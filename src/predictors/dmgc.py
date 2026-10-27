from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .external_loader import load_openmag_model_module


_openmag_dmgc = load_openmag_model_module("DMGC.py")
GraphEncoder = _openmag_dmgc.GraphEncoder
AttentionShared = _openmag_dmgc.Attention_shared
FusionRepresentation = _openmag_dmgc.FusionRepresentation

EPS = 1e-15


def _normalize_sparse_binary_edges(
    row: torch.Tensor,
    col: torch.Tensor,
    num_nodes: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    indices = torch.stack([row, col], dim=0)
    rev_indices = torch.stack([col, row], dim=0)
    all_indices = torch.cat([indices, rev_indices], dim=1)
    all_values = torch.ones(all_indices.size(1), device=device, dtype=dtype)
    adj = torch.sparse_coo_tensor(all_indices, all_values, (num_nodes, num_nodes), device=device).coalesce()
    adj = torch.sparse_coo_tensor(
        adj.indices(),
        torch.ones_like(adj.values()),
        adj.size(),
        device=device,
        dtype=dtype,
    ).coalesce()
    idx = adj.indices()
    vals = adj.values()
    degree = torch.zeros(num_nodes, device=device, dtype=dtype)
    degree.index_add_(0, idx[0], vals)
    inv_sqrt_degree = degree.clamp_min(1e-10).rsqrt()
    norm_values = vals * inv_sqrt_degree[idx[0]] * inv_sqrt_degree[idx[1]]
    return torch.sparse_coo_tensor(idx, norm_values, adj.size(), device=device, dtype=dtype).coalesce()


def _sparse_laplacian(norm_adj: torch.Tensor) -> torch.Tensor:
    norm_adj = norm_adj.coalesce()
    n = norm_adj.size(0)
    device = norm_adj.device
    dtype = norm_adj.dtype
    diag = torch.arange(n, device=device)
    identity_idx = torch.stack([diag, diag], dim=0)
    indices = torch.cat([identity_idx, norm_adj.indices()], dim=1)
    values = torch.cat([torch.ones(n, device=device, dtype=dtype), -norm_adj.values()], dim=0)
    return torch.sparse_coo_tensor(indices, values, norm_adj.size(), device=device, dtype=dtype).coalesce()


def _chunked_knn_edges(
    feat: torch.Tensor,
    k: int,
    *,
    largest: bool,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_nodes = feat.size(0)
    k = min(max(int(k), 1), num_nodes)
    chunk_size = max(1, int(chunk_size))
    rows: list[torch.Tensor] = []
    cols: list[torch.Tensor] = []
    feat_t = feat.t()
    for start in range(0, num_nodes, chunk_size):
        end = min(start + chunk_size, num_nodes)
        sim = feat[start:end] @ feat_t
        _, idx = sim.topk(k=k, dim=1, largest=largest)
        row = torch.arange(start, end, device=feat.device).view(-1, 1).expand_as(idx)
        rows.append(row.reshape(-1))
        cols.append(idx.reshape(-1))
        del sim
    return torch.cat(rows, dim=0), torch.cat(cols, dim=0)


def _generate_simple_graph(
    feat: torch.Tensor,
    k_l: int,
    k_h: int,
    *,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # The original code min-max normalizes each row before top-k. That transform
    # is monotone per row, so the low/high-frequency neighbor indices can be
    # recovered directly from cosine top-k/bottom-k without materializing N x N.
    feat = F.normalize(feat.detach().float(), dim=1, p=2)
    num_nodes = feat.size(0)
    row_l, col_l = _chunked_knn_edges(feat, k_l, largest=True, chunk_size=chunk_size)
    row_h, col_h = _chunked_knn_edges(feat, k_h, largest=False, chunk_size=chunk_size)
    adj_l = _normalize_sparse_binary_edges(
        row_l,
        col_l,
        num_nodes,
        device=feat.device,
        dtype=feat.dtype,
    )
    adj_h = _normalize_sparse_binary_edges(
        row_h,
        col_h,
        num_nodes,
        device=feat.device,
        dtype=feat.dtype,
    )
    return adj_l, _sparse_laplacian(adj_h)


def _sce_loss(x: torch.Tensor, y: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)
    return 10.0 * (1.0 - (x * y).sum(dim=-1)).pow(beta).mean()


def _target_distribution(q: torch.Tensor) -> torch.Tensor:
    weight = q.pow(2) / (q.sum(0, keepdim=True) + EPS)
    return (weight.t() / (weight.sum(1) + EPS)).t()


def _torch_kmeans(x: torch.Tensor, num_clusters: int, num_iters: int = 20) -> torch.Tensor:
    n = x.size(0)
    k = max(1, min(int(num_clusters), n))
    if k == 1:
        return torch.zeros(n, device=x.device, dtype=torch.long)

    init = torch.randperm(n, device=x.device)[:k]
    centers = x.index_select(0, init).clone()
    labels = torch.zeros(n, device=x.device, dtype=torch.long)
    for _ in range(num_iters):
        distances = torch.cdist(x, centers, p=2)
        new_labels = distances.argmin(dim=1)
        new_centers = centers.clone()
        for cluster_id in range(k):
            mask = new_labels == cluster_id
            if mask.any():
                new_centers[cluster_id] = x[mask].mean(dim=0)
        if torch.equal(new_labels, labels):
            centers = new_centers
            break
        labels = new_labels
        centers = new_centers
    return labels


def _kl_clustering(z: torch.Tensor, num_clusters: int) -> torch.Tensor:
    z = F.normalize(z, dim=1, p=2)
    labels = _torch_kmeans(z.detach(), num_clusters)
    centers = []
    fallback = z.detach().mean(dim=0)
    for cluster_id in range(max(1, int(num_clusters))):
        mask = labels == cluster_id
        centers.append(z.detach()[mask].mean(dim=0) if mask.any() else fallback)
    cluster_centers = torch.stack(centers, dim=0).to(z.device)

    q = 1.0 / (1.0 + torch.sum((z.unsqueeze(1) - cluster_centers.unsqueeze(0)).pow(2), dim=2))
    q = q.pow(1.0)
    q = (q.t() / (q.sum(1) + EPS)).t()
    p = _target_distribution(q).detach()
    return F.kl_div(q.clamp_min(EPS).log(), p, reduction="mean")


class _OriginalContrast(nn.Module):
    def __init__(self, hidden_dim: int, project_dim: int, tau: float):
        super().__init__()
        self.tau = float(tau)
        self.proj_1 = nn.Sequential(
            nn.Linear(hidden_dim, project_dim),
            nn.BatchNorm1d(project_dim),
            nn.ReLU(),
            nn.Linear(project_dim, project_dim),
        )
        self.proj_2 = nn.Sequential(
            nn.Linear(hidden_dim, project_dim),
            nn.BatchNorm1d(project_dim),
            nn.ReLU(),
            nn.Linear(project_dim, project_dim),
        )
        for module in self.proj_1:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)
        for module in self.proj_2:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)

    def _sim(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        z1_norm = torch.norm(z1, dim=-1, keepdim=True)
        z2_norm = torch.norm(z2, dim=-1, keepdim=True)
        numerator = z1 @ z2.t()
        denominator = z1_norm @ z2_norm.t()
        return torch.exp(numerator / (denominator + EPS) / self.tau)

    def forward(self, z_1: torch.Tensor, z_2: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        z_proj_1 = self.proj_1(z_1)
        z_proj_2 = self.proj_2(z_2)
        matrix_1 = self._sim(z_proj_1, z_proj_2)
        matrix_2 = matrix_1.t()

        dense_pos = pos.to_dense()
        matrix_1 = matrix_1 / (torch.sum(matrix_1, dim=1).view(-1, 1) + EPS)
        loss_1 = -torch.log(matrix_1.mul(dense_pos).sum(dim=-1) + EPS).mean()
        matrix_2 = matrix_2 / (torch.sum(matrix_2, dim=1).view(-1, 1) + EPS)
        loss_2 = -torch.log(matrix_2.mul(dense_pos).sum(dim=-1) + EPS).mean()
        return (loss_1 + loss_2) / 2.0


class _OriginalDMGCCore(nn.Module):
    """DMGC core restored from the original clustering implementation."""

    def __init__(
        self,
        modals: int,
        feats_dim: int,
        hidden_dim: int,
        embed_dim: int,
        num_clusters: int,
        tau: float,
        beta: float,
        dropout: float,
        nlayer: int,
        sparse: bool,
    ):
        super().__init__()
        self.modals = int(modals)
        self.feats_dim = int(feats_dim)
        self.hidden_dim = int(hidden_dim)
        self.embed_dim = int(embed_dim)
        self.num_clusters = int(num_clusters)
        self.nlayer = int(nlayer)
        self.tau = float(tau)
        self.beta = float(beta)
        self.encoder = GraphEncoder(hidden_dim, hidden_dim, dropout, self.nlayer, sparse=sparse)
        self.att = AttentionShared(hidden_dim)
        self.att_t = AttentionShared(hidden_dim)
        self.att_m = AttentionShared(hidden_dim)
        self.decoder = nn.Sequential(
            nn.Linear(2 * hidden_dim, embed_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, feats_dim),
        )
        for layer in self.decoder:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))

        self.contrast_l = _OriginalContrast(hidden_dim, hidden_dim, self.tau)
        self.contrast_h = _OriginalContrast(hidden_dim, hidden_dim, self.tau)
        self.contrast = _OriginalContrast(hidden_dim, hidden_dim, self.tau)
        self.fusion_1 = FusionRepresentation()
        self.fusion_2 = FusionRepresentation()

        self.multi_view_projections = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(self.feats_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
                for _ in range(modals)
            ]
        )
        self.multi_view_projections_t = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(self.feats_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
                for _ in range(modals)
            ]
        )
        self.multi_view_projections_m = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(self.feats_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
                for _ in range(modals)
            ]
        )

    def _encode(self, f_list, adj_l, L_hs):
        t_list = f_list[0]
        m_list = f_list[1]
        zt_list = [self.multi_view_projections_t[i](t_list[i]) for i in range(len(t_list))]
        zm_list = [self.multi_view_projections_m[i](m_list[i]) for i in range(len(m_list))]
        z_list = [zt_list, zm_list]

        z_lps = []
        z_hps = []
        for i in range(self.modals):
            z_l_sublist = []
            z_h_sublist = []
            for j in range(len(z_list[0])):
                z_l_sublist.append(self.encoder(z_list[i][j], adj_l))
                z_h_sublist.append(self.encoder(z_list[i][j], L_hs[i]))
            z_lps.append(z_l_sublist)
            z_hps.append(z_h_sublist)

        zt_mean_l = torch.stack(z_lps[0], dim=0).mean(dim=0)
        zm_mean_l = torch.stack(z_lps[1], dim=0).mean(dim=0)
        zt_mean_h = torch.stack(z_hps[0], dim=0).mean(dim=0)
        zm_mean_h = torch.stack(z_hps[1], dim=0).mean(dim=0)

        z_t = self.fusion_1(zt_mean_l, zt_mean_h)
        z_m = self.fusion_2(zm_mean_l, zm_mean_h)
        z = self.att([z_t], [z_m])
        return z, z_t, z_m, z_lps, z_hps, [zt_mean_l, zm_mean_l], [zt_mean_h, zm_mean_h]

    def forward(self, f_list, adj_l, L_hs):
        z, z_t, z_m, z_lps, z_hps, z_lps_mean, z_hps_mean = self._encode(f_list, adj_l, L_hs)

        loss_rec = 0.0
        for i in range(self.modals):
            z_cat = torch.cat([torch.stack(z_lps[i], dim=0), torch.stack(z_hps[i], dim=0)], dim=-1)
            fea_rec = self.decoder(z_cat)
            loss_rec = loss_rec + _sce_loss(fea_rec, torch.stack(f_list[i], dim=0))
        loss_rec = loss_rec / (len(f_list[0]) * 2)

        # The public DMGC training script sets lamb=0 and miu=0.  We keep the
        # same effective objective: reconstruction + KL clustering.
        loss_clu = _kl_clustering(z, self.num_clusters)
        loss = loss_rec + loss_clu
        return loss, z

    def get_embeds(self, f_list, adj_l, L_hs):
        z, _, _, _, _, _, _ = self._encode(f_list, adj_l, L_hs)
        return z.detach()


class DMGC(nn.Module):
    """Protocol adapter around the original DMGC clustering core.

    The original repository returns one fused node embedding for clustering.
    Paired image-text retrieval still needs two branches, so this wrapper keeps
    DMGC's internal graph/loss/embedding path intact and adds only lightweight
    retrieval heads on the fused embedding.
    """

    def __init__(
        self,
        v_feat_dim: int,
        t_feat_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 1,
        tau: float = 1.0,
        beta: float = 0.1,
        dropout: float = 0.5,
        num_clusters: int = 2,
        embed_dim: int | None = None,
        k_l: int = 10,
        k_h: int = 6,
        graph_chunk_size: int | None = None,
        sparse: bool = False,
        **kwargs,
    ):
        super().__init__()
        del kwargs
        if v_feat_dim != t_feat_dim:
            raise ValueError(
                "The original DMGC implementation assumes equal text/image feature dimensions; "
                f"got v_feat_dim={v_feat_dim}, t_feat_dim={t_feat_dim}."
            )
        self.v_feat_dim = int(v_feat_dim)
        self.t_feat_dim = int(t_feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.k_l = int(k_l)
        self.k_h = int(k_h)
        self.graph_chunk_size = graph_chunk_size
        self.can_return_loss = True
        self.core = _OriginalDMGCCore(
            modals=2,
            feats_dim=self.v_feat_dim,
            hidden_dim=hidden_dim,
            embed_dim=embed_dim or hidden_dim,
            num_clusters=num_clusters,
            tau=tau,
            beta=beta,
            dropout=dropout,
            nlayer=num_layers,
            sparse=sparse,
        )
        self.vision_head = nn.Linear(hidden_dim, hidden_dim)
        self.text_head = nn.Linear(hidden_dim, hidden_dim)
        self._adj_l = None
        self._L_hs = None
        self._graph_built = False

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _build_original_graphs(self, text_feat: torch.Tensor, image_feat: torch.Tensor):
        with torch.no_grad():
            chunk_size = self.graph_chunk_size
            if chunk_size is None:
                chunk_size = 1024 if text_feat.is_cuda else 256
            print(
                f"[DMGC] building original feature kNN graphs: "
                f"N={text_feat.size(0)} dim={text_feat.size(1)} k_l={self.k_l} k_h={self.k_h} "
                f"chunk={chunk_size} device={text_feat.device}",
                flush=True,
            )
            text_norm = F.normalize(text_feat.detach().float(), p=2, dim=1)
            image_norm = F.normalize(image_feat.detach().float(), p=2, dim=1)
            # main_mm.py sets r=1, so the shared low-pass graph is built from
            # the text view; high-pass graphs are modality-specific.
            adj_l, text_lh = _generate_simple_graph(text_norm, self.k_l, self.k_h, chunk_size=chunk_size)
            _, image_lh = _generate_simple_graph(image_norm, self.k_l, self.k_h, chunk_size=chunk_size)
        return adj_l, [text_lh, image_lh]

    def forward(self, x, edge_index, use_subgraph=False):
        del edge_index
        del use_subgraph
        image_feat = x[:, : self.v_feat_dim]
        text_feat = x[:, self.v_feat_dim : self.v_feat_dim + self.t_feat_dim]
        if not self._graph_built or self._adj_l is None or self._adj_l.size(0) != x.size(0):
            self._adj_l, self._L_hs = self._build_original_graphs(text_feat, image_feat)
            self._graph_built = True

        f_list = [[text_feat], [image_feat]]
        if self.training:
            loss, h = self.core(f_list, self._adj_l, self._L_hs)
        else:
            h = self.core.get_embeds(f_list, self._adj_l, self._L_hs)
            loss = None

        x_vision = F.dropout(F.relu(self.vision_head(h)), p=self.dropout, training=self.training)
        x_text = F.dropout(F.relu(self.text_head(h)), p=self.dropout, training=self.training)
        if self.training:
            return h, x_vision, x_text, loss
        return h, x_vision, x_text


__all__ = ["DMGC"]
