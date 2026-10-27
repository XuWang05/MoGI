from __future__ import annotations

import torch
import torch.nn.functional as F

from .external_loader import load_openmag_model_module


_openmag_dgf = load_openmag_model_module("DGF.py")
_BaseDGF = _openmag_dgf.DGF
cluster_loss = _openmag_dgf.cluster_loss
_base_compute_cross_modal_loss = _openmag_dgf.compute_cross_modal_loss
determine_threshold = _openmag_dgf.determine_threshold
filter_adj_by_similarity = _openmag_dgf.filter_adj_by_similarity
graph_contrastive_loss = _openmag_dgf.graph_contrastive_loss
neg_sample_rw = _openmag_dgf.neg_sample_rw
pos_sample_rw = _openmag_dgf.pos_sample_rw


def _chunked_directional_cross_entropy(
    queries: torch.Tensor,
    keys: torch.Tensor,
    margin: float,
    chunk_size: int,
) -> torch.Tensor:
    """Exact row-wise CE without materializing the full similarity matrix."""

    n = queries.size(0)
    if n == 0:
        return queries.sum() * 0.0

    queries = queries.float()
    keys = keys.float()
    chunk = max(1, int(chunk_size))
    total_loss = queries.new_zeros(())

    for row_start in range(0, n, chunk):
        row_end = min(row_start + chunk, n)
        query_chunk = queries[row_start:row_end]
        row_count = row_end - row_start
        row_max = torch.full((row_count,), -float("inf"), device=queries.device, dtype=queries.dtype)
        row_sumexp = torch.zeros((row_count,), device=queries.device, dtype=queries.dtype)
        positives = torch.empty((row_count,), device=queries.device, dtype=queries.dtype)

        for col_start in range(0, n, chunk):
            col_end = min(col_start + chunk, n)
            key_chunk = keys[col_start:col_end]
            sims = (query_chunk @ key_chunk.t()).to(queries.dtype)

            overlap_start = max(row_start, col_start)
            overlap_end = min(row_end, col_end)
            if overlap_start < overlap_end:
                diag_rows = torch.arange(overlap_start, overlap_end, device=queries.device) - row_start
                diag_cols = torch.arange(overlap_start, overlap_end, device=queries.device) - col_start
                sims = sims.clone()
                sims[diag_rows, diag_cols] = sims[diag_rows, diag_cols] - margin
                positives[diag_rows] = sims[diag_rows, diag_cols]

            chunk_max = sims.max(dim=1).values
            new_max = torch.maximum(row_max, chunk_max)
            row_sumexp = row_sumexp * torch.exp(row_max - new_max) + torch.exp(
                sims - new_max.unsqueeze(1)
            ).sum(dim=1)
            row_max = new_max

        total_loss = total_loss + (-positives + row_max + torch.log(row_sumexp)).sum()

    return total_loss / float(n)


def _chunked_mms_loss(
    left: torch.Tensor,
    right: torch.Tensor,
    margin: float,
    chunk_size: int,
) -> torch.Tensor:
    return _chunked_directional_cross_entropy(left, right, margin, chunk_size) + _chunked_directional_cross_entropy(
        right, left, margin, chunk_size
    )


def compute_cross_modal_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    h: torch.Tensor,
    margin: float = 0.001,
    *,
    chunk_size: int = 2048,
    full_threshold: int | None = 4096,
) -> torch.Tensor:
    """Exact OpenMAG DGF loss with an OOM-safe chunked fallback for large graphs."""

    n = z1.size(0)
    if full_threshold is not None and n <= int(full_threshold):
        try:
            return _base_compute_cross_modal_loss(z1, z2, h, margin=margin)
        except torch.OutOfMemoryError:
            if z1.is_cuda:
                torch.cuda.empty_cache()

    return (
        _chunked_mms_loss(z1, z2, margin, chunk_size)
        + _chunked_mms_loss(z1, h, margin, chunk_size)
        + _chunked_mms_loss(z2, h, margin, chunk_size)
    )


class DGF(_BaseDGF):
    """Local wrapper that restores protocol-aligned train-node loss scoping."""

    def __init__(
        self,
        *args,
        cross_modal_chunk_size: int = 2048,
        cross_modal_full_threshold: int | None = 4096,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.cross_modal_chunk_size = max(1, int(cross_modal_chunk_size))
        self.cross_modal_full_threshold = (
            None if cross_modal_full_threshold is None else max(0, int(cross_modal_full_threshold))
        )

    @staticmethod
    def _zero_loss(device: torch.device) -> torch.Tensor:
        return torch.zeros((), device=device, requires_grad=True)

    @staticmethod
    def _select_train_scope(
        z1: torch.Tensor,
        z2: torch.Tensor,
        h: torch.Tensor,
        train_local_idx,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if train_local_idx is None:
            return z1, z2, h

        idx = torch.as_tensor(train_local_idx, device=z1.device, dtype=torch.long).flatten()
        if idx.numel() == 0:
            return None
        idx = torch.unique(idx)
        return (
            z1.index_select(0, idx),
            z2.index_select(0, idx),
            h.index_select(0, idx),
        )

    def forward(self, x, edge_index, use_subgraph=False, train_local_idx=None):
        del use_subgraph
        device = x.device
        n_nodes = x.size(0)
        self.core.device = device

        v_feat = x[:, : self.v_feat_dim]
        t_feat = x[:, self.v_feat_dim :]

        if (
            self._adj_cache is None
            or self._adj_cache.device != device
            or self._adj_cache.size(0) != n_nodes
        ):
            self._adj_cache, self._norm_adj_cache = self._build_adj(edge_index, n_nodes, device)

        z1, z2, h = self.core(t_feat, v_feat, self._norm_adj_cache)

        x_v = F.dropout(F.relu(self.vision_head(h)), p=self.dropout, training=self.training)
        x_t = F.dropout(F.relu(self.text_head(h)), p=self.dropout, training=self.training)

        if not self.training:
            return h, x_v, x_t

        scoped = self._select_train_scope(z1, z2, h, train_local_idx)
        if scoped is None:
            loss_mod = self._zero_loss(device)
        else:
            loss_mod = compute_cross_modal_loss(
                *scoped,
                chunk_size=self.cross_modal_chunk_size,
                full_threshold=self.cross_modal_full_threshold,
            )

        adj = self._adj_cache
        if self.aas:
            threshold = determine_threshold(adj, z1, z2, self.std)
            filtered_adj = filter_adj_by_similarity(adj, z1, z2, threshold)
        else:
            filtered_adj = adj

        pos_rw = pos_sample_rw(
            filtered_adj,
            n_nodes,
            self.walks_per_node,
            self.walk_length,
            self.context_size,
            device,
        )
        neg_rw = neg_sample_rw(
            n_nodes,
            self.walks_per_node,
            self.walk_length,
            self.context_size,
            device,
        )
        loss_nbr = graph_contrastive_loss(pos_rw, neg_rw, h, self.hidden_dim, device)

        loss_comm = self._zero_loss(device)
        if self._kmeans_centers is not None and self._kmeans_labels is not None:
            h_norm = F.normalize(h, dim=1, p=2)
            centers_norm = F.normalize(self._kmeans_centers, dim=1, p=2)
            loss_comm = cluster_loss(h_norm, centers_norm, self._kmeans_labels, self.theta)

        eps = 1e-8
        raw_loss = loss_mod + loss_nbr + loss_comm
        normalized_loss = (
            loss_mod / (loss_mod.detach() + eps)
            + loss_nbr / (loss_nbr.detach() + eps)
        )
        if loss_comm.requires_grad and loss_comm.item() > eps:
            normalized_loss = normalized_loss + loss_comm / (loss_comm.detach() + eps)
        loss = raw_loss.detach() + (normalized_loss - normalized_loss.detach())

        return h, x_v, x_t, loss


__all__ = ["DGF"]
