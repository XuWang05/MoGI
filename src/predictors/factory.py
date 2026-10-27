"""Build and load the eight frozen predictors used by the paper."""

from __future__ import annotations

import inspect
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import GAT, GCN, GraphSAGE, LGMRec
from .dmgc import DMGC
from .mmgcn import Net as MMGCN
from .mgat import MGAT


MATCHED_DIM = 256
PREDICTOR_NAMES = (
    "gcn",
    "graphsage",
    "gat",
    "mmgcn",
    "mgat",
    "lgmrec",
    "dmgc",
    "dgf",
)


class ModalitySeparatedGraphModel(nn.Module):
    """Run the same graph architecture independently on image and text."""

    def __init__(
        self,
        image_dim: int,
        text_dim: int,
        image_encoder: nn.Module,
        text_encoder: nn.Module,
    ):
        super().__init__()
        self.image_dim = int(image_dim)
        self.text_dim = int(text_dim)
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.image_input_adapter = nn.Linear(image_dim, MATCHED_DIM)
        self.text_input_adapter = nn.Linear(text_dim, MATCHED_DIM)
        hidden = int(image_encoder.vision_head.out_features)
        self.image_head = nn.Linear(hidden, hidden)
        self.text_head = nn.Linear(hidden, hidden)

    @staticmethod
    def _branch(encoder: nn.Module, features: torch.Tensor, edge_index: torch.Tensor):
        outputs = encoder(features, edge_index, use_subgraph=False)
        if isinstance(outputs, (tuple, list)):
            return outputs[0]
        return outputs

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, use_subgraph: bool = False):
        del use_subgraph
        image = self.image_input_adapter(x[:, : self.image_dim])
        text = self.text_input_adapter(
            x[:, self.image_dim : self.image_dim + self.text_dim]
        )
        image_hidden = self._branch(self.image_encoder, image, edge_index)
        text_hidden = self._branch(self.text_encoder, text, edge_index)
        image_out = F.normalize(F.relu(self.image_head(image_hidden)), dim=-1)
        text_out = F.normalize(F.relu(self.text_head(text_hidden)), dim=-1)
        return F.normalize(image_out + text_out, dim=-1), image_out, text_out


class InputAdaptedConcatModel(nn.Module):
    """Project modalities to the matched dimension before a multimodal model."""

    def __init__(self, image_dim: int, text_dim: int, base_model: nn.Module):
        super().__init__()
        self.image_dim = int(image_dim)
        self.text_dim = int(text_dim)
        self.image_input_adapter = nn.Linear(image_dim, MATCHED_DIM)
        self.text_input_adapter = nn.Linear(text_dim, MATCHED_DIM)
        self.base_model = base_model

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        use_subgraph: bool = False,
        n_id: torch.Tensor | None = None,
    ):
        image = self.image_input_adapter(x[:, : self.image_dim])
        text = self.text_input_adapter(
            x[:, self.image_dim : self.image_dim + self.text_dim]
        )
        features = torch.cat([image, text], dim=1)
        kwargs = {}
        signature = inspect.signature(self.base_model.forward).parameters
        if "use_subgraph" in signature:
            kwargs["use_subgraph"] = use_subgraph
        if "n_id" in signature and n_id is not None:
            kwargs["n_id"] = n_id
        return self.base_model(features, edge_index, **kwargs)


class DGFClassificationAdapter(nn.Module):
    """Use DGF's graph filter and propagation core under node classification."""

    def __init__(self, wrapped: InputAdaptedConcatModel):
        super().__init__()
        self.wrapped = wrapped

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, use_subgraph: bool = False):
        del use_subgraph
        wrapped = self.wrapped
        base = wrapped.base_model
        image = wrapped.image_input_adapter(x[:, : wrapped.image_dim])
        text = wrapped.text_input_adapter(
            x[:, wrapped.image_dim : wrapped.image_dim + wrapped.text_dim]
        )
        base.core.device = x.device
        if (
            base._adj_cache is None
            or base._adj_cache.device != x.device
            or base._adj_cache.size(0) != x.size(0)
        ):
            base._adj_cache, base._norm_adj_cache = base._build_adj(
                edge_index, x.size(0), x.device
            )
        _, _, fused = base.core(text, image, base._norm_adj_cache)
        image_out = F.dropout(
            F.relu(base.vision_head(fused)), p=base.dropout, training=self.training
        )
        text_out = F.dropout(
            F.relu(base.text_head(fused)), p=base.dropout, training=self.training
        )
        return fused, image_out, text_out


class DMGCClassificationAdapter(nn.Module):
    """Use DMGC's low/high-pass graph encoder under node classification."""

    def __init__(self, image_dim: int, text_dim: int):
        super().__init__()
        self.image_dim = int(image_dim)
        self.text_dim = int(text_dim)
        self.image_input_adapter = nn.Linear(image_dim, MATCHED_DIM)
        self.text_input_adapter = nn.Linear(text_dim, MATCHED_DIM)
        self.base_model = DMGC(
            v_feat_dim=MATCHED_DIM,
            t_feat_dim=MATCHED_DIM,
            hidden_dim=128,
            num_layers=1,
            tau=1.0,
            beta=0.1,
            dropout=0.5,
            num_clusters=2,
            embed_dim=128,
            k_l=10,
            k_h=6,
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, use_subgraph: bool = False):
        del edge_index
        del use_subgraph
        image = self.image_input_adapter(x[:, : self.image_dim])
        text = self.text_input_adapter(
            x[:, self.image_dim : self.image_dim + self.text_dim]
        )
        base = self.base_model
        if not base._graph_built or base._adj_l is None or base._adj_l.size(0) != x.size(0):
            base._adj_l, base._L_hs = base._build_original_graphs(text, image)
            base._graph_built = True
        fused = base.core._encode([[text], [image]], base._adj_l, base._L_hs)[0]
        image_out = F.dropout(
            F.relu(base.vision_head(fused)), p=base.dropout, training=self.training
        )
        text_out = F.dropout(
            F.relu(base.text_head(fused)), p=base.dropout, training=self.training
        )
        return fused, image_out, text_out


class FrozenPredictor(nn.Module):
    """Common frozen backbone plus node-classification head."""

    def __init__(self, backbone: nn.Module, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.LazyLinear(num_classes)

    def forward(
        self,
        image: torch.Tensor,
        text: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        features = torch.cat([image, text], dim=1)
        outputs = self.backbone(features, edge_index, use_subgraph=False)
        fused = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
        return self.head(fused)


def _separated(
    encoder_type,
    image_dim: int,
    text_dim: int,
    **kwargs,
) -> ModalitySeparatedGraphModel:
    return ModalitySeparatedGraphModel(
        image_dim,
        text_dim,
        encoder_type(in_dim=MATCHED_DIM, **kwargs),
        encoder_type(in_dim=MATCHED_DIM, **kwargs),
    )


def _make_dgf(image_dim: int, text_dim: int) -> DGFClassificationAdapter:
    from .dgf import DGF

    base = DGF(
        v_feat_dim=MATCHED_DIM,
        t_feat_dim=MATCHED_DIM,
        hidden_dim=64,
        alpha=1.0,
        beta=1.0,
        num_layers=10,
        theta=0.3,
        walks_per_node=10,
        walk_length=5,
        context_size=3,
        aas=True,
        std=1.0,
        cross_modal_chunk_size=2048,
        cross_modal_full_threshold=4096,
        dropout=0.0,
    )
    return DGFClassificationAdapter(InputAdaptedConcatModel(image_dim, text_dim, base))


def build_predictor(
    name: str,
    *,
    image_dim: int,
    text_dim: int,
    num_nodes: int,
    num_classes: int,
    device: str | torch.device = "cpu",
) -> FrozenPredictor:
    """Instantiate one exact predictor architecture under the common head."""

    key = name.strip().lower()
    if key not in PREDICTOR_NAMES:
        raise ValueError(f"unknown predictor {name!r}; choose from {PREDICTOR_NAMES}")

    if key == "gcn":
        backbone = _separated(
            GCN, image_dim, text_dim, hidden_dim=256, num_layers=3, dropout=0.2
        )
    elif key == "graphsage":
        backbone = _separated(
            GraphSAGE, image_dim, text_dim, hidden_dim=256, num_layers=3, dropout=0.02
        )
    elif key == "gat":
        backbone = _separated(
            GAT,
            image_dim,
            text_dim,
            hidden_dim=256,
            num_layers=3,
            heads=3,
            dropout=0.1,
            att_dropout=0.1,
        )
    elif key == "lgmrec":
        backbone = _separated(
            LGMRec,
            image_dim,
            text_dim,
            hidden_dim=128,
            num_layers=3,
            dropout=0.2,
            hyper_num=64,
            alpha=0.1,
        )
    elif key == "mmgcn":
        base = MMGCN(
            v_feat_dim=MATCHED_DIM,
            t_feat_dim=MATCHED_DIM,
            num_nodes=num_nodes,
            aggr_mode="mean",
            concate=False,
            num_layers=2,
            has_id=False,
            dim_x=128,
            v_dim=MATCHED_DIM,
        )
        backbone = InputAdaptedConcatModel(image_dim, text_dim, base)
    elif key == "mgat":
        base = MGAT(
            v_feat_dim=MATCHED_DIM,
            t_feat_dim=MATCHED_DIM,
            num_nodes=num_nodes,
            num_layers=1,
            dim_x=128,
            v_dim=MATCHED_DIM,
            use_id=False,
        )
        backbone = InputAdaptedConcatModel(image_dim, text_dim, base)
    elif key == "dmgc":
        backbone = DMGCClassificationAdapter(image_dim, text_dim)
    else:
        backbone = _make_dgf(image_dim, text_dim)

    model = FrozenPredictor(backbone, num_classes).to(device)
    if key == "lgmrec":
        for module in model.modules():
            if module.__class__.__name__ != "HGNNLayer":
                continue

            def deterministic_eval_forward(
                layer: nn.Module, x: torch.Tensor
            ) -> torch.Tensor:
                scores = layer.hyper_projector(x)
                incidence = (
                    F.gumbel_softmax(scores, tau=layer.tau, dim=1, hard=False)
                    if layer.training
                    else F.softmax(scores / layer.tau, dim=1)
                )
                out = x
                for _ in range(layer.n_layers):
                    out = torch.mm(incidence, torch.mm(incidence.T, out))
                return out

            module.forward = types.MethodType(deterministic_eval_forward, module)
    return model


def load_predictor_checkpoint(
    name: str,
    checkpoint: str | Path,
    *,
    image_dim: int,
    text_dim: int,
    num_nodes: int,
    num_classes: int,
    device: str | torch.device = "cpu",
) -> FrozenPredictor:
    """Build one architecture and strictly load a frozen state dictionary."""

    model = build_predictor(
        name,
        image_dim=image_dim,
        text_dim=text_dim,
        num_nodes=num_nodes,
        num_classes=num_classes,
        device=device,
    )
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model
