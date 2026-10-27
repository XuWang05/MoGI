"""Model-independent reference replacement for a frozen graph predictor."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class FrozenPredictor(Protocol):
    """Minimal interface required by MoGI; no retraining is performed."""

    def predict(
        self,
        adjacency: np.ndarray,
        text_features: np.ndarray,
        image_features: np.ndarray,
    ) -> np.ndarray:
        """Return a node-by-class probability matrix."""


def training_mean(features: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    """Return the same-modality reference computed from training nodes only."""
    if features.ndim != 2 or train_mask.shape != (features.shape[0],):
        raise ValueError("feature or training-mask shape mismatch")
    if not np.any(train_mask):
        raise ValueError("training mask is empty")
    return features[train_mask].mean(axis=0)


def reference_replace(
    text_features: np.ndarray,
    image_features: np.ndarray,
    *,
    node: int,
    modality: str,
    reference: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace one node representation while leaving graph and predictor fixed."""
    text = text_features.copy()
    image = image_features.copy()
    target = text if modality == "text" else image if modality == "image" else None
    if target is None:
        raise ValueError("modality must be 'text' or 'image'")
    if reference.shape != target[node].shape:
        raise ValueError("reference shape mismatch")
    target[node] = reference
    return text, image


def original_and_replaced_predictions(
    predictor: FrozenPredictor,
    adjacency: np.ndarray,
    text_features: np.ndarray,
    image_features: np.ndarray,
    *,
    node: int,
    modality: str,
    reference: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the same frozen predictor before and after one replacement."""
    original = predictor.predict(adjacency, text_features, image_features)
    text, image = reference_replace(
        text_features,
        image_features,
        node=node,
        modality=modality,
        reference=reference,
    )
    replaced = predictor.predict(adjacency, text, image)
    return original, replaced

