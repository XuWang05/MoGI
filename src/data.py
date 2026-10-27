"""Load and validate the exact inputs used by the main comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


DATASETS = {"SemArt", "Grocery", "Toys", "Movies", "RedditS"}
PREDICTORS = {"gcn", "graphsage", "gat", "mmgcn", "mgat", "lgmrec", "dmgc", "dgf"}
SEEDS = {44, 45, 46}
MODALITIES = {"text", "image"}
EXPECTED_CANDIDATES_PER_METHOD = 52_800
KEY_COLUMNS = ["dataset", "seed", "backbone", "node", "modality"]
EPS = 1e-9


def propagate_training_labels(
    row_normalized_adjacency: object,
    labels: np.ndarray,
    train_indices: np.ndarray,
    num_classes: int,
    *,
    steps: int = 5,
    restart: float = 0.15,
) -> np.ndarray:
    """Construct MoGI's task posterior direction from training labels only."""
    seed = np.zeros((len(labels), num_classes), dtype=np.float32)
    seed[train_indices, labels[train_indices]] = 1.0
    scores = seed.copy()
    for _ in range(steps):
        scores = restart * seed + (1.0 - restart) * row_normalized_adjacency.dot(scores)
        scores[train_indices] = seed[train_indices]
    row_sum = scores.sum(axis=1, keepdims=True)
    uniform = np.full_like(scores, 1.0 / num_classes)
    probabilities = np.divide(scores, row_sum, out=uniform, where=row_sum > EPS)
    return np.clip(probabilities, EPS, 1.0)


def target_shells(
    adjacency: object,
    source: int,
    target_mask: np.ndarray,
    *,
    max_targets_per_shell: int = 120,
) -> np.ndarray:
    """Return the capped, disjoint self/one-hop/two-hop evaluation targets."""
    one = adjacency.getrow(source).indices.astype(np.int64)
    two = adjacency.getrow(source).dot(adjacency).indices.astype(np.int64)
    one = one[(one != source) & target_mask[one]]
    one_set = set(one.tolist())
    two = np.asarray(
        [node for node in two if node != source and node not in one_set and target_mask[node]],
        dtype=np.int64,
    )
    self_nodes = np.asarray([source], dtype=np.int64) if target_mask[source] else np.empty(0, dtype=np.int64)
    return np.concatenate(
        [
            self_nodes[:max_targets_per_shell],
            np.sort(one)[:max_targets_per_shell],
            np.sort(two)[:max_targets_per_shell],
        ]
    )


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"missing packaged input: {path}")
    return pd.read_csv(path)


def load_benchmark(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scores = _read_csv(data_dir / "candidate_scores.csv")
    utility = _read_csv(data_dir / "heldout_utility.csv")
    expected = _read_csv(data_dir / "reported_summary.csv")

    required_scores = {*KEY_COLUMNS, "method", "score"}
    required_utility = {*KEY_COLUMNS, "local_loss_benefit"}
    if not required_scores.issubset(scores.columns):
        raise ValueError("candidate_scores.csv has an invalid schema")
    if not required_utility.issubset(utility.columns):
        raise ValueError("heldout_utility.csv has an invalid schema")
    if scores.duplicated(KEY_COLUMNS + ["method"]).any():
        raise ValueError("duplicate candidate score rows")
    if utility.duplicated(KEY_COLUMNS).any():
        raise ValueError("duplicate held-out utility rows")
    if not np.isfinite(scores["score"].to_numpy()).all() or not np.isfinite(
        utility["local_loss_benefit"].to_numpy()
    ).all():
        raise ValueError("non-finite score or utility input")

    if set(scores["dataset"]) != DATASETS:
        raise ValueError("dataset coverage mismatch")
    if set(scores["backbone"]) != PREDICTORS:
        raise ValueError("predictor coverage mismatch")
    if set(scores["seed"]) != SEEDS:
        raise ValueError("seed coverage mismatch")
    if set(scores["modality"]) != MODALITIES:
        raise ValueError("modality coverage mismatch")

    method_counts = scores.groupby("method").size()
    if len(method_counts) != 9 or set(method_counts.to_list()) != {
        EXPECTED_CANDIDATES_PER_METHOD
    }:
        raise ValueError("method or candidate coverage mismatch")
    if len(utility) != EXPECTED_CANDIDATES_PER_METHOD:
        raise ValueError("held-out utility coverage mismatch")
    return scores, utility, expected
