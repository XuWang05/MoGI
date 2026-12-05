"""Load and validate the exact inputs used by the main comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .mogi import EPS, HARD_METHOD, MOGI_METHOD, SOFT_METHOD


DATASETS = {"SemArt", "Grocery", "Toys", "Movies", "RedditS"}
PREDICTORS = {"gcn", "graphsage", "gat", "mmgcn", "mgat", "lgmrec", "dmgc", "dgf"}
SEEDS = {44, 45, 46}
MODALITIES = {"text", "image"}
CANDIDATES_PER_MODALITY = 220
KEY_COLUMNS = ["dataset", "seed", "backbone", "node", "modality"]
CONTEXT_COLUMNS = ["dataset", "seed", "backbone", "modality"]
EXPECTED_CONTEXTS = len(DATASETS) * len(PREDICTORS) * len(SEEDS) * len(MODALITIES)
EXPECTED_CANDIDATES_PER_METHOD = EXPECTED_CONTEXTS * CANDIDATES_PER_MODALITY


def propagate_training_labels(
    row_normalized_adjacency: object,
    labels: np.ndarray,
    train_indices: np.ndarray,
    num_classes: int,
    *,
    steps: int = 5,
    restart: float = 0.15,
) -> np.ndarray:
    """Return the propagated class distribution Q using training labels only."""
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
    compressed = path.with_suffix(path.suffix + ".gz")
    if compressed.is_file():
        return pd.read_csv(compressed)
    if path.is_file():
        return pd.read_csv(path)
    raise FileNotFoundError(
        f"Missing {path.name} or {compressed.name} in {path.parent}. "
        "Use the code and data archive, including its data directory."
    )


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
    # Read MoGI alone even when the supplied archive has additional score rows.
    readings = {HARD_METHOD, SOFT_METHOD}
    mogi_methods = {MOGI_METHOD, *readings}
    scores = scores.loc[scores["method"].isin(mogi_methods)].copy()
    methods = set(scores["method"])
    if methods not in ({MOGI_METHOD}, mogi_methods):
        raise ValueError("provide MoGI scores and, optionally, both directional readings")
    if "method" not in expected:
        raise ValueError("reported_summary.csv has an invalid schema")
    expected = expected.loc[expected["method"].isin(methods)].copy()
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

    context_counts = scores.groupby(CONTEXT_COLUMNS + ["method"]).size()
    if (len(context_counts) != EXPECTED_CONTEXTS * len(methods) or
            not context_counts.eq(CANDIDATES_PER_MODALITY).all()):
        raise ValueError("each MoGI score must rank 220 candidates in all 240 modality contexts")
    if len(utility) != EXPECTED_CANDIDATES_PER_METHOD:
        raise ValueError("held-out utility coverage mismatch")
    return scores, utility, expected
