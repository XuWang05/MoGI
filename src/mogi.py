"""MoGI graph-response scoring and within-modality rank consensus."""

from __future__ import annotations

import numpy as np
import pandas as pd


POSTERIOR_WEIGHT = 0.10
HARD_WEIGHT = 0.50
SOFT_WEIGHT = 0.50
EPS = 1e-9
HARD_METHOD = "posterior_targeted_probability_drop_beta_0.10"
SOFT_METHOD = "posterior_expected_log_loss_beta_0.10"
MOGI_METHOD = "posterior_rank_consensus"


def graph_response_readings(
    original_probabilities: np.ndarray,
    replaced_probabilities: np.ndarray,
    propagated_training_labels: np.ndarray,
) -> tuple[float, float]:
    """Return the favored-class and full-distribution readings on the retained targets.

    Inputs correspond to P, P^{-e}, and Q in the paper. The mixture R is the
    task posterior. Held-out labels are not used by either reading.
    """
    p = np.asarray(original_probabilities, dtype=np.float64)
    replaced = np.asarray(replaced_probabilities, dtype=np.float64)
    q = np.asarray(propagated_training_labels, dtype=np.float64)
    if p.ndim != 2 or p.size == 0 or p.shape != replaced.shape or p.shape != q.shape:
        raise ValueError("probability arrays must have the same nonempty [targets, classes] shape")
    if any(np.any(values < 0) or not np.isfinite(values).all() for values in (p, replaced, q)):
        raise ValueError("probabilities must be finite and nonnegative")
    p = np.maximum(p, EPS)
    replaced = np.maximum(replaced, EPS)
    posterior = (1.0 - POSTERIOR_WEIGHT) * p + POSTERIOR_WEIGHT * q
    target_class = posterior.argmax(axis=1)
    row = np.arange(len(p))
    targeted_drop = np.mean(p[row, target_class] - replaced[row, target_class])
    expected_log_loss_change = np.mean(
        np.sum(posterior * (np.log(p) - np.log(replaced)), axis=1)
    )
    return float(targeted_drop), float(expected_log_loss_change)


def add_rank_consensus(raw_scores: pd.DataFrame) -> pd.DataFrame:
    """Append the equal-rank consensus that forms the final MoGI score."""
    keys = ["dataset", "seed", "backbone", "node", "modality"]
    groups = ["dataset", "seed", "backbone", "modality"]
    hard = raw_scores[raw_scores["method"] == HARD_METHOD].copy()
    soft = raw_scores[raw_scores["method"] == SOFT_METHOD][keys + ["score"]].rename(
        columns={"score": "soft_score"}
    )
    hard["hard_rank"] = hard.groupby(groups)["score"].rank(method="average")
    soft["soft_rank"] = soft.groupby(groups)["soft_score"].rank(method="average")
    consensus = hard.merge(soft[keys + ["soft_rank"]], on=keys, validate="one_to_one")
    candidate_count = consensus.groupby(groups)["node"].transform("size")
    consensus["score"] = (
        HARD_WEIGHT * consensus["hard_rank"] + SOFT_WEIGHT * consensus["soft_rank"]
    ) / candidate_count
    consensus["method"] = MOGI_METHOD
    return pd.concat([raw_scores, consensus[raw_scores.columns]], ignore_index=True)


def rebuild_and_verify_mogi(scores: pd.DataFrame) -> pd.DataFrame:
    """Rebuild final MoGI scores from the two saved directional readings."""
    keys = ["dataset", "seed", "backbone", "node", "modality"]
    reported = (
        scores[scores["method"] == MOGI_METHOD][keys + ["score"]]
        .sort_values(keys)
        .reset_index(drop=True)
    )
    components = scores[scores["method"] != MOGI_METHOD].copy()
    rebuilt = add_rank_consensus(components)
    regenerated = (
        rebuilt[rebuilt["method"] == MOGI_METHOD][keys + ["score"]]
        .sort_values(keys)
        .reset_index(drop=True)
    )
    if not reported[keys].equals(regenerated[keys]):
        raise AssertionError("rebuilt MoGI candidate keys do not match")
    error = np.max(np.abs(reported["score"].to_numpy() - regenerated["score"].to_numpy()))
    if error > 1e-12:
        raise AssertionError(f"rebuilt MoGI score mismatch: max absolute error {error:.3e}")
    return rebuilt
