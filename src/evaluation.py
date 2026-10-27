"""Reconstruct and verify the held-out top-prefix comparison."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


KEYS = ["dataset", "seed", "backbone", "node", "modality"]
GROUPS = ["dataset", "seed", "backbone", "modality", "method"]
DEPTHS = (5, 10, 20)
MOGI = "posterior_rank_consensus"
COMPARATORS = (
    "feature_ablation",
    "grouped_shapley",
    "integrated_gradients",
    "gnnexplainer",
    "goat_reference_direct_term",
)
MAIN_METHODS = (*COMPARATORS, MOGI)
DISPLAY_NAMES = {
    "feature_ablation": "Feature Ablation",
    "grouped_shapley": "Grouped Shapley",
    "integrated_gradients": "Integrated Gradients",
    "gnnexplainer": "GNNExplainer",
    "goat_reference_direct_term": "GOAt direct term",
    MOGI: "MoGI",
}


def evaluate_prefixes(scores: pd.DataFrame, utility: pd.DataFrame) -> pd.DataFrame:
    """Rank within each modality and recompute every reported prefix metric."""
    merged = scores.merge(utility, on=KEYS, validate="many_to_one")
    if merged["local_loss_benefit"].isna().any():
        raise ValueError("a candidate is missing held-out utility")

    contexts: list[dict[str, float | int | str]] = []
    for key, group in merged.groupby(GROUPS, sort=True):
        ordered = group.sort_values(["score", "node"], ascending=[False, True])
        for depth in DEPTHS:
            k = max(1, math.ceil(len(ordered) * depth / 100.0))
            chosen = ordered.head(k)
            contexts.append(
                {
                    "method": key[4],
                    "depth_percent": depth,
                    "mean_local_loss_benefit": float(chosen["local_loss_benefit"].mean()),
                    "harmful_selection_rate": float((chosen["local_loss_benefit"] < 0).mean()),
                }
            )

    context_frame = pd.DataFrame(contexts)
    return (
        context_frame.groupby(["method", "depth_percent"], as_index=False)
        .agg(
            rows=("mean_local_loss_benefit", "size"),
            mean_local_loss_benefit=("mean_local_loss_benefit", "mean"),
            mean_harmful_selection_rate=("harmful_selection_rate", "mean"),
        )
        .sort_values(["method", "depth_percent"])
        .reset_index(drop=True)
    )


def verify_reported_summary(reproduced: pd.DataFrame, expected: pd.DataFrame) -> None:
    columns = [
        "method",
        "depth_percent",
        "rows",
        "mean_local_loss_benefit",
        "mean_harmful_selection_rate",
    ]
    left = reproduced[columns].sort_values(["method", "depth_percent"]).reset_index(drop=True)
    right = expected[columns].sort_values(["method", "depth_percent"]).reset_index(drop=True)
    if not left[["method", "depth_percent", "rows"]].equals(
        right[["method", "depth_percent", "rows"]]
    ):
        raise AssertionError("reported result keys or row counts do not match")
    for column in ("mean_local_loss_benefit", "mean_harmful_selection_rate"):
        error = np.max(np.abs(left[column].to_numpy() - right[column].to_numpy()))
        if error > 1e-12:
            raise AssertionError(f"{column} mismatch: max absolute error {error:.3e}")


def assert_main_result(summary: pd.DataFrame) -> None:
    indexed = summary.set_index(["method", "depth_percent"])
    for depth in DEPTHS:
        mogi = indexed.loc[(MOGI, depth), "mean_local_loss_benefit"]
        if not all(
            mogi > indexed.loc[(method, depth), "mean_local_loss_benefit"]
            for method in COMPARATORS
        ):
            raise AssertionError(f"MoGI is not the aggregate leader at {depth}%")


def format_main_table(summary: pd.DataFrame) -> str:
    table = summary.pivot(index="method", columns="depth_percent", values="mean_local_loss_benefit")
    order = [method for method in MAIN_METHODS if method in table.index]
    table = table.loc[order, list(DEPTHS)].rename(index=DISPLAY_NAMES)
    table.columns = [f"{depth}%" for depth in DEPTHS]
    return table.to_string(float_format=lambda value: f"{value:.6f}")

