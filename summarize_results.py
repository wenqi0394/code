"""Summarize run-level ARI/NMI as mean +/- sample standard deviation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd


from utils import atomic_csv as atomic_to_csv


def mean_std_text(mean: float, std: float) -> str:
    if pd.isna(std):
        return f"{mean:.4f} ± NA"
    return f"{mean:.4f} ± {std:.4f}"


def _as_strings(values: Iterable[object]) -> list[str]:
    return [str(value) for value in values]


def write_summaries(
    metrics: pd.DataFrame,
    output_dir: Path,
    *,
    expected_samples: Iterable[object] | None = None,
    expected_seeds: Iterable[int] | None = None,
) -> None:
    if metrics.empty:
        return

    output_dir = Path(output_dir)
    clean = metrics.copy()
    clean["dataset"] = clean["dataset"].astype(str)
    clean["seed"] = clean["seed"].astype(int)
    clean["ari"] = pd.to_numeric(clean["ari"], errors="raise")
    clean["nmi"] = pd.to_numeric(clean["nmi"], errors="raise")
    clean = clean.drop_duplicates(["dataset", "seed"], keep="last")

    sample_order = (
        _as_strings(expected_samples)
        if expected_samples is not None
        else sorted(clean["dataset"].unique())
    )
    seed_order = (
        [int(seed) for seed in expected_seeds]
        if expected_seeds is not None
        else sorted(clean["seed"].unique())
    )
    expected_sample_set = set(sample_order)
    expected_seed_set = set(seed_order)

    per_sample = (
        clean.groupby("dataset", as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            ari_mean=("ari", "mean"),
            ari_std=("ari", "std"),
            nmi_mean=("nmi", "mean"),
            nmi_std=("nmi", "std"),
        )
    )
    per_sample["complete"] = per_sample["dataset"].map(
        lambda dataset: set(clean.loc[clean["dataset"] == dataset, "seed"])
        == expected_seed_set
    )
    per_sample["ari_mean_std"] = per_sample.apply(
        lambda row: mean_std_text(row["ari_mean"], row["ari_std"]), axis=1
    )
    per_sample["nmi_mean_std"] = per_sample.apply(
        lambda row: mean_std_text(row["nmi_mean"], row["nmi_std"]), axis=1
    )
    sample_rank = {sample: rank for rank, sample in enumerate(sample_order)}
    per_sample["_rank"] = per_sample["dataset"].map(sample_rank).fillna(len(sample_rank))
    per_sample = per_sample.sort_values(["_rank", "dataset"]).drop(columns="_rank")
    atomic_to_csv(per_sample, output_dir / "metrics_per_sample.csv")

    per_seed = (
        clean.groupby("seed", as_index=False)
        .agg(
            n_samples=("dataset", "count"),
            ari_mean=("ari", "mean"),
            ari_std=("ari", "std"),
            nmi_mean=("nmi", "mean"),
            nmi_std=("nmi", "std"),
        )
    )
    per_seed["complete"] = per_seed["seed"].map(
        lambda seed: set(clean.loc[clean["seed"] == seed, "dataset"])
        == expected_sample_set
    )
    per_seed["ari_mean_std"] = per_seed.apply(
        lambda row: mean_std_text(row["ari_mean"], row["ari_std"]), axis=1
    )
    per_seed["nmi_mean_std"] = per_seed.apply(
        lambda row: mean_std_text(row["nmi_mean"], row["nmi_std"]), axis=1
    )
    seed_rank = {seed: rank for rank, seed in enumerate(seed_order)}
    per_seed["_rank"] = per_seed["seed"].map(seed_rank).fillna(len(seed_rank))
    per_seed = per_seed.sort_values(["_rank", "seed"]).drop(columns="_rank")
    atomic_to_csv(per_seed, output_dir / "metrics_per_seed.csv")

    # The overall statistical unit is a random seed: first macro-average ARI
    # across all expected slices within each complete seed, then summarize the
    # seed-level values. Partial seeds are deliberately excluded.
    complete_seed_means = per_seed.loc[
        per_seed["complete"], ["ari_mean", "nmi_mean"]
    ]
    if complete_seed_means.empty:
        ari_overall_mean = float("nan")
        ari_overall_std = float("nan")
        nmi_overall_mean = float("nan")
        nmi_overall_std = float("nan")
        ari_display = "NA ± NA"
        nmi_display = "NA ± NA"
    else:
        ari_overall_mean = float(complete_seed_means["ari_mean"].mean())
        ari_overall_std = float(complete_seed_means["ari_mean"].std(ddof=1))
        nmi_overall_mean = float(complete_seed_means["nmi_mean"].mean())
        nmi_overall_std = float(complete_seed_means["nmi_mean"].std(ddof=1))
        ari_display = mean_std_text(ari_overall_mean, ari_overall_std)
        nmi_display = mean_std_text(nmi_overall_mean, nmi_overall_std)

    overall = pd.DataFrame(
        [
            {
                "scope": "DLPFC_macro_over_slices_then_seeds",
                "n_complete_seeds": int(complete_seed_means.shape[0]),
                "expected_seeds": len(seed_order),
                "expected_samples_per_seed": len(sample_order),
                "ari_mean": ari_overall_mean,
                "ari_std": ari_overall_std,
                "ari_mean_std": ari_display,
                "nmi_mean": nmi_overall_mean,
                "nmi_std": nmi_overall_std,
                "nmi_mean_std": nmi_display,
                "complete": int(complete_seed_means.shape[0]) == len(seed_order),
            }
        ]
    )
    atomic_to_csv(overall, output_dir / "metrics_overall.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate ARI/NMI mean/std summaries from metrics_runs.csv."
    )
    parser.add_argument(
        "metrics",
        type=Path,
        help="Path to a metrics_runs.csv file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics_path = args.metrics.expanduser().resolve()
    metrics = pd.read_csv(metrics_path, dtype={"dataset": str, "seed": int})
    write_summaries(metrics, metrics_path.parent)
    print(f"Wrote summaries to {metrics_path.parent}")


if __name__ == "__main__":
    main()
