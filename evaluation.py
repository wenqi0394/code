"""Mclust clustering, spatial refinement, and metrics."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import ot
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def refine_labels(adata: Any, radius: int, key: str = "domain") -> list[str]:
    labels = adata.obs[key].values
    distance = ot.dist(
        adata.obsm["spatial"], adata.obsm["spatial"], metric="euclidean"
    )
    neighbors = min(radius, adata.n_obs - 1)
    refined = []
    for spot in range(adata.n_obs):
        nearest = distance[spot].argsort()[1 : neighbors + 1]
        values = labels[nearest].tolist()
        refined.append(str(max(values, key=values.count)))
    return refined


def cluster(
    adata: Any,
    n_clusters: int,
    *,
    rscript: Path | None,
    script: Path | None,
    pca_components: int = 20,
    pca_seed: int = 42,
    mclust_seed: int = 2020,
    mclust_starts: int = 10,
    mclust_selection: str = "stability",
    refinement: bool = True,
    radius: int = 50,
) -> pd.DataFrame:

    components = min(pca_components, adata.n_obs, adata.obsm["emb"].shape[1])
    embedding = PCA(
        n_components=components, random_state=pca_seed
    ).fit_transform(adata.obsm["emb"].copy())

    selection = str(mclust_selection).strip().lower()

    with tempfile.TemporaryDirectory(prefix="mclust_") as directory_name:
        directory = Path(directory_name)
        source = directory / "embedding.csv"
        destination = directory / "labels.csv"
        diagnostics_path = directory / "diagnostics.csv"
        pd.DataFrame(embedding).to_csv(source, index=False, header=False)
        subprocess.run(
            [
                str(rscript),
                "--vanilla",
                str(script),
                str(source),
                str(destination),
                str(n_clusters),
                str(mclust_seed),
                str(mclust_starts),
                str(diagnostics_path),
                selection,
            ],
            check=True,
            env={**os.environ, "LANG": "C", "LC_ALL": "C"},
        )
        labels = pd.read_csv(destination, header=None).iloc[:, 0].to_numpy()
        diagnostics = pd.read_csv(diagnostics_path)

    selected_flag = diagnostics["selected"].astype(str).str.lower().eq("true")
    selected = diagnostics.loc[selected_flag]

    adata.obs["domain"] = pd.Categorical(labels)
    raw_largest_share = float(pd.Series(labels).value_counts().max() / labels.size)
    if refinement:
        adata.obs["domain"] = refine_labels(adata, radius)
    refined_labels = adata.obs["domain"].astype(str)
    refined_largest_share = float(
        refined_labels.value_counts().max() / refined_labels.shape[0]
    )

    chosen = selected.iloc[0]
    success_flag = diagnostics["success"].astype(str).str.lower().eq("true")
    adata.uns["mclust_selection"] = {
        "n_starts": int(mclust_starts),
        "successful_starts": int(success_flag.sum()),
        "method": str(chosen["selection_method"]),
        "model_name": str(chosen["model_name"]),
        "fallback_used": str(chosen["attempted_model"]) != "EEE",
        "selected_seed": int(chosen["random_seed"]),
        "bic": float(chosen["bic"]),
        "loglik": float(chosen["loglik"]),
        "icl": float(chosen["icl"]),
        "stability_mean_ari": float(chosen["stability_mean_ari"]),
        "stability_median_ari": float(chosen["stability_median_ari"]),
        "stability_min_ari": float(chosen["stability_min_ari"]),
        "raw_largest_cluster_share": raw_largest_share,
        "refined_largest_cluster_share": refined_largest_share,
    }
    return diagnostics


def evaluate(adata: Any) -> tuple[float, float, pd.DataFrame]:
    valid = adata.obs["ground_truth"].notna()
    truth = adata.obs.loc[valid, "ground_truth"].astype(str)
    prediction = adata.obs.loc[valid, "domain"].astype(str)
    ari = adjusted_rand_score(truth, prediction)
    nmi = normalized_mutual_info_score(
        truth, prediction, average_method="arithmetic"
    )
    frame = pd.DataFrame(
        {
            "ground_truth": adata.obs["ground_truth"].to_numpy(),
            "domain": adata.obs["domain"].astype(str).to_numpy(),
            "spatial_x": adata.obsm["spatial"][:, 0],
            "spatial_y": adata.obsm["spatial"][:, 1],
        },
        index=adata.obs_names,
    )
    frame.index.name = "barcode"
    return ari, nmi, frame
