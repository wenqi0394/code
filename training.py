"""Shared training, clustering, and artifact output for the three datasets."""

from __future__ import annotations

import gc
import os
from pathlib import Path

from utils import activate_environment

activate_environment()
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from dlpfc_preprocess import (
    load_human_breast_cancer_slice,
    load_mouse_brain_slice,
    load_slice,
)
from evaluation import cluster, evaluate
from model import RANGESTModel
from summarize_results import write_summaries
from utils import (
    atomic_csv, atomic_npy, reconstruction_paths, resolve_device,
    resolve_rscript, save_reconstruction_outputs,
)


def run(cfg: DictConfig) -> None:
    data_dir = Path(cfg.paths.data_dir).expanduser().resolve()
    output_dir = Path(cfg.paths.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output_dir / "config_resolved.yaml", resolve=True)
    device = resolve_device(str(cfg.training.device))
    rscript = resolve_rscript(cfg.paths.rscript)
    metrics_path = output_dir / "metrics_runs.csv"
    metrics = (
        pd.read_csv(metrics_path, dtype={"dataset": str})
        if metrics_path.is_file() and not cfg.overwrite else pd.DataFrame()
    )
    graph_seed = int(cfg.model.graph_seed)
    metrics = metrics.loc[metrics.graph_seed == graph_seed] if "graph_seed" in metrics else pd.DataFrame()
    dataset_name = str(OmegaConf.select(cfg, "dataset.name", default="DLPFC"))
    samples = list(cfg.dataset.samples) if dataset_name == "DLPFC" else [dataset_name]
    seeds = [int(seed) for seed in cfg.training.seeds]
    loader = {
        "DLPFC": load_slice,
        "mouse_brain_anterior": load_mouse_brain_slice,
        "human_breast_cancer": load_human_breast_cancer_slice,
    }[dataset_name]
    load_options = {
        key: str(cfg.dataset[key]) for key in
        ("count_file", "metadata_file", "label_column", "barcode_column")
        if key in cfg.dataset
    }
    model_options = OmegaConf.to_container(cfg.model, resolve=True)
    save_reconstruction = bool(cfg.artifacts.save_reconstruction)

    for sample in samples:
        sample = str(sample)
        adata, n_clusters = loader(
            data_dir / sample if dataset_name == "DLPFC" else data_dir,
            **load_options,
        )
        for seed in seeds:
            stem = f"{sample}_seed{seed}"
            prediction_path = output_dir / "predictions" / f"{stem}.csv"
            embedding_path = output_dir / "embeddings" / f"{stem}.npy"
            clustering_path = output_dir / "clustering" / f"{stem}.csv"
            expected_files = [prediction_path, embedding_path, clustering_path]
            if save_reconstruction:
                expected_files.extend(reconstruction_paths(output_dir, sample, seed))
            complete = (
                not metrics.empty
                and ((metrics.dataset.astype(str) == sample) & (metrics.seed == seed)).any()
                and all(path.is_file() for path in expected_files)
            )
            if complete and not cfg.overwrite:
                print(f"[{sample} seed={seed}] complete, skipped")
                continue

            result = RANGESTModel(
                adata, device=device,
                learning_rate=float(cfg.training.learning_rate),
                weight_decay=float(cfg.training.weight_decay),
                epochs=int(cfg.training.epochs),
                dim_output=int(cfg.training.dim_output),
                random_seed=seed, **model_options,
            ).train()
            atomic_npy(result.obsm["emb"], embedding_path)
            if save_reconstruction:
                save_reconstruction_outputs(
                    result, output_dir, sample, seed, overwrite=bool(cfg.overwrite)
                )
            diagnostics = cluster(
                result, n_clusters, rscript=rscript,
                script=Path(cfg.paths.mclust_script).expanduser().resolve(),
                **OmegaConf.to_container(cfg.evaluation, resolve=True),
            )
            diagnostics.insert(0, "training_seed", seed)
            diagnostics.insert(0, "dataset", sample)
            atomic_csv(diagnostics, clustering_path)
            ari, nmi, predictions = evaluate(result)
            atomic_csv(predictions, prediction_path, index=True)
            selection = result.uns["mclust_selection"]
            row = {
                "dataset": sample, "seed": seed, "graph_seed": graph_seed,
                "n_clusters": n_clusters,
                "n_spots": result.n_obs, "ari": ari, "nmi": nmi,
                "epochs": int(cfg.training.epochs),
                "dim_output": int(cfg.training.dim_output),
                "learning_rate": float(cfg.training.learning_rate),
                "mclust_starts": selection["n_starts"],
                "mclust_selection": selection["method"],
                **{f"mclust_{key}": selection[key] for key in (
                    "model_name", "fallback_used", "selected_seed", "bic", "loglik",
                    "stability_mean_ari", "stability_median_ari", "stability_min_ari",
                )},
                **{key: selection[key] for key in (
                    "raw_largest_cluster_share", "refined_largest_cluster_share",
                )},
            }
            metrics = (
                pd.concat([metrics, pd.DataFrame([row])], ignore_index=True)
                .drop_duplicates(["dataset", "seed"], keep="last")
                .sort_values(["dataset", "seed"]).reset_index(drop=True)
            )
            atomic_csv(metrics, metrics_path)
            write_summaries(metrics, output_dir, expected_samples=samples, expected_seeds=seeds)
            if dataset_name != "DLPFC":
                overall_path = output_dir / "metrics_overall.csv"
                overall = pd.read_csv(overall_path)
                overall["scope"] = f"{dataset_name}_over_seeds"
                atomic_csv(overall, overall_path)
            print(f"[{sample} seed={seed}] ARI={ari:.4f}, NMI={nmi:.4f}")
            del result
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print(f"Finished: {output_dir}")
