"""Visium loading, expression preprocessing, and graph construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import ot
import pandas as pd
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix


def load_slice(
    sample_dir: Path,
    *,
    count_file: str = "filtered_feature_bc_matrix.h5",
    metadata_file: str = "metadata.tsv",
    label_column: str = "layer_guess",
    barcode_column: str | None = None,
    first_column: bool = False,
) -> tuple[Any, int]:
    import scanpy as sc

    adata = sc.read_visium(
        path=str(sample_dir), count_file=count_file, load_images=True
    )
    adata.var_names_make_unique()
    metadata = pd.read_csv(sample_dir / metadata_file, sep="\t")

    barcodes = pd.Index(adata.obs_names.astype(str))
    if barcode_column:
        identifiers = pd.Index(metadata[barcode_column].astype(str))
    elif first_column:
        identifiers = pd.Index(metadata.iloc[:, 0].astype(str))
    else:
        candidates = [pd.Index(metadata.index.astype(str))]
        candidates.extend(
            pd.Index(metadata[column].astype(str))
            for column in ("barcode", "key") if column in metadata
        )
        identifiers = max(candidates, key=lambda index: float(barcodes.isin(index).mean()))

    metadata.index = identifiers
    labels = metadata.reindex(barcodes)[label_column]
    adata.obs["ground_truth"] = labels.replace(
        {"": np.nan, "NA": np.nan}
    ).to_numpy()
    n_clusters = int(
        adata.obs["ground_truth"].dropna().astype(str).nunique()
    )
    return adata, n_clusters


def load_mouse_brain_slice(data_dir: Path, **options) -> tuple[Any, int]:
    return load_slice(data_dir, first_column=True, **options)


def load_human_breast_cancer_slice(data_dir: Path, **options) -> tuple[Any, int]:
    return load_slice(data_dir, **options)


def permutation(features):
    indices = np.random.permutation(np.arange(features.shape[0]))
    return features[indices]


def construct_context_neighborhood(adata: Any, n_neighbors: int = 3) -> None:
    """Construct the physical-neighbour mask used for context readout."""
    position = adata.obsm["spatial"]
    distance_matrix = ot.dist(position, position, metric="euclidean")
    n_spots = distance_matrix.shape[0]

    interaction = np.zeros((n_spots, n_spots))
    for spot_index in range(n_spots):
        nearest = distance_matrix[spot_index].argsort()[1 : n_neighbors + 1]
        interaction[spot_index, nearest] = 1
    adata.obsm["context_neighborhood_mask"] = interaction
    adata.obsm["context_adjacency"] = np.minimum(
        interaction + interaction.T, 1
    )


def construct_two_hop_topology_adjacency(
    features: np.ndarray,
    spatial_edge_index: np.ndarray,
    *,
    spatial_coordinates: np.ndarray | None = None,
    distance_sigma: float | None = None,
    random_walk_times: int = 30,
    random_walk_length: int = 5,
    graph_seed: int = 42,
    use_visit_frequency: bool = True,
    use_expression_similarity: bool = True,
) -> csr_matrix:
    """Construct a pure two-hop topology/expression/distance-weighted graph.

    Every walk starts at a target spot and is restricted to that target's
    induced two-hop ego-subgraph. First-hop nodes participate in transitions,
    but only visits to pure two-hop nodes are counted. The resulting directed
    rows are weighted by visit frequency and non-negative expression cosine
    similarity. When coordinates and a distance scale are supplied, a BANKSY-
    inspired Gaussian spatial kernel additionally downweights distant pure
    two-hop nodes. Final rows are normalized to sum to one.
    Disabling a weighting factor leaves the random walks and sampled candidates
    unchanged. Uniform visit weights also keep fallback rows normalized.
    ``graph_seed`` controls a local random generator independently of training.
    """
    features = np.asarray(features, dtype=np.float32)
    edge_index = np.asarray(spatial_edge_index, dtype=np.int64)

    n_spots = features.shape[0]

    use_distance_kernel = (
        spatial_coordinates is not None or distance_sigma is not None
    )
    coordinates = None
    sigma = None
    if use_distance_kernel:
        coordinates = np.asarray(spatial_coordinates, dtype=np.float32)
        sigma = float(distance_sigma)

    neighbor_sets: list[set[int]] = [set() for _ in range(n_spots)]
    for source, target in edge_index.T:
        source_index = int(source)
        target_index = int(target)
        if source_index != target_index:
            neighbor_sets[source_index].add(target_index)
    neighbor_arrays = [
        np.asarray(sorted(neighbors), dtype=np.int64)
        for neighbors in neighbor_sets
    ]

    normalized_features = features / np.clip(
        np.linalg.norm(features, axis=1, keepdims=True), 1e-12, None
    )
    generator = np.random.default_rng(int(graph_seed))
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []

    for target_index in range(n_spots):
        first_hop = neighbor_sets[target_index]
        if not first_hop:
            continue

        second_hop: set[int] = set()
        for neighbor in first_hop:
            second_hop.update(neighbor_sets[neighbor])
        pure_second_hop = second_hop.difference(
            first_hop, {target_index}
        )
        if not pure_second_hop:
            continue

        ego_nodes = set(first_hop)
        ego_nodes.update(pure_second_hop)
        ego_nodes.add(target_index)
        ego_neighbors: dict[int, np.ndarray] = {}
        for node in ego_nodes:
            candidates = neighbor_arrays[node]
            ego_neighbors[node] = np.asarray(
                [candidate for candidate in candidates if candidate in ego_nodes],
                dtype=np.int64,
            )

        visit_counts: dict[int, int] = {}
        for _ in range(random_walk_times):
            current = target_index
            for _ in range(random_walk_length):
                candidates = ego_neighbors[current]
                if candidates.size == 0:
                    break
                current = int(candidates[generator.integers(candidates.size)])
                if current in pure_second_hop:
                    visit_counts[current] = visit_counts.get(current, 0) + 1

        if not visit_counts:
            continue
        visited_nodes = np.asarray(sorted(visit_counts), dtype=np.int64)
        frequencies = np.asarray(
            [visit_counts[int(node)] for node in visited_nodes],
            dtype=np.float32,
        )
        frequency_sum = float(frequencies.sum())
        if not np.isfinite(frequency_sum) or frequency_sum <= 0.0:
            continue
        if use_visit_frequency:
            topology_weights = frequencies / frequency_sum
        else:
            topology_weights = np.full_like(frequencies, 1.0 / visited_nodes.size)

        if use_expression_similarity:
            expression_weights = np.maximum(
                normalized_features[visited_nodes] @ normalized_features[target_index],
                0.0,
            ).astype(np.float32, copy=False)
        else:
            expression_weights = np.ones_like(topology_weights)
        if coordinates is not None and sigma is not None:
            coordinate_offsets = (
                coordinates[visited_nodes] - coordinates[target_index]
            )
            squared_distances = np.sum(
                coordinate_offsets * coordinate_offsets, axis=1
            )
            distance_weights = np.exp(
                -0.5 * squared_distances / (sigma * sigma)
            ).astype(np.float32, copy=False)
        else:
            distance_weights = np.ones_like(topology_weights)

        topology_distance_weights = topology_weights * distance_weights
        raw_weights = topology_distance_weights * expression_weights
        raw_sum = float(raw_weights.sum())
        if np.isfinite(raw_sum) and raw_sum > 0.0:
            final_weights = raw_weights / raw_sum
        else:
            fallback_sum = float(topology_distance_weights.sum())
            if np.isfinite(fallback_sum) and fallback_sum > 0.0:
                final_weights = topology_distance_weights / fallback_sum
            else:
                final_weights = topology_weights

        rows.extend([target_index] * visited_nodes.size)
        columns.extend(visited_nodes.tolist())
        values.extend(final_weights.astype(np.float32, copy=False).tolist())

    adjacency = csr_matrix(
        (
            np.asarray(values, dtype=np.float32),
            (
                np.asarray(rows, dtype=np.int64),
                np.asarray(columns, dtype=np.int64),
            ),
        ),
        shape=(n_spots, n_spots),
        dtype=np.float32,
    )
    adjacency.setdiag(0.0)
    adjacency.eliminate_zeros()
    adjacency.sort_indices()
    return adjacency


def preprocess_expression(adata: Any, n_top_genes: int = 3000) -> None:
    import scanpy as sc

    sc.pp.highly_variable_genes(
        adata, flavor="seurat_v3", n_top_genes=n_top_genes
    )
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.scale(adata, zero_center=False, max_value=10)


def add_features(adata: Any) -> None:
    selected = adata[:, adata.var["highly_variable"]]
    if isinstance(selected.X, (csc_matrix, csr_matrix)):
        features = selected.X.toarray()
    else:
        features = np.asarray(selected.X)
    adata.obsm["feat"] = features
    adata.obsm["feat_a"] = permutation(features)


def add_contrastive_labels(adata: Any) -> None:
    n_spots = adata.n_obs
    adata.obsm["label_CSL"] = np.concatenate(
        (np.ones((n_spots, 1)), np.zeros((n_spots, 1))), axis=1
    )
