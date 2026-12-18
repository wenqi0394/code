"""Training wrapper for the RANGE-ST spatial representation model."""

from __future__ import annotations

from typing import Any

from utils import activate_environment

activate_environment()

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import radius_neighbors_graph
from torch import nn
from tqdm import tqdm

from dlpfc_preprocess import (
    add_contrastive_labels,
    add_features,
    construct_context_neighborhood,
    construct_two_hop_topology_adjacency,
    preprocess_expression,
)
from net import SpatialChannelResidualEncoder
from utils import set_seed


class RANGESTModel:
    """RANGE-ST with adaptive channel fusion and a gated two-hop residual."""

    def __init__(
        self,
        adata: Any,
        *,
        device: torch.device,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0,
        epochs: int = 700,
        dim_output: int = 256,
        random_seed: int = 41,
        graph_seed: int = 42,
        reconstruction_weight: float = 10.0,
        contrastive_weight: float = 1.0,
        context_neighbors: int = 3,
        spatial_radius: float = 280.0,
        random_walk_times: int = 30,
        random_walk_length: int = 5,
        use_two_hop_residual: bool = True,
        use_two_hop_visit_frequency: bool = True,
        use_two_hop_expression_similarity: bool = True,
        use_two_hop_distance_kernel: bool = True,
        two_hop_distance_sigma: float | None = None,
        channel_mode: str = "adaptive",
        local_fusion_weight_mode: str = "nodewise",
        two_hop_gate_mode: str = "nodewise",
        channel_mixer_bias: tuple[float, float, float] | list[float] = (
            0.0,
            0.0,
            0.0,
        ),
        channel_temperature: float = 3.0,
        encoder_attention_activation: str = "sigmoid",
        two_hop_gate_bias: float = -4.0,
        spatial_edge_topk: int | None = None,
        spatial_edge_sim_scale: float = 0.0,
        dropout: float = 0.0,
        deterministic: bool = True,
        n_top_genes: int = 3000,
    ) -> None:
        self.adata = adata.copy()
        self.device = device
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.dim_output = dim_output
        self.random_seed = random_seed
        self.graph_seed = int(graph_seed)
        self.reconstruction_weight = reconstruction_weight
        self.contrastive_weight = contrastive_weight
        self.random_walk_times = int(random_walk_times)
        self.random_walk_length = int(random_walk_length)
        self.use_two_hop_residual = bool(use_two_hop_residual)
        self.use_two_hop_visit_frequency = bool(use_two_hop_visit_frequency)
        self.use_two_hop_expression_similarity = bool(
            use_two_hop_expression_similarity
        )
        self.use_two_hop_distance_kernel = bool(use_two_hop_distance_kernel)
        self.two_hop_gate_bias = float(two_hop_gate_bias)
        self.dropout = dropout
        self.deterministic = deterministic
        self.channel_mode = str(channel_mode)
        self.local_fusion_weight_mode = str(local_fusion_weight_mode)
        self.two_hop_gate_mode = str(two_hop_gate_mode)
        self.channel_mixer_bias = tuple(
            float(value) for value in channel_mixer_bias
        )
        self.channel_temperature = float(channel_temperature)
        self.encoder_attention_activation = str(encoder_attention_activation)
        if spatial_edge_topk is not None:
            spatial_edge_topk = int(spatial_edge_topk)
        self.spatial_edge_topk = spatial_edge_topk
        self.spatial_edge_sim_scale = float(spatial_edge_sim_scale)

        set_seed(random_seed)
        if deterministic:
            torch.use_deterministic_algorithms(True)

        if "highly_variable" not in self.adata.var:
            preprocess_expression(self.adata, n_top_genes=n_top_genes)
        if "context_neighborhood_mask" not in self.adata.obsm:
            construct_context_neighborhood(
                self.adata, n_neighbors=int(context_neighbors)
            )
        if "label_CSL" not in self.adata.obsm:
            add_contrastive_labels(self.adata)
        if "feat" not in self.adata.obsm:
            add_features(self.adata)

        self.spatial_radius = float(spatial_radius)
        if self.use_two_hop_distance_kernel:
            self.two_hop_distance_sigma = (
                self.spatial_radius
                if two_hop_distance_sigma is None
                else float(two_hop_distance_sigma)
            )
        else:
            self.two_hop_distance_sigma = None
        self.spatial_edge_index, self.spatial_edge_similarity = (
            self._spatial_edges(self.spatial_radius)
        )
        if self.use_two_hop_residual:
            two_hop_adjacency = construct_two_hop_topology_adjacency(
                self.adata.obsm["feat"],
                self.spatial_edge_index.detach().cpu().numpy(),
                spatial_coordinates=(
                    self.adata.obsm["spatial"]
                    if self.use_two_hop_distance_kernel
                    else None
                ),
                distance_sigma=self.two_hop_distance_sigma,
                random_walk_times=self.random_walk_times,
                random_walk_length=self.random_walk_length,
                graph_seed=self.graph_seed,
                use_visit_frequency=self.use_two_hop_visit_frequency,
                use_expression_similarity=self.use_two_hop_expression_similarity,
            )
            self.adata.obsp["two_hop_topology_adj"] = two_hop_adjacency
            self.two_hop_topology_adj = self._to_torch_sparse(
                two_hop_adjacency
            )
        else:
            self.two_hop_topology_adj = None

        self.features = torch.as_tensor(
            self.adata.obsm["feat"].copy(), dtype=torch.float32, device=device
        )
        highly_variable = np.asarray(self.adata.var["highly_variable"], dtype=bool)
        self.reconstruction_genes = np.asarray(
            self.adata.var_names[highly_variable].astype(str), dtype=np.str_
        )
        self.features_a = torch.as_tensor(
            self.adata.obsm["feat_a"].copy(),
            dtype=torch.float32,
            device=device,
        )
        self.labels = torch.as_tensor(
            self.adata.obsm["label_CSL"], dtype=torch.float32, device=device
        )
        n_spots = self.adata.n_obs
        self.context_neighborhood_mask = torch.as_tensor(
            self.adata.obsm["context_neighborhood_mask"].copy()
            + np.eye(n_spots),
            dtype=torch.float32,
            device=device,
        )
        self.network: SpatialChannelResidualEncoder | None = None

    def _to_torch_sparse(self, adjacency) -> torch.Tensor:
        adjacency = adjacency.tocoo()
        indices = torch.as_tensor(
            np.vstack((adjacency.row, adjacency.col)),
            dtype=torch.long,
            device=self.device,
        )
        values = torch.as_tensor(
            adjacency.data,
            dtype=torch.float32,
            device=self.device,
        )
        return torch.sparse_coo_tensor(
            indices,
            values,
            size=adjacency.shape,
            dtype=torch.float32,
            device=self.device,
        ).coalesce()

    def _spatial_edges(
        self, radius: float
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Build an undirected spatial graph from a fixed physical radius.

        Returns the edge index plus the per-edge expression cosine similarity.
        When ``spatial_edge_topk`` is set, each spot keeps only its ``k`` most
        expression-similar radius neighbours (ties broken by distance), so
        edges that cross domain boundaries are pruned before training.
        """
        positions = np.asarray(self.adata.obsm["spatial"], dtype=np.float64)

        features = np.asarray(self.adata.obsm["feat"], dtype=np.float64)
        norms = np.clip(
            np.linalg.norm(features, axis=1, keepdims=True), 1e-12, None
        )
        normalized_features = features / norms

        radius_graph = radius_neighbors_graph(
            positions,
            radius=radius,
            mode="distance",
            include_self=False,
        ).tocsr()
        radius_graph.setdiag(0.0)
        radius_graph.eliminate_zeros()
        source, target = radius_graph.nonzero()
        similarities = np.einsum(
            "ij,ij->i", normalized_features[source], normalized_features[target]
        )
        offsets = positions[source] - positions[target]
        distances = np.sqrt(np.sum(offsets * offsets, axis=1))

        if self.spatial_edge_topk is not None:
            order = np.lexsort((distances, -similarities, source))
            sorted_source = source[order]
            boundaries = np.flatnonzero(np.diff(sorted_source)) + 1
            starts = np.concatenate(([0], boundaries))
            group_sizes = np.diff(np.append(starts, order.size))
            ranks = np.arange(order.size) - np.repeat(starts, group_sizes)
            keep = ranks < self.spatial_edge_topk
            selected = order[keep]
            source = source[selected]
            target = target[selected]
            similarities = similarities[selected]

        pairs = np.sort(
            np.stack((source, target), axis=1), axis=1
        ).astype(np.int64)
        unique_pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
        counts = np.bincount(inverse, minlength=unique_pairs.shape[0])
        sums = np.bincount(
            inverse, weights=similarities, minlength=unique_pairs.shape[0]
        )
        edge_similarity = sums / np.clip(counts, 1, None)
        edges = np.unique(
            np.stack(
                (
                    np.concatenate((unique_pairs[:, 0], unique_pairs[:, 1])),
                    np.concatenate((unique_pairs[:, 1], unique_pairs[:, 0])),
                ),
                axis=1,
            ),
            axis=0,
        )
        return (
            torch.as_tensor(edges.T, dtype=torch.long, device=self.device),
            edge_similarity.astype(np.float64, copy=False),
        )

    def train(self) -> Any:
        self.network = SpatialChannelResidualEncoder(
            self.features.shape[1],
            self.dim_output,
            self.context_neighborhood_mask,
            self.two_hop_topology_adj,
            channel_mode=self.channel_mode,
            local_fusion_weight_mode=self.local_fusion_weight_mode,
            two_hop_gate_mode=self.two_hop_gate_mode,
            channel_mixer_bias=self.channel_mixer_bias,
            channel_temperature=self.channel_temperature,
            encoder_attention_activation=self.encoder_attention_activation,
            dropout=self.dropout,
            deterministic_aggregation=self.deterministic,
        ).to(self.device)
        with torch.no_grad():
            if self.network.two_hop_gate is not None:
                self.network.two_hop_gate.bias.fill_(self.two_hop_gate_bias)
            if self.spatial_edge_sim_scale:
                self.network.set_edge_logit_bias(
                    torch.as_tensor(
                        self.spatial_edge_sim_scale
                        * self.spatial_edge_similarity,
                        dtype=torch.float32,
                        device=self.device,
                    )
                )

        contrastive_loss = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(
            self.network.parameters(),
            self.learning_rate,
            weight_decay=self.weight_decay,
        )

        for _ in tqdm(range(self.epochs), desc="RANGE-ST", leave=False):
            self.network.train()
            permutation_indices = torch.as_tensor(
                np.random.permutation(self.features.shape[0]),
                dtype=torch.long,
                device=self.device,
            )
            self.features_a = self.features.index_select(
                0, permutation_indices
            )
            (
                hidden,
                reconstruction,
                positive_logits,
                negative_logits,
                _,
            ) = self.network(
                self.features,
                self.features_a,
                self.spatial_edge_index,
            )

            positive_loss = contrastive_loss(positive_logits, self.labels)
            negative_loss = contrastive_loss(negative_logits, self.labels)
            reconstruction_loss = F.mse_loss(self.features, reconstruction)
            dgi_loss = positive_loss + negative_loss
            loss = (
                self.reconstruction_weight * reconstruction_loss
                + self.contrastive_weight * dgi_loss
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        self.network.eval()
        with torch.no_grad():
            hidden, reconstruction, _, _, _ = self.network(
                self.features,
                self.features_a,
                self.spatial_edge_index,
            )
            embedding = F.normalize(hidden, p=2, dim=1).cpu().numpy()
            reconstructed_expression = (
                reconstruction.cpu().numpy().astype(np.float32, copy=False)
            )
        self.adata.obsm["emb"] = embedding
        self.adata.obsm["reconstructed_expression"] = reconstructed_expression
        self.adata.uns["reconstruction_genes"] = (
            self.reconstruction_genes.tolist()
        )
        return self.adata
