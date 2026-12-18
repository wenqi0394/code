"""Neural network components for the RANGE-ST representation model."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.module import Module
from torch.nn.parameter import Parameter


class Discriminator(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.bilinear = nn.Bilinear(hidden_dim, hidden_dim, 1)
        torch.nn.init.xavier_uniform_(self.bilinear.weight.data)
        if self.bilinear.bias is not None:
            self.bilinear.bias.data.zero_()

    def forward(
        self,
        context: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> torch.Tensor:
        expanded_context = context.expand_as(positive)
        return torch.cat(
            (
                self.bilinear(positive, expanded_context),
                self.bilinear(negative, expanded_context),
            ),
            dim=1,
        )


class AvgReadout(nn.Module):
    def forward(self, embedding: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        summed = torch.mm(mask, embedding)
        row_sum = torch.sum(mask, dim=1, keepdim=True)
        return F.normalize(summed / row_sum.clamp_min(1e-12), p=2, dim=1)


class TwoHopTopologyResidualBase(Module):
    """Base module containing context readout and two-hop residual parameters."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        context_neighborhood_mask: torch.Tensor,
        two_hop_topology_adj: torch.Tensor | None,
        dropout: float = 0.0,
        act=F.relu,
    ) -> None:
        super().__init__()
        self.context_neighborhood_mask = context_neighborhood_mask
        # Fixed graph follows the module's device/dtype without enlarging checkpoints.
        self.register_buffer(
            "two_hop_topology_adj", two_hop_topology_adj, persistent=False
        )
        self.dropout = dropout
        self.act = act

        if two_hop_topology_adj is None:
            self.register_parameter("two_hop_weight", None)
            self.two_hop_gate = None
        else:
            self.two_hop_weight = Parameter(
                torch.empty(in_features, out_features)
            )
            self.two_hop_gate = nn.Linear(2 * out_features, 1)
        self.discriminator = Discriminator(out_features)
        self.sigmoid = nn.Sigmoid()
        self.readout = AvgReadout()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.two_hop_weight is not None:
            torch.nn.init.xavier_uniform_(self.two_hop_weight)
        if self.two_hop_gate is not None:
            torch.nn.init.zeros_(self.two_hop_gate.weight)
            self.two_hop_gate.bias.data.fill_(-4.0)


class SparseEdgeGATConv(nn.Module):
    """Sparse edge-wise graph attention without torch-geometric."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        heads: int = 1,
        dropout: float = 0.0,
        deterministic_aggregation: bool = True,
        attention_activation: str = "sigmoid",
    ) -> None:
        super().__init__()
        self.attention_activation = attention_activation
        self.out_features = out_features
        self.heads = heads
        self.dropout = dropout
        self.deterministic_aggregation = deterministic_aggregation
        self.weight = Parameter(torch.empty(in_features, heads * out_features))
        self.att_src = Parameter(torch.empty(1, heads, out_features))
        self.att_dst = Parameter(torch.empty(1, heads, out_features))
        torch.nn.init.xavier_normal_(self.weight, gain=1.414)
        torch.nn.init.xavier_normal_(self.att_src, gain=1.414)
        torch.nn.init.xavier_normal_(self.att_dst, gain=1.414)
        self.last_attention: torch.Tensor | None = None
        self.last_target: torch.Tensor | None = None

    @staticmethod
    def _with_self_loops(
        edge_index: torch.Tensor, n_nodes: int
    ) -> torch.Tensor:
        source, target = edge_index
        non_self = source != target
        loops = torch.arange(
            n_nodes, device=edge_index.device, dtype=edge_index.dtype
        )
        return torch.cat(
            (edge_index[:, non_self], torch.stack((loops, loops), dim=0)), dim=1
        )

    @staticmethod
    def _segment_softmax(
        logits: torch.Tensor, index: torch.Tensor, n_nodes: int
    ) -> torch.Tensor:
        heads = logits.shape[1]
        expanded_index = index[:, None].expand(-1, heads)
        maximum = torch.full(
            (n_nodes, heads),
            -torch.inf,
            device=logits.device,
            dtype=logits.dtype,
        )
        maximum.scatter_reduce_(
            0, expanded_index, logits, reduce="amax", include_self=True
        )
        exponent = torch.exp(logits - maximum[index])
        denominator = torch.zeros(
            (n_nodes, heads), device=logits.device, dtype=logits.dtype
        )
        denominator.index_add_(0, index, exponent)
        return exponent / denominator[index].clamp_min(1e-12)

    def forward(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_logit_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_nodes = features.shape[0]
        edge_index = self._with_self_loops(edge_index, n_nodes)
        source, target = edge_index[0].long(), edge_index[1].long()
        hidden = torch.mm(features, self.weight).view(
            n_nodes, self.heads, self.out_features
        )
        source_score = (hidden * self.att_src).sum(dim=-1)
        target_score = (hidden * self.att_dst).sum(dim=-1)
        edge_scores = source_score[source] + target_score[target]
        if edge_logit_bias is not None:
            # Bias values are aligned with the caller's edge list; self-loops
            # appended last receive zero bias so the self state stays unbiased.
            n_input_edges = edge_logit_bias.shape[0]
            bias = edge_logit_bias.to(edge_scores.dtype)
            if bias.dim() < edge_scores.dim():
                bias = bias.view(
                    -1, *([1] * (edge_scores.dim() - bias.dim()))
                )
            padding = edge_scores.new_zeros(
                (edge_scores.shape[0] - n_input_edges, *edge_scores.shape[1:])
            )
            edge_scores = edge_scores + torch.cat((bias, padding), dim=0)
        logits = (
            torch.sigmoid(edge_scores)
            if self.attention_activation == "sigmoid"
            else F.leaky_relu(edge_scores, negative_slope=0.2)
        )

        if self.deterministic_aggregation:
            score_matrix = torch.full(
                (self.heads, n_nodes, n_nodes),
                -torch.inf,
                device=logits.device,
                dtype=logits.dtype,
            )
            score_matrix[:, target, source] = logits.T
            attention_matrix = F.softmax(score_matrix, dim=2)
            attention_for_logging = attention_matrix[:, target, source].T.detach()
            attention_matrix = F.dropout(
                attention_matrix, p=self.dropout, training=self.training
            )
            output = torch.bmm(
                attention_matrix, hidden.permute(1, 0, 2)
            ).permute(1, 0, 2)
        else:
            attention = self._segment_softmax(logits, target, n_nodes)
            attention_for_logging = attention.detach()
            attention = F.dropout(
                attention, p=self.dropout, training=self.training
            )
            output = torch.zeros_like(hidden)
            output.index_add_(
                0, target, hidden[source] * attention.unsqueeze(-1)
            )

        # Keep probabilities before dropout so neighbourhood entropy is valid.
        self.last_attention = attention_for_logging
        self.last_target = target
        return output.mean(dim=1)


class SpatialChannelResidualEncoder(TwoHopTopologyResidualBase):
    """Sparse spatial GAT with channel mixing and a pure two-hop residual."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        context_neighborhood_mask: torch.Tensor,
        two_hop_topology_adj: torch.Tensor | None,
        *,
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
        dropout: float = 0.0,
        deterministic_aggregation: bool = True,
    ) -> None:
        # Convert once, not per forward: CUDA sparse.mm was non-reproducible
        # on the real two-hop graph even with deterministic algorithms enabled.
        if (
            deterministic_aggregation
            and two_hop_topology_adj is not None
            and two_hop_topology_adj.layout != torch.strided
        ):
            two_hop_topology_adj = two_hop_topology_adj.to_dense()
        super().__init__(
            in_features,
            out_features,
            context_neighborhood_mask,
            two_hop_topology_adj,
            dropout,
        )
        self.channel_mode = channel_mode
        self.local_fusion_weight_mode = local_fusion_weight_mode
        self.two_hop_gate_mode = two_hop_gate_mode
        self.channel_temperature = float(channel_temperature)
        self.gat_encoder = SparseEdgeGATConv(
            in_features,
            out_features,
            heads=1,
            dropout=dropout,
            deterministic_aggregation=deterministic_aggregation,
            attention_activation=encoder_attention_activation,
        )
        self.gat_decoder = SparseEdgeGATConv(
            out_features,
            in_features,
            heads=1,
            dropout=dropout,
            deterministic_aggregation=deterministic_aggregation,
            attention_activation="sigmoid",
        )
        n_channels = (
            2 if channel_mode in {"two_channel_softmax", "two_channel_signed"} else 3
        )
        self.channel_mixer = nn.Linear(n_channels * out_features, n_channels)
        torch.nn.init.zeros_(self.channel_mixer.weight)
        initial_channel_bias = torch.as_tensor(
            channel_mixer_bias,
            dtype=self.channel_mixer.bias.dtype,
            device=self.channel_mixer.bias.device,
        )
        if channel_mode == "two_channel_softmax":
            # Remove the difference-channel logit and renormalize self/spatial.
            initial_channel_bias = initial_channel_bias[:2]
        elif channel_mode == "two_channel_signed":
            # Match A3's initial effective self/spatial coefficients. For logits
            # (s, n, d), a=p_s+p_d and b=p_n-p_d. These log-domain inverses
            # avoid rounding a or b to the endpoints before logit/atanh.
            reference_logits = initial_channel_bias / self.channel_temperature
            self_logit, spatial_logit, diff_logit = reference_logits.unbind()
            initial_channel_bias = torch.stack(
                (
                    torch.logaddexp(self_logit, diff_logit) - spatial_logit,
                    0.5 * (
                        torch.logaddexp(self_logit, spatial_logit + math.log(2.0))
                        - torch.logaddexp(self_logit, diff_logit + math.log(2.0))
                    ),
                )
            )
        with torch.no_grad():
            self.channel_mixer.bias.copy_(initial_channel_bias)
        # Reuse the initialized biases as shared logits. Retaining but freezing
        # the unused matrices preserves the existing random initialization order.
        if self.local_fusion_weight_mode == "shared":
            self.channel_mixer.weight.requires_grad_(False)
        if self.two_hop_gate_mode == "shared":
            self.two_hop_gate.weight.requires_grad_(False)
        self.last_channel_weights: torch.Tensor | None = None
        self.last_two_hop_gate: torch.Tensor | None = None
        # Optional per-edge attention-logit bias (expression-similarity gate).
        self.edge_logit_bias: torch.Tensor | None = None

    def set_edge_logit_bias(self, bias: torch.Tensor | None) -> None:
        """Install a fixed per-edge additive bias on attention logits.

        The tensor must already live on the network's device; it is stored
        as-is so deterministic behavior is preserved.
        """
        self.edge_logit_bias = bias

    def _encode(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        inputs = F.dropout(features, self.dropout, self.training)
        spatial_state = self.gat_encoder(
            inputs, edge_index, self.edge_logit_bias
        )
        self_state = torch.mm(inputs, self.gat_encoder.weight).view(
            inputs.shape[0],
            self.gat_encoder.heads,
            self.gat_encoder.out_features,
        ).mean(dim=1)
        contrast_state = self_state - spatial_state
        if self.channel_mode == "adaptive":
            if self.local_fusion_weight_mode == "shared":
                channel_logits = self.channel_mixer.bias.unsqueeze(0).expand(
                    inputs.shape[0], -1
                ) / self.channel_temperature
            else:
                mixer_inputs = [self_state, spatial_state, contrast_state]
                channel_logits = self.channel_mixer(
                    torch.cat(mixer_inputs, dim=1)
                ) / self.channel_temperature
            channel_weights = F.softmax(
                channel_logits,
                dim=1,
            )
            main_state = (
                channel_weights[:, 0:1] * self_state
                + channel_weights[:, 1:2] * spatial_state
                + channel_weights[:, 2:3] * contrast_state
            )
        elif self.channel_mode in {"two_channel_softmax", "two_channel_signed"}:
            channel_logits = self.channel_mixer(
                torch.cat((self_state, spatial_state), dim=1)
            )
            if self.channel_mode == "two_channel_softmax":
                coefficients = F.softmax(
                    channel_logits / self.channel_temperature, dim=1
                )
            else:
                # A2 uses raw affine outputs, exactly sigmoid(u) and tanh(v).
                coefficients = torch.cat(
                    (
                        torch.sigmoid(channel_logits[:, 0:1]),
                        torch.tanh(channel_logits[:, 1:2]),
                    ),
                    dim=1,
                )
            main_state = (
                coefficients[:, 0:1] * self_state
                + coefficients[:, 1:2] * spatial_state
            )
            # Preserve the three-column logging contract (self, spatial, diff).
            # A2's spatial coefficient is signed, rather than a probability.
            channel_weights = torch.cat(
                (coefficients, coefficients.new_zeros((coefficients.shape[0], 1))),
                dim=1,
            )
        else:
            channel_weights = spatial_state.new_zeros(
                (spatial_state.shape[0], 3)
            )
            channel_weights[:, 1] = 1.0
            main_state = spatial_state
        self.last_channel_weights = channel_weights

        latent = main_state
        two_hop_gate = None
        if self.two_hop_topology_adj is not None:
            projected = torch.mm(inputs, self.two_hop_weight)
            if self.two_hop_topology_adj.layout == torch.strided:
                two_hop_state = torch.mm(self.two_hop_topology_adj, projected)
            else:
                two_hop_state = torch.sparse.mm(
                    self.two_hop_topology_adj, projected
                )
            if self.two_hop_gate_mode == "shared":
                two_hop_gate = torch.sigmoid(self.two_hop_gate.bias).view(
                    1, 1
                ).expand(inputs.shape[0], 1)
            else:
                two_hop_gate = torch.sigmoid(
                    self.two_hop_gate(
                        torch.cat((main_state, two_hop_state), dim=1)
                    )
                )
            latent = latent + two_hop_gate * two_hop_state
        self.last_two_hop_gate = two_hop_gate

        reconstruction = self.gat_decoder(
            latent, edge_index, self.edge_logit_bias
        )
        return latent, reconstruction, two_hop_gate

    def forward(
        self,
        features: torch.Tensor,
        corrupted_features: torch.Tensor,
        spatial_edge_index: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        latent, reconstruction, two_hop_gate = self._encode(
            features, spatial_edge_index
        )
        clean_channel_weights = self.last_channel_weights
        clean_attention = self.gat_encoder.last_attention
        clean_target = self.gat_encoder.last_target
        corrupted_latent, _, _ = self._encode(
            corrupted_features,
            spatial_edge_index,
        )
        self.last_channel_weights = clean_channel_weights
        self.gat_encoder.last_attention = clean_attention
        self.gat_encoder.last_target = clean_target
        self.last_two_hop_gate = two_hop_gate

        embedding = self.act(latent)
        corrupted_embedding = self.act(corrupted_latent)
        context = self.sigmoid(
            self.readout(embedding, self.context_neighborhood_mask)
        )
        corrupted_context = self.sigmoid(
            self.readout(
                corrupted_embedding, self.context_neighborhood_mask
            )
        )
        positive_logits = self.discriminator(
            context, embedding, corrupted_embedding
        )
        negative_logits = self.discriminator(
            corrupted_context, corrupted_embedding, embedding
        )
        return (
            latent,
            reconstruction,
            positive_logits,
            negative_logits,
            two_hop_gate,
        )
