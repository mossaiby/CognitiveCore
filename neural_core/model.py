"""Compact Edge-Typed Relational GNN (`EpistemicCoreNet`) for language-free planning."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from neural_core.graph import (
    ATOM_FEAT_DIM,
    NUM_EDGE_TYPES,
    OP_FEAT_DIM,
    BatchedFactorGraph,
)

# Value target normalization divisor: target = raw_cost / (max_op_cost * COST_SCALE)
COST_SCALE = 10.0


@dataclass(frozen=True)
class NetOutputs:
    """Outputs produced by `EpistemicCoreNet.forward` on a batched factor graph."""

    pi_logits: torch.Tensor  # [sum N_o] unnormalized policy logits
    value_pred: torch.Tensor  # [B] non-negative normalized remaining cost-to-go
    solvable_logit: torch.Tensor  # [B] unnormalized solvability logit
    global_latent: torch.Tensor  # [B, D] global virtual node latent state


def _scatter_mean_and_max(
    x: torch.Tensor,
    batch_idx: torch.Tensor,
    batch_size: int,
    counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute batched mean and max pooling for `[N, D]` nodes into `[B, D]`."""
    dim = x.shape[1]
    mean_sum = torch.zeros((batch_size, dim), dtype=x.dtype, device=x.device)
    mean_sum.index_add_(0, batch_idx, x)
    safe_counts = torch.clamp(counts, min=1).unsqueeze(-1).to(x.dtype)
    mean_out = mean_sum / safe_counts

    if x.shape[0] == 0:
        max_out = torch.zeros_like(mean_out)
    else:
        max_out = torch.full((batch_size, dim), -1e9, dtype=x.dtype, device=x.device)
        exp_idx = batch_idx.unsqueeze(-1).expand(-1, dim)
        max_out.scatter_reduce_(0, exp_idx, x, reduce="amax", include_self=False)
        empty_mask = (counts == 0).unsqueeze(-1)
        max_out = torch.where(empty_mask, torch.zeros_like(max_out), max_out)
    return mean_out, max_out


def _build_fused_edge_schedule(
    src_idx_list: tuple[torch.Tensor, ...],
    dst_idx_list: tuple[torch.Tensor, ...],
    num_dst: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute fused `[sum E]` src/shifted-dst indices and `[5, num_dst, 1]` deg scales once."""
    src_chunks: list[torch.Tensor] = []
    dst_chunks: list[torch.Tensor] = []
    deg = torch.zeros((NUM_EDGE_TYPES * num_dst,), dtype=dtype, device=device)

    for r in range(NUM_EDGE_TYPES):
        s_idx = src_idx_list[r]
        if s_idx.numel() == 0:
            continue
        d_shifted = dst_idx_list[r] + (r * num_dst)
        src_chunks.append(s_idx)
        dst_chunks.append(d_shifted)

    if not src_chunks:
        empty_l = torch.empty(0, dtype=torch.long, device=device)
        ones_scale = torch.ones((NUM_EDGE_TYPES, num_dst, 1), dtype=dtype, device=device)
        return empty_l, empty_l, ones_scale, ones_scale

    all_src = torch.cat(src_chunks, dim=0)
    all_dst = torch.cat(dst_chunks, dim=0)
    ones = torch.ones((all_dst.shape[0],), dtype=dtype, device=device)
    deg.index_add_(0, all_dst, ones)

    clamped = torch.clamp(deg, min=1.0).view(NUM_EDGE_TYPES, num_dst, 1)
    return all_src, all_dst, 1.0 / clamped, torch.rsqrt(clamped)


def _typed_bipartite_fused(
    src_h: torch.Tensor,
    all_src: torch.Tensor,
    all_dst: torch.Tensor,
    inv_deg: torch.Tensor,  # [5, num_dst, 1]
    inv_sqrt: torch.Tensor,  # [5, num_dst, 1]
    num_dst: int,
    proj_weights: torch.Tensor,  # [10, D, rel_dim]
) -> torch.Tensor:
    """Single-scatter bidirectional typed aggregation across all 5 edge relations."""
    dim = src_h.shape[1]
    rel_dim = proj_weights.shape[2]
    dtype = src_h.dtype
    device = src_h.device

    if all_src.numel() == 0:
        return torch.zeros((num_dst, 2 * NUM_EDGE_TYPES * rel_dim), dtype=dtype, device=device)

    msg_buf = torch.zeros((NUM_EDGE_TYPES * num_dst, dim), dtype=dtype, device=device)
    msg_buf.index_add_(0, all_dst, src_h[all_src])
    msg_5 = msg_buf.view(NUM_EDGE_TYPES, num_dst, dim)

    agg_10 = torch.cat((msg_5 * inv_deg, msg_5 * inv_sqrt), dim=0)  # [10, num_dst, D]
    projected = torch.bmm(agg_10, proj_weights)  # [10, num_dst, rel_dim]
    return projected.permute(1, 0, 2).reshape(num_dst, 2 * NUM_EDGE_TYPES * rel_dim)


class _RelationalBipartiteLayer(nn.Module):
    """One bidirectional Atom<->Op message-passing + Global Virtual Node residual block."""

    def __init__(self, hidden_dim: int, rel_dim: int = 8, dropout: float = 0.05) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rel_dim = rel_dim
        msg_concat_dim = 2 * NUM_EDGE_TYPES * rel_dim
        mlp_mid = hidden_dim // 2  # 64 when hidden_dim=128 (~1.1M total params)

        # Stacked projection weights [10, D, rel_dim] (5 mean + 5 sqrt-deg)
        self.a2o_weights = nn.Parameter(torch.empty(2 * NUM_EDGE_TYPES, hidden_dim, rel_dim))
        self.o2a_weights = nn.Parameter(torch.empty(2 * NUM_EDGE_TYPES, hidden_dim, rel_dim))
        nn.init.xavier_uniform_(self.a2o_weights)
        nn.init.xavier_uniform_(self.o2a_weights)

        node_in_dim = hidden_dim + msg_concat_dim + hidden_dim
        self.norm_o1 = nn.LayerNorm(hidden_dim)
        self.norm_o2 = nn.LayerNorm(hidden_dim)
        self.op_mlp = nn.Sequential(
            nn.Linear(node_in_dim, mlp_mid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_mid, hidden_dim),
        )
        self.op_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )

        self.norm_a1 = nn.LayerNorm(hidden_dim)
        self.atom_mlp = nn.Sequential(
            nn.Linear(node_in_dim, mlp_mid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_mid, hidden_dim),
        )
        self.atom_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )

        # Global Virtual Node update from [mean(h_a), max(h_a), mean(h_o), max(h_o), g]
        self.norm_g = nn.LayerNorm(hidden_dim)
        self.global_mlp = nn.Sequential(
            nn.Linear(5 * hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim),
        )

    def forward(
        self,
        h_a: torch.Tensor,
        h_o: torch.Tensor,
        g: torch.Tensor,
        batch: BatchedFactorGraph,
        a2o_sched: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        o2a_sched: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        na = h_a.shape[0]
        no = h_o.shape[0]

        # 1. Atom -> Operator
        h_a_norm = self.norm_a1(h_a)
        h_o_norm = self.norm_o1(h_o)
        g_norm = self.norm_g(g)

        a2o_msg = _typed_bipartite_fused(
            src_h=h_a_norm,
            all_src=a2o_sched[0],
            all_dst=a2o_sched[1],
            inv_deg=a2o_sched[2],
            inv_sqrt=a2o_sched[3],
            num_dst=no,
            proj_weights=self.a2o_weights,
        )
        g_for_o = g_norm[batch.op_batch]
        op_in = torch.cat((h_o_norm, a2o_msg, g_for_o), dim=-1)
        h_o = h_o + self.op_gate(h_o_norm) * self.op_mlp(op_in)

        # 2. Operator -> Atom (using freshly updated h_o)
        h_o_upd_norm = self.norm_o2(h_o)
        o2a_msg = _typed_bipartite_fused(
            src_h=h_o_upd_norm,
            all_src=o2a_sched[0],
            all_dst=o2a_sched[1],
            inv_deg=o2a_sched[2],
            inv_sqrt=o2a_sched[3],
            num_dst=na,
            proj_weights=self.o2a_weights,
        )
        g_for_a = g_norm[batch.atom_batch]
        atom_in = torch.cat((h_a_norm, o2a_msg, g_for_a), dim=-1)
        h_a = h_a + self.atom_gate(h_a_norm) * self.atom_mlp(atom_in)

        # 3. Global Virtual Node readout & residual update
        if batch.shared_template is not None:
            ha_v = h_a.view(batch.batch_size, batch.shared_template.num_atoms, self.hidden_dim)
            ho_v = h_o.view(batch.batch_size, batch.shared_template.num_ops, self.hidden_dim)
            mean_a = ha_v.mean(dim=1)
            max_a = ha_v.amax(dim=1)
            mean_o = ho_v.mean(dim=1)
            max_o = ho_v.amax(dim=1)
        else:
            mean_a, max_a = _scatter_mean_and_max(
                h_a, batch.atom_batch, batch.batch_size, batch.atom_counts
            )
            mean_o, max_o = _scatter_mean_and_max(
                h_o, batch.op_batch, batch.batch_size, batch.op_counts
            )
        g_cat = torch.cat((mean_a, max_a, mean_o, max_o, g_norm), dim=-1)
        g = g + self.global_mlp(g_cat)
        return h_a, h_o, g


class EpistemicCoreNet(nn.Module):
    """Compact Edge-Typed Relational GNN with Global Virtual Node and 3 planning heads."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 6,
        rel_dim: int = 8,
        dropout: float = 0.05,
        atom_feat_dim: int = ATOM_FEAT_DIM,
        op_feat_dim: int = OP_FEAT_DIM,
        feature_mode: str = "full",
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rel_dim = rel_dim
        self.atom_feat_dim = atom_feat_dim
        self.op_feat_dim = op_feat_dim
        self.feature_mode = feature_mode

        self.atom_enc = nn.Sequential(
            nn.Linear(atom_feat_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.op_enc = nn.Sequential(
            nn.Linear(op_feat_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.global_init = nn.Parameter(torch.zeros(1, hidden_dim))
        nn.init.normal_(self.global_init, mean=0.0, std=0.02)

        self.layers = nn.ModuleList(
            [
                _RelationalBipartiteLayer(
                    hidden_dim=hidden_dim,
                    rel_dim=rel_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm_a = nn.LayerNorm(hidden_dim)
        self.final_norm_o = nn.LayerNorm(hidden_dim)
        self.final_norm_g = nn.LayerNorm(hidden_dim)

        # 1. Policy Head over [h_o, g]
        self.policy_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Global pooled representation: [mean(h_a), max(h_a), mean(h_o), max(h_o), g]
        readout_dim = 5 * hidden_dim

        # 2. Value Head (scalar >= 0 via Softplus) predicting normalized remaining cost-to-go
        self.value_head = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # 3. Solvability / Dead-End Head
        self.solvable_head = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def count_parameters(self) -> int:
        """Return total number of trainable scalar parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _run_backbone(
        self, batch: BatchedFactorGraph
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_a = self.atom_enc(batch.atom_x)
        h_o = self.op_enc(batch.op_x)
        g = self.global_init.expand(batch.batch_size, -1)

        if batch.shared_template is not None:
            a2o_sched = batch.shared_template.a2o_sched
            o2a_sched = batch.shared_template.o2a_sched
        else:
            a2o_sched = _build_fused_edge_schedule(
                batch.edge_atom_idx, batch.edge_op_idx, h_o.shape[0], h_o.dtype, h_o.device
            )
            o2a_sched = _build_fused_edge_schedule(
                batch.edge_op_idx, batch.edge_atom_idx, h_a.shape[0], h_a.dtype, h_a.device
            )

        for layer in self.layers:
            h_a, h_o, g = layer(h_a, h_o, g, batch, a2o_sched, o2a_sched)

        h_a_out = self.final_norm_a(h_a)
        h_o_out = self.final_norm_o(h_o)
        g_out = self.final_norm_g(g)

        if batch.shared_template is not None:
            ha_v = h_a_out.view(batch.batch_size, batch.shared_template.num_atoms, self.hidden_dim)
            ho_v = h_o_out.view(batch.batch_size, batch.shared_template.num_ops, self.hidden_dim)
            mean_a = ha_v.mean(dim=1)
            max_a = ha_v.amax(dim=1)
            mean_o = ho_v.mean(dim=1)
            max_o = ho_v.amax(dim=1)
        else:
            mean_a, max_a = _scatter_mean_and_max(
                h_a_out, batch.atom_batch, batch.batch_size, batch.atom_counts
            )
            mean_o, max_o = _scatter_mean_and_max(
                h_o_out, batch.op_batch, batch.batch_size, batch.op_counts
            )
        readout = torch.cat((mean_a, max_a, mean_o, max_o, g_out), dim=-1)
        return h_a_out, h_o_out, g_out, readout

    def encode_state(self, batch: BatchedFactorGraph) -> torch.Tensor:
        """Return the global latent vector `g` (`[B, D]`) for M3 structural/bisimulation analysis."""
        _, _, g_out, _ = self._run_backbone(batch)
        return g_out

    def forward(self, batch: BatchedFactorGraph) -> NetOutputs:
        """Compute policy logits `[sum N_o]`, non-negative values `[B]`, and solvability logits `[B]`."""
        _, h_o_out, g_out, readout = self._run_backbone(batch)

        if batch.shared_template is not None:
            g_for_o = (
                g_out.unsqueeze(1)
                .expand(-1, batch.shared_template.num_ops, -1)
                .reshape(h_o_out.shape[0], -1)
            )
        else:
            g_for_o = g_out[batch.op_batch]
        pi_logits = self.policy_head(torch.cat((h_o_out, g_for_o), dim=-1)).squeeze(-1)

        raw_val = self.value_head(readout).squeeze(-1)
        value_pred = F.softplus(raw_val)

        solvable_logit = self.solvable_head(readout).squeeze(-1)
        return NetOutputs(
            pi_logits=pi_logits,
            value_pred=value_pred,
            solvable_logit=solvable_logit,
            global_latent=g_out,
        )
