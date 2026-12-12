"""Zero-vocabulary Epistemic Atom-Operator Factor Graph representation.

Strictly alpha-renaming invariant: consumes only typed structural incidence between
interned ground atoms and ground operators (actions + oracles), three-valued truth
assignments (TRUE/FALSE/UNKNOWN), goal literals, and normalized operator costs.
All symbol names, metadata, and domain provenance are completely excluded.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from formal_core.kernel import EpistemicState, GroundProblem
from formal_core.types import TruthVal

# Edge relation indices (undirected connectivity viewed as typed bidirectional Atom <-> Op pairs)
REL_PRE_POS = 0
REL_PRE_NEG = 1
REL_ADD_EFF = 2
REL_DEL_EFF = 3
REL_OBSERVES = 4
EDGE_RELATIONS: tuple[str, ...] = ("PRE_POS", "PRE_NEG", "ADD_EFF", "DEL_EFF", "OBSERVES")
NUM_EDGE_TYPES = len(EDGE_RELATIONS)

ATOM_STATIC_DIM = 8
ATOM_DYN_DIM = 4
ATOM_FEAT_DIM = ATOM_STATIC_DIM + ATOM_DYN_DIM

OP_STATIC_DIM = 7
OP_DYN_DIM = 5
OP_FEAT_DIM = OP_STATIC_DIM + OP_DYN_DIM

ATOM_MINIMAL_STATIC_DIM = 2
ATOM_MINIMAL_FEAT_DIM = ATOM_MINIMAL_STATIC_DIM + ATOM_DYN_DIM
OP_MINIMAL_STATIC_DIM = 2
OP_MINIMAL_DYN_DIM = 1
OP_MINIMAL_FEAT_DIM = OP_MINIMAL_STATIC_DIM + OP_MINIMAL_DYN_DIM

FeatureMode = Literal["full", "minimal"]


def to_minimal_sample(sample: EpistemicGraphSample) -> EpistemicGraphSample:
    """Slice raw minimal features (`[N_a, 6]` atoms, `[N_o, 3]` ops) from a full sample."""
    if sample.atom_x.shape[1] == ATOM_MINIMAL_FEAT_DIM and sample.op_x.shape[1] == OP_MINIMAL_FEAT_DIM:
        return sample
    return EpistemicGraphSample(
        atom_x=torch.cat((sample.atom_x[:, 0:2], sample.atom_x[:, 8:12]), dim=-1),
        op_x=torch.cat((sample.op_x[:, 0:2], sample.op_x[:, 7:8]), dim=-1),
        edge_atom_idx=sample.edge_atom_idx,
        edge_op_idx=sample.edge_op_idx,
        applicable_mask=sample.applicable_mask,
        max_op_cost=sample.max_op_cost,
    )


@dataclass(frozen=True)
class EpistemicGraphSample:
    """Single graph tensor bundle ready for collation or direct forward pass."""

    atom_x: torch.Tensor  # [N_a, 12]
    op_x: torch.Tensor  # [N_o, 12]
    edge_atom_idx: tuple[torch.Tensor, ...]  # length 5, each [E_r] long
    edge_op_idx: tuple[torch.Tensor, ...]  # length 5, each [E_r] long
    applicable_mask: torch.Tensor  # [N_o] bool
    max_op_cost: float


@dataclass(frozen=True)
class SharedTemplateBatchData:
    """Precomputed shared-topology tensors & edge schedules for fast batched inference."""

    num_atoms: int
    num_ops: int
    a2o_sched: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    o2a_sched: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class BatchedFactorGraph:
    """Disjoint union batch of Epistemic Atom-Operator Factor Graphs."""

    atom_x: torch.Tensor  # [sum N_a, 12]
    op_x: torch.Tensor  # [sum N_o, 12]
    atom_batch: torch.Tensor  # [sum N_a] long
    op_batch: torch.Tensor  # [sum N_o] long
    edge_atom_idx: tuple[torch.Tensor, ...]  # length 5, each [sum E_r] long (global atom indices)
    edge_op_idx: tuple[torch.Tensor, ...]  # length 5, each [sum E_r] long (global op indices)
    batch_size: int
    atom_counts: torch.Tensor  # [B] long
    op_counts: torch.Tensor  # [B] long
    applicable_mask: torch.Tensor  # [sum N_o] bool
    op_offsets: tuple[int, ...]  # cumulative start offsets for each graph in batch
    shared_template: SharedTemplateBatchData | None = None

    def to(self, device: torch.device | str) -> BatchedFactorGraph:
        """Move all tensors to `device`."""
        shared = (
            SharedTemplateBatchData(
                num_atoms=self.shared_template.num_atoms,
                num_ops=self.shared_template.num_ops,
                a2o_sched=tuple(t.to(device) for t in self.shared_template.a2o_sched),  # type: ignore[arg-type]
                o2a_sched=tuple(t.to(device) for t in self.shared_template.o2a_sched),  # type: ignore[arg-type]
            )
            if self.shared_template is not None
            else None
        )
        return BatchedFactorGraph(
            atom_x=self.atom_x.to(device),
            op_x=self.op_x.to(device),
            atom_batch=self.atom_batch.to(device),
            op_batch=self.op_batch.to(device),
            edge_atom_idx=tuple(t.to(device) for t in self.edge_atom_idx),
            edge_op_idx=tuple(t.to(device) for t in self.edge_op_idx),
            batch_size=self.batch_size,
            atom_counts=self.atom_counts.to(device),
            op_counts=self.op_counts.to(device),
            applicable_mask=self.applicable_mask.to(device),
            op_offsets=self.op_offsets,
            shared_template=shared,
        )


class ProblemGraphTemplate:
    """Static graph structure cached once per `GroundProblem` for fast state encoding.

    Operator node indexing:
        0 .. num_actions - 1                  -> gp.actions
        num_actions .. num_actions+num_oracles - 1 -> gp.oracles
    """

    def __init__(self, gp: GroundProblem, feature_mode: FeatureMode = "full") -> None:
        if feature_mode not in ("full", "minimal"):
            raise ValueError(f"Unsupported feature_mode: {feature_mode!r}")
        self.feature_mode: FeatureMode = feature_mode
        self.atom_feat_dim: int = (
            ATOM_MINIMAL_FEAT_DIM if feature_mode == "minimal" else ATOM_FEAT_DIM
        )
        self.op_feat_dim: int = (
            OP_MINIMAL_FEAT_DIM if feature_mode == "minimal" else OP_FEAT_DIM
        )
        self.num_atoms: int = gp.num_atoms
        self.num_actions: int = len(gp.actions)
        self.num_oracles: int = len(gp.oracles)
        self.num_ops: int = self.num_actions + self.num_oracles

        all_costs = [a.cost for a in gp.actions] + [o.cost for o in gp.oracles]
        self.max_op_cost: float = float(max(all_costs)) if all_costs and max(all_costs) > 0 else 1.0

        # Goal vectors (boolean float masks built in plain Python lists for fast __init__)
        goal_true_l = [0.0] * self.num_atoms
        goal_false_l = [0.0] * self.num_atoms
        for gl in gp.goal:
            aid = int(gl.atom_id)
            if gl.value is TruthVal.TRUE:
                goal_true_l[aid] = 1.0
            elif gl.value is TruthVal.FALSE:
                goal_false_l[aid] = 1.0
        self.goal_true_mask: torch.Tensor = torch.tensor(goal_true_l, dtype=torch.float32)
        self.goal_false_mask: torch.Tensor = torch.tensor(goal_false_l, dtype=torch.float32)

        # Collect 5 typed edge lists + incidence matrices for fast vectorized op feature updates
        atom_edges: list[list[int]] = [[] for _ in range(NUM_EDGE_TYPES)]
        op_edges: list[list[int]] = [[] for _ in range(NUM_EDGE_TYPES)]

        pre_pos_l = [[0.0] * self.num_ops for _ in range(self.num_atoms)]
        pre_neg_l = [[0.0] * self.num_ops for _ in range(self.num_atoms)]
        obs_l = [[0.0] * self.num_ops for _ in range(self.num_atoms)]

        in_add = [0] * self.num_atoms
        in_del = [0] * self.num_atoms
        in_obs = [0] * self.num_atoms
        out_pre_pos = [0] * self.num_atoms
        out_pre_neg = [0] * self.num_atoms

        op_static_l: list[list[float]] = [[0.0] * OP_STATIC_DIM for _ in range(self.num_ops)]
        num_pre_l = [0.0] * self.num_ops
        num_obs_l = [0.0] * self.num_ops

        def _record_pre(op_idx: int, preconditions: tuple) -> tuple[int, int]:
            n_pos = 0
            n_neg = 0
            for lit in preconditions:
                aid = int(lit.atom_id)
                if lit.value is TruthVal.TRUE:
                    atom_edges[REL_PRE_POS].append(aid)
                    op_edges[REL_PRE_POS].append(op_idx)
                    pre_pos_l[aid][op_idx] = 1.0
                    out_pre_pos[aid] += 1
                    n_pos += 1
                elif lit.value is TruthVal.FALSE:
                    atom_edges[REL_PRE_NEG].append(aid)
                    op_edges[REL_PRE_NEG].append(op_idx)
                    pre_neg_l[aid][op_idx] = 1.0
                    out_pre_neg[aid] += 1
                    n_neg += 1
            return n_pos, n_neg

        inv_max_cost = 1.0 / self.max_op_cost
        for act_idx, act in enumerate(gp.actions):
            n_pos, n_neg = _record_pre(act_idx, act.preconditions)
            n_add = 0
            n_del = 0
            for eff in act.effects:
                aid = int(eff.atom_id)
                if eff.value is TruthVal.TRUE:
                    atom_edges[REL_ADD_EFF].append(aid)
                    op_edges[REL_ADD_EFF].append(act_idx)
                    in_add[aid] += 1
                    n_add += 1
                elif eff.value is TruthVal.FALSE:
                    atom_edges[REL_DEL_EFF].append(aid)
                    op_edges[REL_DEL_EFF].append(act_idx)
                    in_del[aid] += 1
                    n_del += 1
            row = op_static_l[act_idx]
            row[0] = 0.0
            row[1] = float(act.cost) * inv_max_cost
            row[2] = math.log1p(n_pos)
            row[3] = math.log1p(n_neg)
            row[4] = math.log1p(n_add)
            row[5] = math.log1p(n_del)
            row[6] = 0.0
            num_pre_l[act_idx] = float(n_pos + n_neg)

        for orc_offset, orc in enumerate(gp.oracles):
            op_idx = self.num_actions + orc_offset
            n_pos, n_neg = _record_pre(op_idx, orc.preconditions)
            n_obs = 0
            for aid_raw in orc.observed_atom_ids:
                aid = int(aid_raw)
                atom_edges[REL_OBSERVES].append(aid)
                op_edges[REL_OBSERVES].append(op_idx)
                obs_l[aid][op_idx] = 1.0
                in_obs[aid] += 1
                n_obs += 1
            row = op_static_l[op_idx]
            row[0] = 1.0
            row[1] = float(orc.cost) * inv_max_cost
            row[2] = math.log1p(n_pos)
            row[3] = math.log1p(n_neg)
            row[4] = 0.0
            row[5] = 0.0
            row[6] = math.log1p(n_obs)
            num_pre_l[op_idx] = float(n_pos + n_neg)
            num_obs_l[op_idx] = float(n_obs)

        atom_static_l: list[list[float]] = []
        for aid in range(self.num_atoms):
            has_add = in_add[aid] > 0
            has_del = in_del[aid] > 0
            has_obs = in_obs[aid] > 0
            atom_static_l.append(
                [
                    goal_true_l[aid],
                    goal_false_l[aid],
                    1.0 if has_add else 0.0,
                    1.0 if has_del else 0.0,
                    1.0 if has_obs else 0.0,
                    1.0 if (has_del and not has_add) else 0.0,
                    math.log1p(in_add[aid] + in_del[aid] + in_obs[aid]),
                    math.log1p(out_pre_pos[aid] + out_pre_neg[aid]),
                ]
            )

        self.atom_static: torch.Tensor = torch.tensor(atom_static_l, dtype=torch.float32)  # [N_a, 8]
        self.op_static: torch.Tensor = torch.tensor(op_static_l, dtype=torch.float32)  # [N_o, 7]
        self.edge_atom_idx: tuple[torch.Tensor, ...] = tuple(
            torch.tensor(atom_edges[r], dtype=torch.long) for r in range(NUM_EDGE_TYPES)
        )
        self.edge_op_idx: tuple[torch.Tensor, ...] = tuple(
            torch.tensor(op_edges[r], dtype=torch.long) for r in range(NUM_EDGE_TYPES)
        )

        # Cached dense incidence helpers for ultra-fast vectorized state feature extraction
        pre_pos_mat = torch.tensor(pre_pos_l, dtype=torch.float32)
        pre_neg_mat = torch.tensor(pre_neg_l, dtype=torch.float32)
        obs_mat = torch.tensor(obs_l, dtype=torch.float32)
        num_pre_vec = torch.tensor(num_pre_l, dtype=torch.float32)
        num_obs_vec = torch.tensor(num_obs_l, dtype=torch.float32)

        # Cached dense incidence helpers for ultra-fast vectorized state feature extraction
        self._pre_pos_mat: torch.Tensor = pre_pos_mat
        self._pre_neg_mat: torch.Tensor = pre_neg_mat
        self._pre_any_mat: torch.Tensor = pre_pos_mat + pre_neg_mat
        self._obs_mat: torch.Tensor = obs_mat
        self._num_pre: torch.Tensor = num_pre_vec
        self._num_pre_denom: torch.Tensor = torch.clamp(num_pre_vec, min=1.0)
        self._has_pre: torch.Tensor = num_pre_vec > 0.0
        self._num_obs_denom: torch.Tensor = torch.clamp(num_obs_vec, min=1.0)
        self._has_obs: torch.Tensor = num_obs_vec > 0.0
        self._device_cache: dict[str, dict[str, object]] = {}
        self._batch_struct_cache: dict[tuple[str, int], dict[str, object]] = {}

    @staticmethod
    def _build_fused_sched(
        src_idx_list: tuple[torch.Tensor, ...],
        dst_idx_list: tuple[torch.Tensor, ...],
        num_dst: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        src_chunks: list[torch.Tensor] = []
        dst_chunks: list[torch.Tensor] = []
        deg = torch.zeros((NUM_EDGE_TYPES * num_dst,), dtype=torch.float32, device=device)
        for r in range(NUM_EDGE_TYPES):
            s_idx = src_idx_list[r]
            if s_idx.numel() == 0:
                continue
            src_chunks.append(s_idx)
            dst_chunks.append(dst_idx_list[r] + (r * num_dst))
        if not src_chunks:
            empty_l = torch.empty(0, dtype=torch.long, device=device)
            ones = torch.ones((NUM_EDGE_TYPES, num_dst, 1), dtype=torch.float32, device=device)
            return empty_l, empty_l, ones, ones
        all_src = torch.cat(src_chunks, dim=0)
        all_dst = torch.cat(dst_chunks, dim=0)
        deg.index_add_(0, all_dst, torch.ones((all_dst.shape[0],), dtype=torch.float32, device=device))
        clamped = torch.clamp(deg, min=1.0).view(NUM_EDGE_TYPES, num_dst, 1)
        return all_src, all_dst, 1.0 / clamped, torch.rsqrt(clamped)

    def _tensors_on(self, device: torch.device) -> dict[str, object]:
        key = str(device)
        cached = self._device_cache.get(key)
        if cached is not None:
            return cached
        bundle: dict[str, object] = {
            "atom_static": self.atom_static.to(device),
            "op_static": self.op_static.to(device),
            "goal_true": self.goal_true_mask.to(device),
            "goal_false": self.goal_false_mask.to(device),
            "pre_pos": self._pre_pos_mat.to(device),
            "pre_neg": self._pre_neg_mat.to(device),
            "pre_any": self._pre_any_mat.to(device),
            "obs": self._obs_mat.to(device),
            "num_pre": self._num_pre.to(device),
            "num_pre_denom": self._num_pre_denom.to(device),
            "has_pre": self._has_pre.to(device),
            "num_obs_denom": self._num_obs_denom.to(device),
            "has_obs": self._has_obs.to(device),
            "edge_atom": tuple(e.to(device) for e in self.edge_atom_idx),
            "edge_op": tuple(e.to(device) for e in self.edge_op_idx),
        }
        self._device_cache[key] = bundle
        return bundle

    def _batch_struct(self, b: int, dev: torch.device, cache: dict[str, object]) -> dict[str, object]:
        key = (str(dev), b)
        cached = self._batch_struct_cache.get(key)
        if cached is not None:
            return cached
        na = self.num_atoms
        no = self.num_ops
        atom_batch = torch.arange(b, device=dev, dtype=torch.long).repeat_interleave(na)
        op_batch = torch.arange(b, device=dev, dtype=torch.long).repeat_interleave(no)
        atom_counts = torch.full((b,), na, device=dev, dtype=torch.long)
        op_counts = torch.full((b,), no, device=dev, dtype=torch.long)

        edge_a_list: list[torch.Tensor] = []
        edge_o_list: list[torch.Tensor] = []
        a_offsets = torch.arange(b, device=dev, dtype=torch.long) * na
        o_offsets = torch.arange(b, device=dev, dtype=torch.long) * no
        edge_atom = cache["edge_atom"]  # type: ignore[assignment]
        edge_op = cache["edge_op"]  # type: ignore[assignment]
        for r in range(NUM_EDGE_TYPES):
            ea = edge_atom[r]
            eo = edge_op[r]
            if ea.numel() == 0:
                edge_a_list.append(ea)
                edge_o_list.append(eo)
            else:
                edge_a_list.append((a_offsets.unsqueeze(1) + ea.unsqueeze(0)).reshape(-1))
                edge_o_list.append((o_offsets.unsqueeze(1) + eo.unsqueeze(0)).reshape(-1))

        ea_tuple = tuple(edge_a_list)
        eo_tuple = tuple(edge_o_list)
        a2o_sched = self._build_fused_sched(ea_tuple, eo_tuple, b * no, dev)
        o2a_sched = self._build_fused_sched(eo_tuple, ea_tuple, b * na, dev)
        struct = {
            "atom_batch": atom_batch,
            "op_batch": op_batch,
            "atom_counts": atom_counts,
            "op_counts": op_counts,
            "edge_atom_idx": ea_tuple,
            "edge_op_idx": eo_tuple,
            "op_offsets": tuple(i * no for i in range(b)),
            "shared": SharedTemplateBatchData(
                num_atoms=na,
                num_ops=no,
                a2o_sched=a2o_sched,
                o2a_sched=o2a_sched,
            ),
        }
        self._batch_struct_cache[key] = struct
        return struct

    def encode_state(self, state: EpistemicState) -> EpistemicGraphSample:
        """Encode a single EpistemicState into static+dynamic tensors on CPU."""
        atom_x, op_x, app_mask = self._compute_features_batch([state], device=torch.device("cpu"))
        return EpistemicGraphSample(
            atom_x=atom_x[0],
            op_x=op_x[0],
            edge_atom_idx=self.edge_atom_idx,
            edge_op_idx=self.edge_op_idx,
            applicable_mask=app_mask[0],
            max_op_cost=self.max_op_cost,
        )

    def encode_states_batch(
        self,
        states: Sequence[EpistemicState],
        device: torch.device | str = "cpu",
    ) -> BatchedFactorGraph:
        """Encode multiple states of THIS GroundProblem into a single BatchedFactorGraph.

        Optimized for search expansions where `B` child states share identical graph edges.
        """
        b = len(states)
        if b == 0:
            raise ValueError("Cannot encode empty sequence of states.")
        dev = torch.device(device)
        cache = self._tensors_on(dev)
        struct = self._batch_struct(b, dev, cache)
        atom_x_b, op_x_b, app_b = self._compute_features_batch(states, device=dev)

        na = self.num_atoms
        no = self.num_ops
        return BatchedFactorGraph(
            atom_x=atom_x_b.reshape(b * na, self.atom_feat_dim),
            op_x=op_x_b.reshape(b * no, self.op_feat_dim),
            atom_batch=struct["atom_batch"],  # type: ignore[arg-type]
            op_batch=struct["op_batch"],  # type: ignore[arg-type]
            edge_atom_idx=struct["edge_atom_idx"],  # type: ignore[arg-type]
            edge_op_idx=struct["edge_op_idx"],  # type: ignore[arg-type]
            batch_size=b,
            atom_counts=struct["atom_counts"],  # type: ignore[arg-type]
            op_counts=struct["op_counts"],  # type: ignore[arg-type]
            applicable_mask=app_b.reshape(b * no),
            op_offsets=struct["op_offsets"],  # type: ignore[arg-type]
            shared_template=struct["shared"],  # type: ignore[arg-type]
        )

    def _compute_features_batch(
        self,
        states: Sequence[EpistemicState],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = len(states)
        cache = self._tensors_on(device)

        # TruthVal enum integers: FALSE=0, TRUE=1, UNKNOWN=2
        raw_vals = [[v.value for v in s.values] for s in states]
        vals = torch.tensor(raw_vals, dtype=torch.long, device=device)  # [B, N_a]

        is_false = (vals == 0).to(torch.float32)
        is_true = (vals == 1).to(torch.float32)
        is_unknown = (vals == 2).to(torch.float32)
        goal_unsat = cache["goal_true"] * (1.0 - is_true) + cache["goal_false"] * (1.0 - is_false)

        atom_dyn = torch.stack((is_true, is_false, is_unknown, goal_unsat), dim=-1)  # [B, N_a, 4]
        atom_stat_all = cache["atom_static"]
        if self.feature_mode == "minimal":
            atom_stat = atom_stat_all[:, 0:2].unsqueeze(0).expand(b, -1, -1)
        else:
            atom_stat = atom_stat_all.unsqueeze(0).expand(b, -1, -1)
        atom_x = torch.cat((atom_stat, atom_dyn), dim=-1)

        sat_pre = is_true @ cache["pre_pos"] + is_false @ cache["pre_neg"]
        has_pre = cache["has_pre"]
        num_pre = cache["num_pre"]
        app_bool = sat_pre == num_pre
        is_app = app_bool.to(torch.float32)

        op_stat_all = cache["op_static"]
        if self.feature_mode == "minimal":
            op_stat = op_stat_all[:, 0:2].unsqueeze(0).expand(b, -1, -1)
            op_x = torch.cat((op_stat, is_app.unsqueeze(-1)), dim=-1)
            return atom_x, op_x, app_bool

        unk_pre = is_unknown @ cache["pre_any"]
        fal_pre = is_false @ cache["pre_pos"] + is_true @ cache["pre_neg"]
        obs_unk = is_unknown @ cache["obs"]

        denom_pre = cache["num_pre_denom"]
        frac_sat = torch.where(has_pre, sat_pre / denom_pre, torch.ones_like(sat_pre))
        unk_norm = torch.where(has_pre, unk_pre / denom_pre, torch.zeros_like(unk_pre))
        fal_norm = torch.where(has_pre, fal_pre / denom_pre, torch.zeros_like(fal_pre))
        obs_norm = torch.where(
            cache["has_obs"],
            obs_unk / cache["num_obs_denom"],
            torch.zeros_like(obs_unk),
        )

        op_dyn = torch.stack((is_app, frac_sat, unk_norm, fal_norm, obs_norm), dim=-1)
        op_stat = op_stat_all.unsqueeze(0).expand(b, -1, -1)
        op_x = torch.cat((op_stat, op_dyn), dim=-1)
        return atom_x, op_x, app_bool


def collate_factor_graphs(samples: Sequence[EpistemicGraphSample]) -> BatchedFactorGraph:
    """Collate heterogeneous-size EpistemicGraphSamples into a disjoint union batch."""
    if not samples:
        raise ValueError("Cannot collate empty sample list.")

    atom_xs: list[torch.Tensor] = []
    op_xs: list[torch.Tensor] = []
    atom_batches: list[torch.Tensor] = []
    op_batches: list[torch.Tensor] = []
    app_masks: list[torch.Tensor] = []
    atom_counts: list[int] = []
    op_counts: list[int] = []
    op_offsets: list[int] = []

    edge_a_chunks: list[list[torch.Tensor]] = [[] for _ in range(NUM_EDGE_TYPES)]
    edge_o_chunks: list[list[torch.Tensor]] = [[] for _ in range(NUM_EDGE_TYPES)]

    a_off = 0
    o_off = 0
    for b_idx, sample in enumerate(samples):
        na = int(sample.atom_x.shape[0])
        no = int(sample.op_x.shape[0])
        atom_xs.append(sample.atom_x)
        op_xs.append(sample.op_x)
        atom_batches.append(torch.full((na,), b_idx, dtype=torch.long))
        op_batches.append(torch.full((no,), b_idx, dtype=torch.long))
        app_masks.append(sample.applicable_mask)
        atom_counts.append(na)
        op_counts.append(no)
        op_offsets.append(o_off)

        for r in range(NUM_EDGE_TYPES):
            ea = sample.edge_atom_idx[r]
            eo = sample.edge_op_idx[r]
            if ea.numel() > 0:
                edge_a_chunks[r].append(ea + a_off)
                edge_o_chunks[r].append(eo + o_off)
        a_off += na
        o_off += no

    edge_atom_idx = tuple(
        torch.cat(chunks, dim=0) if chunks else torch.empty(0, dtype=torch.long)
        for chunks in edge_a_chunks
    )
    edge_op_idx = tuple(
        torch.cat(chunks, dim=0) if chunks else torch.empty(0, dtype=torch.long)
        for chunks in edge_o_chunks
    )

    return BatchedFactorGraph(
        atom_x=torch.cat(atom_xs, dim=0),
        op_x=torch.cat(op_xs, dim=0),
        atom_batch=torch.cat(atom_batches, dim=0),
        op_batch=torch.cat(op_batches, dim=0),
        edge_atom_idx=edge_atom_idx,
        edge_op_idx=edge_op_idx,
        batch_size=len(samples),
        atom_counts=torch.tensor(atom_counts, dtype=torch.long),
        op_counts=torch.tensor(op_counts, dtype=torch.long),
        applicable_mask=torch.cat(app_masks, dim=0),
        op_offsets=tuple(op_offsets),
    )
