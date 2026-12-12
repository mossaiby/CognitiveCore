"""Kernel-verified neural epistemic planners integrated with `formal_core`.

Every planner enforces 100% precondition legality, never invokes closed-world falsity,
never claims `UNSOLVABLE` without an exact symbolic `h_max == inf` / exhaustive certificate,
and plugs seamlessly into `ContingentClosedLoopRunner` and `verify_closed_loop_trace`.
"""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Iterator
from itertools import product

import torch
import torch.nn.functional as F

from formal_core.heuristics import HMaxHeuristic
from formal_core.kernel import (
    EpistemicState,
    GroundProblem,
    PlanStep,
    StepKind,
    is_goal_satisfied,
)
from formal_core.solvers import (
    BasePlanner,
    EpistemicAStar,
    EpistemicGBFS,
    PlannerResult,
    SolverBudget,
    SolverStatus,
)
from formal_core.types import Atom, TruthVal
from neural_core.graph import BatchedFactorGraph, ProblemGraphTemplate
from neural_core.model import COST_SCALE, EpistemicCoreNet


def _state_masks(state: EpistemicState) -> tuple[int, int]:
    t_mask = 0
    f_mask = 0
    for aid, v in enumerate(state.values):
        if v is TruthVal.TRUE:
            t_mask |= 1 << aid
        elif v is TruthVal.FALSE:
            f_mask |= 1 << aid
    return t_mask, f_mask


class _NeuralFastOpIndex:
    """Bitmask operator index returning `op_idx` in `[0, num_actions + num_oracles)`."""

    __slots__ = (
        "gp",
        "num_actions",
        "act_specs",
        "orc_specs",
        "pos_anchor_acts",
        "fallback_acts",
        "pos_anchor_orcs",
        "fallback_orcs",
    )

    def __init__(self, gp: GroundProblem, ref_state: EpistemicState) -> None:
        self.gp = gp
        num_atoms = gp.num_atoms
        self.num_actions = len(gp.actions)
        ref_vals = ref_state.values

        mutable = [False] * num_atoms
        for act in gp.actions:
            for eff in act.effects:
                mutable[eff.atom_id] = True
        for orc in gp.oracles:
            for aid in orc.observed_atom_ids:
                if ref_vals[aid] is TruthVal.UNKNOWN:
                    mutable[aid] = True

        pos_anchor_acts: list[list[int]] = [[] for _ in range(num_atoms)]
        fallback_acts: list[int] = []
        act_specs: list[tuple[int, int, int, int, int, PlanStep]] = []

        for act_id, act in enumerate(gp.actions):
            req_t = 0
            req_f = 0
            anchor: int | None = None
            dead = False
            for lit in act.preconditions:
                if not mutable[lit.atom_id]:
                    if ref_vals[lit.atom_id] is not lit.value:
                        dead = True
                        break
                    continue
                bit = 1 << lit.atom_id
                if lit.value is TruthVal.TRUE:
                    req_t |= bit
                    if anchor is None:
                        anchor = int(lit.atom_id)
                else:
                    req_f |= bit
            if dead:
                continue
            add_m = 0
            del_m = 0
            for eff in act.effects:
                bit = 1 << eff.atom_id
                if eff.value is TruthVal.TRUE:
                    add_m |= bit
                else:
                    del_m |= bit
            step = PlanStep(
                kind=StepKind.ACTION,
                schema_name=act.schema_name,
                args=act.args,
                cost=act.cost,
            )
            spec_idx = len(act_specs)
            act_specs.append((act_id, req_t, req_f, add_m, del_m, step))
            if anchor is not None:
                pos_anchor_acts[anchor].append(spec_idx)
            else:
                fallback_acts.append(spec_idx)

        pos_anchor_orcs: list[list[int]] = [[] for _ in range(num_atoms)]
        fallback_orcs: list[int] = []
        orc_specs: list[tuple[int, int, int]] = []
        for orc_id, orc in enumerate(gp.oracles):
            req_t = 0
            req_f = 0
            anchor = None
            dead = False
            for lit in orc.preconditions:
                if not mutable[lit.atom_id]:
                    if ref_vals[lit.atom_id] is not lit.value:
                        dead = True
                        break
                    continue
                bit = 1 << lit.atom_id
                if lit.value is TruthVal.TRUE:
                    req_t |= bit
                    if anchor is None:
                        anchor = int(lit.atom_id)
                else:
                    req_f |= bit
            if dead:
                continue
            if not any(ref_vals[aid] is TruthVal.UNKNOWN for aid in orc.observed_atom_ids):
                continue
            spec_idx = len(orc_specs)
            orc_specs.append((orc_id, req_t, req_f))
            if anchor is not None:
                pos_anchor_orcs[anchor].append(spec_idx)
            else:
                fallback_orcs.append(spec_idx)

        self.act_specs = tuple(act_specs)
        self.orc_specs = tuple(orc_specs)
        self.pos_anchor_acts = tuple(tuple(lst) for lst in pos_anchor_acts)
        self.fallback_acts = tuple(fallback_acts)
        self.pos_anchor_orcs = tuple(tuple(lst) for lst in pos_anchor_orcs)
        self.fallback_orcs = tuple(fallback_orcs)

    def iter_successors(
        self,
        state: EpistemicState,
        t_mask: int,
        f_mask: int,
    ) -> Iterator[tuple[int, PlanStep, EpistemicState, int, int]]:
        """Yield `(op_idx, PlanStep, next_state, next_t_mask, next_f_mask)`."""
        vals = state.values
        matching_acts: list[int] = [
            sidx
            for sidx in self.fallback_acts
            if (t_mask & self.act_specs[sidx][1]) == self.act_specs[sidx][1]
            and (f_mask & self.act_specs[sidx][2]) == self.act_specs[sidx][2]
        ]
        tm = t_mask
        pos_acts = self.pos_anchor_acts
        specs = self.act_specs
        while tm:
            lsb = tm & -tm
            aid = lsb.bit_length() - 1
            for sidx in pos_acts[aid]:
                _, req_t, req_f, _, _, _ = specs[sidx]
                if (t_mask & req_t) == req_t and (f_mask & req_f) == req_f:
                    matching_acts.append(sidx)
            tm ^= lsb
        matching_acts.sort()

        for sidx in matching_acts:
            act_id, _, _, add_m, del_m, step = specs[sidx]
            new_t = (t_mask | add_m) & ~del_m
            new_f = (f_mask | del_m) & ~add_m
            if new_t == t_mask and new_f == f_mask:
                yield act_id, step, state, t_mask, f_mask
            else:
                act = self.gp.actions[act_id]
                buf = list(vals)
                for eff in act.effects:
                    buf[eff.atom_id] = eff.value
                yield act_id, step, EpistemicState(tuple(buf)), new_t, new_f

        if not self.orc_specs:
            return
        matching_orcs: list[int] = [
            sidx
            for sidx in self.fallback_orcs
            if (t_mask & self.orc_specs[sidx][1]) == self.orc_specs[sidx][1]
            and (f_mask & self.orc_specs[sidx][2]) == self.orc_specs[sidx][2]
        ]
        tm = t_mask
        pos_orcs = self.pos_anchor_orcs
        ospecs = self.orc_specs
        while tm:
            lsb = tm & -tm
            aid = lsb.bit_length() - 1
            for sidx in pos_orcs[aid]:
                _, req_t, req_f = ospecs[sidx]
                if (t_mask & req_t) == req_t and (f_mask & req_f) == req_f:
                    matching_orcs.append(sidx)
            tm ^= lsb
        matching_orcs.sort()

        for sidx in matching_orcs:
            orc_id = ospecs[sidx][0]
            oracle = self.gp.oracles[orc_id]
            unk_positions = [
                p for p, aid in enumerate(oracle.observed_atom_ids) if vals[aid] is TruthVal.UNKNOWN
            ]
            if not unk_positions:
                continue
            op_idx = self.num_actions + orc_id
            for bits in product((TruthVal.TRUE, TruthVal.FALSE), repeat=len(unk_positions)):
                bit_iter = iter(bits)
                buf = list(vals)
                nt = t_mask
                nf = f_mask
                obs_pairs: list[tuple[Atom, TruthVal]] = []
                for atom, aid in zip(oracle.observed_atoms, oracle.observed_atom_ids):
                    v = vals[aid]
                    if v is TruthVal.UNKNOWN:
                        v = next(bit_iter)
                        buf[aid] = v
                        bit = 1 << aid
                        if v is TruthVal.TRUE:
                            nt |= bit
                        else:
                            nf |= bit
                    obs_pairs.append((atom, v))
                yield (
                    op_idx,
                    PlanStep(
                        kind=StepKind.ORACLE,
                        schema_name=oracle.schema_name,
                        args=oracle.args,
                        cost=oracle.cost,
                        expected_observations=tuple(obs_pairs),
                    ),
                    EpistemicState(tuple(buf)),
                    nt,
                    nf,
                )


_CUDA_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)


def _next_bucket(n: int) -> int:
    for b in _CUDA_BUCKETS:
        if n <= b:
            return b
    return 32


class _SessionEvaluator:
    """Manages ProblemGraphTemplate, per-episode state cache, and CUDA Graph replay."""

    def __init__(self, model: EpistemicCoreNet, device: torch.device) -> None:
        self.model = model
        self.model.eval()
        self.device = device
        self._active_gp: GroundProblem | None = None
        self._tmpl: ProblemGraphTemplate | None = None
        self.eval_cache: dict[EpistemicState, tuple[float, float, torch.Tensor]] = {}
        self._bucket_counts: dict[int, int] = {}
        self._graph_pool = torch.cuda.graph_pool_handle() if device.type == "cuda" else None
        self._cuda_graphs: dict[
            int,
            tuple[
                torch.cuda.CUDAGraph,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ],
        ] = {}

    def prepare(self, gp: GroundProblem, is_root_start: bool) -> ProblemGraphTemplate:
        """Return cached template for `gp`; clear state cache at every fresh episode."""
        self.model.eval()
        if gp is not self._active_gp:
            self._cuda_graphs.clear()
            self._bucket_counts.clear()
            self.eval_cache.clear()
            if self.device.type == "cuda":
                self._graph_pool = torch.cuda.graph_pool_handle()
            self._tmpl = ProblemGraphTemplate(
                gp,
                feature_mode=getattr(self.model, "feature_mode", "full"),  # type: ignore[arg-type]
            )
            self._active_gp = gp
        elif is_root_start:
            # Independent fresh search from initial_state must not reuse old episode caches
            self.eval_cache.clear()
        assert self._tmpl is not None
        return self._tmpl

    def evaluate(self, states: list[EpistemicState]) -> None:
        """Evaluate uncached states via batched forward pass or CUDA Graph replay."""
        uncached = [s for s in states if s not in self.eval_cache]
        if not uncached:
            return
        tmpl = self._tmpl
        assert tmpl is not None
        unique_states = list(dict.fromkeys(uncached))
        no = tmpl.num_ops
        use_cuda_graph = self.device.type == "cuda"

        with torch.inference_mode():
            for start_i in range(0, len(unique_states), 32):
                chunk = unique_states[start_i : start_i + 32]
                n_real = len(chunk)

                if not use_cuda_graph:
                    batch = tmpl.encode_states_batch(chunk, device=self.device)
                    out = self.model(batch)
                    pi_view = out.pi_logits.view(n_real, no)
                    app_view = batch.applicable_mask.view(n_real, no)
                    log_probs = F.log_softmax(pi_view.masked_fill(~app_view, -1e9), dim=-1)
                    packed = torch.cat(
                        (
                            out.value_pred.unsqueeze(-1),
                            torch.sigmoid(out.solvable_logit).unsqueeze(-1),
                            log_probs,
                        ),
                        dim=-1,
                    ).cpu()
                    for i, st in enumerate(chunk):
                        row = packed[i]
                        self.eval_cache[st] = (float(row[0].item()), float(row[1].item()), row[2:])
                    continue

                b_cap = _next_bucket(n_real)
                padded = chunk if n_real == b_cap else [*chunk, *([chunk[-1]] * (b_cap - n_real))]

                entry = self._cuda_graphs.get(b_cap)
                if entry is not None:
                    cg, s_ax, s_ox, s_app, o_packed = entry
                    ax_b, ox_b, app_b = tmpl._compute_features_batch(padded, device=self.device)
                    s_ax.copy_(ax_b.reshape(b_cap * tmpl.num_atoms, -1))
                    s_ox.copy_(ox_b.reshape(b_cap * no, -1))
                    s_app.copy_(app_b.reshape(b_cap * no))
                    cg.replay()
                    packed = o_packed[:n_real].cpu()
                    for i, st in enumerate(chunk):
                        row = packed[i]
                        self.eval_cache[st] = (float(row[0].item()), float(row[1].item()), row[2:])
                    continue

                batch = tmpl.encode_states_batch(padded, device=self.device)
                seen_n = self._bucket_counts.get(b_cap, 0)
                if seen_n >= 1:
                    # Capture CUDA Graph on 2nd occurrence using shared graph memory pool
                    s_ax = batch.atom_x.clone()
                    s_ox = batch.op_x.clone()
                    s_app = batch.applicable_mask.clone()
                    s_batch = BatchedFactorGraph(
                        atom_x=s_ax,
                        op_x=s_ox,
                        atom_batch=batch.atom_batch,
                        op_batch=batch.op_batch,
                        edge_atom_idx=batch.edge_atom_idx,
                        edge_op_idx=batch.edge_op_idx,
                        batch_size=b_cap,
                        atom_counts=batch.atom_counts,
                        op_counts=batch.op_counts,
                        applicable_mask=s_app,
                        op_offsets=batch.op_offsets,
                        shared_template=batch.shared_template,
                    )
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(2):
                            _ = self.model(s_batch)
                    torch.cuda.current_stream().wait_stream(stream)

                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg, pool=self._graph_pool):
                        g_out = self.model(s_batch)
                        pi_v = g_out.pi_logits.view(b_cap, no)
                        app_v = s_app.view(b_cap, no)
                        logpi_g = F.log_softmax(pi_v.masked_fill(~app_v, -1e9), dim=-1)
                        o_packed = torch.cat(
                            (
                                g_out.value_pred.unsqueeze(-1),
                                torch.sigmoid(g_out.solvable_logit).unsqueeze(-1),
                                logpi_g,
                            ),
                            dim=-1,
                        )
                    self._cuda_graphs[b_cap] = (cg, s_ax, s_ox, s_app, o_packed)
                    cg.replay()
                    packed = o_packed[:n_real].cpu()
                else:
                    self._bucket_counts[b_cap] = 1
                    out = self.model(batch)
                    pi_v = out.pi_logits.view(b_cap, no)[:n_real]
                    app_v = batch.applicable_mask.view(b_cap, no)[:n_real]
                    logpi_e = F.log_softmax(pi_v.masked_fill(~app_v, -1e9), dim=-1)
                    packed = torch.cat(
                        (
                            out.value_pred[:n_real].unsqueeze(-1),
                            torch.sigmoid(out.solvable_logit[:n_real]).unsqueeze(-1),
                            logpi_e,
                        ),
                        dim=-1,
                    ).cpu()

                for i, st in enumerate(chunk):
                    row = packed[i]
                    self.eval_cache[st] = (float(row[0].item()), float(row[1].item()), row[2:])


def _evaluate_batch_into_cache(
    model: EpistemicCoreNet,
    tmpl: ProblemGraphTemplate,
    states: list[EpistemicState],
    device: torch.device,
    cache: dict[EpistemicState, tuple[float, float, torch.Tensor]],
    chunk_size: int = 32,
) -> None:
    """Evaluate uncached states in batched forward passes and populate `cache`."""
    uncached = [s for s in states if s not in cache]
    if not uncached:
        return
    unique_states = list(dict.fromkeys(uncached))
    no = tmpl.num_ops

    model.eval()
    with torch.inference_mode():
        for start_i in range(0, len(unique_states), chunk_size):
            chunk = unique_states[start_i : start_i + chunk_size]
            batch = tmpl.encode_states_batch(chunk, device=device)
            out = model(batch)
            vals = out.value_pred.detach().cpu().tolist()
            solv_probs = torch.sigmoid(out.solvable_logit).detach().cpu().tolist()

            pi_view = out.pi_logits.view(len(chunk), no)
            app_view = batch.applicable_mask.view(len(chunk), no)
            masked_logits = pi_view.masked_fill(~app_view, -1e9)
            log_probs_batch = F.log_softmax(masked_logits, dim=-1).detach().cpu()

            for i, st in enumerate(chunk):
                cache[st] = (float(vals[i]), float(solv_probs[i]), log_probs_batch[i])


def _reconstruct_plan(
    nodes: list[tuple[EpistemicState, int | None, PlanStep | None, int, int, int, int]],
    goal_idx: int,
) -> tuple[tuple[PlanStep, ...], int]:
    steps: list[PlanStep] = []
    curr: int | None = goal_idx
    total_cost = nodes[goal_idx][4]
    while curr is not None:
        _, parent, step, _, _, _, _ = nodes[curr]
        if step is not None:
            steps.append(step)
        curr = parent
    steps.reverse()
    return tuple(steps), total_cost


class NeuralGuidedGBFS(BasePlanner):
    """Best-first search guided by `EpistemicCoreNet` value, dead-end score, and policy prior.

    Priority:
        priority(s') = V_theta(s') + lambda_dead * (1 - p_solv(s')) - lambda_pi * log_pi(op|s)
    Retains exact `h_max == inf` pruning and NEVER emits `UNSOLVABLE` without exhaustive/h_max proof.
    """

    def __init__(
        self,
        model: EpistemicCoreNet,
        *,
        device: torch.device | str = "cpu",
        lambda_dead: float = 2.5,
        lambda_pi: float = 0.25,
        name: str = "NeuralGuidedGBFS",
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.lambda_dead = lambda_dead
        self.lambda_pi = lambda_pi
        self.name = name
        self._session = _SessionEvaluator(model, self.device)

    def plan(
        self,
        gp: GroundProblem,
        start_state: EpistemicState | None = None,
        budget: SolverBudget | None = None,
        seed: int = 0,
        _shared_session: _SessionEvaluator | None = None,
    ) -> PlannerResult:
        b = budget or SolverBudget()
        t0 = time.perf_counter()
        start = gp.initial_state if start_state is None else start_state

        if is_goal_satisfied(start, gp.goal):
            return PlannerResult(
                solver_name=self.name,
                status=SolverStatus.SOLVED,
                plan=(),
                total_cost=0,
                nodes_expanded=0,
                nodes_generated=1,
                elapsed_sec=time.perf_counter() - t0,
                seed=seed,
            )

        hmax = HMaxHeuristic(gp, ref_state=start)
        if math.isinf(hmax.evaluate(start)):
            return PlannerResult(
                solver_name=self.name,
                status=SolverStatus.UNSOLVABLE,
                plan=(),
                total_cost=0,
                nodes_expanded=0,
                nodes_generated=1,
                elapsed_sec=time.perf_counter() - t0,
                seed=seed,
            )

        if _shared_session is not None:
            session = _shared_session
            eval_cache = session.eval_cache
        else:
            session = self._session
            session.prepare(gp, is_root_start=(start_state is None or start_state == gp.initial_state))
            eval_cache = session.eval_cache
        start_t, start_f = _state_masks(start)
        op_index = _NeuralFastOpIndex(gp, ref_state=start)

        session.evaluate([start])
        v0, p0, _ = eval_cache[start]
        prio0 = v0 + self.lambda_dead * (1.0 - p0)

        nodes: list[tuple[EpistemicState, int | None, PlanStep | None, int, int, int, int]] = [
            (start, None, None, 0, 0, start_t, start_f)
        ]
        heap: list[tuple[float, int, int, int]] = [(prio0, 0, 0, 0)]
        visited: set[EpistemicState] = {start}
        counter = 1
        nodes_expanded = 0
        nodes_generated = 1
        depth_limited = False

        while heap:
            if nodes_expanded >= b.max_nodes:
                return PlannerResult(
                    solver_name=self.name,
                    status=SolverStatus.BUDGET_EXCEEDED,
                    plan=(),
                    total_cost=0,
                    nodes_expanded=nodes_expanded,
                    nodes_generated=nodes_generated,
                    elapsed_sec=time.perf_counter() - t0,
                    seed=seed,
                )
            if (time.perf_counter() - t0) >= b.max_time_sec:
                return PlannerResult(
                    solver_name=self.name,
                    status=SolverStatus.TIMEOUT,
                    plan=(),
                    total_cost=0,
                    nodes_expanded=nodes_expanded,
                    nodes_generated=nodes_generated,
                    elapsed_sec=time.perf_counter() - t0,
                    seed=seed,
                )

            _, _, _, idx = heapq.heappop(heap)
            state, _, _, depth, g_cost, t_m, f_m = nodes[idx]
            nodes_expanded += 1

            if is_goal_satisfied(state, gp.goal):
                plan, total_cost = _reconstruct_plan(nodes, idx)
                return PlannerResult(
                    solver_name=self.name,
                    status=SolverStatus.SOLVED,
                    plan=plan,
                    total_cost=total_cost,
                    nodes_expanded=nodes_expanded,
                    nodes_generated=nodes_generated,
                    elapsed_sec=time.perf_counter() - t0,
                    seed=seed,
                )

            if b.max_depth is not None and depth >= b.max_depth:
                depth_limited = True
                continue

            candidates: list[tuple[int, PlanStep, EpistemicState, int, int]] = []
            for op_idx, step, next_state, nt, nf in op_index.iter_successors(state, t_m, f_m):
                if next_state in visited:
                    continue
                visited.add(next_state)
                if math.isinf(hmax.evaluate(next_state)):
                    # Exact symbolic dead-end pruning; safe to mark visited permanently
                    continue
                child_idx = len(nodes)
                nodes.append((next_state, idx, step, depth + 1, g_cost + step.cost, nt, nf))
                nodes_generated += 1
                if is_goal_satisfied(next_state, gp.goal):
                    plan, total_cost = _reconstruct_plan(nodes, child_idx)
                    return PlannerResult(
                        solver_name=self.name,
                        status=SolverStatus.SOLVED,
                        plan=plan,
                        total_cost=total_cost,
                        nodes_expanded=nodes_expanded,
                        nodes_generated=nodes_generated,
                        elapsed_sec=time.perf_counter() - t0,
                        seed=seed,
                    )
                candidates.append((op_idx, step, next_state, child_idx, g_cost + step.cost))

            if not candidates:
                continue

            session.evaluate([c[2] for c in candidates])
            _, _, parent_log_pi = eval_cache[state]
            for op_idx, _, next_state, child_idx, _ in candidates:
                v_child, p_solv, _ = eval_cache[next_state]
                log_p = float(parent_log_pi[op_idx].item())
                prio = v_child + self.lambda_dead * (1.0 - p_solv) - self.lambda_pi * log_p
                heapq.heappush(heap, (prio, depth + 1, counter, child_idx))
                counter += 1

        status = SolverStatus.BUDGET_EXCEEDED if depth_limited else SolverStatus.UNSOLVABLE
        return PlannerResult(
            solver_name=self.name,
            status=status,
            plan=(),
            total_cost=0,
            nodes_expanded=nodes_expanded,
            nodes_generated=nodes_generated,
            elapsed_sec=time.perf_counter() - t0,
            seed=seed,
        )


class HybridNeuralGBFS(BasePlanner):
    """Hybrid GBFS combining admissible `h_max` lower bounds with `EpistemicCoreNet` predictions.

    Balances learned decoy/dead-end avoidance and policy priors against exact symbolic
    delete-relaxation reachability distances in matching raw-cost units.
    """

    def __init__(
        self,
        model: EpistemicCoreNet,
        *,
        device: torch.device | str = "cpu",
        sym_weight: float = 0.35,
        lambda_dead: float = 20.0,
        lambda_pi: float = 1.5,
        name: str = "HybridNeuralGBFS",
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.sym_weight = sym_weight
        self.lambda_dead = lambda_dead
        self.lambda_pi = lambda_pi
        self.name = name
        self._session = _SessionEvaluator(model, self.device)

    def plan(
        self,
        gp: GroundProblem,
        start_state: EpistemicState | None = None,
        budget: SolverBudget | None = None,
        seed: int = 0,
    ) -> PlannerResult:
        b = budget or SolverBudget()
        t0 = time.perf_counter()
        start = gp.initial_state if start_state is None else start_state

        if is_goal_satisfied(start, gp.goal):
            return PlannerResult(
                solver_name=self.name,
                status=SolverStatus.SOLVED,
                plan=(),
                total_cost=0,
                nodes_expanded=0,
                nodes_generated=1,
                elapsed_sec=time.perf_counter() - t0,
                seed=seed,
            )

        hmax = HMaxHeuristic(gp, ref_state=start)
        h0 = hmax.evaluate(start)
        if math.isinf(h0):
            return PlannerResult(
                solver_name=self.name,
                status=SolverStatus.UNSOLVABLE,
                plan=(),
                total_cost=0,
                nodes_expanded=0,
                nodes_generated=1,
                elapsed_sec=time.perf_counter() - t0,
                seed=seed,
            )

        tmpl = self._session.prepare(
            gp, is_root_start=(start_state is None or start_state == gp.initial_state)
        )
        cost_scale = tmpl.max_op_cost * COST_SCALE
        eval_cache = self._session.eval_cache
        start_t, start_f = _state_masks(start)
        op_index = _NeuralFastOpIndex(gp, ref_state=start)

        self._session.evaluate([start])
        v0, p0, _ = eval_cache[start]
        prio0 = (1.0 - self.sym_weight) * (v0 * cost_scale) + self.sym_weight * h0 + self.lambda_dead * (1.0 - p0)

        nodes: list[tuple[EpistemicState, int | None, PlanStep | None, int, int, int, int]] = [
            (start, None, None, 0, 0, start_t, start_f)
        ]
        heap: list[tuple[float, int, int, int]] = [(prio0, 0, 0, 0)]
        visited: set[EpistemicState] = {start}
        counter = 1
        nodes_expanded = 0
        nodes_generated = 1
        depth_limited = False

        while heap:
            if nodes_expanded >= b.max_nodes:
                return PlannerResult(
                    solver_name=self.name,
                    status=SolverStatus.BUDGET_EXCEEDED,
                    plan=(),
                    total_cost=0,
                    nodes_expanded=nodes_expanded,
                    nodes_generated=nodes_generated,
                    elapsed_sec=time.perf_counter() - t0,
                    seed=seed,
                )
            if (time.perf_counter() - t0) >= b.max_time_sec:
                return PlannerResult(
                    solver_name=self.name,
                    status=SolverStatus.TIMEOUT,
                    plan=(),
                    total_cost=0,
                    nodes_expanded=nodes_expanded,
                    nodes_generated=nodes_generated,
                    elapsed_sec=time.perf_counter() - t0,
                    seed=seed,
                )

            _, _, _, idx = heapq.heappop(heap)
            state, _, _, depth, g_cost, t_m, f_m = nodes[idx]
            nodes_expanded += 1

            if is_goal_satisfied(state, gp.goal):
                plan, total_cost = _reconstruct_plan(nodes, idx)
                return PlannerResult(
                    solver_name=self.name,
                    status=SolverStatus.SOLVED,
                    plan=plan,
                    total_cost=total_cost,
                    nodes_expanded=nodes_expanded,
                    nodes_generated=nodes_generated,
                    elapsed_sec=time.perf_counter() - t0,
                    seed=seed,
                )

            if b.max_depth is not None and depth >= b.max_depth:
                depth_limited = True
                continue

            surviving: list[tuple[int, EpistemicState, int, float]] = []
            for op_idx, step, next_state, nt, nf in op_index.iter_successors(state, t_m, f_m):
                if next_state in visited:
                    continue
                visited.add(next_state)
                h_child = hmax.evaluate(next_state)
                if math.isinf(h_child):
                    continue
                child_idx = len(nodes)
                nodes.append((next_state, idx, step, depth + 1, g_cost + step.cost, nt, nf))
                nodes_generated += 1
                if is_goal_satisfied(next_state, gp.goal):
                    plan, total_cost = _reconstruct_plan(nodes, child_idx)
                    return PlannerResult(
                        solver_name=self.name,
                        status=SolverStatus.SOLVED,
                        plan=plan,
                        total_cost=total_cost,
                        nodes_expanded=nodes_expanded,
                        nodes_generated=nodes_generated,
                        elapsed_sec=time.perf_counter() - t0,
                        seed=seed,
                    )
                surviving.append((op_idx, next_state, child_idx, h_child))

            if not surviving:
                continue

            self._session.evaluate([s[1] for s in surviving])
            _, _, parent_log_pi = eval_cache[state]
            for op_idx, next_state, child_idx, h_child in surviving:
                v_child, p_solv, _ = eval_cache[next_state]
                v_raw = v_child * cost_scale
                log_p = float(parent_log_pi[op_idx].item())
                prio = (
                    (1.0 - self.sym_weight) * v_raw
                    + self.sym_weight * h_child
                    + self.lambda_dead * (1.0 - p_solv)
                    - self.lambda_pi * log_p
                )
                heapq.heappush(heap, (prio, depth + 1, counter, child_idx))
                counter += 1

        status = SolverStatus.BUDGET_EXCEEDED if depth_limited else SolverStatus.UNSOLVABLE
        return PlannerResult(
            solver_name=self.name,
            status=status,
            plan=(),
            total_cost=0,
            nodes_expanded=nodes_expanded,
            nodes_generated=nodes_generated,
            elapsed_sec=time.perf_counter() - t0,
            seed=seed,
        )


class NeuralPolicyRollout(BasePlanner):
    """Greedy policy rollout with solvability-veto and `NeuralGuidedGBFS` fallback."""

    def __init__(
        self,
        model: EpistemicCoreNet,
        *,
        device: torch.device | str = "cpu",
        rollout_step_cap: int = 40,
        dead_end_veto_prob: float = 0.20,
        lambda_dead: float = 2.5,
        lambda_pi: float = 0.25,
        name: str = "NeuralPolicyRollout+Fallback",
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.rollout_step_cap = rollout_step_cap
        self.dead_end_veto_prob = dead_end_veto_prob
        self.lambda_dead = lambda_dead
        self.lambda_pi = lambda_pi
        self.name = name
        self._session = _SessionEvaluator(model, self.device)
        self._fallback = NeuralGuidedGBFS(
            model=model,
            device=device,
            lambda_dead=lambda_dead,
            lambda_pi=lambda_pi,
            name=name,
        )

    def plan(
        self,
        gp: GroundProblem,
        start_state: EpistemicState | None = None,
        budget: SolverBudget | None = None,
        seed: int = 0,
    ) -> PlannerResult:
        b = budget or SolverBudget()
        t0 = time.perf_counter()
        start = gp.initial_state if start_state is None else start_state

        if is_goal_satisfied(start, gp.goal):
            return PlannerResult(
                solver_name=self.name,
                status=SolverStatus.SOLVED,
                plan=(),
                total_cost=0,
                nodes_expanded=0,
                nodes_generated=1,
                elapsed_sec=time.perf_counter() - t0,
                seed=seed,
            )

        hmax = HMaxHeuristic(gp, ref_state=start)
        if math.isinf(hmax.evaluate(start)):
            return PlannerResult(
                solver_name=self.name,
                status=SolverStatus.UNSOLVABLE,
                plan=(),
                total_cost=0,
                nodes_expanded=0,
                nodes_generated=1,
                elapsed_sec=time.perf_counter() - t0,
                seed=seed,
            )

        self._session.prepare(
            gp, is_root_start=(start_state is None or start_state == gp.initial_state)
        )
        eval_cache = self._session.eval_cache
        op_index = _NeuralFastOpIndex(gp, ref_state=start)

        step_limit = self.rollout_step_cap
        if b.max_depth is not None:
            step_limit = min(step_limit, b.max_depth)

        curr = start
        t_m, f_m = _state_masks(curr)
        visited: set[EpistemicState] = {curr}
        rollout_steps: list[PlanStep] = []
        total_cost = 0
        nodes_expanded = 0
        nodes_generated = 1

        # Greedy policy phase
        for _ in range(step_limit):
            if nodes_expanded >= b.max_nodes or (time.perf_counter() - t0) >= b.max_time_sec:
                break

            self._session.evaluate([curr])
            _, _, log_pi = eval_cache[curr]
            nodes_expanded += 1

            # Group unvisited non-dead successors by op_idx
            by_op: dict[int, list[tuple[PlanStep, EpistemicState, int, int]]] = {}
            for op_idx, step, next_state, nt, nf in op_index.iter_successors(curr, t_m, f_m):
                if next_state in visited:
                    continue
                if math.isinf(hmax.evaluate(next_state)):
                    visited.add(next_state)
                    continue
                if is_goal_satisfied(next_state, gp.goal):
                    rollout_steps.append(step)
                    return PlannerResult(
                        solver_name=self.name,
                        status=SolverStatus.SOLVED,
                        plan=tuple(rollout_steps),
                        total_cost=total_cost + step.cost,
                        nodes_expanded=nodes_expanded,
                        nodes_generated=nodes_generated + 1,
                        elapsed_sec=time.perf_counter() - t0,
                        seed=seed,
                    )
                by_op.setdefault(op_idx, []).append((step, next_state, nt, nf))

            if not by_op:
                break

            # Try candidate ops in descending pi_theta order; evaluate children cleanly
            ranked_ops = sorted(by_op.keys(), key=lambda oi: float(log_pi[oi].item()), reverse=True)
            chosen: tuple[PlanStep, EpistemicState, int, int] | None = None
            for cand_op in ranked_ops[:4]:
                branches = by_op[cand_op]
                self._session.evaluate([br[1] for br in branches])
                nodes_generated += len(branches)
                best_br = min(
                    branches,
                    key=lambda br: (
                        eval_cache[br[1]][0] + self.lambda_dead * (1.0 - eval_cache[br[1]][1])
                    ),
                )
                _, p_solv, _ = eval_cache[best_br[1]]
                if p_solv >= self.dead_end_veto_prob:
                    chosen = best_br
                    break

            if chosen is None:
                break

            step, next_state, nt, nf = chosen
            visited.add(next_state)
            rollout_steps.append(step)
            total_cost += step.cost
            curr, t_m, f_m = next_state, nt, nf

        # Fallback to full NeuralGuidedGBFS from `start` using remaining budget & warm cache
        rem_nodes = b.max_nodes - nodes_expanded
        rem_time = b.max_time_sec - (time.perf_counter() - t0)
        if rem_nodes <= 0:
            return PlannerResult(
                solver_name=self.name,
                status=SolverStatus.BUDGET_EXCEEDED,
                plan=(),
                total_cost=0,
                nodes_expanded=nodes_expanded,
                nodes_generated=nodes_generated,
                elapsed_sec=time.perf_counter() - t0,
                seed=seed,
            )
        if rem_time <= 0.0:
            return PlannerResult(
                solver_name=self.name,
                status=SolverStatus.TIMEOUT,
                plan=(),
                total_cost=0,
                nodes_expanded=nodes_expanded,
                nodes_generated=nodes_generated,
                elapsed_sec=time.perf_counter() - t0,
                seed=seed,
            )

        fb_res = self._fallback.plan(
            gp,
            start_state=start,
            budget=SolverBudget(max_nodes=rem_nodes, max_time_sec=rem_time, max_depth=b.max_depth),
            seed=seed,
            _shared_session=self._session,
        )
        return PlannerResult(
            solver_name=self.name,
            status=fb_res.status,
            plan=fb_res.plan,
            total_cost=fb_res.total_cost,
            nodes_expanded=nodes_expanded + fb_res.nodes_expanded,
            nodes_generated=nodes_generated + fb_res.nodes_generated,
            elapsed_sec=time.perf_counter() - t0,
            seed=seed,
        )


NeuralRolloutWithFallback = NeuralPolicyRollout


class AdaptiveNeuralPolicySearch(BasePlanner):
    """Neural policy rollout + GBFS with calibrated `p_solv`-triggered CPU exact proof probe.

    Inspects `p_solv = sigmoid(solvable_logit)` at the root state and after optimistic
    oracle steps; when `p_solv < tau_unsolv`, launches a tiny bounded exact CPU probe
    (`probe_max_nodes`, `probe_max_time_sec`). If the probe certifies `UNSOLVABLE` at the
    search root (or solves from any state), returns immediately with 100% soundness; if the
    probe hits its tiny cap (false negative on a hard solvable instance), seamlessly resumes
    neural rollout and `NeuralGuidedGBFS` fallback using the remaining budget.
    """

    def __init__(
        self,
        model: EpistemicCoreNet,
        *,
        device: torch.device | str = "cpu",
        tau_unsolv: float = 0.25,
        probe_max_nodes: int = 400,
        probe_max_time_sec: float = 0.15,
        probe_heuristic: str = "max",
        certify_unsolvable_only: bool = True,
        rollout_step_cap: int = 40,
        dead_end_veto_prob: float = 0.20,
        lambda_dead: float = 2.5,
        lambda_pi: float = 0.25,
        name: str | None = None,
    ) -> None:
        if probe_heuristic not in ("max", "add"):
            raise ValueError(f"Unsupported probe_heuristic: {probe_heuristic!r}")
        self.model = model
        self.device = torch.device(device)
        self.tau_unsolv = tau_unsolv
        self.probe_max_nodes = probe_max_nodes
        self.probe_max_time_sec = probe_max_time_sec
        self.probe_heuristic = probe_heuristic
        self.certify_unsolvable_only = certify_unsolvable_only
        self.rollout_step_cap = rollout_step_cap
        self.dead_end_veto_prob = dead_end_veto_prob
        self.lambda_dead = lambda_dead
        self.lambda_pi = lambda_pi
        self.name = name or f"AdaptiveNeuralPolicySearch(tau={tau_unsolv:.2f})"
        self._session = _SessionEvaluator(model, self.device)
        self._probe: BasePlanner = (
            EpistemicAStar(heuristic_mode="max")
            if probe_heuristic == "max"
            else EpistemicGBFS(heuristic_mode="add")
        )
        self._fallback = NeuralGuidedGBFS(
            model=model,
            device=device,
            lambda_dead=lambda_dead,
            lambda_pi=lambda_pi,
            name=self.name,
        )

    def _budget_exhausted(
        self,
        t0: float,
        b: SolverBudget,
        nodes_expanded: int,
        nodes_generated: int,
        seed: int,
    ) -> PlannerResult | None:
        if nodes_expanded >= b.max_nodes:
            return PlannerResult(
                solver_name=self.name,
                status=SolverStatus.BUDGET_EXCEEDED,
                plan=(),
                total_cost=0,
                nodes_expanded=nodes_expanded,
                nodes_generated=nodes_generated,
                elapsed_sec=time.perf_counter() - t0,
                seed=seed,
            )
        if (time.perf_counter() - t0) >= b.max_time_sec:
            return PlannerResult(
                solver_name=self.name,
                status=SolverStatus.TIMEOUT,
                plan=(),
                total_cost=0,
                nodes_expanded=nodes_expanded,
                nodes_generated=nodes_generated,
                elapsed_sec=time.perf_counter() - t0,
                seed=seed,
            )
        return None

    def plan(
        self,
        gp: GroundProblem,
        start_state: EpistemicState | None = None,
        budget: SolverBudget | None = None,
        seed: int = 0,
    ) -> PlannerResult:
        b = budget or SolverBudget()
        t0 = time.perf_counter()
        start = gp.initial_state if start_state is None else start_state

        if is_goal_satisfied(start, gp.goal):
            return PlannerResult(
                solver_name=self.name,
                status=SolverStatus.SOLVED,
                plan=(),
                total_cost=0,
                nodes_expanded=0,
                nodes_generated=1,
                elapsed_sec=time.perf_counter() - t0,
                seed=seed,
            )

        hmax = HMaxHeuristic(gp, ref_state=start)
        if math.isinf(hmax.evaluate(start)):
            return PlannerResult(
                solver_name=self.name,
                status=SolverStatus.UNSOLVABLE,
                plan=(),
                total_cost=0,
                nodes_expanded=0,
                nodes_generated=1,
                elapsed_sec=time.perf_counter() - t0,
                seed=seed,
            )

        self._session.prepare(
            gp, is_root_start=(start_state is None or start_state == gp.initial_state)
        )
        eval_cache = self._session.eval_cache
        op_index = _NeuralFastOpIndex(gp, ref_state=start)

        nodes_expanded = 0
        nodes_generated = 1

        # Root (or post-Contingent-Oracle replan root) solvability probe trigger
        self._session.evaluate([start])
        _, p0, _ = eval_cache[start]
        if p0 < self.tau_unsolv:
            probe_nodes = min(self.probe_max_nodes, b.max_nodes - nodes_expanded)
            probe_time = min(self.probe_max_time_sec, b.max_time_sec - (time.perf_counter() - t0))
            if probe_nodes > 0 and probe_time > 0.0:
                probe_res = self._probe.plan(
                    gp,
                    start_state=start,
                    budget=SolverBudget(
                        max_nodes=probe_nodes,
                        max_time_sec=probe_time,
                        max_depth=b.max_depth,
                    ),
                    seed=seed,
                )
                nodes_expanded += probe_res.nodes_expanded
                nodes_generated += probe_res.nodes_generated
                if (not self.certify_unsolvable_only) and (probe_res.status is SolverStatus.SOLVED):
                    return PlannerResult(
                        solver_name=self.name,
                        status=SolverStatus.SOLVED,
                        plan=probe_res.plan,
                        total_cost=probe_res.total_cost,
                        nodes_expanded=nodes_expanded,
                        nodes_generated=nodes_generated,
                        elapsed_sec=time.perf_counter() - t0,
                        seed=seed,
                    )
                if probe_res.status is SolverStatus.UNSOLVABLE:
                    return PlannerResult(
                        solver_name=self.name,
                        status=SolverStatus.UNSOLVABLE,
                        plan=(),
                        total_cost=0,
                        nodes_expanded=nodes_expanded,
                        nodes_generated=nodes_generated,
                        elapsed_sec=time.perf_counter() - t0,
                        seed=seed,
                    )

        exhausted = self._budget_exhausted(t0, b, nodes_expanded, nodes_generated, seed)
        if exhausted is not None:
            return exhausted

        step_limit = self.rollout_step_cap
        if b.max_depth is not None:
            step_limit = min(step_limit, b.max_depth)

        curr = start
        t_m, f_m = _state_masks(curr)
        visited: set[EpistemicState] = {curr}
        rollout_steps: list[PlanStep] = []
        total_cost = 0

        # Greedy policy phase (resume seamlessly even if root probe hit its cap)
        for _ in range(step_limit):
            if nodes_expanded >= b.max_nodes or (time.perf_counter() - t0) >= b.max_time_sec:
                break

            self._session.evaluate([curr])
            _, p_curr, log_pi = eval_cache[curr]
            nodes_expanded += 1

            by_op: dict[int, list[tuple[PlanStep, EpistemicState, int, int]]] = {}
            for op_idx, step, next_state, nt, nf in op_index.iter_successors(curr, t_m, f_m):
                if next_state in visited:
                    continue
                if math.isinf(hmax.evaluate(next_state)):
                    visited.add(next_state)
                    continue
                if is_goal_satisfied(next_state, gp.goal):
                    rollout_steps.append(step)
                    return PlannerResult(
                        solver_name=self.name,
                        status=SolverStatus.SOLVED,
                        plan=tuple(rollout_steps),
                        total_cost=total_cost + step.cost,
                        nodes_expanded=nodes_expanded,
                        nodes_generated=nodes_generated + 1,
                        elapsed_sec=time.perf_counter() - t0,
                        seed=seed,
                    )
                by_op.setdefault(op_idx, []).append((step, next_state, nt, nf))

            if not by_op:
                break

            ranked_ops = sorted(by_op.keys(), key=lambda oi: float(log_pi[oi].item()), reverse=True)
            chosen: tuple[PlanStep, EpistemicState, int, int] | None = None
            for cand_op in ranked_ops[:4]:
                branches = by_op[cand_op]
                self._session.evaluate([br[1] for br in branches])
                nodes_generated += len(branches)
                best_br = min(
                    branches,
                    key=lambda br: (
                        eval_cache[br[1]][0] + self.lambda_dead * (1.0 - eval_cache[br[1]][1])
                    ),
                )
                _, p_solv, _ = eval_cache[best_br[1]]
                if p_solv >= self.dead_end_veto_prob:
                    chosen = best_br
                    break

            if chosen is None:
                if (not self.certify_unsolvable_only) and curr != start and p_curr < self.tau_unsolv:
                    probe_nodes = min(self.probe_max_nodes, b.max_nodes - nodes_expanded)
                    probe_time = min(
                        self.probe_max_time_sec, b.max_time_sec - (time.perf_counter() - t0)
                    )
                    if probe_nodes > 0 and probe_time > 0.0:
                        probe_res = self._probe.plan(
                            gp,
                            start_state=curr,
                            budget=SolverBudget(max_nodes=probe_nodes, max_time_sec=probe_time),
                            seed=seed,
                        )
                        nodes_expanded += probe_res.nodes_expanded
                        nodes_generated += probe_res.nodes_generated
                        if (not self.certify_unsolvable_only) and (
                            probe_res.status is SolverStatus.SOLVED
                        ):
                            return PlannerResult(
                                solver_name=self.name,
                                status=SolverStatus.SOLVED,
                                plan=tuple(rollout_steps) + probe_res.plan,
                                total_cost=total_cost + probe_res.total_cost,
                                nodes_expanded=nodes_expanded,
                                nodes_generated=nodes_generated,
                                elapsed_sec=time.perf_counter() - t0,
                                seed=seed,
                            )
                break

            step, next_state, nt, nf = chosen
            visited.add(next_state)
            rollout_steps.append(step)
            total_cost += step.cost
            curr, t_m, f_m = next_state, nt, nf

            # Trigger post-oracle probe inside rollout if optimistic branch dropped solvability confidence
            if step.kind is StepKind.ORACLE:
                _, p_next, _ = eval_cache[curr]
                if p_next < self.tau_unsolv:
                    probe_nodes = min(self.probe_max_nodes, b.max_nodes - nodes_expanded)
                    probe_time = min(
                        self.probe_max_time_sec, b.max_time_sec - (time.perf_counter() - t0)
                    )
                    if probe_nodes > 0 and probe_time > 0.0:
                        probe_res = self._probe.plan(
                            gp,
                            start_state=curr,
                            budget=SolverBudget(max_nodes=probe_nodes, max_time_sec=probe_time),
                            seed=seed,
                        )
                        nodes_expanded += probe_res.nodes_expanded
                        nodes_generated += probe_res.nodes_generated
                        if (not self.certify_unsolvable_only) and (
                            probe_res.status is SolverStatus.SOLVED
                        ):
                            return PlannerResult(
                                solver_name=self.name,
                                status=SolverStatus.SOLVED,
                                plan=tuple(rollout_steps) + probe_res.plan,
                                total_cost=total_cost + probe_res.total_cost,
                                nodes_expanded=nodes_expanded,
                                nodes_generated=nodes_generated,
                                elapsed_sec=time.perf_counter() - t0,
                                seed=seed,
                            )
                        if probe_res.status is SolverStatus.UNSOLVABLE:
                            # `curr != start` may be a dead-end reached during greedy rollout; break to GBFS fallback
                            break

        exhausted = self._budget_exhausted(t0, b, nodes_expanded, nodes_generated, seed)
        if exhausted is not None:
            return exhausted

        fb_res = self._fallback.plan(
            gp,
            start_state=start,
            budget=SolverBudget(
                max_nodes=b.max_nodes - nodes_expanded,
                max_time_sec=b.max_time_sec - (time.perf_counter() - t0),
                max_depth=b.max_depth,
            ),
            seed=seed,
            _shared_session=self._session,
        )
        return PlannerResult(
            solver_name=self.name,
            status=fb_res.status,
            plan=fb_res.plan,
            total_cost=fb_res.total_cost,
            nodes_expanded=nodes_expanded + fb_res.nodes_expanded,
            nodes_generated=nodes_generated + fb_res.nodes_generated,
            elapsed_sec=time.perf_counter() - t0,
            seed=seed,
        )
