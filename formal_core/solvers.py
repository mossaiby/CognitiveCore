"""Exact and heuristic symbolic epistemic planners and closed-loop execution runner."""

from __future__ import annotations

import dataclasses
import heapq
import math
import random
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import Any, Literal

from formal_core.certificates import (
    CertificateBudget,
    UnsolvabilityCertificate,
    extract_unsolvability_certificate,
)
from formal_core.heuristics import EpistemicHeuristic, HAddHeuristic, HMaxHeuristic
from formal_core.kernel import (
    ContingentPolicyNode,
    EpistemicState,
    ExecutionTrace,
    GroundProblem,
    HiddenWorld,
    PlanStep,
    PolicyActionNode,
    PolicyGoalNode,
    PolicyOracleNode,
    StepKind,
    TraceStep,
    apply_world_action,
    ground_problem,
    is_applicable,
    is_goal_satisfied,
    query_oracle,
    transition,
)
from formal_core.schema import Problem
from formal_core.types import Atom, TruthVal


class SolverStatus(Enum):
    """Terminal status of a planner or closed-loop execution run."""

    SOLVED = "SOLVED"
    UNSOLVABLE = "UNSOLVABLE"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    TIMEOUT = "TIMEOUT"


@dataclass(frozen=True, slots=True)
class SolverBudget:
    """Strict node-expansion, wall-clock, and depth limits for symbolic solvers."""

    max_nodes: int = 50_000
    max_time_sec: float = 5.0
    max_depth: int | None = None

    def __post_init__(self) -> None:
        if self.max_nodes <= 0:
            raise ValueError(f"max_nodes must be > 0, got {self.max_nodes}.")
        if self.max_time_sec <= 0.0:
            raise ValueError(f"max_time_sec must be > 0, got {self.max_time_sec}.")
        if self.max_depth is not None and self.max_depth < 0:
            raise ValueError(f"max_depth must be >= 0, got {self.max_depth}.")


@dataclass(frozen=True, slots=True)
class PlannerResult:
    """Result from a single-episode planner call."""

    solver_name: str
    status: SolverStatus
    plan: tuple[PlanStep, ...]
    total_cost: int
    nodes_expanded: int
    nodes_generated: int
    elapsed_sec: float
    seed: int

    def to_dict(self, include_timing: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "solver_name": self.solver_name,
            "status": self.status.value,
            "total_cost": self.total_cost,
            "plan_length": len(self.plan),
            "plan": [step.to_dict() for step in self.plan],
            "nodes_expanded": self.nodes_expanded,
            "nodes_generated": self.nodes_generated,
            "seed": self.seed,
        }
        if include_timing:
            payload["elapsed_sec"] = round(self.elapsed_sec, 6)
        return payload


@dataclass(frozen=True, slots=True)
class ContingentPolicyResult:
    """Result from exact AND-OR contingent policy synthesis."""

    solver_name: str
    status: SolverStatus
    policy: ContingentPolicyNode | None
    worst_case_cost: int
    nodes_expanded: int
    elapsed_sec: float
    seed: int


@dataclass(frozen=True, slots=True)
class ClosedLoopResult:
    """Result from running a planner inside the ContingentClosedLoopRunner."""

    solver_name: str
    status: SolverStatus
    trace: ExecutionTrace
    total_cost: int
    action_steps: int
    oracle_steps: int
    replans: int
    nodes_expanded: int
    nodes_generated: int
    elapsed_sec: float
    seed: int
    certificate: UnsolvabilityCertificate | None = None
    certificate_emit_ms: float | None = None

    def to_dict(self, atoms: tuple[Atom, ...], include_timing: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "solver_name": self.solver_name,
            "status": self.status.value,
            "total_cost": self.total_cost,
            "certificate_kind": None if self.certificate is None else self.certificate.kind,
            "certificate_size": None if self.certificate is None else self.certificate.size(),
            "action_steps": self.action_steps,
            "oracle_steps": self.oracle_steps,
            "replans": self.replans,
            "nodes_expanded": self.nodes_expanded,
            "nodes_generated": self.nodes_generated,
            "seed": self.seed,
            "trace": self.trace.to_dict(atoms),
        }
        if include_timing:
            payload["elapsed_sec"] = round(self.elapsed_sec, 6)
        return payload


def _state_masks(state: EpistemicState) -> tuple[int, int]:
    t_mask = 0
    f_mask = 0
    for aid, v in enumerate(state.values):
        if v is TruthVal.TRUE:
            t_mask |= 1 << aid
        elif v is TruthVal.FALSE:
            f_mask |= 1 << aid
    return t_mask, f_mask


class _FastOpIndex:
    """Bitmask + anchor-indexed operator lookup with static-predicate pruning."""

    __slots__ = (
        "gp",
        "act_specs",
        "orc_specs",
        "pos_anchor_acts",
        "fallback_acts",
        "pos_anchor_orcs",
        "fallback_orcs",
    )

    def __init__(self, gp: GroundProblem, ref_state: EpistemicState | None = None) -> None:
        self.gp = gp
        num_atoms = gp.num_atoms
        ref = gp.initial_state if ref_state is None else ref_state
        ref_vals = ref.values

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
    ) -> Iterator[tuple[PlanStep, EpistemicState, int, int]]:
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
                yield step, state, t_mask, f_mask
            else:
                act = self.gp.actions[act_id]
                buf = list(vals)
                for eff in act.effects:
                    buf[eff.atom_id] = eff.value
                yield step, EpistemicState(tuple(buf)), new_t, new_f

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


def _iter_epistemic_successors(
    gp: GroundProblem,
    state: EpistemicState,
) -> Iterator[tuple[PlanStep, EpistemicState]]:
    """Yield canonical (PlanStep, next_EpistemicState) pairs for actions and sensing oracles."""
    for action in gp.actions:
        if is_applicable(state, action):
            yield (
                PlanStep(
                    kind=StepKind.ACTION,
                    schema_name=action.schema_name,
                    args=action.args,
                    cost=action.cost,
                ),
                transition(state, action),
            )

    vals = state.values
    for oracle in gp.oracles:
        if not is_applicable(state, oracle):
            continue
        unk_positions = [
            idx
            for idx, aid in enumerate(oracle.observed_atom_ids)
            if vals[aid] is TruthVal.UNKNOWN
        ]
        if not unk_positions:
            # Querying an already completely known oracle provides zero new knowledge.
            continue
        for bits in product((TruthVal.TRUE, TruthVal.FALSE), repeat=len(unk_positions)):
            bit_iter = iter(bits)
            obs_map = {}
            obs_pairs: list[tuple[Atom, TruthVal]] = []
            for atom, aid in zip(oracle.observed_atoms, oracle.observed_atom_ids):
                v = vals[aid]
                if v is TruthVal.UNKNOWN:
                    v = next(bit_iter)
                obs_map[aid] = v
                obs_pairs.append((atom, v))
            next_state = query_oracle(state, oracle, obs_map)
            yield (
                PlanStep(
                    kind=StepKind.ORACLE,
                    schema_name=oracle.schema_name,
                    args=oracle.args,
                    cost=oracle.cost,
                    expected_observations=tuple(obs_pairs),
                ),
                next_state,
            )


def _reconstruct_plan(
    nodes: list[tuple[EpistemicState, int | None, PlanStep | None, int, int]],
    goal_idx: int,
) -> tuple[tuple[PlanStep, ...], int]:
    steps: list[PlanStep] = []
    curr: int | None = goal_idx
    total_cost = nodes[goal_idx][4]
    while curr is not None:
        _, parent, step, _, _ = nodes[curr]
        if step is not None:
            steps.append(step)
        curr = parent
    steps.reverse()
    return tuple(steps), total_cost


def _reconstruct_plan_fast(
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


class BasePlanner:
    """Base interface for deterministic epistemic planners."""

    name: str = "BasePlanner"

    def solve(
        self,
        problem: Problem,
        budget: SolverBudget | None = None,
        seed: int = 0,
    ) -> PlannerResult:
        gp = ground_problem(problem)
        return self.plan(gp, start_state=gp.initial_state, budget=budget, seed=seed)

    def plan(
        self,
        gp: GroundProblem,
        start_state: EpistemicState | None = None,
        budget: SolverBudget | None = None,
        seed: int = 0,
    ) -> PlannerResult:
        raise NotImplementedError


class BlindBFS(BasePlanner):
    """Uninformed breadth-first search baseline over three-valued epistemic states."""

    def __init__(self, tie_break_random: bool = False) -> None:
        self.name = "BlindBFS"
        self.tie_break_random = tie_break_random

    def plan(
        self,
        gp: GroundProblem,
        start_state: EpistemicState | None = None,
        budget: SolverBudget | None = None,
        seed: int = 0,
    ) -> PlannerResult:
        b = budget or SolverBudget()
        t0 = time.perf_counter()
        rng = random.Random(seed) if self.tie_break_random else None
        start = gp.initial_state if start_state is None else start_state
        start_t, start_f = _state_masks(start)
        op_index = _FastOpIndex(gp, ref_state=start)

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

        nodes: list[tuple[EpistemicState, int | None, PlanStep | None, int, int, int, int]] = [
            (start, None, None, 0, 0, start_t, start_f)
        ]
        queue: deque[int] = deque([0])
        visited: set[EpistemicState] = {start}
        nodes_expanded = 0
        nodes_generated = 1
        depth_limited = False

        while queue:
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

            idx = queue.popleft()
            state, _, _, depth, g_cost, t_m, f_m = nodes[idx]
            nodes_expanded += 1

            if b.max_depth is not None and depth >= b.max_depth:
                depth_limited = True
                continue

            succs = list(op_index.iter_successors(state, t_m, f_m))
            if rng is not None:
                rng.shuffle(succs)

            for step, next_state, nt, nf in succs:
                if next_state in visited:
                    continue
                visited.add(next_state)
                child_idx = len(nodes)
                nodes.append((next_state, idx, step, depth + 1, g_cost + step.cost, nt, nf))
                nodes_generated += 1
                if is_goal_satisfied(next_state, gp.goal):
                    plan, total_cost = _reconstruct_plan_fast(nodes, child_idx)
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
                queue.append(child_idx)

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


def _make_heuristic(
    gp: GroundProblem,
    mode: Literal["max", "add"] | EpistemicHeuristic,
    ref_state: EpistemicState | None = None,
) -> EpistemicHeuristic:
    if isinstance(mode, str):
        return (
            HMaxHeuristic(gp, ref_state=ref_state)
            if mode == "max"
            else HAddHeuristic(gp, ref_state=ref_state)
        )
    return mode


class EpistemicGBFS(BasePlanner):
    """Greedy Best-First Search with epistemic delete-relaxation heuristic."""

    def __init__(
        self,
        heuristic_mode: Literal["max", "add"] = "add",
        tie_break_random: bool = False,
    ) -> None:
        self.heuristic_mode: Literal["max", "add"] = heuristic_mode
        self.tie_break_random = tie_break_random
        self.name = f"EpistemicGBFS(h_{heuristic_mode})"

    def plan(
        self,
        gp: GroundProblem,
        start_state: EpistemicState | None = None,
        budget: SolverBudget | None = None,
        seed: int = 0,
    ) -> PlannerResult:
        b = budget or SolverBudget()
        t0 = time.perf_counter()
        rng = random.Random(seed) if self.tie_break_random else None
        start = gp.initial_state if start_state is None else start_state
        start_t, start_f = _state_masks(start)
        op_index = _FastOpIndex(gp, ref_state=start)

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

        heur = _make_heuristic(gp, self.heuristic_mode, ref_state=start)
        h0 = heur.evaluate(start)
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

        nodes: list[tuple[EpistemicState, int | None, PlanStep | None, int, int, int, int]] = [
            (start, None, None, 0, 0, start_t, start_f)
        ]
        heap: list[tuple[float, int, float, int]] = [(h0, 0, 0, 0)]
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
                plan, total_cost = _reconstruct_plan_fast(nodes, idx)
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

            for step, next_state, nt, nf in op_index.iter_successors(state, t_m, f_m):
                if next_state in visited:
                    continue
                visited.add(next_state)
                h_next = heur.evaluate(next_state)
                if math.isinf(h_next):
                    continue
                child_idx = len(nodes)
                nodes.append((next_state, idx, step, depth + 1, g_cost + step.cost, nt, nf))
                nodes_generated += 1
                if is_goal_satisfied(next_state, gp.goal):
                    plan, total_cost = _reconstruct_plan_fast(nodes, child_idx)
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
                tie = rng.random() if rng is not None else counter
                counter += 1
                heapq.heappush(heap, (h_next, depth + 1, tie, child_idx))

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


class EpistemicAStar(BasePlanner):
    """Cost-optimal A* planner using admissible epistemic delete-relaxation (h_max)."""

    def __init__(
        self,
        heuristic_mode: Literal["max", "add"] = "max",
        tie_break_random: bool = False,
    ) -> None:
        self.heuristic_mode: Literal["max", "add"] = heuristic_mode
        self.tie_break_random = tie_break_random
        self.name = f"EpistemicAStar(h_{heuristic_mode})"

    def plan(
        self,
        gp: GroundProblem,
        start_state: EpistemicState | None = None,
        budget: SolverBudget | None = None,
        seed: int = 0,
    ) -> PlannerResult:
        b = budget or SolverBudget()
        t0 = time.perf_counter()
        rng = random.Random(seed) if self.tie_break_random else None
        start = gp.initial_state if start_state is None else start_state
        start_t, start_f = _state_masks(start)
        op_index = _FastOpIndex(gp, ref_state=start)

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

        heur = _make_heuristic(gp, self.heuristic_mode, ref_state=start)
        h0 = heur.evaluate(start)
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

        nodes: list[tuple[EpistemicState, int | None, PlanStep | None, int, int, int, int]] = [
            (start, None, None, 0, 0, start_t, start_f)
        ]
        heap: list[tuple[float, float, float, int]] = [(h0, h0, 0, 0)]
        best_g: dict[EpistemicState, int] = {start: 0}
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
            if g_cost > best_g.get(state, math.inf):
                continue

            nodes_expanded += 1
            if is_goal_satisfied(state, gp.goal):
                plan, total_cost = _reconstruct_plan_fast(nodes, idx)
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

            for step, next_state, nt, nf in op_index.iter_successors(state, t_m, f_m):
                new_g = g_cost + step.cost
                if new_g >= best_g.get(next_state, math.inf):
                    continue
                h_next = heur.evaluate(next_state)
                if math.isinf(h_next):
                    continue
                best_g[next_state] = new_g
                child_idx = len(nodes)
                nodes.append((next_state, idx, step, depth + 1, new_g, nt, nf))
                nodes_generated += 1
                tie = rng.random() if rng is not None else counter
                counter += 1
                heapq.heappush(heap, (new_g + h_next, h_next, tie, child_idx))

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


class ContingentPolicySolver:
    """Exact IDAO* AND-OR contingent policy synthesizer over three-valued epistemic states."""

    def __init__(self) -> None:
        self.name = "ContingentPolicySolver"

    def solve(
        self,
        problem: Problem,
        budget: SolverBudget | None = None,
        seed: int = 0,
    ) -> ContingentPolicyResult:
        gp = ground_problem(problem)
        return self.synthesize(gp, start_state=gp.initial_state, budget=budget, seed=seed)

    def synthesize(
        self,
        gp: GroundProblem,
        start_state: EpistemicState | None = None,
        budget: SolverBudget | None = None,
        seed: int = 0,
    ) -> ContingentPolicyResult:
        b = budget or SolverBudget()
        t0 = time.perf_counter()
        start = gp.initial_state if start_state is None else start_state
        heur = HMaxHeuristic(gp)
        h0 = heur.evaluate(start)
        if math.isinf(h0):
            return ContingentPolicyResult(
                solver_name=self.name,
                status=SolverStatus.UNSOLVABLE,
                policy=None,
                worst_case_cost=0,
                nodes_expanded=0,
                elapsed_sec=time.perf_counter() - t0,
                seed=seed,
            )

        nodes_expanded = 0
        dead_states: set[EpistemicState] = set()
        bound: float = h0
        max_depth_limit = b.max_depth if b.max_depth is not None else 256
        abort_status: SolverStatus | None = None

        def _search(
            state: EpistemicState,
            g_cost: int,
            depth: int,
            cur_bound: float,
            path: set[EpistemicState],
        ) -> tuple[bool, ContingentPolicyNode | None, int, float]:
            nonlocal nodes_expanded, abort_status
            if abort_status is not None:
                return False, None, 0, math.inf
            if nodes_expanded >= b.max_nodes:
                abort_status = SolverStatus.BUDGET_EXCEEDED
                return False, None, 0, math.inf
            if (time.perf_counter() - t0) >= b.max_time_sec:
                abort_status = SolverStatus.TIMEOUT
                return False, None, 0, math.inf

            if is_goal_satisfied(state, gp.goal):
                return True, PolicyGoalNode(), 0, math.inf

            if state in dead_states:
                return False, None, 0, math.inf

            h_val = heur.evaluate(state)
            if math.isinf(h_val):
                dead_states.add(state)
                return False, None, 0, math.inf

            f_val = g_cost + h_val
            if f_val > cur_bound:
                return False, None, 0, f_val

            if depth >= max_depth_limit:
                return False, None, 0, math.inf

            nodes_expanded += 1
            next_bound = math.inf

            # 1. Try deterministic actions
            for action in gp.actions:
                if not is_applicable(state, action):
                    continue
                next_state = transition(state, action)
                if next_state in path:
                    continue
                path.add(next_state)
                ok, child_node, child_rem_cost, exceeded = _search(
                    next_state,
                    g_cost + action.cost,
                    depth + 1,
                    cur_bound,
                    path,
                )
                path.remove(next_state)
                if abort_status is not None:
                    return False, None, 0, math.inf
                if ok and child_node is not None:
                    return (
                        True,
                        PolicyActionNode(
                            schema_name=action.schema_name,
                            args=action.args,
                            cost=action.cost,
                            child=child_node,
                        ),
                        action.cost + child_rem_cost,
                        math.inf,
                    )
                if exceeded < next_bound:
                    next_bound = exceeded

            # 2. Try branching sensing oracles (ALL consistent outcomes must succeed)
            vals = state.values
            for oracle in gp.oracles:
                if not is_applicable(state, oracle):
                    continue
                unk_positions = [
                    idx
                    for idx, aid in enumerate(oracle.observed_atom_ids)
                    if vals[aid] is TruthVal.UNKNOWN
                ]
                if not unk_positions:
                    continue

                branch_results: list[
                    tuple[tuple[tuple[Atom, TruthVal], ...], ContingentPolicyNode]
                ] = []
                all_ok = True
                max_child_cost = 0
                branch_exceeded = math.inf

                for bits in product((TruthVal.TRUE, TruthVal.FALSE), repeat=len(unk_positions)):
                    bit_iter = iter(bits)
                    obs_map = {}
                    obs_pairs: list[tuple[Atom, TruthVal]] = []
                    for atom, aid in zip(oracle.observed_atoms, oracle.observed_atom_ids):
                        v = vals[aid]
                        if v is TruthVal.UNKNOWN:
                            v = next(bit_iter)
                        obs_map[aid] = v
                        obs_pairs.append((atom, v))
                    next_state = query_oracle(state, oracle, obs_map)
                    if next_state in path:
                        all_ok = False
                        break
                    path.add(next_state)
                    ok, child_node, child_rem_cost, exceeded = _search(
                        next_state,
                        g_cost + oracle.cost,
                        depth + 1,
                        cur_bound,
                        path,
                    )
                    path.remove(next_state)
                    if abort_status is not None:
                        return False, None, 0, math.inf
                    if not ok or child_node is None:
                        all_ok = False
                        if exceeded < branch_exceeded:
                            branch_exceeded = exceeded
                        break
                    if child_rem_cost > max_child_cost:
                        max_child_cost = child_rem_cost
                    branch_results.append((tuple(obs_pairs), child_node))

                if all_ok:
                    return (
                        True,
                        PolicyOracleNode(
                            schema_name=oracle.schema_name,
                            args=oracle.args,
                            cost=oracle.cost,
                            branches=tuple(branch_results),
                        ),
                        oracle.cost + max_child_cost,
                        math.inf,
                    )
                if branch_exceeded < next_bound:
                    next_bound = branch_exceeded

            if math.isinf(next_bound) and depth < max_depth_limit:
                dead_states.add(state)
            return False, None, 0, next_bound

        while True:
            ok, policy, cost, next_bound = _search(start, 0, 0, bound, {start})
            if abort_status is not None:
                return ContingentPolicyResult(
                    solver_name=self.name,
                    status=abort_status,
                    policy=None,
                    worst_case_cost=0,
                    nodes_expanded=nodes_expanded,
                    elapsed_sec=time.perf_counter() - t0,
                    seed=seed,
                )
            if ok and policy is not None:
                return ContingentPolicyResult(
                    solver_name=self.name,
                    status=SolverStatus.SOLVED,
                    policy=policy,
                    worst_case_cost=cost,
                    nodes_expanded=nodes_expanded,
                    elapsed_sec=time.perf_counter() - t0,
                    seed=seed,
                )
            if math.isinf(next_bound):
                return ContingentPolicyResult(
                    solver_name=self.name,
                    status=SolverStatus.UNSOLVABLE,
                    policy=None,
                    worst_case_cost=0,
                    nodes_expanded=nodes_expanded,
                    elapsed_sec=time.perf_counter() - t0,
                    seed=seed,
                )
            bound = next_bound


class ContingentClosedLoopRunner:
    """Closed-loop perceive-plan-act-replan runner against a physical HiddenWorld."""

    def run(
        self,
        problem: Problem,
        hidden_world: HiddenWorld,
        planner: BasePlanner | ContingentPolicySolver,
        budget: SolverBudget | None = None,
        seed: int = 0,
        certify_unsolvable: bool = False,
        certificate_budget: CertificateBudget | None = None,
    ) -> ClosedLoopResult:
        """Run `planner` closed-loop against `hidden_world`.

        With `certify_unsolvable=True`, an UNSOLVABLE outcome is followed by
        `attach_unsolvability_certificate`: a standalone certificate rooted at the final
        observed state is extracted (outside the solver's own time budget) and stored
        on the result, or left as None when none can be found within
        `certificate_budget`.
        """
        gp = ground_problem(problem)
        if not hidden_world.is_consistent_with(gp.initial_state):
            raise ValueError("HiddenWorld is inconsistent with Problem initial epistemic state.")

        b = budget or SolverBudget()
        t0 = time.perf_counter()

        if isinstance(planner, ContingentPolicySolver):
            result = self._run_policy(gp, hidden_world, planner, b, seed, t0)
        else:
            result = self._run_online_replan(gp, hidden_world, planner, b, seed, t0)
        if certify_unsolvable and result.status is SolverStatus.UNSOLVABLE:
            result = attach_unsolvability_certificate(gp, result, certificate_budget)
        return result

    def _run_policy(
        self,
        gp: GroundProblem,
        hidden_world: HiddenWorld,
        planner: ContingentPolicySolver,
        budget: SolverBudget,
        seed: int,
        t0: float,
    ) -> ClosedLoopResult:
        synth = planner.synthesize(gp, start_state=gp.initial_state, budget=budget, seed=seed)
        curr_state = gp.initial_state
        curr_world = hidden_world
        trace_steps: list[TraceStep] = []
        action_steps = 0
        oracle_steps = 0
        total_cost = 0

        if synth.status is not SolverStatus.SOLVED or synth.policy is None:
            trace = ExecutionTrace(
                problem_name=gp.problem.name,
                initial_state=gp.initial_state,
                steps=(),
                final_state=curr_state,
                status=synth.status.value,
                total_cost=0,
            )
            return ClosedLoopResult(
                solver_name=planner.name,
                status=synth.status,
                trace=trace,
                total_cost=0,
                action_steps=0,
                oracle_steps=0,
                replans=1,
                nodes_expanded=synth.nodes_expanded,
                nodes_generated=synth.nodes_expanded,
                elapsed_sec=time.perf_counter() - t0,
                seed=seed,
            )

        node: ContingentPolicyNode = synth.policy
        while not isinstance(node, PolicyGoalNode):
            step_idx = len(trace_steps)
            if isinstance(node, PolicyActionNode):
                act = gp.get_action(node.schema_name, node.args)
                next_state = transition(curr_state, act)
                next_world = apply_world_action(curr_world, act)
                trace_steps.append(
                    TraceStep(
                        step_index=step_idx,
                        kind=StepKind.ACTION,
                        schema_name=act.schema_name,
                        args=act.args,
                        cost=act.cost,
                        observations=(),
                        state_before=curr_state,
                        state_after=next_state,
                    )
                )
                curr_state, curr_world = next_state, next_world
                total_cost += act.cost
                action_steps += 1
                node = node.child
            elif isinstance(node, PolicyOracleNode):
                oracle = gp.get_oracle(node.schema_name, node.args)
                obs_pairs = tuple(
                    (atom, curr_world.values[aid])
                    for atom, aid in zip(oracle.observed_atoms, oracle.observed_atom_ids)
                )
                next_state = query_oracle(curr_state, oracle, curr_world)
                trace_steps.append(
                    TraceStep(
                        step_index=step_idx,
                        kind=StepKind.ORACLE,
                        schema_name=oracle.schema_name,
                        args=oracle.args,
                        cost=oracle.cost,
                        observations=obs_pairs,
                        state_before=curr_state,
                        state_after=next_state,
                    )
                )
                curr_state = next_state
                total_cost += oracle.cost
                oracle_steps += 1
                obs_sorted = tuple(sorted(obs_pairs, key=lambda x: str(x[0])))
                matched_child: ContingentPolicyNode | None = None
                for br_obs, br_child in node.branches:
                    if tuple(sorted(br_obs, key=lambda x: str(x[0]))) == obs_sorted:
                        matched_child = br_child
                        break
                if matched_child is None:
                    raise RuntimeError(
                        f"Contingent policy missing branch for observation {obs_pairs}."
                    )
                node = matched_child

        trace = ExecutionTrace(
            problem_name=gp.problem.name,
            initial_state=gp.initial_state,
            steps=tuple(trace_steps),
            final_state=curr_state,
            status=SolverStatus.SOLVED.value,
            total_cost=total_cost,
        )
        return ClosedLoopResult(
            solver_name=planner.name,
            status=SolverStatus.SOLVED,
            trace=trace,
            total_cost=total_cost,
            action_steps=action_steps,
            oracle_steps=oracle_steps,
            replans=1,
            nodes_expanded=synth.nodes_expanded,
            nodes_generated=synth.nodes_expanded,
            elapsed_sec=time.perf_counter() - t0,
            seed=seed,
        )

    def _run_online_replan(
        self,
        gp: GroundProblem,
        hidden_world: HiddenWorld,
        planner: BasePlanner,
        budget: SolverBudget,
        seed: int,
        t0: float,
    ) -> ClosedLoopResult:
        curr_state = gp.initial_state
        curr_world = hidden_world
        trace_steps: list[TraceStep] = []
        action_steps = 0
        oracle_steps = 0
        total_cost = 0
        replans = 0
        total_expanded = 0
        total_generated = 0
        visited_closed_loop: set[tuple[EpistemicState, HiddenWorld]] = {(curr_state, curr_world)}

        status: SolverStatus | None = None
        while not is_goal_satisfied(curr_state, gp.goal):
            remaining_nodes = budget.max_nodes - total_expanded
            elapsed = time.perf_counter() - t0
            remaining_time = budget.max_time_sec - elapsed
            if remaining_nodes <= 0:
                status = SolverStatus.BUDGET_EXCEEDED
                break
            if remaining_time <= 0.0:
                status = SolverStatus.TIMEOUT
                break

            sub_budget = SolverBudget(
                max_nodes=remaining_nodes,
                max_time_sec=remaining_time,
                max_depth=budget.max_depth,
            )
            plan_res = planner.plan(
                gp,
                start_state=curr_state,
                budget=sub_budget,
                seed=seed + replans,
            )
            replans += 1
            total_expanded += plan_res.nodes_expanded
            total_generated += plan_res.nodes_generated

            if plan_res.status is not SolverStatus.SOLVED:
                status = plan_res.status
                break

            if not plan_res.plan:
                status = SolverStatus.UNSOLVABLE
                break

            replan_needed = False
            aborted = False
            for step in plan_res.plan:
                step_idx = len(trace_steps)
                if step.kind is StepKind.ACTION:
                    act = gp.get_action(step.schema_name, step.args)
                    next_state = transition(curr_state, act)
                    next_world = apply_world_action(curr_world, act)
                    trace_steps.append(
                        TraceStep(
                            step_index=step_idx,
                            kind=StepKind.ACTION,
                            schema_name=act.schema_name,
                            args=act.args,
                            cost=act.cost,
                            observations=(),
                            state_before=curr_state,
                            state_after=next_state,
                        )
                    )
                    curr_state, curr_world = next_state, next_world
                    total_cost += act.cost
                    action_steps += 1
                    pair = (curr_state, curr_world)
                    if pair in visited_closed_loop:
                        status = SolverStatus.BUDGET_EXCEEDED
                        aborted = True
                        break
                    visited_closed_loop.add(pair)
                else:
                    oracle = gp.get_oracle(step.schema_name, step.args)
                    actual_obs = tuple(
                        (atom, curr_world.values[aid])
                        for atom, aid in zip(oracle.observed_atoms, oracle.observed_atom_ids)
                    )
                    next_state = query_oracle(curr_state, oracle, curr_world)
                    trace_steps.append(
                        TraceStep(
                            step_index=step_idx,
                            kind=StepKind.ORACLE,
                            schema_name=oracle.schema_name,
                            args=oracle.args,
                            cost=oracle.cost,
                            observations=actual_obs,
                            state_before=curr_state,
                            state_after=next_state,
                        )
                    )
                    curr_state = next_state
                    total_cost += oracle.cost
                    oracle_steps += 1
                    pair = (curr_state, curr_world)
                    if pair in visited_closed_loop:
                        status = SolverStatus.BUDGET_EXCEEDED
                        aborted = True
                        break
                    visited_closed_loop.add(pair)

                    expected_sorted = tuple(
                        sorted(step.expected_observations, key=lambda x: str(x[0]))
                    )
                    actual_sorted = tuple(sorted(actual_obs, key=lambda x: str(x[0])))
                    if actual_sorted != expected_sorted:
                        replan_needed = True
                        break

            if aborted:
                break
            if is_goal_satisfied(curr_state, gp.goal):
                status = SolverStatus.SOLVED
                break
            if not replan_needed and not is_goal_satisfied(curr_state, gp.goal):
                # Completed optimistic plan without hitting goal; continue replanning
                continue

        if is_goal_satisfied(curr_state, gp.goal):
            status = SolverStatus.SOLVED
        elif status is None:
            status = SolverStatus.UNSOLVABLE

        trace = ExecutionTrace(
            problem_name=gp.problem.name,
            initial_state=gp.initial_state,
            steps=tuple(trace_steps),
            final_state=curr_state,
            status=status.value,
            total_cost=total_cost,
        )
        return ClosedLoopResult(
            solver_name=planner.name,
            status=status,
            trace=trace,
            total_cost=total_cost,
            action_steps=action_steps,
            oracle_steps=oracle_steps,
            replans=replans,
            nodes_expanded=total_expanded,
            nodes_generated=total_generated,
            elapsed_sec=time.perf_counter() - t0,
            seed=seed,
        )


def attach_unsolvability_certificate(
    gp: GroundProblem,
    result: ClosedLoopResult,
    budget: CertificateBudget | None = None,
) -> ClosedLoopResult:
    """Return `result` with a certificate for its final state's unsolvability attached.

    Tries a weak certificate first (FactClosure or WeakInductiveSet: no plan under any
    world consistent with the final state), then a ContingentInductiveSet (no strong
    policy). The extraction time is recorded in `certificate_emit_ms`.
    """
    t0 = time.perf_counter()
    root = result.trace.final_state
    cert = extract_unsolvability_certificate(gp, root, mode="weak", budget=budget)
    if cert is None:
        cert = extract_unsolvability_certificate(gp, root, mode="contingent", budget=budget)
    return dataclasses.replace(
        result,
        certificate=cert,
        certificate_emit_ms=(time.perf_counter() - t0) * 1000.0,
    )
