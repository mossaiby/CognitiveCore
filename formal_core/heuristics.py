"""Epistemic delete-relaxation heuristics (h_max, h_add) over optimistic completions."""

from __future__ import annotations

import heapq
import math
from typing import Literal, Protocol

from formal_core.kernel import EpistemicState, GroundProblem
from formal_core.types import AtomId, GroundLiteral, TruthVal


class EpistemicHeuristic(Protocol):
    """Protocol for admissible/informative three-valued epistemic heuristics."""

    name: str

    def evaluate(self, state: EpistemicState) -> float:
        """Estimate cost from `state` to the goal (math.inf if unreachable)."""
        ...


def _fact_index(atom_id: AtomId | int, val: TruthVal) -> int:
    return (int(atom_id) << 1) | (1 if val is TruthVal.TRUE else 0)


class EpistemicDeleteRelaxation:
    """Fast counter-based Dijkstra delete-relaxation heuristic (h_max or h_add).

    Semantics over three-valued epistemic states:
    - Each ground atom `a` has two relaxed knowledge propositions: `(a, TRUE)` and `(a, FALSE)`.
    - If `state[a]` is TRUE, `(a, TRUE)` starts at cost 0 and `(a, FALSE)` starts at inf.
    - If `state[a]` is FALSE, `(a, FALSE)` starts at cost 0 and `(a, TRUE)` starts at inf.
    - If `state[a]` is UNKNOWN, BOTH `(a, TRUE)` and `(a, FALSE)` start at inf (no CWA).
    - Static atoms (never modified by any action effect or observed by any oracle) are
      evaluated against `ref_state` once at construction time for ~10x faster search.
    """

    def __init__(
        self,
        gp: GroundProblem,
        mode: Literal["max", "add"] = "max",
        ref_state: EpistemicState | None = None,
    ) -> None:
        if mode not in ("max", "add"):
            raise ValueError(f"Unsupported heuristic mode: {mode!r}")
        self.gp = gp
        self.mode: Literal["max", "add"] = mode
        self.name = f"h_{mode}"
        self.num_atoms = gp.num_atoms
        self.num_facts = 2 * gp.num_atoms
        ref = gp.initial_state if ref_state is None else ref_state
        ref_vals = ref.values

        # Identify mutable atoms (those that appear in any effect or any oracle observation)
        mutable = [False] * self.num_atoms
        for action in gp.actions:
            for eff in action.effects:
                mutable[eff.atom_id] = True
        for oracle in gp.oracles:
            for aid in oracle.observed_atom_ids:
                if ref_vals[aid] is TruthVal.UNKNOWN:
                    mutable[aid] = True

        self._mutable_ids = tuple(aid for aid, m in enumerate(mutable) if m)

        # Check static goal literals immediately; keep only mutable goal facts
        goal_seen: set[int] = set()
        goal_facts: list[int] = []
        static_goal_failed = False
        for gl in gp.goal:
            if not mutable[gl.atom_id]:
                if ref_vals[gl.atom_id] is not gl.value:
                    static_goal_failed = True
                continue
            fi = _fact_index(gl.atom_id, gl.value)
            if fi not in goal_seen:
                goal_seen.add(fi)
                goal_facts.append(fi)
        self._static_goal_failed = static_goal_failed
        self._goal_facts = tuple(goal_facts)
        self._is_goal = [False] * self.num_facts
        for fi in self._goal_facts:
            self._is_goal[fi] = True

        # Precompute pruned operator graph (strip satisfied static preconditions, drop dead ops)
        op_costs: list[int] = []
        op_is_oracle: list[bool] = []
        op_eff_facts: list[tuple[int, ...]] = []
        op_obs_atoms: list[tuple[AtomId, ...]] = []
        init_unsat: list[int] = []
        zero_pre_ops: list[int] = []
        fact_to_ops: list[list[int]] = [[] for _ in range(self.num_facts)]

        def _filter_pre(pre: tuple[GroundLiteral, ...]) -> list[int] | None:
            seen_pre: set[int] = set()
            dyn_facts: list[int] = []
            for lit in pre:
                if not mutable[lit.atom_id]:
                    if ref_vals[lit.atom_id] is not lit.value:
                        return None
                    continue
                fi = _fact_index(lit.atom_id, lit.value)
                if fi not in seen_pre:
                    seen_pre.add(fi)
                    dyn_facts.append(fi)
            return dyn_facts

        for action in gp.actions:
            dyn_pre = _filter_pre(action.preconditions)
            if dyn_pre is None:
                continue
            op_idx = len(op_costs)
            op_costs.append(action.cost)
            op_is_oracle.append(False)
            op_eff_facts.append(
                tuple(_fact_index(eff.atom_id, eff.value) for eff in action.effects)
            )
            op_obs_atoms.append(())
            for fi in dyn_pre:
                fact_to_ops[fi].append(op_idx)
            cnt = len(dyn_pre)
            init_unsat.append(cnt)
            if cnt == 0:
                zero_pre_ops.append(op_idx)

        for oracle in gp.oracles:
            dyn_pre = _filter_pre(oracle.preconditions)
            if dyn_pre is None:
                continue
            obs_unknown = tuple(
                aid for aid in oracle.observed_atom_ids if ref_vals[aid] is TruthVal.UNKNOWN
            )
            if not obs_unknown:
                continue
            op_idx = len(op_costs)
            op_costs.append(oracle.cost)
            op_is_oracle.append(True)
            op_eff_facts.append(())
            op_obs_atoms.append(obs_unknown)
            for fi in dyn_pre:
                fact_to_ops[fi].append(op_idx)
            cnt = len(dyn_pre)
            init_unsat.append(cnt)
            if cnt == 0:
                zero_pre_ops.append(op_idx)

        self._num_ops = len(op_costs)
        self._op_costs = tuple(op_costs)
        self._op_is_oracle = tuple(op_is_oracle)
        self._op_eff_facts = tuple(op_eff_facts)
        self._op_obs_atoms = tuple(op_obs_atoms)
        self._init_unsat = tuple(init_unsat)
        self._zero_pre_ops = tuple(zero_pre_ops)
        self._fact_to_ops = tuple(tuple(ops) for ops in fact_to_ops)

    def evaluate(self, state: EpistemicState) -> float:
        """Compute h_max or h_add from `state`."""
        if self._static_goal_failed:
            return math.inf
        num_goals = len(self._goal_facts)
        if num_goals == 0:
            return 0

        inf = math.inf
        fact_cost: list[float] = [inf] * self.num_facts
        closed = [False] * self.num_facts
        heap: list[tuple[float, int]] = []
        vals = state.values

        for aid in self._mutable_ids:
            v = vals[aid]
            if v is TruthVal.TRUE:
                fi = (aid << 1) | 1
                fact_cost[fi] = 0
                heapq.heappush(heap, (0, fi))
            elif v is TruthVal.FALSE:
                fi = aid << 1
                fact_cost[fi] = 0
                heapq.heappush(heap, (0, fi))

        unsat = list(self._init_unsat)
        pre_cost = [0] * self._num_ops
        op_costs = self._op_costs
        op_is_oracle = self._op_is_oracle
        op_eff_facts = self._op_eff_facts
        op_obs_atoms = self._op_obs_atoms

        def _trigger(op_idx: int, base_cost: int | float) -> None:
            total_c = base_cost + op_costs[op_idx]
            if op_is_oracle[op_idx]:
                for aid in op_obs_atoms[op_idx]:
                    if vals[aid] is TruthVal.UNKNOWN:
                        f0 = aid << 1
                        f1 = f0 | 1
                        if total_c < fact_cost[f0]:
                            fact_cost[f0] = total_c
                            heapq.heappush(heap, (total_c, f0))
                        if total_c < fact_cost[f1]:
                            fact_cost[f1] = total_c
                            heapq.heappush(heap, (total_c, f1))
            else:
                for ef in op_eff_facts[op_idx]:
                    if total_c < fact_cost[ef]:
                        fact_cost[ef] = total_c
                        heapq.heappush(heap, (total_c, ef))

        for op_idx in self._zero_pre_ops:
            _trigger(op_idx, 0)

        remaining_goals = num_goals
        is_goal = self._is_goal
        fact_to_ops = self._fact_to_ops
        is_max = self.mode == "max"

        while heap:
            c, f = heapq.heappop(heap)
            if closed[f]:
                continue
            closed[f] = True
            if is_goal[f]:
                remaining_goals -= 1
                if remaining_goals == 0:
                    break
            for op_idx in fact_to_ops[f]:
                u = unsat[op_idx] - 1
                unsat[op_idx] = u
                if is_max:
                    if c > pre_cost[op_idx]:
                        pre_cost[op_idx] = c
                else:
                    pre_cost[op_idx] += c
                if u == 0:
                    _trigger(op_idx, pre_cost[op_idx])

        if remaining_goals > 0:
            return inf

        if is_max:
            best = 0
            for gf in self._goal_facts:
                gc = fact_cost[gf]
                if gc > best:
                    best = gc
            return best

        total = 0
        for gf in self._goal_facts:
            total += fact_cost[gf]
        return total


class HMaxHeuristic(EpistemicDeleteRelaxation):
    """Admissible epistemic delete-relaxation max heuristic (h_max)."""

    def __init__(self, gp: GroundProblem, ref_state: EpistemicState | None = None) -> None:
        super().__init__(gp, mode="max", ref_state=ref_state)


class HAddHeuristic(EpistemicDeleteRelaxation):
    """Informative epistemic delete-relaxation additive heuristic (h_add)."""

    def __init__(self, gp: GroundProblem, ref_state: EpistemicState | None = None) -> None:
        super().__init__(gp, mode="add", ref_state=ref_state)


def h_max(gp: GroundProblem, state: EpistemicState) -> float:
    """Compute admissible epistemic h_max for `state`."""
    return HMaxHeuristic(gp, ref_state=state).evaluate(state)


def h_add(gp: GroundProblem, state: EpistemicState) -> float:
    """Compute epistemic h_add for `state`."""
    return HAddHeuristic(gp, ref_state=state).evaluate(state)
