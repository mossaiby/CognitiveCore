"""Clean decoy-free offline TRAIN / VAL dataset generator for `EpistemicCoreNet`.

Strictly operates ONLY on `Split.TRAIN` and `Split.VAL` (never touches `Split.TEST`).
Generates:
1. Decoy-free optimal epistemic trajectories via `HindsightEpistemicTeacher` (strictly
   obeying all epistemic preconditions and kernel legality, never cheating past required
   oracles, while using HiddenWorld outcomes offline to avoid decoy oracle pollution).
2. Exact minimax `ContingentPolicySolver` policy-tree transitions on `difficulty=1..2`.
3. Dead-end and provably unsolvable negative examples (`solvable=0`) strictly from states
   that are epistemically unsolvable from `(gp, state)` alone (zero Bayes label noise).
"""

from __future__ import annotations

import heapq
import math
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from formal_core.generator import BenchmarkGenerator, GeneratedInstance, Split, UnsolvableMode
from formal_core.heuristics import HMaxHeuristic
from formal_core.kernel import (
    ContingentPolicyNode,
    EpistemicState,
    GroundProblem,
    HiddenWorld,
    PlanStep,
    PolicyActionNode,
    PolicyGoalNode,
    PolicyOracleNode,
    StepKind,
    apply_world_action,
    ground_problem,
    is_applicable,
    is_goal_satisfied,
    query_oracle,
    transition,
)
from formal_core.solvers import (
    BasePlanner,
    ContingentPolicySolver,
    EpistemicAStar,
    PlannerResult,
    SolverBudget,
    SolverStatus,
)
from formal_core.types import Atom, AtomId, GroundLiteral, TruthVal
from neural_core.graph import EpistemicGraphSample, ProblemGraphTemplate
from neural_core.model import COST_SCALE


def _bit_masks(state: EpistemicState) -> tuple[int, int]:
    t_m = 0
    f_m = 0
    for aid, v in enumerate(state.values):
        if v is TruthVal.TRUE:
            t_m |= 1 << aid
        elif v is TruthVal.FALSE:
            f_m |= 1 << aid
    return t_m, f_m


class _TeacherOpIndex:
    """Bitmask operator lookup for fast offline hindsight teacher search."""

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
        act_specs: list[tuple[int, int, int, int, int]] = []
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
            spec_idx = len(act_specs)
            act_specs.append((act_id, req_t, req_f, add_m, del_m))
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
        self.pos_anchor_acts = tuple(tuple(x) for x in pos_anchor_acts)
        self.fallback_acts = tuple(fallback_acts)
        self.pos_anchor_orcs = tuple(tuple(x) for x in pos_anchor_orcs)
        self.fallback_orcs = tuple(fallback_orcs)

    def matching_actions(self, t_mask: int, f_mask: int) -> list[int]:
        specs = self.act_specs
        out = [
            sidx
            for sidx in self.fallback_acts
            if (t_mask & specs[sidx][1]) == specs[sidx][1]
            and (f_mask & specs[sidx][2]) == specs[sidx][2]
        ]
        tm = t_mask
        pos = self.pos_anchor_acts
        while tm:
            lsb = tm & -tm
            aid = lsb.bit_length() - 1
            for sidx in pos[aid]:
                if (t_mask & specs[sidx][1]) == specs[sidx][1] and (f_mask & specs[sidx][2]) == specs[sidx][2]:
                    out.append(sidx)
            tm ^= lsb
        out.sort()
        return out

    def matching_oracles(self, t_mask: int, f_mask: int) -> list[int]:
        if not self.orc_specs:
            return []
        ospecs = self.orc_specs
        out = [
            sidx
            for sidx in self.fallback_orcs
            if (t_mask & ospecs[sidx][1]) == ospecs[sidx][1]
            and (f_mask & ospecs[sidx][2]) == ospecs[sidx][2]
        ]
        tm = t_mask
        pos = self.pos_anchor_orcs
        while tm:
            lsb = tm & -tm
            aid = lsb.bit_length() - 1
            for sidx in pos[aid]:
                if (t_mask & ospecs[sidx][1]) == ospecs[sidx][1] and (f_mask & ospecs[sidx][2]) == ospecs[sidx][2]:
                    out.append(sidx)
            tm ^= lsb
        out.sort()
        return out


@dataclass(frozen=True)
class TransitionRecord:
    """Single labeled training transition stored cleanly as CPU tensors."""

    sample: EpistemicGraphSample
    target_op_idx: int  # -1 if solvable == 0
    value_target: float  # normalized remaining cost (0.0 if solvable == 0)
    solvable: float  # 1.0 or 0.0
    tier: int
    difficulty: int
    split: str


class _WorldConstrainedHMax:
    """Admissible offline h_max heuristic where unknown static oracle atoms use `world[aid]`.

    Strictly preserves all epistemic preconditions (atoms unknown in `state` still start at
    `inf` and can only be learned via an applicable oracle), while immediately ruling out
    decoy branches whose world outcome contradicts a needed literal.
    """

    def __init__(self, gp: GroundProblem, world: HiddenWorld, mode: str = "max") -> None:
        self.mode = mode
        self.num_atoms = gp.num_atoms
        self.num_facts = 2 * gp.num_atoms
        ref = gp.initial_state
        ref_vals = ref.values

        action_modified = [False] * self.num_atoms
        for act in gp.actions:
            for eff in act.effects:
                action_modified[eff.atom_id] = True

        mutable = list(action_modified)
        for orc in gp.oracles:
            for aid in orc.observed_atom_ids:
                if ref_vals[aid] is TruthVal.UNKNOWN:
                    mutable[aid] = True

        self._mutable_ids = tuple(aid for aid, m in enumerate(mutable) if m)
        self._action_modified = tuple(action_modified)

        goal_facts: list[int] = []
        goal_seen: set[int] = set()
        static_fail = False
        for gl in gp.goal:
            if not mutable[gl.atom_id]:
                if ref_vals[gl.atom_id] is not gl.value:
                    static_fail = True
                continue
            fi = (int(gl.atom_id) << 1) | (1 if gl.value is TruthVal.TRUE else 0)
            if fi not in goal_seen:
                goal_seen.add(fi)
                goal_facts.append(fi)
        self._static_fail = static_fail
        self._goal_facts = tuple(goal_facts)
        self._is_goal = [False] * self.num_facts
        for fi in self._goal_facts:
            self._is_goal[fi] = True

        op_costs: list[int] = []
        op_is_oracle: list[bool] = []
        op_eff_facts: list[tuple[int, ...]] = []
        op_obs_atoms: list[tuple[AtomId, ...]] = []
        init_unsat: list[int] = []
        zero_pre_ops: list[int] = []
        fact_to_ops: list[list[int]] = [[] for _ in range(self.num_facts)]

        def _filter_pre(pre: tuple[GroundLiteral, ...]) -> list[int] | None:
            seen: set[int] = set()
            dyn: list[int] = []
            for lit in pre:
                if not mutable[lit.atom_id]:
                    if ref_vals[lit.atom_id] is not lit.value:
                        return None
                    continue
                fi = (int(lit.atom_id) << 1) | (1 if lit.value is TruthVal.TRUE else 0)
                if fi not in seen:
                    seen.add(fi)
                    dyn.append(fi)
            return dyn

        for act in gp.actions:
            dyn_pre = _filter_pre(act.preconditions)
            if dyn_pre is None:
                continue
            op_idx = len(op_costs)
            op_costs.append(act.cost)
            op_is_oracle.append(False)
            op_eff_facts.append(
                tuple((int(eff.atom_id) << 1) | (1 if eff.value is TruthVal.TRUE else 0) for eff in act.effects)
            )
            op_obs_atoms.append(())
            for fi in dyn_pre:
                fact_to_ops[fi].append(op_idx)
            init_unsat.append(len(dyn_pre))
            if not dyn_pre:
                zero_pre_ops.append(op_idx)

        for orc in gp.oracles:
            dyn_pre = _filter_pre(orc.preconditions)
            if dyn_pre is None:
                continue
            obs_unk = tuple(aid for aid in orc.observed_atom_ids if ref_vals[aid] is TruthVal.UNKNOWN)
            if not obs_unk:
                continue
            op_idx = len(op_costs)
            op_costs.append(orc.cost)
            op_is_oracle.append(True)
            op_eff_facts.append(())
            op_obs_atoms.append(obs_unk)
            for fi in dyn_pre:
                fact_to_ops[fi].append(op_idx)
            init_unsat.append(len(dyn_pre))
            if not dyn_pre:
                zero_pre_ops.append(op_idx)

        self._num_ops = len(op_costs)
        self._op_costs = tuple(op_costs)
        self._op_is_oracle = tuple(op_is_oracle)
        self._op_eff_facts = tuple(op_eff_facts)
        self._op_obs_atoms = tuple(op_obs_atoms)
        self._init_unsat = tuple(init_unsat)
        self._zero_pre_ops = tuple(zero_pre_ops)
        self._fact_to_ops = tuple(tuple(lst) for lst in fact_to_ops)
        self._world = world

    def evaluate(self, state: EpistemicState, curr_world: HiddenWorld) -> float:
        if self._static_fail:
            return math.inf
        num_goals = len(self._goal_facts)
        if num_goals == 0:
            return 0.0

        inf = math.inf
        fact_cost: list[float] = [inf] * self.num_facts
        closed = [False] * self.num_facts
        heap: list[tuple[float, int]] = []
        vals = state.values
        w_vals = curr_world.values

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
        pre_cost = [0.0] * self._num_ops
        op_costs = self._op_costs
        op_is_oracle = self._op_is_oracle
        op_eff_facts = self._op_eff_facts
        op_obs_atoms = self._op_obs_atoms
        action_modified = self._action_modified

        def _trigger(op_idx: int, base_cost: float) -> None:
            total_c = base_cost + op_costs[op_idx]
            if op_is_oracle[op_idx]:
                for aid in op_obs_atoms[op_idx]:
                    if vals[aid] is TruthVal.UNKNOWN:
                        if action_modified[aid]:
                            f0 = aid << 1
                            f1 = f0 | 1
                            if total_c < fact_cost[f0]:
                                fact_cost[f0] = total_c
                                heapq.heappush(heap, (total_c, f0))
                            if total_c < fact_cost[f1]:
                                fact_cost[f1] = total_c
                                heapq.heappush(heap, (total_c, f1))
                        else:
                            wv = w_vals[aid]
                            fi = (aid << 1) | (1 if wv is TruthVal.TRUE else 0)
                            if total_c < fact_cost[fi]:
                                fact_cost[fi] = total_c
                                heapq.heappush(heap, (total_c, fi))
            else:
                for ef in op_eff_facts[op_idx]:
                    if total_c < fact_cost[ef]:
                        fact_cost[ef] = total_c
                        heapq.heappush(heap, (total_c, ef))

        for op_idx in self._zero_pre_ops:
            _trigger(op_idx, 0.0)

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
            best = 0.0
            for gf in self._goal_facts:
                gc = fact_cost[gf]
                if gc > best:
                    best = gc
            return best
        return float(sum(fact_cost[gf] for gf in self._goal_facts))


class HindsightEpistemicTeacher:
    """Offline optimal epistemic planner for TRAIN/VAL trace synthesis (NEVER used on TEST).

    Runs A*(world-constrained h_max) using fast bitmask indexing where every action obeys
    three-valued epistemic preconditions and every oracle must be legally queried before
    unknown preconditions become available, while oracle invocations resolve to `hidden_world`.
    """

    def solve_trace(
        self,
        gp: GroundProblem,
        hidden_world: HiddenWorld,
        budget: SolverBudget | None = None,
        weight: float = 1.0,
        heur_mode: str = "max",
    ) -> tuple[SolverStatus, tuple[tuple[EpistemicState, HiddenWorld, int, int], ...], int]:
        """Return `(status, steps_with_op_idx_and_step_cost, nodes_expanded)`."""
        b = budget or SolverBudget(max_nodes=25_000, max_time_sec=5.0)
        t0 = time.perf_counter()
        start = gp.initial_state
        if is_goal_satisfied(start, gp.goal):
            return SolverStatus.SOLVED, (), 0

        heur = _WorldConstrainedHMax(gp, hidden_world, mode=heur_mode)
        h0 = heur.evaluate(start, hidden_world)
        if math.isinf(h0):
            return SolverStatus.UNSOLVABLE, (), 0

        op_index = _TeacherOpIndex(gp, start)
        start_tm, start_fm = _bit_masks(start)
        num_actions = len(gp.actions)

        # (state, world, parent_idx, op_idx, g_cost, step_cost, t_mask, f_mask)
        nodes: list[tuple[EpistemicState, HiddenWorld, int | None, int, int, int, int, int]] = [
            (start, hidden_world, None, -1, 0, 0, start_tm, start_fm)
        ]
        heap: list[tuple[float, float, int, int]] = [(weight * h0, h0, 0, 0)]
        best_g: dict[tuple[EpistemicState, HiddenWorld], int] = {(start, hidden_world): 0}
        counter = 1
        expanded = 0

        while heap:
            if expanded >= b.max_nodes:
                return SolverStatus.BUDGET_EXCEEDED, (), expanded
            if (time.perf_counter() - t0) >= b.max_time_sec:
                return SolverStatus.TIMEOUT, (), expanded

            _, _, _, idx = heapq.heappop(heap)
            state, world, _, _, g_cost, _, tm, fm = nodes[idx]
            if g_cost > best_g.get((state, world), math.inf):
                continue
            expanded += 1

            if is_goal_satisfied(state, gp.goal):
                chain: list[tuple[EpistemicState, HiddenWorld, int, int]] = []
                cur: int | None = idx
                while cur is not None:
                    st, wd, par, op_i, _, sc, _, _ = nodes[cur]
                    if par is not None and op_i >= 0:
                        pst, pwd, _, _, _, _, _, _ = nodes[par]
                        chain.append((pst, pwd, op_i, sc))
                    cur = par
                chain.reverse()
                return SolverStatus.SOLVED, tuple(chain), expanded

            vals = state.values
            w_vals = world.values

            # 1. Applicable Actions (bitmask-indexed)
            for sidx in op_index.matching_actions(tm, fm):
                act_id, _, _, add_m, del_m = op_index.act_specs[sidx]
                act = gp.actions[act_id]
                nt = (tm | add_m) & ~del_m
                nf = (fm | del_m) & ~add_m
                if nt == tm and nf == fm:
                    ns = state
                else:
                    buf = list(vals)
                    for eff in act.effects:
                        buf[eff.atom_id] = eff.value
                    ns = EpistemicState(tuple(buf))
                nw = apply_world_action(world, act)
                if ns == state and nw == world:
                    continue
                new_g = g_cost + act.cost
                key = (ns, nw)
                if new_g >= best_g.get(key, math.inf):
                    continue
                h_n = heur.evaluate(ns, nw)
                if math.isinf(h_n):
                    continue
                best_g[key] = new_g
                child_idx = len(nodes)
                nodes.append((ns, nw, idx, act_id, new_g, act.cost, nt, nf))
                heapq.heappush(heap, (new_g + weight * h_n, h_n, counter, child_idx))
                counter += 1

            # 2. Applicable Oracles resolving deterministically to `world`
            for sidx in op_index.matching_oracles(tm, fm):
                orc_id = op_index.orc_specs[sidx][0]
                orc = gp.oracles[orc_id]
                has_unk = False
                nt = tm
                nf = fm
                buf = list(vals)
                for aid in orc.observed_atom_ids:
                    if vals[aid] is TruthVal.UNKNOWN:
                        has_unk = True
                        wv = w_vals[aid]
                        buf[aid] = wv
                        bit = 1 << aid
                        if wv is TruthVal.TRUE:
                            nt |= bit
                        else:
                            nf |= bit
                if not has_unk:
                    continue
                ns = EpistemicState(tuple(buf))
                new_g = g_cost + orc.cost
                key = (ns, world)
                if new_g >= best_g.get(key, math.inf):
                    continue
                h_n = heur.evaluate(ns, world)
                if math.isinf(h_n):
                    continue
                best_g[key] = new_g
                child_idx = len(nodes)
                nodes.append((ns, world, idx, num_actions + orc_id, new_g, orc.cost, nt, nf))
                heapq.heappush(heap, (new_g + weight * h_n, h_n, counter, child_idx))
                counter += 1

        return SolverStatus.UNSOLVABLE, (), expanded


def _extract_policy_tree_transitions(
    gp: GroundProblem,
    node: ContingentPolicyNode,
    state: EpistemicState,
) -> tuple[int, list[tuple[EpistemicState, int, int]]]:
    """Return `(worst_case_rem_cost, [(state, op_idx, rem_cost), ...])` for policy tree."""
    if isinstance(node, PolicyGoalNode):
        return 0, []
    if isinstance(node, PolicyActionNode):
        act_id = int(gp.action_to_id[(node.schema_name, node.args)])
        act = gp.actions[act_id]
        next_s = transition(state, act)
        child_cost, child_rows = _extract_policy_tree_transitions(gp, node.child, next_s)
        rem_cost = act.cost + child_cost
        rows = [(state, act_id, rem_cost)]
        rows.extend(child_rows)
        return rem_cost, rows
    # PolicyOracleNode
    orc_id = int(gp.oracle_to_id[(node.schema_name, node.args)])
    orc = gp.oracles[orc_id]
    op_idx = len(gp.actions) + orc_id
    all_branch_rows: list[tuple[EpistemicState, int, int]] = []
    worst_branch = 0
    for obs_pairs, br_child in node.branches:
        obs_map = {gp.atom_to_id[atom]: val for atom, val in obs_pairs}
        next_s = query_oracle(state, orc, obs_map)
        br_cost, br_rows = _extract_policy_tree_transitions(gp, br_child, next_s)
        if br_cost > worst_branch:
            worst_branch = br_cost
        all_branch_rows.extend(br_rows)
    rem_cost = orc.cost + worst_branch
    rows = [(state, op_idx, rem_cost)]
    rows.extend(all_branch_rows)
    return rem_cost, rows


def _is_epistemically_unsolvable(gp: GroundProblem, state: EpistemicState) -> bool:
    """Certify mathematically that NO consistent world completion from `state` can reach goal."""
    res = EpistemicAStar(heuristic_mode="max").plan(
        gp,
        start_state=state,
        budget=SolverBudget(max_nodes=800, max_time_sec=0.5),
    )
    return res.status is SolverStatus.UNSOLVABLE


def _mine_unsolvable_states(
    gp: GroundProblem,
    hidden_world: HiddenWorld,
    unsolvable_mode: UnsolvableMode | None,
    rng: random.Random,
    max_samples: int = 8,
) -> list[EpistemicState]:
    """Collect provably epistemically unsolvable states from an UNSOLVABLE instance.

    For DEAD_END_OUTCOME, first follows oracle observation(s) under `hidden_world` so we ONLY
    label states as `solvable=0` once the revealed epistemic state is genuinely impossible
    (preventing noisy contradictions on pre-oracle states that look solvable).
    """
    hmax = HMaxHeuristic(gp, ref_state=gp.initial_state)
    collected: list[EpistemicState] = []
    seen_out: set[EpistemicState] = set()
    deep_probes = 0

    def _maybe_add(st: EpistemicState, allow_deep: bool = True) -> None:
        nonlocal deep_probes
        if st in seen_out or len(collected) >= max_samples:
            return
        if math.isinf(hmax.evaluate(st)):
            seen_out.add(st)
            collected.append(st)
            return
        if allow_deep and deep_probes < 4:
            deep_probes += 1
            res = EpistemicAStar(heuristic_mode="max").plan(
                gp,
                start_state=st,
                budget=SolverBudget(max_nodes=250, max_time_sec=0.06),
            )
            if res.status is SolverStatus.UNSOLVABLE:
                seen_out.add(st)
                collected.append(st)

    if unsolvable_mode is not UnsolvableMode.DEAD_END_OUTCOME:
        _maybe_add(gp.initial_state, allow_deep=True)

    # Explore reachable states under hidden_world (oracles first so DEAD_END_OUTCOME reveals immediately)
    queue: deque[tuple[EpistemicState, HiddenWorld]] = deque([(gp.initial_state, hidden_world)])
    visited: set[tuple[EpistemicState, HiddenWorld]] = {(gp.initial_state, hidden_world)}
    expansions = 0
    while queue and expansions < 40 and len(collected) < max_samples:
        st, wd = queue.popleft()
        expansions += 1
        oracle_nexts: list[tuple[EpistemicState, HiddenWorld]] = []
        action_nexts: list[tuple[EpistemicState, HiddenWorld]] = []
        vals = st.values
        for orc in gp.oracles:
            if is_applicable(st, orc) and any(
                vals[aid] is TruthVal.UNKNOWN for aid in orc.observed_atom_ids
            ):
                oracle_nexts.append((query_oracle(st, orc, wd), wd))
        for act in gp.actions:
            if is_applicable(st, act):
                action_nexts.append((transition(st, act), apply_world_action(wd, act)))
        rng.shuffle(oracle_nexts)
        rng.shuffle(action_nexts)
        for ns, nw in [*oracle_nexts, *action_nexts]:
            if (ns, nw) in visited:
                continue
            visited.add((ns, nw))
            _maybe_add(ns, allow_deep=(unsolvable_mode is not UnsolvableMode.DEAD_END_OUTCOME or expansions <= 4))
            queue.append((ns, nw))
            if len(collected) >= max_samples:
                break
    return collected


def build_clean_transition_dataset(
    *,
    split: Split,
    seed: int,
    difficulties: tuple[int, ...],
    tier1_per_diff: int,
    tier2_solv_per_diff: int,
    tier2_unsolv_per_diff: int,
    include_contingent_policy: bool = True,
    max_negatives_per_trace: int = 4,
) -> tuple[list[TransitionRecord], dict[str, Any]]:
    """Generate clean decoy-free transitions strictly for `Split.TRAIN` or `Split.VAL`."""
    if split is Split.TEST:
        raise ValueError("Refusing to generate training/validation dataset from Split.TEST!")

    gen = BenchmarkGenerator()
    teacher = HindsightEpistemicTeacher()
    policy_solver = ContingentPolicySolver()
    rng = random.Random(seed)

    records: list[TransitionRecord] = []
    seen_per_instance: set[tuple[int, EpistemicState, float]] = set()
    stats: dict[str, Any] = {
        "split": split.value,
        "seed": seed,
        "difficulties": list(difficulties),
        "instances_total": 0,
        "instances_solved_by_teacher": 0,
        "contingent_policies_added": 0,
        "positives": 0,
        "negatives_dead_end": 0,
        "negatives_unsolvable": 0,
    }

    inst_counter = 0
    for d_idx, diff in enumerate(difficulties):
        raw_ds = gen.generate_dataset(
            seed=seed + d_idx * 1000,
            split=split,
            num_tier1=tier1_per_diff,
            num_tier2_solvable=tier2_solv_per_diff,
            num_tier2_unsolvable=tier2_unsolv_per_diff,
            difficulty=diff,
        )
        for inst in raw_ds:
            inst_counter += 1
            stats["instances_total"] += 1
            gp = ground_problem(inst.problem)
            tmpl = ProblemGraphTemplate(gp)
            norm_denom = tmpl.max_op_cost * COST_SCALE

            if not inst.solvable:
                neg_states = _mine_unsolvable_states(
                    gp, inst.hidden_world, inst.unsolvable_mode, rng, max_samples=6
                )
                for nst in neg_states:
                    key = (inst_counter, nst, 0.0)
                    if key in seen_per_instance:
                        continue
                    seen_per_instance.add(key)
                    records.append(
                        TransitionRecord(
                            sample=tmpl.encode_state(nst),
                            target_op_idx=-1,
                            value_target=0.0,
                            solvable=0.0,
                            tier=inst.tier,
                            difficulty=diff,
                            split=split.value,
                        )
                    )
                    stats["negatives_unsolvable"] += 1
                continue

            # Optional exact contingent policy tree on fast difficulty<=1 Tier-2 tasks
            added_from_policy = False
            if (
                include_contingent_policy
                and inst.tier == 2
                and diff <= 1
                and gp.initial_state.unknown_count() <= 3
            ):
                c_res = policy_solver.synthesize(
                    gp,
                    start_state=gp.initial_state,
                    budget=SolverBudget(max_nodes=3_000, max_time_sec=0.25),
                    seed=seed + inst_counter,
                )
                if c_res.status is SolverStatus.SOLVED and c_res.policy is not None:
                    _, tree_rows = _extract_policy_tree_transitions(
                        gp, c_res.policy, gp.initial_state
                    )
                    for st, op_idx, rem_cost in tree_rows:
                        key = (inst_counter, st, 1.0)
                        if key in seen_per_instance:
                            continue
                        seen_per_instance.add(key)
                        records.append(
                            TransitionRecord(
                                sample=tmpl.encode_state(st),
                                target_op_idx=op_idx,
                                value_target=float(rem_cost) / norm_denom,
                                solvable=1.0,
                                tier=inst.tier,
                                difficulty=diff,
                                split=split.value,
                            )
                        )
                        stats["positives"] += 1
                    stats["contingent_policies_added"] += 1
                    added_from_policy = True

            # Stage 1: Fast world-constrained add search (still 100% epistemically legal);
            # verify decoy-free oracle count, else Stage 2 exact admissible w=1.0 world-constrained h_max.
            status, chain, _ = teacher.solve_trace(
                gp,
                inst.hidden_world,
                budget=SolverBudget(max_nodes=2_500, max_time_sec=0.75),
                weight=1.0,
                heur_mode="add",
            )
            if status is SolverStatus.SOLVED and inst.tier == 2 and inst.min_oracles is not None:
                orc_used = sum(1 for _, _, oi, _ in chain if oi >= len(gp.actions))
                if orc_used > inst.min_oracles:
                    status = SolverStatus.BUDGET_EXCEEDED
            if status is not SolverStatus.SOLVED:
                status, chain, _ = teacher.solve_trace(
                    gp,
                    inst.hidden_world,
                    budget=SolverBudget(max_nodes=18_000, max_time_sec=8.0),
                    weight=1.0,
                    heur_mode="max",
                )
            if status is not SolverStatus.SOLVED or not chain:
                continue

            stats["instances_solved_by_teacher"] += 1
            total_trace_cost = sum(sc for _, _, _, sc in chain)
            cum_cost = 0
            hmax = HMaxHeuristic(gp, ref_state=gp.initial_state)

            neg_added = 0
            deep_probes = 0
            for st_before, wd_before, op_idx, sc in chain:
                rem_cost = total_trace_cost - cum_cost
                cum_cost += sc
                if not added_from_policy:
                    key = (inst_counter, st_before, 1.0)
                    if key not in seen_per_instance:
                        seen_per_instance.add(key)
                        records.append(
                            TransitionRecord(
                                sample=tmpl.encode_state(st_before),
                                target_op_idx=op_idx,
                                value_target=float(rem_cost) / norm_denom,
                                solvable=1.0,
                                tier=inst.tier,
                                difficulty=diff,
                                split=split.value,
                            )
                        )
                        stats["positives"] += 1

                # Mine 1-step off-policy irreversible dead-end negatives cleanly
                if neg_added < max_negatives_per_trace:
                    alt_actions = [
                        (aid, act)
                        for aid, act in enumerate(gp.actions)
                        if aid != op_idx and is_applicable(st_before, act)
                    ]
                    rng.shuffle(alt_actions)
                    for _, alt_act in alt_actions[:4]:
                        ns = transition(st_before, alt_act)
                        if ns == st_before:
                            continue
                        nkey = (inst_counter, ns, 0.0)
                        if nkey in seen_per_instance or (inst_counter, ns, 1.0) in seen_per_instance:
                            continue
                        is_dead = math.isinf(hmax.evaluate(ns))
                        if not is_dead and deep_probes < 6:
                            # Deeper dead-end check (e.g., irreversible resource burn / lock)
                            deep_probes += 1
                            probe = EpistemicAStar(heuristic_mode="max").plan(
                                gp,
                                start_state=ns,
                                budget=SolverBudget(max_nodes=400, max_time_sec=0.15),
                            )
                            is_dead = probe.status is SolverStatus.UNSOLVABLE
                        if is_dead:
                            seen_per_instance.add(nkey)
                            records.append(
                                TransitionRecord(
                                    sample=tmpl.encode_state(ns),
                                    target_op_idx=-1,
                                    value_target=0.0,
                                    solvable=0.0,
                                    tier=inst.tier,
                                    difficulty=diff,
                                    split=split.value,
                                )
                            )
                            stats["negatives_dead_end"] += 1
                            neg_added += 1
                            if neg_added >= max_negatives_per_trace:
                                break

    stats["total_transitions"] = len(records)
    return records, stats


def save_transition_dataset(
    path: str | Path,
    records: list[TransitionRecord],
    stats: dict[str, Any],
) -> None:
    """Serialize list of TransitionRecords and metadata cleanly via `torch.save`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stats": stats,
        "records": [
            {
                "atom_x": r.sample.atom_x,
                "op_x": r.sample.op_x,
                "edge_atom_idx": r.sample.edge_atom_idx,
                "edge_op_idx": r.sample.edge_op_idx,
                "applicable_mask": r.sample.applicable_mask,
                "max_op_cost": r.sample.max_op_cost,
                "target_op_idx": r.target_op_idx,
                "value_target": r.value_target,
                "solvable": r.solvable,
                "tier": r.tier,
                "difficulty": r.difficulty,
                "split": r.split,
            }
            for r in records
        ],
    }
    torch.save(payload, out)


def load_transition_dataset(path: str | Path) -> tuple[list[TransitionRecord], dict[str, Any]]:
    """Load cached dataset generated by `save_transition_dataset`."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    records = [
        TransitionRecord(
            sample=EpistemicGraphSample(
                atom_x=item["atom_x"],
                op_x=item["op_x"],
                edge_atom_idx=item["edge_atom_idx"],
                edge_op_idx=item["edge_op_idx"],
                applicable_mask=item["applicable_mask"],
                max_op_cost=float(item["max_op_cost"]),
            ),
            target_op_idx=int(item["target_op_idx"]),
            value_target=float(item["value_target"]),
            solvable=float(item["solvable"]),
            tier=int(item["tier"]),
            difficulty=int(item["difficulty"]),
            split=str(item["split"]),
        )
        for item in payload["records"]
    ]
    return records, dict(payload["stats"])
