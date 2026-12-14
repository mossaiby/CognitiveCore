"""Tests for the compiled Fast Downward K0 baseline (benchmarks/fd_k0_baseline.py)."""

from __future__ import annotations

import re
import tempfile
from functools import lru_cache
from pathlib import Path

import pytest

from benchmarks.fd_k0_baseline import (
    FastDownwardK0Planner,
    compile_k0,
    find_fast_downward,
    run_fast_downward,
)
from formal_core.alien_domains import generate_alien_suite
from formal_core.certificates import verify_certificate
from formal_core.generator import BenchmarkGenerator, Split
from formal_core.kernel import (
    EpistemicState,
    StepKind,
    ground_problem,
    is_goal_satisfied,
    query_oracle,
    transition,
)
from formal_core.solvers import (
    ContingentClosedLoopRunner,
    EpistemicAStar,
    SolverBudget,
    SolverStatus,
)
from formal_core.types import TruthVal
from formal_core.verifier import verify_closed_loop_trace

FD = find_fast_downward()
pytestmark = pytest.mark.skipif(FD is None, reason="Fast Downward (up-fast-downward) not installed")


@lru_cache(maxsize=None)
def _test_insts():
    gen = BenchmarkGenerator()
    return gen.generate_dataset(
        seed=42, split=Split.TEST, num_tier1=1, num_tier2_solvable=2, num_tier2_unsolvable=3, difficulty=3
    )


@lru_cache(maxsize=None)
def _alien():
    return generate_alien_suite(seed=700)


def _cases():
    t = _test_insts()
    a = _alien()
    return {
        "test_t1": t[0],
        "test_t2s": t[1],
        "test_t2u": t[3],
        "alien_t1": a[0],
        "alien_t2s": a[2],
        "alien_t2s_small": a[27],  # small enough for EpistemicAStar to prove optimality
        "alien_t2u": next(i for i in a if not i.solvable),
    }


def _decode_init(problem_pddl: str, comp, gp) -> EpistemicState:
    """Read the K0 initial state back from the PDDL text."""
    init = problem_pddl.split("(:init", 1)[1].split("(:goal", 1)[0]
    pred_by_id = {f"p{i}": p.name for i, p in enumerate(gp.domain.predicates)}
    vals = [TruthVal.UNKNOWN] * gp.num_atoms
    for prefix, pid, args in re.findall(r"\((kp|kn)_(p\d+)((?: [co]\d+)*)\)", init):
        from formal_core.types import Atom

        atom = Atom(pred_by_id[pid], tuple(comp.object_names[a] for a in args.split()))
        vals[gp.atom_id(atom)] = TruthVal.TRUE if prefix == "kp" else TruthVal.FALSE
    return EpistemicState(tuple(vals))


@pytest.mark.parametrize("key", ["test_t2s", "test_t2u", "alien_t2s", "alien_t2u"])
def test_k0_state_encoding_round_trip(key):
    inst = _cases()[key]
    gp = ground_problem(inst.problem)
    for state in (gp.initial_state, gp.initial_state.with_updates([(0, TruthVal.TRUE)])):
        comp = compile_k0(inst.problem, state, gp)
        assert _decode_init(comp.problem_pddl, comp, gp) == state


@pytest.mark.parametrize("key", ["test_t1", "test_t2s", "test_t2u", "alien_t1", "alien_t2s_small"])
def test_k0_optimal_cost_matches_epistemic_astar_and_plan_replays(key):
    """FD A*(blind) on the K0 PDDL and formal_core's EpistemicAStar agree on the optimal
    optimistic cost, and FD's plan replays through the formal_core kernel to the goal."""
    inst = _cases()[key]
    gp = ground_problem(inst.problem)
    ref = EpistemicAStar("max").plan(gp, budget=SolverBudget(max_nodes=300_000, max_time_sec=30.0))
    assert ref.status is SolverStatus.SOLVED
    fd = FastDownwardK0Planner("astar-blind")
    try:
        res = fd.plan(gp, budget=SolverBudget(max_time_sec=60.0))
    finally:
        fd.close()
    assert res.status is SolverStatus.SOLVED
    assert res.total_cost == ref.total_cost
    state = gp.initial_state
    for step in res.plan:
        if step.kind is StepKind.ACTION:
            state = transition(state, gp.get_action(step.schema_name, step.args))
        else:
            orc = gp.get_oracle(step.schema_name, step.args)
            obs = {gp.atom_id(a): v for a, v in step.expected_observations}
            assert any(state.values[aid] is TruthVal.UNKNOWN for aid in orc.observed_atom_ids)
            state = query_oracle(state, orc, obs)
    assert is_goal_satisfied(state, gp.goal)


@pytest.mark.parametrize("config", ["lama-first", "gbfs-ff"])
@pytest.mark.parametrize("key", ["test_t2s", "alien_t2s"])
def test_fd_k0_closed_loop_replanning_solves_tier2(config, key):
    inst = _cases()[key]
    fd = FastDownwardK0Planner(config)
    try:
        res = ContingentClosedLoopRunner().run(
            inst.problem, inst.hidden_world, fd, budget=SolverBudget(max_time_sec=30.0)
        )
    finally:
        fd.close()
    assert res.status is SolverStatus.SOLVED
    assert res.oracle_steps >= 1 and res.replans >= 1
    assert len(fd.call_log) == res.replans
    vr = verify_closed_loop_trace(inst.problem, res.trace, hidden_world=inst.hidden_world)
    assert vr.valid, vr.errors


@pytest.mark.parametrize("key", ["test_t2u", "alien_t2u"])
def test_fd_k0_unsolvable_emits_verified_certificate(key):
    inst = _cases()[key]
    gp = ground_problem(inst.problem)
    fd = FastDownwardK0Planner("lama-first")
    try:
        res = ContingentClosedLoopRunner().run(
            inst.problem, inst.hidden_world, fd, budget=SolverBudget(max_time_sec=30.0),
            certify_unsolvable=True,
        )
    finally:
        fd.close()
    assert res.status is SolverStatus.UNSOLVABLE
    assert fd.call_log[-1].exit_code in (10, 11)
    assert res.certificate is not None
    check = verify_certificate(res.certificate, gp, root_state=res.trace.final_state)
    assert check.valid, check.errors
    vr = verify_closed_loop_trace(
        inst.problem, res.trace, hidden_world=inst.hidden_world, certificate=res.certificate
    )
    assert vr.valid, vr.errors


def test_inprocess_and_subprocess_translation_agree():
    inst = _cases()["alien_t2s"]
    gp = ground_problem(inst.problem)
    comp = compile_k0(inst.problem, gp.initial_state, gp)
    outs = []
    for mode in ("inprocess", "subprocess"):
        with tempfile.TemporaryDirectory() as tmp:
            stats, plan = run_fast_downward(comp, "gbfs-ff", FD, 60.0, Path(tmp), translator=mode)
            assert stats.exit_code == 0 and plan
            outs.append(plan)
    assert outs[0] == outs[1]
