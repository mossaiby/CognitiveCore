"""Unit tests for epistemic heuristics, symbolic solvers, closed-loop runner, and benchmark CLI."""

from __future__ import annotations

import json
import math
import subprocess
import sys

from formal_core.benchmark import format_markdown_summary, run_benchmark
from formal_core.generator import SPLIT_ARCHETYPES, BenchmarkGenerator, Split, UnsolvableMode
from formal_core.heuristics import HAddHeuristic, HMaxHeuristic, h_add, h_max
from formal_core.kernel import (
    HiddenWorld,
    ground_problem,
    query_oracle,
    transition,
)
from formal_core.schema import ActionSchema, Domain, OracleSchema, Problem
from formal_core.solvers import (
    BlindBFS,
    ContingentClosedLoopRunner,
    ContingentPolicySolver,
    EpistemicAStar,
    EpistemicGBFS,
    SolverBudget,
    SolverStatus,
)
from formal_core.types import Atom, Literal, Object, Parameter, Predicate, TruthVal, Type
from formal_core.verifier import verify_closed_loop_trace, verify_contingent_policy


def test_heuristics_admissibility_dominance_and_dead_end() -> None:
    gen = BenchmarkGenerator()
    for tier in (1, 2):
        inst = gen.generate_instance(
            seed=11,
            tier=tier,
            split=Split.TRAIN,
            family_index=0,
            solvable=True,
        )
        gp = ground_problem(inst.problem)
        hm = h_max(gp, gp.initial_state)
        ha = h_add(gp, gp.initial_state)
        assert not math.isinf(hm)
        assert not math.isinf(ha)
        assert hm <= ha

        # Admissibility: h_max <= optimal cost from A*
        astar = EpistemicAStar(heuristic_mode="max")
        res = astar.solve(inst.problem, budget=SolverBudget(max_nodes=20_000))
        assert res.status is SolverStatus.SOLVED
        assert hm <= res.total_cost

    # Unobservable unknown -> both h_max and h_add MUST be +inf
    unsolv = gen.generate_instance(
        seed=15,
        tier=2,
        split=Split.TEST,
        family_index=0,
        solvable=False,
        unsolvable_mode=UnsolvableMode.UNOBSERVABLE_UNKNOWN,
    )
    gp_u = ground_problem(unsolv.problem)
    assert math.isinf(HMaxHeuristic(gp_u).evaluate(gp_u.initial_state))
    assert math.isinf(HAddHeuristic(gp_u).evaluate(gp_u.initial_state))


def test_tier1_optimality_and_search_efficiency() -> None:
    gen = BenchmarkGenerator()
    bfs = BlindBFS()
    gbfs = EpistemicGBFS()
    astar = EpistemicAStar()
    runner = ContingentClosedLoopRunner()
    budget = SolverBudget(max_nodes=30_000, max_time_sec=5.0)

    for split in Split:
        for fam_idx in range(len(SPLIT_ARCHETYPES[split])):
            inst = gen.generate_instance(
                seed=50 + fam_idx,
                tier=1,
                split=split,
                family_index=fam_idx,
                solvable=True,
                difficulty=2,
            )
            r_bfs = runner.run(inst.problem, inst.hidden_world, bfs, budget=budget, seed=1)
            r_gbfs = runner.run(inst.problem, inst.hidden_world, gbfs, budget=budget, seed=1)
            r_astar = runner.run(inst.problem, inst.hidden_world, astar, budget=budget, seed=1)

            assert r_bfs.status is SolverStatus.SOLVED
            assert r_gbfs.status is SolverStatus.SOLVED
            assert r_astar.status is SolverStatus.SOLVED
            assert r_astar.total_cost <= r_bfs.total_cost
            assert r_astar.total_cost <= r_gbfs.total_cost

            for res in (r_bfs, r_gbfs, r_astar):
                vres = verify_closed_loop_trace(inst.problem, res.trace, inst.hidden_world)
                assert vres.valid, f"{res.solver_name} failed verification: {vres.errors}"


def test_tier2_closed_loop_replanning_across_both_hidden_worlds() -> None:
    gen = BenchmarkGenerator()
    runner = ContingentClosedLoopRunner()
    budget = SolverBudget(max_nodes=30_000, max_time_sec=5.0)

    # Pick a solvable Tier 2 problem and flip the hidden unknown atom BOTH ways (TRUE and FALSE)
    inst = gen.generate_instance(
        seed=77,
        tier=2,
        split=Split.TEST,
        family_index=0,
        solvable=True,
    )
    gp = ground_problem(inst.problem)
    unk_ids = gp.initial_state.unknown_atom_ids()
    assert len(unk_ids) == 1
    unk_id = unk_ids[0]

    w_true_vals = list(inst.hidden_world.values)
    w_true_vals[unk_id] = TruthVal.TRUE
    w_true = HiddenWorld(tuple(w_true_vals))

    w_false_vals = list(inst.hidden_world.values)
    w_false_vals[unk_id] = TruthVal.FALSE
    w_false = HiddenWorld(tuple(w_false_vals))

    for solver in (BlindBFS(), EpistemicGBFS(), EpistemicAStar()):
        res_t = runner.run(inst.problem, w_true, solver, budget=budget, seed=5)
        res_f = runner.run(inst.problem, w_false, solver, budget=budget, seed=5)
        assert res_t.status is SolverStatus.SOLVED
        assert res_f.status is SolverStatus.SOLVED
        assert res_t.oracle_steps >= 1
        assert res_f.oracle_steps >= 1
        # At least one of the two worlds MUST have diverged from optimistic plan and replanned
        assert max(res_t.replans, res_f.replans) >= 2
        assert verify_closed_loop_trace(inst.problem, res_t.trace, w_true).valid
        assert verify_closed_loop_trace(inst.problem, res_f.trace, w_false).valid


def test_irreversible_pre_oracle_trap_solved_by_contingent_policy_solver() -> None:
    """Verify ContingentPolicySolver avoids an irreversible pre-oracle blind trap."""
    types = (Type("T0"),)
    preds = (
        Predicate("safe", ("T0",)),
        Predicate("flag", ("T0",)),
        Predicate("goal", ("T0",)),
    )
    # Trap action A_trap is cheap (cost=1), deletes safe(O0), and only reaches goal if flag=TRUE!
    # Safe route requires Q_sense(O0) first (cost=3), then picks A_pos or A_neg cleanly.
    dom = Domain(
        name="D_trap",
        types=types,
        predicates=preds,
        actions=(
            ActionSchema(
                "A_trap",
                (Parameter("x", "T0"),),
                (Literal.pos(Atom("safe", ("x",))),),
                (Literal.neg(Atom("safe", ("x",))), Literal.pos(Atom("goal", ("x",)))),
                cost=1,
            ),
            # Actually make A_trap NOT set goal directly: instead it breaks safe needed for A_neg!
        ),
        oracles=(),
    )
    # Build explicit trap: A_burn_bridge deletes safe(x), gives shortcut_ready(x);
    # A_fast needs shortcut_ready(x) + flag=TRUE; A_safe_neg needs safe(x) + flag=FALSE.
    preds2 = (
        Predicate("safe", ("T0",)),
        Predicate("shortcut", ("T0",)),
        Predicate("flag", ("T0",)),
        Predicate("goal", ("T0",)),
    )
    dom2 = Domain(
        name="D_trap2",
        types=types,
        predicates=preds2,
        actions=(
            ActionSchema(
                "A_burn",
                (Parameter("x", "T0"),),
                (Literal.pos(Atom("safe", ("x",))),),
                (Literal.neg(Atom("safe", ("x",))), Literal.pos(Atom("shortcut", ("x",)))),
                cost=1,
            ),
            ActionSchema(
                "A_fast_pos",
                (Parameter("x", "T0"),),
                (Literal.pos(Atom("shortcut", ("x",))), Literal.pos(Atom("flag", ("x",)))),
                (Literal.pos(Atom("goal", ("x",))),),
                cost=1,
            ),
            ActionSchema(
                "A_safe_neg",
                (Parameter("x", "T0"),),
                (Literal.pos(Atom("safe", ("x",))), Literal.neg(Atom("flag", ("x",)))),
                (Literal.pos(Atom("goal", ("x",))),),
                cost=2,
            ),
        ),
        oracles=(
            OracleSchema(
                "Q_check",
                (Parameter("x", "T0"),),
                (Literal.pos(Atom("safe", ("x",))),),
                (Atom("flag", ("x",)),),
                cost=2,
            ),
        ),
    )
    prob = Problem(
        name="trap_prob",
        domain=dom2,
        objects=(Object("O0", "T0"),),
        init_values=(
            (Atom("safe", ("O0",)), TruthVal.TRUE),
            (Atom("shortcut", ("O0",)), TruthVal.FALSE),
            (Atom("flag", ("O0",)), TruthVal.UNKNOWN),
            (Atom("goal", ("O0",)), TruthVal.FALSE),
        ),
        goal=(Literal.pos(Atom("goal", ("O0",))),),
        default_truth=TruthVal.UNKNOWN,
        tier=2,
    )

    policy_solver = ContingentPolicySolver()
    res = policy_solver.solve(prob, budget=SolverBudget(max_nodes=5000))
    assert res.status is SolverStatus.SOLVED
    assert res.policy is not None
    vres = verify_contingent_policy(prob, res.policy)
    assert vres.valid

    # Execute contingent policy against BOTH flag=TRUE and flag=FALSE worlds
    gp = ground_problem(prob)
    runner = ContingentClosedLoopRunner()
    for flag_val in (TruthVal.TRUE, TruthVal.FALSE):
        w = [TruthVal.FALSE] * gp.num_atoms
        w[gp.atom_id(Atom("safe", ("O0",)))] = TruthVal.TRUE
        w[gp.atom_id(Atom("flag", ("O0",)))] = flag_val
        world = HiddenWorld(tuple(w))
        cl = runner.run(prob, world, policy_solver)
        assert cl.status is SolverStatus.SOLVED
        assert verify_closed_loop_trace(prob, cl.trace, world).valid


def test_budget_enforcement_and_benchmark_determinism() -> None:
    gen = BenchmarkGenerator()
    inst = gen.generate_instance(seed=5, tier=1, split=Split.TRAIN, family_index=0, difficulty=2)

    # Tight node budget must return BUDGET_EXCEEDED (never UNSOLVABLE)
    res_nodes = BlindBFS().solve(inst.problem, budget=SolverBudget(max_nodes=2, max_time_sec=5.0))
    assert res_nodes.status is SolverStatus.BUDGET_EXCEEDED

    # Tiny timeout must return TIMEOUT
    res_time = BlindBFS().solve(inst.problem, budget=SolverBudget(max_nodes=100_000, max_time_sec=1e-9))
    assert res_time.status is SolverStatus.TIMEOUT

    # Full benchmark across splits & tiers must be verified and bit-identical across runs
    rep1 = run_benchmark(
        seed=42,
        splits=(Split.TEST,),
        tiers=(1, 2),
        num_tier1=2,
        num_tier2_solvable=2,
        num_tier2_unsolvable=3,
        budget=SolverBudget(max_nodes=20_000, max_time_sec=5.0),
    )
    rep2 = run_benchmark(
        seed=42,
        splits=(Split.TEST,),
        tiers=(1, 2),
        num_tier1=2,
        num_tier2_solvable=2,
        num_tier2_unsolvable=3,
        budget=SolverBudget(max_nodes=20_000, max_time_sec=5.0),
    )

    j1 = json.dumps(rep1, sort_keys=True, allow_nan=False)
    j2 = json.dumps(rep2, sort_keys=True, allow_nan=False)
    assert j1 == j2

    for row in rep1["summary"]:
        assert row["solved_or_proved"] == row["total"]
        assert row["verified"] == row["total"]

    md = format_markdown_summary(rep1)
    assert "| Category | Solver |" in md


def test_multi_atom_oracle_all_four_contingencies() -> None:
    types = (Type("T0"),)
    preds = (
        Predicate("b0", ("T0",)),
        Predicate("b1", ("T0",)),
        Predicate("done", ("T0",)),
    )
    dom = Domain(
        name="D_multi_obs",
        types=types,
        predicates=preds,
        actions=(
            ActionSchema(
                "A_tt",
                (Parameter("x", "T0"),),
                (Literal.pos(Atom("b0", ("x",))), Literal.pos(Atom("b1", ("x",)))),
                (Literal.pos(Atom("done", ("x",))),),
                cost=1,
            ),
            ActionSchema(
                "A_tf",
                (Parameter("x", "T0"),),
                (Literal.pos(Atom("b0", ("x",))), Literal.neg(Atom("b1", ("x",)))),
                (Literal.pos(Atom("done", ("x",))),),
                cost=2,
            ),
            ActionSchema(
                "A_ft",
                (Parameter("x", "T0"),),
                (Literal.neg(Atom("b0", ("x",))), Literal.pos(Atom("b1", ("x",)))),
                (Literal.pos(Atom("done", ("x",))),),
                cost=3,
            ),
            ActionSchema(
                "A_ff",
                (Parameter("x", "T0"),),
                (Literal.neg(Atom("b0", ("x",))), Literal.neg(Atom("b1", ("x",)))),
                (Literal.pos(Atom("done", ("x",))),),
                cost=4,
            ),
        ),
        oracles=(
            OracleSchema(
                "Q_pair",
                (Parameter("x", "T0"),),
                (),
                (Atom("b0", ("x",)), Atom("b1", ("x",))),
                cost=2,
            ),
        ),
    )
    prob = Problem(
        name="multi_obs_prob",
        domain=dom,
        objects=(Object("O0", "T0"),),
        init_values=(
            (Atom("b0", ("O0",)), TruthVal.UNKNOWN),
            (Atom("b1", ("O0",)), TruthVal.UNKNOWN),
            (Atom("done", ("O0",)), TruthVal.FALSE),
        ),
        goal=(Literal.pos(Atom("done", ("O0",))),),
        default_truth=TruthVal.UNKNOWN,
        tier=2,
    )

    pol_res = ContingentPolicySolver().solve(prob)
    assert pol_res.status is SolverStatus.SOLVED
    assert pol_res.policy is not None
    assert verify_contingent_policy(prob, pol_res.policy).valid

    gp = ground_problem(prob)
    runner = ContingentClosedLoopRunner()
    for v0 in (TruthVal.TRUE, TruthVal.FALSE):
        for v1 in (TruthVal.TRUE, TruthVal.FALSE):
            w_vals = [TruthVal.FALSE] * gp.num_atoms
            w_vals[gp.atom_id(Atom("b0", ("O0",)))] = v0
            w_vals[gp.atom_id(Atom("b1", ("O0",)))] = v1
            world = HiddenWorld(tuple(w_vals))
            cl = runner.run(prob, world, EpistemicAStar())
            assert cl.status is SolverStatus.SOLVED
            assert verify_closed_loop_trace(prob, cl.trace, world).valid


def test_benchmark_cli_zero_warnings(tmp_path) -> None:
    out_json = tmp_path / "bench.json"
    out_traces = tmp_path / "traces.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "formal_core.benchmark",
            "--seed",
            "17",
            "--split",
            "test",
            "--num-tier1",
            "2",
            "--num-tier2-solvable",
            "2",
            "--num-tier2-unsolvable",
            "3",
            "--output-json",
            str(out_json),
            "--traces-out",
            str(out_traces),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stderr.strip() == ""
    assert "| Category | Solver |" in proc.stdout
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    traces = json.loads(out_traces.read_text(encoding="utf-8"))
    assert len(loaded["instances"]) == 7
    assert len(traces) == 7
    for row in loaded["summary"]:
        assert "avg_time_ms" in row and isinstance(row["avg_time_ms"], float)
        assert "budget_or_timeout_count" in row
        assert "avg_excess_oracles" in row

    # Verify --deterministic omits volatile timing and is bit-identical across runs
    det1 = tmp_path / "det1.json"
    det2 = tmp_path / "det2.json"
    for p in (det1, det2):
        res_det = subprocess.run(
            [
                sys.executable,
                "-m",
                "formal_core.benchmark",
                "--seed",
                "17",
                "--split",
                "test",
                "--num-tier1",
                "2",
                "--num-tier2-solvable",
                "2",
                "--num-tier2-unsolvable",
                "2",
                "--deterministic",
                "--output-json",
                str(p),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_det.returncode == 0
    assert det1.read_text(encoding="utf-8") == det2.read_text(encoding="utf-8")
    det_loaded = json.loads(det1.read_text(encoding="utf-8"))
    assert all(row["avg_time_ms"] is None for row in det_loaded["summary"])


def test_benchmark_tracks_budget_exhaustion_and_excess_oracles() -> None:
    rep = run_benchmark(
        seed=42,
        splits=(Split.TEST,),
        tiers=(2,),
        num_tier1=0,
        num_tier2_solvable=2,
        num_tier2_unsolvable=0,
        budget=SolverBudget(max_nodes=5, max_time_sec=5.0),
        solver_names=("BlindBFS", "EpistemicAStar"),
        include_timing=True,
    )
    by_solver = {r["solver"]: r for r in rep["summary"]}
    assert by_solver["BlindBFS"]["budget_or_timeout_count"] == 2
    assert by_solver["BlindBFS"]["avg_time_ms"] is not None
    assert by_solver["EpistemicAStar(h_max)"]["avg_time_ms"] is not None
    # Excess oracles should be computed on solved Tier-2 tasks (and >= 0)
    if by_solver["EpistemicAStar(h_max)"]["solved_or_proved"] > 0:
        assert by_solver["EpistemicAStar(h_max)"]["avg_excess_oracles"] is not None


def test_hardened_traps_backtracking_and_excess_oracles() -> None:
    gen = BenchmarkGenerator()
    runner = ContingentClosedLoopRunner()
    astar = EpistemicAStar()
    gbfs = EpistemicGBFS()
    budget = SolverBudget(max_nodes=5000, max_time_sec=10.0)

    # Tier 1 difficulty=3 delete-relaxation trap forces non-trivial search on both heuristics
    inst_t1 = gen.generate_instance(
        seed=42,
        tier=1,
        split=Split.TRAIN,
        family_index=0,
        solvable=True,
        difficulty=3,
    )
    r_gbfs_t1 = runner.run(inst_t1.problem, inst_t1.hidden_world, gbfs, budget=budget, seed=1)
    r_astar_t1 = runner.run(inst_t1.problem, inst_t1.hidden_world, astar, budget=budget, seed=1)
    assert r_gbfs_t1.status is SolverStatus.SOLVED
    assert r_astar_t1.status is SolverStatus.SOLVED
    assert r_gbfs_t1.nodes_expanded >= 100
    assert r_astar_t1.nodes_expanded >= 100
    assert verify_closed_loop_trace(inst_t1.problem, r_gbfs_t1.trace, inst_t1.hidden_world).valid
    assert verify_closed_loop_trace(inst_t1.problem, r_astar_t1.trace, inst_t1.hidden_world).valid

    # Tier 2 difficulty=3 on VAL: both heuristics solve with multi-oracle queries & excess decoy probes
    rep_val = run_benchmark(
        seed=42,
        splits=(Split.VAL,),
        tiers=(2,),
        num_tier1=0,
        num_tier2_solvable=4,
        num_tier2_unsolvable=0,
        difficulty=3,
        budget=budget,
        solver_names=("EpistemicAStar", "EpistemicGBFS"),
        include_timing=True,
    )
    val_by_solver = {r["solver"]: r for r in rep_val["summary"]}
    for sname in ("EpistemicAStar(h_max)", "EpistemicGBFS(h_add)"):
        row = val_by_solver[sname]
        assert row["solved_or_proved"] == 4
        assert row["verified"] == 4
        assert row["avg_oracles"] is not None and row["avg_oracles"] >= 3.0
        assert row["avg_excess_oracles"] is not None and row["avg_excess_oracles"] > 0.0

    # Tier 2 difficulty=3 on TEST: A* and GBFS exhibit complementary solves with excess oracles
    rep_test = run_benchmark(
        seed=42,
        splits=(Split.TEST,),
        tiers=(2,),
        num_tier1=0,
        num_tier2_solvable=6,
        num_tier2_unsolvable=0,
        difficulty=3,
        budget=budget,
        solver_names=("EpistemicAStar", "EpistemicGBFS"),
        include_timing=True,
    )
    test_by_solver = {r["solver"]: r for r in rep_test["summary"]}
    for sname in ("EpistemicAStar(h_max)", "EpistemicGBFS(h_add)"):
        row = test_by_solver[sname]
        assert row["solved_or_proved"] >= 1
        assert row["verified"] == row["solved_or_proved"]
        assert row["avg_oracles"] is not None and row["avg_oracles"] >= 2.0
        assert row["avg_excess_oracles"] is not None and row["avg_excess_oracles"] > 0.3
