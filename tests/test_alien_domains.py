"""Tests for independent Alien Epistemic Domains (Milestone 3A anti-shortcut suite)."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from formal_core.alien_domains import ALIEN_DOMAIN_NAMES, generate_alien_suite
from formal_core.kernel import ground_problem
from formal_core.solvers import (
    BlindBFS,
    ContingentClosedLoopRunner,
    EpistemicAStar,
    EpistemicGBFS,
    SolverBudget,
    SolverStatus,
)
from formal_core.verifier import verify_closed_loop_trace, verify_unsolvability


def test_alien_domains_zero_imports_from_generator_and_stdlib_only() -> None:
    """alien_domains.py must stay 100% pure stdlib and NEVER import from formal_core.generator."""
    alien_path = Path(__file__).resolve().parent.parent / "formal_core" / "alien_domains.py"
    tree = ast.parse(alien_path.read_text(encoding="utf-8"), filename=str(alien_path))
    forbidden_ml = {"torch", "numpy", "scipy", "sklearn", "torch_geometric", "pytest"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "formal_core.generator"
                assert not alias.name.startswith("formal_core.generator.")
                assert alias.name.split(".")[0] not in forbidden_ml
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("formal_core.generator")
            assert node.module.split(".")[0] not in forbidden_ml


def test_alien_suite_structure_anonymization_and_grounding_bounds() -> None:
    """All 32 instances must be strictly anonymized (T/P/O/A/Q/V) and compactly grounded."""
    suite = generate_alien_suite(seed=700)
    assert len(suite) == 32

    by_family = {name: [inst for inst in suite if inst.domain_family == name] for name in ALIEN_DOMAIN_NAMES}
    for name, items in by_family.items():
        assert len(items) == 8, f"{name} expected 8 instances, got {len(items)}"
        assert sum(1 for x in items if x.tier == 1 and x.solvable) == 2
        assert sum(1 for x in items if x.tier == 2 and x.solvable) == 4
        assert sum(1 for x in items if x.tier == 2 and not x.solvable) == 2

    forbidden_words = (
        "service",
        "token",
        "cluster",
        "deploy",
        "auth",
        "telemetry",
        "package",
        "variant",
        "slot",
        "arch",
        "conflict",
        "legacy",
        "sample",
        "reagent",
        "vial",
        "buffer",
        "catalyst",
        "acid",
        "relay",
        "fuse",
        "breaker",
        "circuit",
        "probe",
        "alien",
    )

    total_atoms = 0
    total_ops = 0
    for inst in suite:
        gp = ground_problem(inst.problem)
        total_atoms += gp.num_atoms
        num_ops = len(gp.actions) + len(gp.oracles)
        total_ops += num_ops
        assert gp.num_atoms <= 300, f"{inst.domain_family} exceeded 300 atoms: {gp.num_atoms}"
        assert num_ops <= 500, f"{inst.domain_family} exceeded 500 ops: {num_ops}"

        # Strict alpha-renaming identifier check + zero English word leakage
        for t in inst.domain.types:
            assert re.fullmatch(r"T\d+", t.name)
        for p in inst.domain.predicates:
            assert re.fullmatch(r"P\d+", p.name)
        for o in (*inst.domain.constants, *inst.problem.objects):
            assert re.fullmatch(r"O\d+", o.name)
        for a in inst.domain.actions:
            assert re.fullmatch(r"A\d+", a.name)
            for pm in a.params:
                assert re.fullmatch(r"V\d+", pm.name)
        for q in inst.domain.oracles:
            assert re.fullmatch(r"Q\d+", q.name)
            for pm in q.params:
                assert re.fullmatch(r"V\d+", pm.name)

        blob = json.dumps({"domain": inst.domain.to_dict(), "problem": inst.problem.to_dict()}).lower()
        # Note metadata/names only contain D_ALIEN_<seed>, P_ALIEN_<seed>, split=alien; verify predicates/actions don't
        dom_blob = json.dumps(
            {
                "types": [t.to_dict() for t in inst.domain.types],
                "predicates": [p.to_dict() for p in inst.domain.predicates],
                "actions": [a.to_dict() for a in inst.domain.actions],
                "oracles": [q.to_dict() for q in inst.domain.oracles],
                "objects": [o.to_dict() for o in inst.problem.objects],
            }
        ).lower()
        for word in forbidden_words:
            assert word not in dom_blob, f"Semantic leak {word!r} in {inst.domain_family}"

    avg_atoms = total_atoms / len(suite)
    avg_ops = total_ops / len(suite)
    assert avg_atoms <= 300
    assert avg_ops <= 500


def test_alien_suite_classical_solvability_and_verifier_soundness() -> None:
    """Every alien instance must be verified solvable/unsolvable cleanly under formal_core.verifier."""
    suite = generate_alien_suite(seed=700)
    runner = ContingentClosedLoopRunner()
    astar = EpistemicAStar(heuristic_mode="max")
    gbfs = EpistemicGBFS(heuristic_mode="add")
    budget = SolverBudget(max_nodes=8_000, max_time_sec=8.0)

    for idx, inst in enumerate(suite):
        if inst.solvable:
            res_a = runner.run(inst.problem, inst.hidden_world, astar, budget=budget, seed=idx)
            res_g = runner.run(inst.problem, inst.hidden_world, gbfs, budget=budget, seed=idx)
            solved_res = res_a if res_a.status is SolverStatus.SOLVED else res_g
            assert solved_res.status is SolverStatus.SOLVED, (
                f"{inst.domain_family} idx={idx} tier={inst.tier} unsolved by both A* and GBFS: "
                f"A*={res_a.status.value}({res_a.nodes_expanded}), GBFS={res_g.status.value}({res_g.nodes_expanded})"
            )
            vres = verify_closed_loop_trace(
                inst.problem, solved_res.trace, hidden_world=inst.hidden_world
            )
            assert vres.valid, f"Verification failed on {inst.domain_family}: {vres.errors}"
        else:
            uv = verify_unsolvability(
                inst.problem, hidden_world=inst.hidden_world, max_states=150_000
            )
            assert uv.valid, f"Unsolvability check failed on {inst.domain_family} idx={idx}: {uv.errors}"
            res_a = runner.run(inst.problem, inst.hidden_world, astar, budget=budget, seed=idx)
            assert res_a.status is not SolverStatus.SOLVED
            if res_a.status is SolverStatus.UNSOLVABLE:
                vres = verify_closed_loop_trace(
                    inst.problem, res_a.trace, hidden_world=inst.hidden_world
                )
                assert vres.valid
