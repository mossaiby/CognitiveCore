"""Unit tests for the procedural anonymized generator, alpha-renaming, and split disjointness."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from formal_core.generator import (
    SPLIT_ARCHETYPES,
    BenchmarkGenerator,
    Split,
    UnsolvableMode,
    alpha_rename,
    canonical_family_signature,
)
from formal_core.kernel import HiddenWorld, PlanStep, StepKind, ground_problem
from formal_core.schema import ActionSchema, Domain, Problem
from formal_core.solvers import ContingentPolicySolver, EpistemicAStar, SolverBudget, SolverStatus
from formal_core.types import Atom, Literal, Object, Parameter, Predicate, TruthVal, Type
from formal_core.verifier import verify_contingent_policy, verify_open_loop_plan, verify_unsolvability

_TYPE_RE = re.compile(r"^T\d+$")
_PRED_RE = re.compile(r"^P\d+$")
_OBJ_RE = re.compile(r"^O\d+$")
_ACT_RE = re.compile(r"^A\d+$")
_ORC_RE = re.compile(r"^Q\d+$")
_VAR_RE = re.compile(r"^V\d+$")


def test_strict_alpha_renaming_zero_semantic_leakage() -> None:
    gen = BenchmarkGenerator()
    for split in (Split.TRAIN, Split.VAL, Split.TEST):
        for fam_idx in range(len(SPLIT_ARCHETYPES[split])):
            inst = gen.generate_instance(
                seed=100 + fam_idx,
                tier=2,
                split=split,
                family_index=fam_idx,
                solvable=True,
            )
            dom = inst.domain
            prob = inst.problem
            assert all(_TYPE_RE.match(t.name) for t in dom.types)
            assert all(_PRED_RE.match(p.name) for p in dom.predicates)
            assert all(_OBJ_RE.match(o.name) for o in prob.objects)
            assert all(_OBJ_RE.match(c.name) for c in dom.constants)
            assert all(_ACT_RE.match(a.name) for a in dom.actions)
            assert all(_ORC_RE.match(q.name) for q in dom.oracles)
            for a in dom.actions:
                assert all(_VAR_RE.match(p.name) for p in a.params)
            for q in dom.oracles:
                assert all(_VAR_RE.match(p.name) for p in q.params)

            # Tier 2 soundness invariants
            assert prob.tier == 2
            assert prob.default_truth is TruthVal.UNKNOWN
            gp = ground_problem(prob)
            assert gp.initial_state.unknown_count() >= 1
            assert inst.hidden_world.is_consistent_with(gp.initial_state)


def test_disjoint_rule_system_families_across_splits() -> None:
    gen = BenchmarkGenerator()
    split_sigs: dict[Split, set[tuple]] = {s: set() for s in Split}

    for split in Split:
        ds = gen.generate_dataset(
            seed=7,
            split=split,
            num_tier1=4,
            num_tier2_solvable=4,
            num_tier2_unsolvable=3,
        )
        for inst in ds:
            split_sigs[split].add((inst.tier, canonical_family_signature(inst.domain)))

    assert split_sigs[Split.TRAIN].isdisjoint(split_sigs[Split.VAL])
    assert split_sigs[Split.TRAIN].isdisjoint(split_sigs[Split.TEST])
    assert split_sigs[Split.VAL].isdisjoint(split_sigs[Split.TEST])


def test_generator_bit_identical_determinism() -> None:
    gen = BenchmarkGenerator()
    ds1 = gen.generate_dataset(seed=99, split=Split.TEST, num_tier1=3, num_tier2_solvable=3, num_tier2_unsolvable=3)
    ds2 = gen.generate_dataset(seed=99, split=Split.TEST, num_tier1=3, num_tier2_solvable=3, num_tier2_unsolvable=3)

    j1 = json.dumps([i.to_dict() for i in ds1], sort_keys=True, allow_nan=False)
    j2 = json.dumps([i.to_dict() for i in ds2], sort_keys=True, allow_nan=False)
    assert j1 == j2


def test_all_tier2_solvable_families_have_verified_contingent_policies() -> None:
    gen = BenchmarkGenerator()
    policy_solver = ContingentPolicySolver()
    budget = SolverBudget(max_nodes=50_000, max_time_sec=5.0)

    for split in (Split.TRAIN, Split.VAL, Split.TEST):
        for fam_idx in range(len(SPLIT_ARCHETYPES[split])):
            inst = gen.generate_instance(
                seed=20 + fam_idx,
                tier=2,
                split=split,
                family_index=fam_idx,
                solvable=True,
            )
            res = policy_solver.solve(inst.problem, budget=budget, seed=0)
            assert res.status is SolverStatus.SOLVED, (
                f"Failed contingent policy on {inst.family_id}: {res.status}"
            )
            assert res.policy is not None
            vres = verify_contingent_policy(inst.problem, res.policy)
            assert vres.valid, f"Policy verification failed on {inst.family_id}: {vres.errors}"


def test_all_tier2_unsolvable_modes_certified_across_splits() -> None:
    gen = BenchmarkGenerator()
    for split in (Split.TRAIN, Split.VAL, Split.TEST):
        for fam_idx in range(len(SPLIT_ARCHETYPES[split])):
            for mode in UnsolvableMode:
                inst = gen.generate_instance(
                    seed=300 + fam_idx,
                    tier=2,
                    split=split,
                    family_index=fam_idx,
                    solvable=False,
                    unsolvable_mode=mode,
                )
                vres = verify_unsolvability(
                    inst.problem,
                    hidden_world=inst.hidden_world,
                    max_states=50_000,
                )
                assert vres.valid, (
                    f"Unsolvability certification failed for {inst.family_id} mode={mode}: {vres.errors}"
                )


def test_alpha_renaming_preserves_plan_isomorphism() -> None:
    dom = Domain(
        name="semantic_dom",
        types=(Type("robot"), Type("room")),
        predicates=(
            Predicate("at", ("robot", "room")),
            Predicate("door", ("room", "room")),
        ),
        actions=(
            ActionSchema(
                "move_robot",
                (Parameter("r", "robot"), Parameter("a", "room"), Parameter("b", "room")),
                (Literal.pos(Atom("at", ("r", "a"))), Literal.pos(Atom("door", ("a", "b")))),
                (Literal.neg(Atom("at", ("r", "a"))), Literal.pos(Atom("at", ("r", "b")))),
                cost=2,
            ),
        ),
    )
    prob = Problem(
        name="semantic_prob",
        domain=dom,
        objects=(Object("bot", "robot"), Object("start", "room"), Object("end", "room")),
        init_values=(
            (Atom("at", ("bot", "start")), TruthVal.TRUE),
            (Atom("at", ("bot", "end")), TruthVal.FALSE),
            (Atom("door", ("start", "end")), TruthVal.TRUE),
        ),
        goal=(Literal.pos(Atom("at", ("bot", "end"))),),
        default_truth=TruthVal.FALSE,
        tier=1,
    )
    gp = ground_problem(prob)
    world = HiddenWorld(gp.initial_state.values)
    res = EpistemicAStar().solve(prob)
    assert res.status is SolverStatus.SOLVED

    anon_dom, anon_prob, anon_world, rmap = alpha_rename(dom, prob, world, seed=77)
    assert anon_world is not None
    assert verify_open_loop_plan(prob, res.plan).valid

    mapped_plan = tuple(
        PlanStep(
            kind=StepKind.ACTION,
            schema_name=rmap.action_map[step.schema_name],
            args=tuple(rmap.obj_map[a] for a in step.args),
            cost=step.cost,
        )
        for step in res.plan
    )
    assert verify_open_loop_plan(anon_prob, mapped_plan).valid
    assert canonical_family_signature(dom) == canonical_family_signature(anon_dom)


def test_formal_core_uses_python_stdlib_only() -> None:
    import formal_core

    pkg_dir = Path(formal_core.__file__).resolve().parent
    allowed_non_stdlib = {"formal_core"}
    forbidden = {"pytest", "numpy", "torch", "sympy", "networkx"}
    for py_file in pkg_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"{py_file.name} imports forbidden {top!r}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"{py_file.name} imports forbidden {top!r}"
                assert top not in allowed_non_stdlib or top == "formal_core"


def test_hardened_regime_scaling_and_disjoint_splits() -> None:
    gen = BenchmarkGenerator()
    for difficulty in (2, 3, 4):
        split_sigs: dict[Split, set[tuple]] = {s: set() for s in Split}
        atom_counts: list[int] = []
        op_counts: list[int] = []

        for split in Split:
            for fam_idx in range(len(SPLIT_ARCHETYPES[split])):
                for tier in (1, 2):
                    inst = gen.generate_instance(
                        seed=200 + difficulty * 10 + fam_idx,
                        tier=tier,
                        split=split,
                        family_index=fam_idx,
                        solvable=True,
                        difficulty=difficulty,
                    )
                    assert all(_TYPE_RE.match(t.name) for t in inst.domain.types)
                    assert all(_PRED_RE.match(p.name) for p in inst.domain.predicates)
                    assert all(_ACT_RE.match(a.name) for a in inst.domain.actions)
                    assert all(_ORC_RE.match(q.name) for q in inst.domain.oracles)

                    split_sigs[split].add((tier, canonical_family_signature(inst.domain)))
                    gp = ground_problem(inst.problem)
                    atom_counts.append(gp.num_atoms)
                    op_counts.append(len(gp.actions) + len(gp.oracles))

                    if tier == 2:
                        k_expected = min(difficulty, 4)
                        assert inst.min_oracles == k_expected
                        # Active unknowns (k_expected) + decoy unknowns (>= k_expected)
                        assert gp.initial_state.unknown_count() >= 2 * k_expected
                        # Non-trivial HiddenWorld: contains both TRUE and FALSE unknown assignments
                        unk_world_vals = {
                            inst.hidden_world.values[aid]
                            for aid, v in enumerate(gp.initial_state.values)
                            if v is TruthVal.UNKNOWN
                        }
                        assert TruthVal.TRUE in unk_world_vals
                        assert TruthVal.FALSE in unk_world_vals

        assert split_sigs[Split.TRAIN].isdisjoint(split_sigs[Split.VAL])
        assert split_sigs[Split.TRAIN].isdisjoint(split_sigs[Split.TEST])
        assert split_sigs[Split.VAL].isdisjoint(split_sigs[Split.TEST])

        avg_atoms = sum(atom_counts) / len(atom_counts)
        avg_ops = sum(op_counts) / len(op_counts)
        assert avg_atoms <= 300.0, f"difficulty={difficulty} avg_atoms={avg_atoms:.1f} > 300"
        assert avg_ops <= 500.0, f"difficulty={difficulty} avg_ops={avg_ops:.1f} > 500"


def test_hardened_unsolvable_modes_certified_across_splits() -> None:
    gen = BenchmarkGenerator()
    for split in Split:
        inst_unobs = gen.generate_instance(
            seed=411,
            tier=2,
            split=split,
            family_index=0,
            solvable=False,
            unsolvable_mode=UnsolvableMode.UNOBSERVABLE_UNKNOWN,
            difficulty=3,
        )
        vres1 = verify_unsolvability(
            inst_unobs.problem,
            hidden_world=inst_unobs.hidden_world,
            max_states=10_000,
        )
        assert vres1.valid, vres1.errors

        inst_dead = gen.generate_instance(
            seed=412,
            tier=2,
            split=split,
            family_index=0,
            solvable=False,
            unsolvable_mode=UnsolvableMode.DEAD_END_OUTCOME,
            difficulty=2,
        )
        vres2 = verify_unsolvability(
            inst_dead.problem,
            hidden_world=inst_dead.hidden_world,
            max_states=10_000,
        )
        assert vres2.valid, vres2.errors
