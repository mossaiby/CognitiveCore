"""Tests for verified lifted macro-operator discovery & expansion (`formal_core.macros`)."""

from __future__ import annotations

import ast
from pathlib import Path

from formal_core.generator import BenchmarkGenerator, Split
from formal_core.kernel import (
    EpistemicState,
    ExecutionTrace,
    StepKind,
    TraceStep,
    ground_problem,
    is_applicable,
    transition,
)
from formal_core.macros import (
    augment_problem_with_macros,
    compose_lifted_macro,
    expand_macro_trace,
    extract_verified_macros,
    filter_aliased_macro_groundings,
    is_macro_aliasing_safe,
    remap_macro_to_domain,
)
from formal_core.schema import ActionSchema, Domain, Problem
from formal_core.solvers import ContingentClosedLoopRunner, EpistemicGBFS, SolverBudget, SolverStatus
from formal_core.types import Atom, Literal, Object, Parameter, Predicate, TruthVal, Type
from formal_core.verifier import verify_closed_loop_trace


def _make_toy_domain_problem() -> tuple[Domain, Problem]:
    types = (Type("Node"), Type("Token"))
    preds = (
        Predicate("at", ("Node",)),
        Predicate("edge", ("Node", "Node")),
        Predicate("has", ("Token",)),
        Predicate("spent", ("Token",)),
        Predicate("done", ("Node",)),
    )
    a_move = ActionSchema(
        name="move",
        params=(Parameter("?u", "Node"), Parameter("?v", "Node")),
        preconditions=(Literal.pos(Atom("at", ("?u",))), Literal.pos(Atom("edge", ("?u", "?v")))),
        effects=(Literal.neg(Atom("at", ("?u",))), Literal.pos(Atom("at", ("?v",)))),
        cost=1,
    )
    a_unlock = ActionSchema(
        name="unlock",
        params=(Parameter("?v", "Node"), Parameter("?t", "Token")),
        preconditions=(Literal.pos(Atom("at", ("?v",))), Literal.pos(Atom("has", ("?t",)))),
        effects=(Literal.neg(Atom("has", ("?t",))), Literal.pos(Atom("done", ("?v",)))),
        cost=2,
    )
    a_clobber_check = ActionSchema(
        name="consume_tok",
        params=(Parameter("?t", "Token"),),
        preconditions=(Literal.pos(Atom("has", ("?t",))),),
        effects=(Literal.neg(Atom("has", ("?t",))), Literal.pos(Atom("spent", ("?t",)))),
        cost=1,
    )
    a_use_tok = ActionSchema(
        name="need_tok",
        params=(Parameter("?t", "Token"),),
        preconditions=(Literal.pos(Atom("has", ("?t",))),),
        effects=(Literal.pos(Atom("spent", ("?t",))),),
        cost=1,
    )
    dom = Domain(
        name="toy_macro_dom",
        types=types,
        predicates=preds,
        actions=(a_move, a_unlock, a_clobber_check, a_use_tok),
    )
    objs = (
        Object("n0", "Node"),
        Object("n1", "Node"),
        Object("n2", "Node"),
        Object("t0", "Token"),
        Object("t1", "Token"),
    )
    prob = Problem(
        name="toy_macro_prob",
        domain=dom,
        objects=objs,
        init_values=(
            (Atom("at", ("n0",)), TruthVal.TRUE),
            (Atom("edge", ("n0", "n1")), TruthVal.TRUE),
            (Atom("edge", ("n1", "n2")), TruthVal.TRUE),
            (Atom("has", ("t0",)), TruthVal.TRUE),
            (Atom("has", ("t1",)), TruthVal.TRUE),
        ),
        goal=(Literal.pos(Atom("done", ("n1",))),),
        default_truth=TruthVal.FALSE,
        tier=1,
    )
    return dom, prob


def test_macros_module_pure_stdlib_only() -> None:
    """formal_core/macros.py must use Python standard library only (zero ML imports)."""
    macros_path = Path(__file__).resolve().parent.parent / "formal_core" / "macros.py"
    tree = ast.parse(macros_path.read_text(encoding="utf-8"), filename=str(macros_path))
    forbidden = {"torch", "numpy", "scipy", "sklearn", "torch_geometric", "pytest"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden


def test_compose_lifted_macro_equivalence_and_rejects_clobber_and_noop() -> None:
    """Macro net state transition must match primitive sequence, rejecting clobbers and no-ops."""
    dom, prob = _make_toy_domain_problem()
    gp = ground_problem(prob)
    s0 = gp.initial_state

    # Valid 2-step sequence: move(n0, n1) -> unlock(n1, t0)
    st0 = TraceStep(0, StepKind.ACTION, "move", ("n0", "n1"), 1, (), s0, s0)
    st1 = TraceStep(1, StepKind.ACTION, "unlock", ("n1", "t0"), 2, (), s0, s0)
    macro = compose_lifted_macro([st0, st1], dom, prob, macro_name="A_move_unlock")
    assert macro is not None
    assert macro.schema.cost == 3
    assert len(macro.schema.params) == 3

    aug_prob, reg = augment_problem_with_macros(prob, [macro])
    gp_aug = filter_aliased_macro_groundings(ground_problem(aug_prob), reg)

    # Compare primitive transition sequence vs macro transition on s0
    ga_m = gp_aug.actions[gp_aug.action_to_id[("A_move_unlock", ("n0", "n1", "t0"))]]
    assert is_applicable(s0, ga_m)
    s_macro = transition(s0, ga_m)

    ga_0 = gp.actions[gp.action_to_id[("move", ("n0", "n1"))]]
    ga_1 = gp.actions[gp.action_to_id[("unlock", ("n1", "t0"))]]
    s_prim = transition(transition(s0, ga_0), ga_1)
    assert s_macro == s_prim

    # Reject internal clobber: consume_tok(t0) deletes has(t0), then need_tok(t0) requires has(t0)
    c0 = TraceStep(0, StepKind.ACTION, "consume_tok", ("t0",), 1, (), s0, s0)
    c1 = TraceStep(1, StepKind.ACTION, "need_tok", ("t0",), 1, (), s0, s0)
    assert compose_lifted_macro([c0, c1], dom, prob) is None

    # Reject no-op / cancel-out: move(n0, n1) -> move(n1, n0) cancels at(n1) & restores at(n0)
    m0 = TraceStep(0, StepKind.ACTION, "move", ("n0", "n1"), 1, (), s0, s0)
    m1 = TraceStep(1, StepKind.ACTION, "move", ("n1", "n0"), 1, (), s0, s0)
    assert compose_lifted_macro([m0, m1], dom, prob) is None


def test_parameter_aliasing_trap_detected_and_filtered() -> None:
    """Aliasing two same-type parameters (t0, t0) on consume_tok(t0)->need_tok(t1) must be blocked."""
    dom, prob = _make_toy_domain_problem()
    gp = ground_problem(prob)
    s0 = gp.initial_state
    c0 = TraceStep(0, StepKind.ACTION, "consume_tok", ("t0",), 1, (), s0, s0)
    c1 = TraceStep(1, StepKind.ACTION, "need_tok", ("t1",), 1, (), s0, s0)
    macro = compose_lifted_macro([c0, c1], dom, prob, macro_name="A_alias_trap", all_distinct_params=True)
    assert macro is not None
    # Aliasing V0==V1 creates an internal clobber -> must be detected unsafe!
    assert not is_macro_aliasing_safe(macro, dom)

    aug_prob, reg = augment_problem_with_macros(prob, [macro])
    gp_filt = filter_aliased_macro_groundings(ground_problem(aug_prob), reg)
    assert ("A_alias_trap", ("t0", "t0")) not in gp_filt.action_to_id
    assert ("A_alias_trap", ("t0", "t1")) in gp_filt.action_to_id


def test_extract_macros_and_expand_trace_verifies_soundly() -> None:
    """End-to-end macro extraction, augmented solve, expansion, and unmodified verifier check."""
    gen = BenchmarkGenerator()
    runner = ContingentClosedLoopRunner()
    gbfs = EpistemicGBFS(heuristic_mode="add")
    budget = SolverBudget(max_nodes=5_000, max_time_sec=5.0)

    warmup_eps: list[tuple[Problem, ExecutionTrace]] = []
    for idx in range(4):
        inst = gen.generate_instance(
            seed=9500 + idx, tier=1, split=Split.TEST, family_index=0, solvable=True, difficulty=2
        )
        res = runner.run(inst.problem, inst.hidden_world, gbfs, budget=budget, seed=idx)
        assert res.status is SolverStatus.SOLVED
        warmup_eps.append((inst.problem, res.trace))

    macros = extract_verified_macros(warmup_eps, max_macros=3, max_arity=4, max_groundings=60, min_frequency=2)
    assert len(macros) >= 1

    eval_inst = gen.generate_instance(
        seed=9600, tier=1, split=Split.TEST, family_index=0, solvable=True, difficulty=2
    )
    ref_dom = warmup_eps[0][0].domain
    mapped = [m for m in (remap_macro_to_domain(mc, ref_dom, eval_inst.domain) for mc in macros) if m is not None]
    assert len(mapped) >= 1
    aug_prob, reg = augment_problem_with_macros(eval_inst.problem, mapped)
    res_aug = runner.run(aug_prob, eval_inst.hidden_world, gbfs, budget=budget, seed=7)
    assert res_aug.status is SolverStatus.SOLVED

    expanded = expand_macro_trace(res_aug.trace, reg, eval_inst.problem)
    vr = verify_closed_loop_trace(eval_inst.problem, expanded, hidden_world=eval_inst.hidden_world)
    assert vr.valid, f"Expanded macro trace failed verification: {vr.errors}"
