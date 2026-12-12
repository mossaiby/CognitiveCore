"""Unit tests for the independent sound verifier."""

from __future__ import annotations

from formal_core.kernel import (
    EpistemicState,
    ExecutionTrace,
    HiddenWorld,
    PlanStep,
    PolicyActionNode,
    PolicyGoalNode,
    PolicyOracleNode,
    StepKind,
    TraceStep,
    ground_problem,
    query_oracle,
    transition,
)
from formal_core.schema import ActionSchema, Domain, OracleSchema, Problem
from formal_core.types import Atom, Literal, Object, Parameter, Predicate, TruthVal, Type
from formal_core.verifier import (
    verify_closed_loop_trace,
    verify_contingent_policy,
    verify_open_loop_plan,
    verify_unsolvability,
)


def _make_tier2_branch_problem(include_neg_branch: bool = True, include_oracle: bool = True) -> Problem:
    types = (Type("T0"),)
    preds = (
        Predicate("P_ready", ("T0",)),
        Predicate("P_flag", ("T0",)),
        Predicate("P_goal", ("T0",)),
    )
    actions = [
        ActionSchema(
            "A_prep",
            (Parameter("x", "T0"),),
            (),
            (Literal.pos(Atom("P_ready", ("x",))),),
            cost=1,
        ),
        ActionSchema(
            "A_pos",
            (Parameter("x", "T0"),),
            (Literal.pos(Atom("P_ready", ("x",))), Literal.pos(Atom("P_flag", ("x",)))),
            (Literal.pos(Atom("P_goal", ("x",))),),
            cost=2,
        ),
    ]
    if include_neg_branch:
        actions.append(
            ActionSchema(
                "A_neg",
                (Parameter("x", "T0"),),
                (Literal.pos(Atom("P_ready", ("x",))), Literal.neg(Atom("P_flag", ("x",)))),
                (Literal.pos(Atom("P_goal", ("x",))),),
                cost=3,
            )
        )
    oracles = ()
    if include_oracle:
        oracles = (
            OracleSchema(
                "Q_sense",
                (Parameter("x", "T0"),),
                (Literal.pos(Atom("P_ready", ("x",))),),
                (Atom("P_flag", ("x",)),),
                cost=2,
            ),
        )
    dom = Domain("D_branch", types, preds, tuple(actions), oracles)
    return Problem(
        name="branch_prob",
        domain=dom,
        objects=(Object("O0", "T0"),),
        init_values=(
            (Atom("P_ready", ("O0",)), TruthVal.FALSE),
            (Atom("P_flag", ("O0",)), TruthVal.UNKNOWN),
            (Atom("P_goal", ("O0",)), TruthVal.FALSE),
        ),
        goal=(Literal.pos(Atom("P_goal", ("O0",))),),
        default_truth=TruthVal.UNKNOWN,
        tier=2,
    )


def test_open_loop_verification_and_cwa_rejection() -> None:
    prob = _make_tier2_branch_problem()
    gp = ground_problem(prob)

    # Attempting A_prep -> A_neg without sensing P_flag MUST FAIL (P_flag is UNKNOWN)
    bad_plan = (
        gp.get_action("A_prep", ("O0",)),
        gp.get_action("A_neg", ("O0",)),
    )
    res = verify_open_loop_plan(prob, bad_plan)
    assert not res.valid
    assert "precondition failure" in res.errors[0]

    # Forged cost must also fail
    forged_step = PlanStep(StepKind.ACTION, "A_prep", ("O0",), cost=99)
    res_cost = verify_open_loop_plan(prob, (forged_step,))
    assert not res_cost.valid
    assert "cost mismatch" in res_cost.errors[0]


def test_closed_loop_trace_verification_valid_and_tamper_detection() -> None:
    prob = _make_tier2_branch_problem()
    gp = ground_problem(prob)

    w_vals = [TruthVal.FALSE] * gp.num_atoms
    w_vals[gp.atom_id(Atom("P_flag", ("O0",)))] = TruthVal.FALSE
    world = HiddenWorld(tuple(w_vals))

    a_prep = gp.get_action("A_prep", ("O0",))
    q_sense = gp.get_oracle("Q_sense", ("O0",))
    a_neg = gp.get_action("A_neg", ("O0",))

    s0 = gp.initial_state
    s1 = transition(s0, a_prep)
    s2 = query_oracle(s1, q_sense, world)
    s3 = transition(s2, a_neg)

    trace = ExecutionTrace(
        problem_name=prob.name,
        initial_state=s0,
        steps=(
            TraceStep(0, StepKind.ACTION, "A_prep", ("O0",), 1, (), s0, s1),
            TraceStep(
                1,
                StepKind.ORACLE,
                "Q_sense",
                ("O0",),
                2,
                ((Atom("P_flag", ("O0",)), TruthVal.FALSE),),
                s1,
                s2,
            ),
            TraceStep(2, StepKind.ACTION, "A_neg", ("O0",), 3, (), s2, s3),
        ),
        final_state=s3,
        status="SOLVED",
        total_cost=6,
    )

    ok_res = verify_closed_loop_trace(prob, trace, hidden_world=world)
    assert ok_res.valid
    assert ok_res.total_cost == 6
    assert "ORACLE_QUERY_LEGALITY" in ok_res.checks_passed
    assert "GOAL_SATISFIED" in ok_res.checks_passed

    # Tamper 1: oracle query BEFORE A_prep (illegal precondition!)
    illegal_trace = ExecutionTrace(
        problem_name=prob.name,
        initial_state=s0,
        steps=(
            TraceStep(
                0,
                StepKind.ORACLE,
                "Q_sense",
                ("O0",),
                2,
                ((Atom("P_flag", ("O0",)), TruthVal.FALSE),),
                s0,
                query_oracle(s1, q_sense, world),
            ),
        ),
        final_state=s3,
        status="SOLVED",
        total_cost=2,
    )
    bad_oracle_res = verify_closed_loop_trace(prob, illegal_trace, hidden_world=world)
    assert not bad_oracle_res.valid
    assert "illegal oracle query" in bad_oracle_res.errors[0]

    # Tamper 2: oracle lies about HiddenWorld (returns TRUE when HiddenWorld has FALSE)
    lying_trace = ExecutionTrace(
        problem_name=prob.name,
        initial_state=s0,
        steps=(
            TraceStep(0, StepKind.ACTION, "A_prep", ("O0",), 1, (), s0, s1),
            TraceStep(
                1,
                StepKind.ORACLE,
                "Q_sense",
                ("O0",),
                2,
                ((Atom("P_flag", ("O0",)), TruthVal.TRUE),),
                s1,
                s1.with_updates(((gp.atom_id(Atom("P_flag", ("O0",))), TruthVal.TRUE),)),
            ),
        ),
        final_state=s1,
        status="SOLVED",
        total_cost=3,
    )
    lying_res = verify_closed_loop_trace(prob, lying_trace, hidden_world=world)
    assert not lying_res.valid
    assert "contradicts HiddenWorld" in lying_res.errors[0]


def test_contingent_policy_verification() -> None:
    prob = _make_tier2_branch_problem()
    flag_atom = Atom("P_flag", ("O0",))

    valid_policy = PolicyActionNode(
        schema_name="A_prep",
        args=("O0",),
        cost=1,
        child=PolicyOracleNode(
            schema_name="Q_sense",
            args=("O0",),
            cost=2,
            branches=(
                (
                    ((flag_atom, TruthVal.TRUE),),
                    PolicyActionNode("A_pos", ("O0",), 2, PolicyGoalNode()),
                ),
                (
                    ((flag_atom, TruthVal.FALSE),),
                    PolicyActionNode("A_neg", ("O0",), 3, PolicyGoalNode()),
                ),
            ),
        ),
    )
    res = verify_contingent_policy(prob, valid_policy)
    assert res.valid
    assert res.total_cost == 6  # max(1+2+2, 1+2+3) = 6

    # Missing FALSE branch must fail contingent completeness check
    incomplete_policy = PolicyActionNode(
        schema_name="A_prep",
        args=("O0",),
        cost=1,
        child=PolicyOracleNode(
            schema_name="Q_sense",
            args=("O0",),
            cost=2,
            branches=(
                (
                    ((flag_atom, TruthVal.TRUE),),
                    PolicyActionNode("A_pos", ("O0",), 2, PolicyGoalNode()),
                ),
            ),
        ),
    )
    bad_res = verify_contingent_policy(prob, incomplete_policy)
    assert not bad_res.valid
    assert "incomplete" in bad_res.errors[0]


def test_unsolvability_certification_and_counterexample_rejection() -> None:
    # Case 1: Unobservable bottleneck (relaxation infeasible)
    prob_unobs = _make_tier2_branch_problem(include_neg_branch=True, include_oracle=False)
    res_unobs = verify_unsolvability(prob_unobs)
    assert res_unobs.valid
    assert res_unobs.certificate == "OPTIMISTIC_RELAXATION_INFEASIBLE"

    # Case 2: Dead-end branch in HiddenWorld where P_flag=FALSE and no A_neg
    prob_dead = _make_tier2_branch_problem(include_neg_branch=False, include_oracle=True)
    gp = ground_problem(prob_dead)
    w_false = [TruthVal.FALSE] * gp.num_atoms
    world_false = HiddenWorld(tuple(w_false))
    res_dead = verify_unsolvability(prob_dead, hidden_world=world_false)
    assert res_dead.valid
    assert res_dead.certificate == "EXHAUSTIVE_WORLD_BFS_UNSOLVABLE"

    # False unsolvability claim when P_flag=TRUE MUST be rejected!
    w_true = [TruthVal.FALSE] * gp.num_atoms
    w_true[gp.atom_id(Atom("P_flag", ("O0",)))] = TruthVal.TRUE
    world_true = HiddenWorld(tuple(w_true))
    res_disproved = verify_unsolvability(prob_dead, hidden_world=world_true)
    assert not res_disproved.valid
    assert "disproved" in res_disproved.errors[0]

    # Contingent unsolvability without hidden_world (FALSE branch unsolvable)
    res_cont_unsolv = verify_unsolvability(prob_dead, hidden_world=None)
    assert res_cont_unsolv.valid
    assert res_cont_unsolv.certificate == "EXHAUSTIVE_CONTINGENT_AND_OR_UNSOLVABLE"

    # Solvable contingent problem must NOT be certified unsolvable!
    prob_solv = _make_tier2_branch_problem(include_neg_branch=True, include_oracle=True)
    res_false_claim = verify_unsolvability(prob_solv)
    assert not res_false_claim.valid
