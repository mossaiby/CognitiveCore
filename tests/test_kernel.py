"""Unit tests for formal_core.types, formal_core.schema, and formal_core.kernel."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import pytest

from formal_core.kernel import (
    EpistemicState,
    HiddenWorld,
    InvalidObservationError,
    PreconditionError,
    SoundnessViolationError,
    apply_world_action,
    ground_problem,
    is_applicable,
    is_goal_satisfied,
    query_oracle,
    transition,
)
from formal_core.schema import ActionSchema, Domain, OracleSchema, Problem
from formal_core.types import Atom, Literal, Object, Parameter, Predicate, TruthVal, Type


def _make_sample_domain() -> Domain:
    return Domain(
        name="D_test",
        types=(
            Type("T0"),
            Type("T1"),
            Type("T2", parent="T1"),
        ),
        predicates=(
            Predicate("P0", ("T0", "T1")),
            Predicate("P1", ("T1",)),
            Predicate("P2", ("T2",)),
        ),
        actions=(
            ActionSchema(
                name="A0",
                params=(Parameter("V0", "T0"), Parameter("V1", "T1"), Parameter("V2", "T2")),
                preconditions=(
                    Literal.pos(Atom("P0", ("V0", "V1"))),
                    Literal.neg(Atom("P1", ("V2",))),
                ),
                effects=(
                    Literal.pos(Atom("P1", ("V2",))),
                    Literal.pos(Atom("P2", ("V2",))),
                ),
                cost=2,
            ),
            ActionSchema(
                name="A1",
                params=(Parameter("V0", "T2"),),
                preconditions=(Literal.pos(Atom("P2", ("V0",))),),
                effects=(Literal.neg(Atom("P1", ("V0",))),),
                cost=1,
            ),
        ),
        oracles=(
            OracleSchema(
                name="Q0",
                params=(Parameter("V0", "T0"), Parameter("V1", "T2")),
                preconditions=(Literal.pos(Atom("P0", ("V0", "V1"))),),
                observed=(Atom("P1", ("V1",)),),
                cost=3,
            ),
        ),
        constants=(Object("O0", "T0"),),
    )


def test_immutability_and_truth_val() -> None:
    assert TruthVal.TRUE.is_known()
    assert TruthVal.FALSE.is_known()
    assert not TruthVal.UNKNOWN.is_known()
    assert TruthVal.TRUE.negate() is TruthVal.FALSE
    assert TruthVal.FALSE.negate() is TruthVal.TRUE
    assert TruthVal.UNKNOWN.negate() is TruthVal.UNKNOWN
    assert TruthVal.from_str("unknown") is TruthVal.UNKNOWN

    atom = Atom("P0", ("O0", "O1"))
    with pytest.raises(FrozenInstanceError):
        atom.predicate = "P1"  # type: ignore[misc]

    with pytest.raises(ValueError):
        Literal(atom=atom, value=TruthVal.UNKNOWN)


def test_tier2_forbids_closed_world_falsity() -> None:
    dom = _make_sample_domain()
    with pytest.raises(ValueError, match="Closed-World Falsity"):
        Problem(
            name="bad_cwa",
            domain=dom,
            objects=(Object("O1", "T2"),),
            init_values=((Atom("P0", ("O0", "O1")), TruthVal.TRUE),),
            goal=(Literal.pos(Atom("P2", ("O1",))),),
            default_truth=TruthVal.FALSE,
            tier=2,
        )


def test_no_cwa_negative_precondition_on_unknown() -> None:
    dom = _make_sample_domain()
    prob = Problem(
        name="prob_unknown",
        domain=dom,
        objects=(Object("O1", "T2"),),
        init_values=((Atom("P0", ("O0", "O1")), TruthVal.TRUE),),
        goal=(Literal.pos(Atom("P2", ("O1",))),),
        default_truth=TruthVal.UNKNOWN,
        tier=2,
    )
    gp = ground_problem(prob)
    s0 = gp.initial_state
    p1_id = gp.atom_id(Atom("P1", ("O1",)))
    p2_id = gp.atom_id(Atom("P2", ("O1",)))

    # Unobserved atoms MUST be explicitly UNKNOWN
    assert s0[p1_id] is TruthVal.UNKNOWN
    assert s0[p2_id] is TruthVal.UNKNOWN

    # Action A0 requires !P1(O1); since P1(O1) is UNKNOWN, A0 MUST NOT be applicable!
    act_a0 = gp.get_action("A0", ("O0", "O1", "O1"))
    assert not is_applicable(s0, act_a0)
    with pytest.raises(PreconditionError):
        transition(s0, act_a0)

    # Goal check also fails on UNKNOWN
    assert not is_goal_satisfied(s0, gp.goal)


def test_oracle_legality_and_world_soundness() -> None:
    dom = _make_sample_domain()
    prob = Problem(
        name="prob_oracle",
        domain=dom,
        objects=(Object("O1", "T2"),),
        init_values=(
            (Atom("P0", ("O0", "O1")), TruthVal.TRUE),
            (Atom("P1", ("O1",)), TruthVal.UNKNOWN),
            (Atom("P2", ("O1",)), TruthVal.FALSE),
        ),
        goal=(Literal.pos(Atom("P2", ("O1",))),),
        default_truth=TruthVal.UNKNOWN,
        tier=2,
    )
    gp = ground_problem(prob)
    s0 = gp.initial_state

    # Construct consistent HiddenWorld where P1(O1) is actually FALSE
    w_vals = [TruthVal.FALSE] * gp.num_atoms
    w_vals[gp.atom_id(Atom("P0", ("O0", "O1")))] = TruthVal.TRUE
    w_vals[gp.atom_id(Atom("P1", ("O1",)))] = TruthVal.FALSE
    w_vals[gp.atom_id(Atom("P2", ("O1",)))] = TruthVal.FALSE
    world = HiddenWorld(tuple(w_vals))
    assert world.is_consistent_with(s0)

    oracle_q0 = gp.get_oracle("Q0", ("O0", "O1"))
    assert is_applicable(s0, oracle_q0)

    # Illegal observation UNKNOWN must fail
    with pytest.raises(InvalidObservationError):
        query_oracle(s0, oracle_q0, (TruthVal.UNKNOWN,))

    # Sound oracle query against HiddenWorld reveals P1(O1) = FALSE
    s1 = query_oracle(s0, oracle_q0, world)
    assert s1[gp.atom_id(Atom("P1", ("O1",)))] is TruthVal.FALSE
    assert s1.is_subsumed_by(world)

    # Contradicting an already-known fact must raise SoundnessViolationError
    with pytest.raises(SoundnessViolationError):
        query_oracle(s1, oracle_q0, (TruthVal.TRUE,))

    # Now A0 is legally applicable!
    act_a0 = gp.get_action("A0", ("O0", "O1", "O1"))
    assert is_applicable(s1, act_a0)
    s2 = transition(s1, act_a0)
    w2 = apply_world_action(world, act_a0)
    assert s2.is_subsumed_by(w2)
    assert is_goal_satisfied(s2, gp.goal)


def test_domain_problem_json_roundtrip_and_type_hierarchy() -> None:
    dom = _make_sample_domain()
    prob = Problem(
        name="roundtrip",
        domain=dom,
        objects=(Object("O1", "T2"),),
        init_values=((Atom("P0", ("O0", "O1")), TruthVal.TRUE),),
        goal=(Literal.pos(Atom("P2", ("O1",))),),
        tier=2,
    )
    prob2 = Problem.from_dict(prob.to_dict())
    assert prob == prob2

    # Cyclic type hierarchy rejected
    with pytest.raises(ValueError, match="Cyclic type"):
        Domain(
            name="bad_cycle",
            types=(Type("T0", parent="T1"), Type("T1", parent="T0")),
            predicates=(),
            actions=(),
        )
