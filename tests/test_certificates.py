"""Tests for standalone search-free unsolvability certificates (formal_core/certificates.py)."""

from __future__ import annotations

import ast
import dataclasses
import json
import sys
from functools import lru_cache
from itertools import product
from pathlib import Path

import pytest

from formal_core.alien_domains import generate_alien_suite
from formal_core.certificates import (
    KIND_CONTINGENT_INDUCTIVE,
    KIND_FACT_CLOSURE,
    KIND_WEAK_INDUCTIVE,
    CertificateBudget,
    ContingentInductiveSetCertificate,
    FactClosureCertificate,
    WeakInductiveSetCertificate,
    certificate_from_dict,
    extract_unsolvability_certificate,
    masks_to_state,
    problem_fingerprint,
    state_to_masks,
    verify_certificate,
)
from formal_core.generator import BenchmarkGenerator, Split, UnsolvableMode
from formal_core.kernel import (
    EpistemicState,
    GroundProblem,
    applicable_actions,
    applicable_oracles,
    ground_problem,
    is_goal_satisfied,
    transition,
)
from formal_core.solvers import (
    ContingentClosedLoopRunner,
    EpistemicAStar,
    EpistemicGBFS,
    SolverBudget,
    SolverStatus,
)
from formal_core.types import AtomId, TruthVal
from formal_core.verifier import verify_closed_loop_trace

CERT_PATH = Path(__file__).resolve().parents[1] / "formal_core" / "certificates.py"
BUDGET = CertificateBudget(max_states=50_000, max_time_sec=30.0)


# ---------------------------------------------------------------------------
# Fixtures (cached: grounding and solving are the expensive part)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _test_unsolvable():
    gen = BenchmarkGenerator()
    return gen.generate_dataset(
        seed=42, split=Split.TEST, num_tier1=0, num_tier2_solvable=0,
        num_tier2_unsolvable=6, difficulty=3,
    )


@lru_cache(maxsize=None)
def _alien_unsolvable():
    return tuple(i for i in generate_alien_suite(seed=700) if not i.solvable)


@lru_cache(maxsize=None)
def _closed_loop(suite: str, idx: int, solver: str):
    inst = (_test_unsolvable() if suite == "test" else _alien_unsolvable())[idx]
    planner = EpistemicGBFS("add") if solver == "gbfs" else EpistemicAStar("max")
    res = ContingentClosedLoopRunner().run(
        inst.problem, inst.hidden_world, planner,
        budget=SolverBudget(max_nodes=200_000, max_time_sec=20.0),
        certify_unsolvable=True, certificate_budget=BUDGET,
    )
    return inst, ground_problem(inst.problem), res


@lru_cache(maxsize=None)
def _test_contingent():
    """Root-level contingent certificate on a TEST LOCKED_ORACLE instance (576 states)."""
    inst = next(
        i for i in _test_unsolvable()
        if i.unsolvable_mode is UnsolvableMode.LOCKED_ORACLE and len(ground_problem(i.problem).atoms) < 150
    )
    gp = ground_problem(inst.problem)
    cert = extract_unsolvability_certificate(gp, mode="contingent", budget=BUDGET)
    return gp, cert


@lru_cache(maxsize=None)
def _weak_alien():
    inst, gp, res = _closed_loop("alien", 6, "astar")
    assert res.status is SolverStatus.UNSOLVABLE
    assert res.certificate is not None and res.certificate.kind == KIND_WEAK_INDUCTIVE
    return gp, res.certificate


# ---------------------------------------------------------------------------
# Static purity
# ---------------------------------------------------------------------------
def test_certificates_module_is_stdlib_only():
    tree = ast.parse(CERT_PATH.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative imports are not allowed"
            roots.add(node.module.split(".")[0])
    third_party = {r for r in roots if r not in sys.stdlib_module_names and r != "formal_core"}
    assert not third_party, f"non-stdlib imports in certificates.py: {sorted(third_party)}"


# ---------------------------------------------------------------------------
# Positive tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("suite,idx", [("test", 0), ("test", 1), ("alien", 0), ("alien", 1)])
def test_fact_closure_emitted_and_verified_on_final_state(suite, idx):
    inst, gp, res = _closed_loop(suite, idx, "gbfs")
    assert res.status is SolverStatus.UNSOLVABLE
    cert = res.certificate
    assert isinstance(cert, FactClosureCertificate)
    assert cert.root_state == res.trace.final_state
    check = verify_certificate(cert, gp, root_state=res.trace.final_state)
    assert check.valid, check.errors
    assert check.size == len(cert.reachable_literals) > 0
    assert check.elapsed_ms < 1000.0
    # JSON round trip keeps the certificate valid and equal.
    blob = json.loads(json.dumps(cert.to_dict()))
    again = certificate_from_dict(blob)
    assert again == cert
    assert verify_certificate(blob, inst.problem).valid


def test_weak_inductive_set_emitted_and_verified_on_alien():
    gp, cert = _weak_alien()
    check = verify_certificate(cert, gp)
    assert check.valid, check.errors
    assert check.kind == KIND_WEAK_INDUCTIVE and check.size == len(cert.dead_states) > 1
    again = WeakInductiveSetCertificate.from_dict(json.loads(json.dumps(cert.to_dict())))
    assert again == cert and verify_certificate(again, gp).valid


def test_weak_inductive_set_on_test_instance_from_dead_state():
    """A weak certificate on a TEST instance, rooted at the GBFS final state, verified directly."""
    _inst, gp, res = _closed_loop("test", 0, "gbfs")
    root = res.trace.final_state
    fact = extract_unsolvability_certificate(gp, root)
    assert isinstance(fact, FactClosureCertificate)
    # Force the inductive-set form by building it from explicit reachability.
    from collections import deque

    seen = {root}
    queue = deque([root])
    while queue:
        s = queue.popleft()
        for act in applicable_actions(s, gp):
            nxt = transition(s, act)
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
        for orc in applicable_oracles(s, gp, require_unknown=True):
            unk = [a for a in orc.observed_atom_ids if s.values[a] is TruthVal.UNKNOWN]
            for bits in product((TruthVal.TRUE, TruthVal.FALSE), repeat=len(unk)):
                nxt = s.with_updates(list(zip(unk, bits)))
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        assert len(seen) < 20_000
    cert = WeakInductiveSetCertificate(
        problem_fingerprint(gp.problem), gp.num_atoms, root, tuple(seen)
    )
    check = verify_certificate(cert, gp)
    assert check.valid, check.errors


@pytest.mark.parametrize("suite", ["test", "alien"])
def test_contingent_inductive_set_emitted_and_verified(suite):
    if suite == "test":
        gp, cert = _test_contingent()
    else:
        alien = _alien_unsolvable()[6]
        gp = ground_problem(alien.problem)
        cert = extract_unsolvability_certificate(gp, mode="contingent", budget=BUDGET)
    assert isinstance(cert, ContingentInductiveSetCertificate)
    assert cert.root_state == gp.initial_state
    # The root is NOT weakly dead (some world is lucky), so only the contingent form exists.
    assert extract_unsolvability_certificate(gp, mode="weak", budget=BUDGET) is None
    check = verify_certificate(cert, gp)
    assert check.valid, check.errors
    assert cert.oracle_witnesses
    again = certificate_from_dict(json.loads(json.dumps(cert.to_dict())))
    assert again == cert and verify_certificate(again, gp).valid


def test_closed_loop_trace_verifier_accepts_attached_certificate():
    inst, gp, res = _closed_loop("test", 0, "gbfs")
    vr = verify_closed_loop_trace(
        inst.problem, res.trace, hidden_world=inst.hidden_world, certificate=res.certificate,
        search_unsolvability=False,
    )
    assert vr.valid, vr.errors
    assert f"STANDALONE_CERTIFICATE_{KIND_FACT_CLOSURE.upper()}" in vr.checks_passed
    assert res.certificate_emit_ms is not None and res.to_dict(gp.atoms)["certificate_kind"] == KIND_FACT_CLOSURE


# ---------------------------------------------------------------------------
# Tamper / adversarial tests
# ---------------------------------------------------------------------------
def _goal_state(gp: GroundProblem, base: EpistemicState) -> EpistemicState:
    state = base.with_updates([(g.atom_id, g.value) for g in gp.goal])
    assert is_goal_satisfied(state, gp.goal)
    return state


def test_reject_missing_root_state():
    gp, cert = _weak_alien()
    blob = cert.to_dict()
    del blob["root_state"]
    check = verify_certificate(blob, gp)
    assert not check.valid and "Malformed" in check.errors[0]
    no_root = dataclasses.replace(cert, root_state=None)
    assert not verify_certificate(no_root, gp).valid
    # A root that is not a member of the dead set is rejected too.
    others = tuple(s for s in cert.dead_states if s != cert.root_state)
    check = verify_certificate(dataclasses.replace(cert, dead_states=others), gp)
    assert not check.valid and check.errors[0].startswith("C1")
    # Fact closure: dropping a known root literal from R breaks C1.
    _inst, gp_t, res = _closed_loop("test", 0, "gbfs")
    fact = res.certificate
    t_mask, _ = state_to_masks(fact.root_state)
    aid = AtomId((t_mask & -t_mask).bit_length() - 1)
    bad = dataclasses.replace(fact, reachable_literals=fact.reachable_literals - {(aid, TruthVal.TRUE)})
    check = verify_certificate(bad, gp_t)
    assert not check.valid and check.errors[0].startswith("C1")


def test_reject_goal_state_in_dead_set():
    gp, cert = _weak_alien()
    bad = dataclasses.replace(cert, dead_states=cert.dead_states + (_goal_state(gp, cert.root_state),))
    check = verify_certificate(bad, gp)
    assert not check.valid and check.errors[0].startswith("C2")


def test_reject_dropped_action_successor():
    gp, cert = _weak_alien()
    members = set(cert.dead_states)
    victim = None
    for s in cert.dead_states:
        for act in applicable_actions(s, gp):
            nxt = transition(s, act)
            if nxt != s and nxt != cert.root_state:
                victim = nxt
                break
        if victim is not None:
            break
    assert victim is not None and victim in members
    bad = dataclasses.replace(cert, dead_states=tuple(s for s in cert.dead_states if s != victim))
    check = verify_certificate(bad, gp)
    assert not check.valid and check.errors[0][:2] in ("C3", "C4")
    # A fact closure that drops an action effect fails C2.
    _inst, gp_t, res = _closed_loop("test", 0, "gbfs")
    fact = res.certificate
    r_t = {a for a, v in fact.reachable_literals if v is TruthVal.TRUE}
    r_f = {a for a, v in fact.reachable_literals if v is TruthVal.FALSE}
    root_t, root_f = state_to_masks(fact.root_state)
    for act in gp_t.actions:
        if all((p.atom_id in (r_t if p.value is TruthVal.TRUE else r_f)) for p in act.preconditions):
            for eff in act.effects:
                bit = 1 << eff.atom_id
                if (eff.value is TruthVal.TRUE and not root_t & bit) or (
                    eff.value is TruthVal.FALSE and not root_f & bit
                ):
                    bad = dataclasses.replace(
                        fact, reachable_literals=fact.reachable_literals - {(eff.atom_id, eff.value)}
                    )
                    check = verify_certificate(bad, gp_t)
                    assert not check.valid and check.errors[0][:2] in ("C2", "C3")
                    return
    pytest.fail("no droppable action effect found")


def test_reject_dropped_oracle_branch_in_weak_mode():
    """A contingent dead set keeps one witnessed branch per oracle and drops the others.

    It is closed under every action, so read as a WEAK certificate the first violated
    condition must be the all-outcomes oracle condition C4.
    """
    gp, cert = _test_contingent()
    assert verify_certificate(cert, gp).valid
    as_weak = WeakInductiveSetCertificate(
        cert.problem_fingerprint, cert.num_atoms, cert.root_state, cert.dead_states
    )
    check = verify_certificate(as_weak, gp)
    assert not check.valid and check.errors[0].startswith("C4")
    # Adding the missing branches back (the full reachable set) is NOT possible here,
    # because some lucky world reaches the goal: weak extraction must fail.
    assert extract_unsolvability_certificate(gp, mode="weak", budget=BUDGET) is None


def test_reject_inconsistent_witness_in_contingent_mode():
    gp, cert = _test_contingent()
    (key, assign), *_ = sorted(cert.oracle_witnesses.items())
    s_idx, _o_id = key
    state = cert.dead_states[s_idx]
    known_aid = next(i for i, v in enumerate(state.values) if v is not TruthVal.UNKNOWN)
    # 1) witness assigns an atom that is already known (inconsistent with the state)
    bad_w = dict(cert.oracle_witnesses)
    bad_w[key] = assign + ((AtomId(known_aid), state.values[known_aid].negate()),)
    check = verify_certificate(dataclasses.replace(cert, oracle_witnesses=bad_w), gp)
    assert not check.valid and check.errors[0].startswith("C4")
    # 2) witness flips an outcome so the witnessed branch leaves the dead set
    flipped = None
    for k, a in sorted(cert.oracle_witnesses.items()):
        st = cert.dead_states[k[0]]
        alt = tuple((aid, v.negate()) for aid, v in a)
        if st.with_updates(list(alt)) not in set(cert.dead_states):
            flipped = (k, alt)
            break
    assert flipped is not None
    bad_w = dict(cert.oracle_witnesses)
    bad_w[flipped[0]] = flipped[1]
    check = verify_certificate(dataclasses.replace(cert, oracle_witnesses=bad_w), gp)
    assert not check.valid and check.errors[0].startswith("C4")
    # 3) a missing witness is rejected
    bad_w = dict(cert.oracle_witnesses)
    del bad_w[key]
    check = verify_certificate(dataclasses.replace(cert, oracle_witnesses=bad_w), gp)
    assert not check.valid and check.errors[0].startswith("C4")


def test_reject_claim_that_solvable_state_is_unsolvable():
    gen = BenchmarkGenerator()
    inst = gen.generate_dataset(
        seed=42, split=Split.TEST, num_tier1=0, num_tier2_solvable=1, num_tier2_unsolvable=0, difficulty=3
    )[0]
    gp = ground_problem(inst.problem)
    root = gp.initial_state
    assert extract_unsolvability_certificate(gp, mode="weak", budget=BUDGET) is None
    fp = problem_fingerprint(gp.problem)
    # Forged fact closure: R = root literals only, which is not closed.
    root_lits = frozenset(
        (AtomId(i), v) for i, v in enumerate(root.values) if v is not TruthVal.UNKNOWN
    )
    check = verify_certificate(FactClosureCertificate(fp, gp.num_atoms, root, root_lits), gp)
    assert not check.valid and check.errors[0][:2] in ("C2", "C3")
    # Forged inductive sets: just the root.
    for forged in (
        WeakInductiveSetCertificate(fp, gp.num_atoms, root, (root,)),
        ContingentInductiveSetCertificate(fp, gp.num_atoms, root, (root,), {}),
    ):
        check = verify_certificate(forged, gp)
        assert not check.valid and check.errors[0][:2] in ("C3", "C4")


def test_reject_certificate_for_another_problem():
    gp, cert = _weak_alien()
    other = ground_problem(_alien_unsolvable()[7].problem)
    check = verify_certificate(cert, other)
    assert not check.valid
    assert verify_certificate(cert, gp, root_state=masks_to_state(0, 0, gp.num_atoms)).valid is False


def test_tampered_certificate_fails_trace_verification():
    inst, gp, res = _closed_loop("test", 0, "gbfs")
    fact = res.certificate
    goal_lit = next(iter(gp.goal))
    forged = dataclasses.replace(
        fact, reachable_literals=fact.reachable_literals | {(goal_lit.atom_id, goal_lit.value)}
        | {(g.atom_id, g.value) for g in gp.goal}
    )
    vr = verify_closed_loop_trace(
        inst.problem, res.trace, hidden_world=inst.hidden_world, certificate=forged
    )
    assert not vr.valid and any("Certificate rejected" in e for e in vr.errors)


def test_extract_rejects_bad_mode():
    gp, _cert = _test_contingent()
    with pytest.raises(ValueError):
        extract_unsolvability_certificate(gp, mode="strong")  # type: ignore[arg-type]
