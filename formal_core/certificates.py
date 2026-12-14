"""Search-free, independently checkable 0-approximation unsolvability certificates.

The certificates extend the inductive-certificate idea of Eriksson, Roeger & Helmert
(ICAPS 2017/2018) from classical planning to the three-valued knowledge states of
``formal_core.kernel`` (TRUE / FALSE / UNKNOWN atoms, actions with three-valued
preconditions, and sensing oracles that reveal UNKNOWN atoms).

Three certificate kinds are provided. Each is a frozen dataclass that round-trips
through JSON (``to_dict`` / ``from_dict``), and each is checked by
``verify_certificate`` with **no search**: the checker only performs set-membership
tests over the objects listed in the certificate.

``FactClosureCertificate`` (delete-relaxation infeasibility, O(|Ops|) bitmask checks)
    A set R of literals that contains every known literal of the root state and is
    closed under every action and oracle whose preconditions lie in R, but misses a
    goal literal. Because knowledge states only ever *gain* literals that are in R,
    no reachable knowledge state (under any hidden world) can satisfy the goal.

    Refinement over the textbook rule: an oracle adds both ``(a, TRUE)`` and
    ``(a, FALSE)`` only for observed atoms ``a`` that are UNKNOWN in ``root_state``.
    In this kernel an atom never returns to UNKNOWN once known (actions write TRUE or
    FALSE, oracles only fill in UNKNOWN atoms), so an oracle can only reveal atoms that
    were already UNKNOWN at the root. Every certificate that satisfies the stricter
    "both values for every observed atom" rule therefore also passes this checker.

``WeakInductiveSetCertificate`` (no optimistic plan under ANY consistent world)
    A finite set D of knowledge states that contains the root, contains no goal
    state, and is closed under every applicable action and every outcome of every
    applicable oracle. O(|D| * |Ops| * 2^m) set lookups, where m is the oracle arity.

``ContingentInductiveSetCertificate`` (no strong contingent policy)
    Like the weak set, but for every applicable oracle that reveals at least one
    UNKNOWN atom only ONE adversarial outcome is required, given explicitly in
    ``oracle_witnesses``. An adversarial nature can then keep any policy inside D
    forever, so no policy reaches the goal in every consistent world.

Every certificate is bound to its problem by a SHA-256 fingerprint of the canonical
JSON of ``Problem.to_dict()`` and to the ground atom count.

This module is part of ``formal_core`` and uses the Python standard library only.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Literal

from formal_core.kernel import (
    EpistemicState,
    ExecutionTrace,
    GroundProblem,
    StepKind,
    ground_problem,
)
from formal_core.schema import Problem
from formal_core.types import AtomId, OracleId, TruthVal

CERT_FORMAT = "cognitivecore.unsolvability-certificate/1"

KIND_FACT_CLOSURE = "FactClosure"
KIND_WEAK_INDUCTIVE = "WeakInductiveSet"
KIND_CONTINGENT_INDUCTIVE = "ContingentInductiveSet"

CertificateMode = Literal["weak", "contingent"]


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------
def problem_fingerprint(problem: Problem) -> str:
    """Return the SHA-256 of the canonical JSON serialisation of `problem`."""
    blob = json.dumps(problem.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def state_to_masks(state: EpistemicState) -> tuple[int, int]:
    """Encode a knowledge state as (known-TRUE bitmask, known-FALSE bitmask)."""
    t_mask = 0
    f_mask = 0
    for aid, val in enumerate(state.values):
        if val is TruthVal.TRUE:
            t_mask |= 1 << aid
        elif val is TruthVal.FALSE:
            f_mask |= 1 << aid
    return t_mask, f_mask


def masks_to_state(t_mask: int, f_mask: int, num_atoms: int) -> EpistemicState:
    """Decode a (TRUE mask, FALSE mask) pair into an EpistemicState."""
    if t_mask & f_mask:
        raise ValueError("State masks overlap: an atom cannot be both TRUE and FALSE.")
    if (t_mask | f_mask) >> num_atoms:
        raise ValueError("State masks reference atoms outside the ground problem.")
    vals = []
    for aid in range(num_atoms):
        bit = 1 << aid
        if t_mask & bit:
            vals.append(TruthVal.TRUE)
        elif f_mask & bit:
            vals.append(TruthVal.FALSE)
        else:
            vals.append(TruthVal.UNKNOWN)
    return EpistemicState(tuple(vals))


def _state_to_json(state: EpistemicState) -> dict[str, str]:
    t_mask, f_mask = state_to_masks(state)
    return {"t": format(t_mask, "x"), "f": format(f_mask, "x")}


def _state_from_json(data: Mapping[str, Any], num_atoms: int) -> EpistemicState:
    return masks_to_state(int(str(data["t"]), 16), int(str(data["f"]), 16), num_atoms)


def _assignment_to_json(assign: Iterable[tuple[AtomId, TruthVal]]) -> list[list[Any]]:
    return [[int(aid), val.to_str()] for aid, val in assign]


def _assignment_from_json(raw: Iterable[Any]) -> tuple[tuple[AtomId, TruthVal], ...]:
    return tuple((AtomId(int(aid)), TruthVal.from_str(str(val))) for aid, val in raw)


# ---------------------------------------------------------------------------
# Certificate dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class FactClosureCertificate:
    """Closed literal set R from `root_state` that misses at least one goal literal."""

    problem_fingerprint: str
    num_atoms: int
    root_state: EpistemicState
    reachable_literals: frozenset[tuple[AtomId, TruthVal]]
    kind: str = field(default=KIND_FACT_CLOSURE, init=False)

    def size(self) -> int:
        """Certificate size in literals."""
        return len(self.reachable_literals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": CERT_FORMAT,
            "kind": self.kind,
            "problem_fingerprint": self.problem_fingerprint,
            "num_atoms": self.num_atoms,
            "root_state": _state_to_json(self.root_state),
            "reachable_literals": _assignment_to_json(sorted(
                self.reachable_literals, key=lambda lit: (int(lit[0]), lit[1].value)
            )),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FactClosureCertificate:
        _check_header(data, KIND_FACT_CLOSURE)
        n = int(data["num_atoms"])
        return cls(
            problem_fingerprint=str(data["problem_fingerprint"]),
            num_atoms=n,
            root_state=_state_from_json(data["root_state"], n),
            reachable_literals=frozenset(_assignment_from_json(data["reachable_literals"])),
        )


@dataclass(frozen=True, slots=True)
class WeakInductiveSetCertificate:
    """Finite goal-free set of knowledge states closed under all actions and outcomes."""

    problem_fingerprint: str
    num_atoms: int
    root_state: EpistemicState
    dead_states: tuple[EpistemicState, ...]
    kind: str = field(default=KIND_WEAK_INDUCTIVE, init=False)

    def size(self) -> int:
        """Certificate size in knowledge states."""
        return len(self.dead_states)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": CERT_FORMAT,
            "kind": self.kind,
            "problem_fingerprint": self.problem_fingerprint,
            "num_atoms": self.num_atoms,
            "root_state": _state_to_json(self.root_state),
            "dead_states": [_state_to_json(s) for s in self.dead_states],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WeakInductiveSetCertificate:
        _check_header(data, KIND_WEAK_INDUCTIVE)
        n = int(data["num_atoms"])
        return cls(
            problem_fingerprint=str(data["problem_fingerprint"]),
            num_atoms=n,
            root_state=_state_from_json(data["root_state"], n),
            dead_states=tuple(_state_from_json(s, n) for s in data["dead_states"]),
        )


@dataclass(frozen=True, slots=True)
class ContingentInductiveSetCertificate:
    """Goal-free state set closed under all actions and one witnessed outcome per oracle.

    `oracle_witnesses` maps ``(index into dead_states, ground oracle id)`` to the
    adversarial outcome: one value for every atom the oracle observes that is
    UNKNOWN in that state.
    """

    problem_fingerprint: str
    num_atoms: int
    root_state: EpistemicState
    dead_states: tuple[EpistemicState, ...]
    oracle_witnesses: Mapping[tuple[int, OracleId], tuple[tuple[AtomId, TruthVal], ...]]
    kind: str = field(default=KIND_CONTINGENT_INDUCTIVE, init=False)

    def size(self) -> int:
        """Certificate size in knowledge states."""
        return len(self.dead_states)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": CERT_FORMAT,
            "kind": self.kind,
            "problem_fingerprint": self.problem_fingerprint,
            "num_atoms": self.num_atoms,
            "root_state": _state_to_json(self.root_state),
            "dead_states": [_state_to_json(s) for s in self.dead_states],
            "oracle_witnesses": [
                [int(s_idx), int(o_id), _assignment_to_json(assign)]
                for (s_idx, o_id), assign in sorted(self.oracle_witnesses.items())
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ContingentInductiveSetCertificate:
        _check_header(data, KIND_CONTINGENT_INDUCTIVE)
        n = int(data["num_atoms"])
        witnesses: dict[tuple[int, OracleId], tuple[tuple[AtomId, TruthVal], ...]] = {}
        for s_idx, o_id, assign in data["oracle_witnesses"]:
            witnesses[(int(s_idx), OracleId(int(o_id)))] = _assignment_from_json(assign)
        return cls(
            problem_fingerprint=str(data["problem_fingerprint"]),
            num_atoms=n,
            root_state=_state_from_json(data["root_state"], n),
            dead_states=tuple(_state_from_json(s, n) for s in data["dead_states"]),
            oracle_witnesses=witnesses,
        )


UnsolvabilityCertificate = (
    FactClosureCertificate | WeakInductiveSetCertificate | ContingentInductiveSetCertificate
)

_KIND_TO_CLASS: dict[str, Any] = {
    KIND_FACT_CLOSURE: FactClosureCertificate,
    KIND_WEAK_INDUCTIVE: WeakInductiveSetCertificate,
    KIND_CONTINGENT_INDUCTIVE: ContingentInductiveSetCertificate,
}


def _check_header(data: Mapping[str, Any], kind: str) -> None:
    if data.get("format") != CERT_FORMAT:
        raise ValueError(f"Unsupported certificate format {data.get('format')!r}.")
    if data.get("kind") != kind:
        raise ValueError(f"Expected certificate kind {kind!r}, got {data.get('kind')!r}.")


def certificate_from_dict(data: Mapping[str, Any]) -> UnsolvabilityCertificate:
    """Deserialize any certificate kind from its `to_dict()` form."""
    cls = _KIND_TO_CLASS.get(str(data.get("kind")))
    if cls is None:
        raise ValueError(f"Unknown certificate kind {data.get('kind')!r}.")
    return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Independent checker (no search)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CertificateCheck:
    """Outcome of `verify_certificate`."""

    valid: bool
    kind: str
    errors: tuple[str, ...]
    size: int
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class _OpMasks:
    """Bitmask view of the ground operators, built from the GroundProblem only."""

    actions: tuple[tuple[int, int, int, int], ...]  # (req_t, req_f, add, delete)
    oracles: tuple[tuple[int, int, tuple[int, ...]], ...]  # (req_t, req_f, observed bits)
    goal_t: int
    goal_f: int


def _op_masks(gp: GroundProblem) -> _OpMasks:
    def _pre(lits: Iterable[Any]) -> tuple[int, int]:
        req_t = 0
        req_f = 0
        for lit in lits:
            if lit.value is TruthVal.TRUE:
                req_t |= 1 << lit.atom_id
            else:
                req_f |= 1 << lit.atom_id
        return req_t, req_f

    actions = []
    for act in gp.actions:
        req_t, req_f = _pre(act.preconditions)
        add, dele = _pre(act.effects)
        actions.append((req_t, req_f, add, dele))
    oracles = []
    for orc in gp.oracles:
        req_t, req_f = _pre(orc.preconditions)
        oracles.append((req_t, req_f, tuple(1 << aid for aid in orc.observed_atom_ids)))
    goal_t, goal_f = _pre(gp.goal)
    return _OpMasks(tuple(actions), tuple(oracles), goal_t, goal_f)


def _check_binding(
    cert: UnsolvabilityCertificate, gp: GroundProblem, errors: list[str]
) -> bool:
    if cert.num_atoms != gp.num_atoms:
        errors.append(
            f"Certificate num_atoms={cert.num_atoms} != ground problem atoms={gp.num_atoms}."
        )
        return False
    if cert.problem_fingerprint != problem_fingerprint(gp.problem):
        errors.append("Certificate problem_fingerprint does not match the ground problem.")
        return False
    if cert.root_state is None or len(cert.root_state) != gp.num_atoms:
        errors.append("Certificate root_state is missing or has the wrong atom count.")
        return False
    return True


def _check_fact_closure(
    cert: FactClosureCertificate, gp: GroundProblem, ops: _OpMasks, errors: list[str]
) -> None:
    r_t = 0
    r_f = 0
    for aid, val in cert.reachable_literals:
        if not 0 <= int(aid) < gp.num_atoms:
            errors.append(f"Reachable literal references unknown atom id {aid}.")
            return
        if val is TruthVal.TRUE:
            r_t |= 1 << aid
        elif val is TruthVal.FALSE:
            r_f |= 1 << aid
        else:
            errors.append(f"Reachable literal for atom id {aid} has value UNKNOWN.")
            return

    root_t, root_f = state_to_masks(cert.root_state)
    root_unknown = ~(root_t | root_f)
    if (root_t & ~r_t) or (root_f & ~r_f):
        errors.append("C1: a known literal of root_state is missing from reachable_literals.")
        return

    for idx, (req_t, req_f, add, dele) in enumerate(ops.actions):
        if (req_t & ~r_t) or (req_f & ~r_f):
            continue
        if (add & ~r_t) or (dele & ~r_f):
            errors.append(
                f"C2: action {gp.actions[idx].signature()} is enabled in R but an effect "
                "is not in reachable_literals."
            )
            return

    for idx, (req_t, req_f, obs_bits) in enumerate(ops.oracles):
        if (req_t & ~r_t) or (req_f & ~r_f):
            continue
        for bit in obs_bits:
            if not (bit & root_unknown):
                continue  # atom known at the root stays known; the oracle cannot reveal it
            if not (bit & r_t) or not (bit & r_f):
                errors.append(
                    f"C3: oracle {gp.oracles[idx].signature()} is enabled in R but an "
                    "outcome of an observed atom is not in reachable_literals."
                )
                return

    if not ((ops.goal_t & ~r_t) or (ops.goal_f & ~r_f)):
        errors.append("C4: every goal literal is in reachable_literals.")


def _check_inductive(
    cert: WeakInductiveSetCertificate | ContingentInductiveSetCertificate,
    gp: GroundProblem,
    ops: _OpMasks,
    errors: list[str],
) -> None:
    contingent = isinstance(cert, ContingentInductiveSetCertificate)
    encoded: list[tuple[int, int]] = []
    for state in cert.dead_states:
        if len(state) != gp.num_atoms:
            errors.append("A dead state has the wrong atom count.")
            return
        encoded.append(state_to_masks(state))
    members = set(encoded)

    root = state_to_masks(cert.root_state)
    if root not in members:
        errors.append("C1: root_state is not in dead_states.")
        return

    if contingent:
        for (s_idx, o_id), _assign in cert.oracle_witnesses.items():
            if not 0 <= s_idx < len(encoded) or not 0 <= int(o_id) < len(ops.oracles):
                errors.append(f"Witness key ({s_idx}, {o_id}) is out of range.")
                return

    for s_idx, (t_mask, f_mask) in enumerate(encoded):
        if not ((ops.goal_t & ~t_mask) or (ops.goal_f & ~f_mask)):
            errors.append(f"C2: dead state #{s_idx} satisfies the goal.")
            return

        for a_idx, (req_t, req_f, add, dele) in enumerate(ops.actions):
            if (req_t & ~t_mask) or (req_f & ~f_mask):
                continue
            succ = ((t_mask | add) & ~dele, (f_mask | dele) & ~add)
            if succ not in members:
                errors.append(
                    f"C3: successor of dead state #{s_idx} under action "
                    f"{gp.actions[a_idx].signature()} is not in dead_states."
                )
                return

        known = t_mask | f_mask
        for o_idx, (req_t, req_f, obs_bits) in enumerate(ops.oracles):
            if (req_t & ~t_mask) or (req_f & ~f_mask):
                continue
            unknown_bits = sorted({bit for bit in obs_bits if not (bit & known)})
            if not unknown_bits:
                continue  # reveals nothing: the successor is the state itself
            signature = gp.oracles[o_idx].signature()
            if not contingent:
                for outcome in product((True, False), repeat=len(unknown_bits)):
                    nt = t_mask
                    nf = f_mask
                    for bit, is_true in zip(unknown_bits, outcome):
                        if is_true:
                            nt |= bit
                        else:
                            nf |= bit
                    if (nt, nf) not in members:
                        errors.append(
                            f"C4: an outcome of oracle {signature} from dead state #{s_idx} "
                            "is not in dead_states."
                        )
                        return
                continue

            witness = cert.oracle_witnesses.get((s_idx, OracleId(o_idx)))
            if witness is None:
                errors.append(f"C4: no witness outcome for oracle {signature} at dead state #{s_idx}.")
                return
            nt = t_mask
            nf = f_mask
            assigned: set[int] = set()
            for aid, val in witness:
                bit = 1 << int(aid)
                if bit not in unknown_bits or bit in assigned:
                    errors.append(
                        f"C4: witness for oracle {signature} at dead state #{s_idx} assigns an "
                        "atom that the oracle does not reveal there (or assigns it twice)."
                    )
                    return
                if val is TruthVal.TRUE:
                    nt |= bit
                elif val is TruthVal.FALSE:
                    nf |= bit
                else:
                    errors.append(f"C4: witness for oracle {signature} assigns UNKNOWN.")
                    return
                assigned.add(bit)
            if len(assigned) != len(unknown_bits):
                errors.append(
                    f"C4: witness for oracle {signature} at dead state #{s_idx} does not assign "
                    "every UNKNOWN observed atom."
                )
                return
            if (nt, nf) not in members:
                errors.append(
                    f"C4: witnessed outcome of oracle {signature} from dead state #{s_idx} is not "
                    "in dead_states."
                )
                return


def verify_certificate(
    cert: UnsolvabilityCertificate | Mapping[str, Any],
    ground: GroundProblem | Problem,
    root_state: EpistemicState | None = None,
) -> CertificateCheck:
    """Check an unsolvability certificate without any search.

    `cert` may be a certificate object or its `to_dict()` form. When `root_state` is
    given, the certificate must be rooted exactly there (e.g. the solver's final state).
    """
    t0 = time.perf_counter()
    errors: list[str] = []
    kind = "INVALID"
    size = 0
    try:
        if isinstance(cert, Mapping):
            cert = certificate_from_dict(cert)
        kind = cert.kind
        size = cert.size()
        gp = ground if isinstance(ground, GroundProblem) else ground_problem(ground)
        if _check_binding(cert, gp, errors):
            if root_state is not None and cert.root_state != root_state:
                errors.append("Certificate root_state differs from the claimed state.")
            else:
                ops = _op_masks(gp)
                if isinstance(cert, FactClosureCertificate):
                    _check_fact_closure(cert, gp, ops, errors)
                elif isinstance(cert, (WeakInductiveSetCertificate, ContingentInductiveSetCertificate)):
                    _check_inductive(cert, gp, ops, errors)
                else:
                    errors.append(f"Unsupported certificate type {type(cert).__name__}.")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        errors.append(f"Malformed certificate: {exc}")
    return CertificateCheck(
        valid=not errors,
        kind=kind,
        errors=tuple(errors),
        size=size,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def certificate_covers_instance(trace: ExecutionTrace, kind: str) -> bool:
    """Return True iff a valid certificate of `kind` at the trace's final state also proves
    the instance unsolvable in its hidden world.

    This holds for FactClosure and WeakInductiveSet certificates (no plan under ANY world
    consistent with the final state) when the trace performed no ACTION: such a prefix
    leaves the world unchanged and only adds true knowledge, and any plan from the initial
    state stays executable, with the same outcomes, from a state that knows more. A
    ContingentInductiveSet only rules out strong policies, and a prefix with actions may
    have walked into an avoidable dead end, so neither is covered.
    """
    if kind not in (KIND_FACT_CLOSURE, KIND_WEAK_INDUCTIVE):
        return False
    return all(step.kind is StepKind.ORACLE for step in trace.steps)


# ---------------------------------------------------------------------------
# Certificate extraction (this part searches; the checker above does not)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CertificateBudget:
    """Limits for certificate extraction."""

    max_states: int = 200_000
    max_time_sec: float = 30.0


def _fact_closure(gp: GroundProblem, ops: _OpMasks, root: EpistemicState) -> tuple[int, int]:
    root_t, root_f = state_to_masks(root)
    root_unknown = ~(root_t | root_f)
    r_t, r_f = root_t, root_f
    changed = True
    while changed:
        changed = False
        for req_t, req_f, add, dele in ops.actions:
            if (req_t & ~r_t) or (req_f & ~r_f):
                continue
            if (add & ~r_t) or (dele & ~r_f):
                r_t |= add
                r_f |= dele
                changed = True
        for req_t, req_f, obs_bits in ops.oracles:
            if (req_t & ~r_t) or (req_f & ~r_f):
                continue
            for bit in obs_bits:
                if bit & root_unknown and (not (bit & r_t) or not (bit & r_f)):
                    r_t |= bit
                    r_f |= bit
                    changed = True
    return r_t, r_f


def _successors(
    ops: _OpMasks, t_mask: int, f_mask: int
) -> tuple[list[tuple[int, int]], list[tuple[int, list[tuple[tuple[int, int], tuple[tuple[int, bool], ...]]]]]]:
    """Return action successors and, per revealing oracle, its (outcome state, assignment) list."""
    act_succ: list[tuple[int, int]] = []
    for req_t, req_f, add, dele in ops.actions:
        if (req_t & ~t_mask) or (req_f & ~f_mask):
            continue
        act_succ.append(((t_mask | add) & ~dele, (f_mask | dele) & ~add))
    known = t_mask | f_mask
    orc_groups = []
    for o_idx, (req_t, req_f, obs_bits) in enumerate(ops.oracles):
        if (req_t & ~t_mask) or (req_f & ~f_mask):
            continue
        unknown_bits = sorted({bit for bit in obs_bits if not (bit & known)})
        if not unknown_bits:
            continue
        outcomes = []
        for outcome in product((True, False), repeat=len(unknown_bits)):
            nt = t_mask
            nf = f_mask
            for bit, is_true in zip(unknown_bits, outcome):
                if is_true:
                    nt |= bit
                else:
                    nf |= bit
            outcomes.append(((nt, nf), tuple(zip(unknown_bits, outcome))))
        orc_groups.append((o_idx, outcomes))
    return act_succ, orc_groups


def _is_goal(ops: _OpMasks, t_mask: int, f_mask: int) -> bool:
    return not ((ops.goal_t & ~t_mask) or (ops.goal_f & ~f_mask))


def extract_unsolvability_certificate(
    ground: GroundProblem | Problem,
    root_state: EpistemicState | None = None,
    mode: CertificateMode = "weak",
    budget: CertificateBudget | None = None,
) -> UnsolvabilityCertificate | None:
    """Emit a standalone unsolvability certificate rooted at `root_state`, or None.

    Tries, in order: a `FactClosureCertificate` (delete relaxation); the full reachable
    knowledge-state set as a `WeakInductiveSetCertificate` when it contains no goal
    state (valid in both modes, since no optimistic plan implies no contingent policy);
    and, in ``mode="contingent"``, a `ContingentInductiveSetCertificate` built by backward
    AND-OR labelling of the explored graph. Returns None when the root is solvable in
    the requested sense or the budget runs out.
    """
    if mode not in ("weak", "contingent"):
        raise ValueError(f"mode must be 'weak' or 'contingent', got {mode!r}.")
    b = budget or CertificateBudget()
    t0 = time.perf_counter()
    gp = ground if isinstance(ground, GroundProblem) else ground_problem(ground)
    root = gp.initial_state if root_state is None else root_state
    ops = _op_masks(gp)
    fingerprint = problem_fingerprint(gp.problem)
    n = gp.num_atoms

    r_t, r_f = _fact_closure(gp, ops, root)
    if not _is_goal(ops, r_t, r_f):
        lits = frozenset(
            [(AtomId(a), TruthVal.TRUE) for a in range(n) if r_t >> a & 1]
            + [(AtomId(a), TruthVal.FALSE) for a in range(n) if r_f >> a & 1]
        )
        return FactClosureCertificate(fingerprint, n, root, lits)

    # Forward exploration of the full reachable knowledge-state graph.
    root_m = state_to_masks(root)
    index: dict[tuple[int, int], int] = {root_m: 0}
    order: list[tuple[int, int]] = [root_m]
    act_edges: list[list[int]] = []
    orc_edges: list[list[tuple[int, list[tuple[int, tuple[tuple[int, bool], ...]]]]]] = []
    goal_ids: set[int] = set()
    queue: deque[int] = deque([0])
    while queue:
        if (time.perf_counter() - t0) > b.max_time_sec:
            return None
        sid = queue.popleft()
        t_mask, f_mask = order[sid]
        while len(act_edges) <= sid:
            act_edges.append([])
            orc_edges.append([])
        if _is_goal(ops, t_mask, f_mask):
            goal_ids.add(sid)
            if mode == "weak":
                return None
            continue
        act_succ, orc_groups = _successors(ops, t_mask, f_mask)
        for succ in act_succ:
            if succ not in index:
                if len(order) >= b.max_states:
                    return None
                index[succ] = len(order)
                order.append(succ)
                queue.append(index[succ])
            act_edges[sid].append(index[succ])
        for o_idx, outcomes in orc_groups:
            group = []
            for succ, assign in outcomes:
                if succ not in index:
                    if len(order) >= b.max_states:
                        return None
                    index[succ] = len(order)
                    order.append(succ)
                    queue.append(index[succ])
                group.append((index[succ], assign))
            orc_edges[sid].append((o_idx, group))

    if not goal_ids:
        return WeakInductiveSetCertificate(
            fingerprint, n, root, tuple(masks_to_state(t, f, n) for t, f in order)
        )

    # Backward AND-OR labelling: winning = least fixpoint (goal | some action -> win |
    # some oracle with every outcome -> win).
    preds: list[list[tuple[int, int]]] = [[] for _ in order]  # succ -> (pred, group or -1)
    remaining: dict[tuple[int, int], int] = {}
    for sid in range(len(order)):
        for succ in act_edges[sid]:
            preds[succ].append((sid, -1))
        for g_idx, (_o_idx, group) in enumerate(orc_edges[sid]):
            remaining[(sid, g_idx)] = len(group)
            for succ, _assign in group:
                preds[succ].append((sid, g_idx))
    winning: set[int] = set(goal_ids)
    work: deque[int] = deque(goal_ids)
    while work:
        sid = work.popleft()
        for pred, g_idx in preds[sid]:
            if pred in winning:
                continue
            if g_idx >= 0:
                remaining[(pred, g_idx)] -= 1
                if remaining[(pred, g_idx)] > 0:
                    continue
            winning.add(pred)
            work.append(pred)
    if 0 in winning:
        return None  # a strong contingent policy exists from the root

    # Keep only the part of the losing region the adversary actually needs.
    kept: dict[int, int] = {0: 0}
    kept_order = [0]
    witnesses_raw: list[tuple[int, int, tuple[tuple[int, bool], ...]]] = []
    work = deque([0])
    while work:
        sid = work.popleft()
        nexts = list(act_edges[sid])
        for o_idx, group in orc_edges[sid]:
            succ, assign = next((s, a) for s, a in group if s not in winning)
            witnesses_raw.append((sid, o_idx, assign))
            nexts.append(succ)
        for succ in nexts:
            if succ not in kept:
                kept[succ] = len(kept_order)
                kept_order.append(succ)
                work.append(succ)
    witnesses: dict[tuple[int, OracleId], tuple[tuple[AtomId, TruthVal], ...]] = {}
    for sid, o_idx, assign in witnesses_raw:
        witnesses[(kept[sid], OracleId(o_idx))] = tuple(
            (AtomId(bit.bit_length() - 1), TruthVal.from_bool(is_true)) for bit, is_true in assign
        )
    return ContingentInductiveSetCertificate(
        fingerprint,
        n,
        root,
        tuple(masks_to_state(*order[sid], n) for sid in kept_order),
        witnesses,
    )
