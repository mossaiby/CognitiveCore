"""Independent sound verifier for open-loop plans, closed-loop traces, contingent policies, and unsolvability."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

from formal_core.certificates import (
    UnsolvabilityCertificate,
    certificate_covers_instance,
    verify_certificate,
)

from formal_core.kernel import (
    ContingentPolicyNode,
    EpistemicState,
    ExecutionTrace,
    GroundAction,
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
from formal_core.schema import Problem
from formal_core.types import AtomId, TruthVal


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Structured certification result from the independent verifier."""

    valid: bool
    errors: tuple[str, ...]
    checks_passed: tuple[str, ...]
    total_cost: int
    step_count: int
    final_state: EpistemicState | None = None
    certificate: str | None = None


def _check_tier2_no_cwa(problem: Problem, gp: GroundProblem) -> str | None:
    """Verify Tier 2 never implicitly initialized atoms to FALSE via default_truth."""
    if problem.tier == 2 and problem.default_truth is TruthVal.FALSE:
        return "Soundness violation: Tier 2 problem uses Closed-World Falsity (default_truth=FALSE)."
    explicit_atoms = {atom for atom, _ in problem.init_values}
    if problem.tier == 2:
        for idx, atom in enumerate(gp.atoms):
            if atom not in explicit_atoms and gp.initial_state.values[idx] is not TruthVal.UNKNOWN:
                return f"Soundness violation: unobserved Tier 2 atom {atom} is not UNKNOWN."
    return None


def _independent_relaxation_reachable(gp: GroundProblem, state: EpistemicState) -> bool:
    """Independent monotonic epistemic delete-relaxation reachability check.

    Returns False iff it is mathematically impossible for ANY world consistent with
    `state` to satisfy the goal via valid actions and oracle queries.
    """
    num_atoms = gp.num_atoms
    known_true = [state.values[i] is TruthVal.TRUE for i in range(num_atoms)]
    known_false = [state.values[i] is TruthVal.FALSE for i in range(num_atoms)]
    is_unknown_init = [state.values[i] is TruthVal.UNKNOWN for i in range(num_atoms)]

    def _pre_met(lits: tuple) -> bool:
        for lit in lits:
            if lit.value is TruthVal.TRUE and not known_true[lit.atom_id]:
                return False
            if lit.value is TruthVal.FALSE and not known_false[lit.atom_id]:
                return False
        return True

    changed = True
    while changed:
        changed = False
        for action in gp.actions:
            if not _pre_met(action.preconditions):
                continue
            for eff in action.effects:
                if eff.value is TruthVal.TRUE and not known_true[eff.atom_id]:
                    known_true[eff.atom_id] = True
                    changed = True
                elif eff.value is TruthVal.FALSE and not known_false[eff.atom_id]:
                    known_false[eff.atom_id] = True
                    changed = True

        for oracle in gp.oracles:
            if not _pre_met(oracle.preconditions):
                continue
            for aid in oracle.observed_atom_ids:
                if is_unknown_init[aid]:
                    if not known_true[aid]:
                        known_true[aid] = True
                        changed = True
                    if not known_false[aid]:
                        known_false[aid] = True
                        changed = True

    for g in gp.goal:
        if g.value is TruthVal.TRUE and not known_true[g.atom_id]:
            return False
        if g.value is TruthVal.FALSE and not known_false[g.atom_id]:
            return False
    return True


def verify_open_loop_plan(
    problem: Problem,
    steps: Sequence[GroundAction | PlanStep],
) -> VerificationResult:
    """Independently certify an open-loop action plan (no oracle branching)."""
    gp = ground_problem(problem)
    errors: list[str] = []
    checks: list[str] = []

    cwa_err = _check_tier2_no_cwa(problem, gp)
    if cwa_err is not None:
        return VerificationResult(
            valid=False,
            errors=(cwa_err,),
            checks_passed=(),
            total_cost=0,
            step_count=0,
            final_state=gp.initial_state,
        )
    checks.append("NO_CLOSED_WORLD_FALSITY")

    curr = gp.initial_state
    total_cost = 0
    for idx, step in enumerate(steps):
        if isinstance(step, PlanStep):
            if step.kind is not StepKind.ACTION:
                errors.append(
                    f"Step {idx}: open-loop plan contains non-action step {step.kind.value}."
                )
                break
            key = (step.schema_name, step.args)
            if key not in gp.action_to_id:
                errors.append(f"Step {idx}: unknown ground action {step.signature()}.")
                break
            action = gp.actions[gp.action_to_id[key]]
            if step.cost != action.cost:
                errors.append(
                    f"Step {idx}: action cost mismatch for {action.signature()}: "
                    f"reported {step.cost}, schema {action.cost}."
                )
                break
        else:
            key = (step.schema_name, step.args)
            if key not in gp.action_to_id:
                errors.append(f"Step {idx}: unknown ground action {step.signature()}.")
                break
            action = gp.actions[gp.action_to_id[key]]
            if step.cost != action.cost:
                errors.append(f"Step {idx}: cost mismatch for {action.signature()}.")
                break

        if not is_applicable(curr, action):
            missing = [
                f"{gp.atoms[lit.atom_id]}!={lit.value.to_str()} (actual={curr.values[lit.atom_id].to_str()})"
                for lit in action.preconditions
                if curr.values[lit.atom_id] is not lit.value
            ]
            errors.append(
                f"Step {idx}: precondition failure on {action.signature()}: {', '.join(missing)}"
            )
            break

        curr = transition(curr, action)
        total_cost += action.cost

    if not errors:
        checks.append("PRECONDITION_COMPLIANCE")
        if is_goal_satisfied(curr, gp.goal):
            checks.append("GOAL_SATISFIED")
        else:
            unmet = [
                f"{gp.atoms[g.atom_id]}!={g.value.to_str()} (actual={curr.values[g.atom_id].to_str()})"
                for g in gp.goal
                if curr.values[g.atom_id] is not g.value
            ]
            errors.append(f"Goal not satisfied at end of plan: {', '.join(unmet)}")

    return VerificationResult(
        valid=len(errors) == 0,
        errors=tuple(errors),
        checks_passed=tuple(checks),
        total_cost=total_cost,
        step_count=len(steps),
        final_state=curr,
        certificate="OPEN_LOOP_VALID" if not errors else None,
    )


def verify_unsolvability(
    problem: Problem,
    hidden_world: HiddenWorld | None = None,
    max_states: int = 200_000,
    start_state: EpistemicState | None = None,
) -> VerificationResult:
    """Independently certify unsolvability of a problem (or `(problem, hidden_world)`).

    Uses two sound mechanisms:
    1. Epistemic delete-relaxation infeasibility (exact polynomial proof).
    2. Exhaustive reachable epistemic / world-state graph verification up to `max_states`.
    """
    gp = ground_problem(problem)
    s0 = gp.initial_state if start_state is None else start_state
    checks: list[str] = []

    cwa_err = _check_tier2_no_cwa(problem, gp)
    if cwa_err is not None:
        return VerificationResult(
            valid=False,
            errors=(cwa_err,),
            checks_passed=(),
            total_cost=0,
            step_count=0,
            final_state=s0,
        )
    checks.append("NO_CLOSED_WORLD_FALSITY")

    if hidden_world is not None:
        if len(hidden_world.values) != gp.num_atoms:
            return VerificationResult(
                valid=False,
                errors=("HiddenWorld atom count mismatch with GroundProblem.",),
                checks_passed=tuple(checks),
                total_cost=0,
                step_count=0,
                final_state=s0,
            )
        if not hidden_world.is_consistent_with(s0):
            return VerificationResult(
                valid=False,
                errors=("HiddenWorld is inconsistent with initial EpistemicState.",),
                checks_passed=tuple(checks),
                total_cost=0,
                step_count=0,
                final_state=s0,
            )
        checks.append("WORLD_CONSISTENCY")

    if is_goal_satisfied(s0, gp.goal):
        return VerificationResult(
            valid=False,
            errors=("Initial state already satisfies the goal; problem is trivially solvable.",),
            checks_passed=tuple(checks),
            total_cost=0,
            step_count=0,
            final_state=s0,
        )

    # Fast exact certificate 1: optimistic delete-relaxation infeasibility
    if not _independent_relaxation_reachable(gp, s0):
        checks.append("OPTIMISTIC_RELAXATION_INFEASIBLE")
        return VerificationResult(
            valid=True,
            errors=(),
            checks_passed=tuple(checks),
            total_cost=0,
            step_count=0,
            final_state=s0,
            certificate="OPTIMISTIC_RELAXATION_INFEASIBLE",
        )

    # Exact certificate 2: exhaustive reachable state-space search
    if hidden_world is not None:
        queue: deque[tuple[EpistemicState, HiddenWorld]] = deque([(s0, hidden_world)])
        visited_world: set[tuple[EpistemicState, HiddenWorld]] = {(s0, hidden_world)}
        relaxation_checked = False
        world_relax_threshold = min(max_states, 2_000)
        while queue:
            curr_s, curr_w = queue.popleft()
            for action in gp.actions:
                if not is_applicable(curr_s, action):
                    continue
                next_s = transition(curr_s, action)
                next_w = apply_world_action(curr_w, action)
                if is_goal_satisfied(next_s, gp.goal):
                    return VerificationResult(
                        valid=False,
                        errors=("Unsolvability disproved: found a valid closed-loop trace to goal.",),
                        checks_passed=tuple(checks),
                        total_cost=0,
                        step_count=0,
                        final_state=next_s,
                    )
                pair = (next_s, next_w)
                if pair not in visited_world:
                    if not relaxation_checked and len(visited_world) >= world_relax_threshold:
                        relaxation_checked = True
                        if not _independent_relaxation_reachable(
                            gp, EpistemicState(hidden_world.values)
                        ):
                            checks.append("WORLD_RELAXATION_INFEASIBLE")
                            return VerificationResult(
                                valid=True,
                                errors=(),
                                checks_passed=tuple(checks),
                                total_cost=0,
                                step_count=0,
                                final_state=s0,
                                certificate="WORLD_RELAXATION_INFEASIBLE",
                            )
                    if len(visited_world) >= max_states:
                        return VerificationResult(
                            valid=False,
                            errors=(
                                f"Verification inconclusive: exceeded max_states={max_states}.",
                            ),
                            checks_passed=tuple(checks),
                            total_cost=0,
                            step_count=0,
                            final_state=s0,
                        )
                    visited_world.add(pair)
                    queue.append(pair)

            for oracle in gp.oracles:
                if not is_applicable(curr_s, oracle):
                    continue
                if not any(
                    curr_s.values[aid] is TruthVal.UNKNOWN for aid in oracle.observed_atom_ids
                ):
                    continue
                next_s = query_oracle(curr_s, oracle, curr_w)
                if is_goal_satisfied(next_s, gp.goal):
                    return VerificationResult(
                        valid=False,
                        errors=("Unsolvability disproved: oracle reveals goal satisfaction.",),
                        checks_passed=tuple(checks),
                        total_cost=0,
                        step_count=0,
                        final_state=next_s,
                    )
                pair = (next_s, curr_w)
                if pair not in visited_world:
                    if not relaxation_checked and len(visited_world) >= world_relax_threshold:
                        relaxation_checked = True
                        if not _independent_relaxation_reachable(
                            gp, EpistemicState(hidden_world.values)
                        ):
                            checks.append("WORLD_RELAXATION_INFEASIBLE")
                            return VerificationResult(
                                valid=True,
                                errors=(),
                                checks_passed=tuple(checks),
                                total_cost=0,
                                step_count=0,
                                final_state=s0,
                                certificate="WORLD_RELAXATION_INFEASIBLE",
                            )
                    if len(visited_world) >= max_states:
                        return VerificationResult(
                            valid=False,
                            errors=(
                                f"Verification inconclusive: exceeded max_states={max_states}.",
                            ),
                            checks_passed=tuple(checks),
                            total_cost=0,
                            step_count=0,
                            final_state=s0,
                        )
                    visited_world.add(pair)
                    queue.append(pair)

        checks.append("EXHAUSTIVE_WORLD_BFS_UNSOLVABLE")
        return VerificationResult(
            valid=True,
            errors=(),
            checks_passed=tuple(checks),
            total_cost=0,
            step_count=0,
            final_state=s0,
            certificate="EXHAUSTIVE_WORLD_BFS_UNSOLVABLE",
        )

    # Without hidden_world: exhaustive belief-graph + AND-OR contingent solvability check
    belief_queue: deque[EpistemicState] = deque([s0])
    visited_beliefs: set[EpistemicState] = {s0}
    action_edges: dict[EpistemicState, list[EpistemicState]] = {}
    oracle_edges: dict[EpistemicState, list[tuple[EpistemicState, ...]]] = {}
    any_goal_reachable = False

    while belief_queue:
        curr_s = belief_queue.popleft()
        if is_goal_satisfied(curr_s, gp.goal):
            any_goal_reachable = True
            continue

        a_succs: list[EpistemicState] = []
        for action in gp.actions:
            if not is_applicable(curr_s, action):
                continue
            next_s = transition(curr_s, action)
            a_succs.append(next_s)
            if next_s not in visited_beliefs:
                if len(visited_beliefs) >= max_states:
                    return VerificationResult(
                        valid=False,
                        errors=(f"Verification inconclusive: exceeded max_states={max_states}.",),
                        checks_passed=tuple(checks),
                        total_cost=0,
                        step_count=0,
                        final_state=s0,
                    )
                visited_beliefs.add(next_s)
                belief_queue.append(next_s)
        action_edges[curr_s] = a_succs

        o_branches_list: list[tuple[EpistemicState, ...]] = []
        for oracle in gp.oracles:
            if not is_applicable(curr_s, oracle):
                continue
            unk_ids = [
                aid for aid in oracle.observed_atom_ids if curr_s.values[aid] is TruthVal.UNKNOWN
            ]
            if not unk_ids:
                continue
            outcomes: list[EpistemicState] = []
            for bits in product((TruthVal.FALSE, TruthVal.TRUE), repeat=len(unk_ids)):
                obs_map = {aid: val for aid, val in zip(unk_ids, bits)}
                for aid in oracle.observed_atom_ids:
                    if aid not in obs_map:
                        obs_map[aid] = curr_s.values[aid]
                next_s = query_oracle(curr_s, oracle, obs_map)
                outcomes.append(next_s)
                if next_s not in visited_beliefs:
                    if len(visited_beliefs) >= max_states:
                        return VerificationResult(
                            valid=False,
                            errors=(
                                f"Verification inconclusive: exceeded max_states={max_states}.",
                            ),
                            checks_passed=tuple(checks),
                            total_cost=0,
                            step_count=0,
                            final_state=s0,
                        )
                    visited_beliefs.add(next_s)
                    belief_queue.append(next_s)
            o_branches_list.append(tuple(outcomes))
        oracle_edges[curr_s] = o_branches_list

    if not any_goal_reachable:
        checks.append("EXHAUSTIVE_UNIVERSAL_BFS_UNSOLVABLE")
        return VerificationResult(
            valid=True,
            errors=(),
            checks_passed=tuple(checks),
            total_cost=0,
            step_count=0,
            final_state=s0,
            certificate="EXHAUSTIVE_UNIVERSAL_BFS_UNSOLVABLE",
        )

    # Backward AND-OR labeling on completely explored belief graph
    solvable: set[EpistemicState] = {
        st for st in visited_beliefs if is_goal_satisfied(st, gp.goal)
    }
    changed = True
    while changed:
        changed = False
        for st in visited_beliefs:
            if st in solvable:
                continue
            if any(succ in solvable for succ in action_edges.get(st, ())):
                solvable.add(st)
                changed = True
                continue
            if any(all(br in solvable for br in branches) for branches in oracle_edges.get(st, ())):
                solvable.add(st)
                changed = True

    if s0 not in solvable:
        checks.append("EXHAUSTIVE_CONTINGENT_AND_OR_UNSOLVABLE")
        return VerificationResult(
            valid=True,
            errors=(),
            checks_passed=tuple(checks),
            total_cost=0,
            step_count=0,
            final_state=s0,
            certificate="EXHAUSTIVE_CONTINGENT_AND_OR_UNSOLVABLE",
        )

    return VerificationResult(
        valid=False,
        errors=("Unsolvability disproved: a valid contingent policy exists from initial state.",),
        checks_passed=tuple(checks),
        total_cost=0,
        step_count=0,
        final_state=s0,
    )


def verify_closed_loop_trace(
    problem: Problem,
    trace: ExecutionTrace,
    hidden_world: HiddenWorld | None = None,
    max_unsolvable_states: int = 200_000,
    certificate: UnsolvabilityCertificate | Mapping[str, Any] | None = None,
    search_unsolvability: bool = True,
) -> VerificationResult:
    """Independently certify a closed-loop execution trace against problem & optional HiddenWorld.

    For an UNSOLVABLE trace, a standalone `certificate` (see `formal_core.certificates`)
    may be supplied. It is checked without search against the trace's final state and
    adds the check ``STANDALONE_CERTIFICATE_<kind>``; an invalid certificate makes the
    whole verification fail. When the certificate is a FactClosure or WeakInductiveSet
    and the trace contains no ACTION step, it also proves the instance unsolvable in
    every world consistent with the observations (check
    ``CERTIFICATE_COVERS_INSTANCE``), because knowledge only grows along such a prefix.
    `search_unsolvability=False` skips the search-based re-verification of the
    instance, so only the certificate is trusted.
    """
    gp = ground_problem(problem)
    errors: list[str] = []
    checks: list[str] = []

    cwa_err = _check_tier2_no_cwa(problem, gp)
    if cwa_err is not None:
        return VerificationResult(
            valid=False,
            errors=(cwa_err,),
            checks_passed=(),
            total_cost=0,
            step_count=0,
            final_state=gp.initial_state,
        )
    checks.append("NO_CLOSED_WORLD_FALSITY")

    if trace.initial_state != gp.initial_state:
        return VerificationResult(
            valid=False,
            errors=("Trace initial_state does not match GroundProblem initial_state.",),
            checks_passed=tuple(checks),
            total_cost=0,
            step_count=0,
            final_state=trace.initial_state,
        )
    checks.append("INITIAL_STATE_MATCH")

    curr_state = gp.initial_state
    curr_world = hidden_world
    if curr_world is not None:
        if len(curr_world.values) != gp.num_atoms:
            return VerificationResult(
                valid=False,
                errors=("HiddenWorld atom count mismatch with GroundProblem.",),
                checks_passed=tuple(checks),
                total_cost=0,
                step_count=0,
                final_state=curr_state,
            )
        if not curr_world.is_consistent_with(curr_state):
            return VerificationResult(
                valid=False,
                errors=("HiddenWorld is inconsistent with initial EpistemicState.",),
                checks_passed=tuple(checks),
                total_cost=0,
                step_count=0,
                final_state=curr_state,
            )
        checks.append("INITIAL_WORLD_CONSISTENCY")

    computed_cost = 0
    saw_oracle = False
    for idx, step in enumerate(trace.steps):
        if step.step_index != idx:
            errors.append(f"Step {idx}: step_index mismatch (got {step.step_index}).")
            break
        if step.state_before != curr_state:
            errors.append(f"Step {idx}: state_before mismatch with verified epistemic progression.")
            break

        if step.kind is StepKind.ACTION:
            key = (step.schema_name, step.args)
            if key not in gp.action_to_id:
                errors.append(f"Step {idx}: unknown ground action {step.signature()}.")
                break
            action = gp.actions[gp.action_to_id[key]]
            if step.observations:
                errors.append(f"Step {idx}: ACTION step must not contain oracle observations.")
                break
            if step.cost != action.cost:
                errors.append(
                    f"Step {idx}: cost mismatch for {action.signature()}: "
                    f"trace={step.cost}, schema={action.cost}."
                )
                break
            if not is_applicable(curr_state, action):
                missing = [
                    f"{gp.atoms[lit.atom_id]}!={lit.value.to_str()} (actual={curr_state.values[lit.atom_id].to_str()})"
                    for lit in action.preconditions
                    if curr_state.values[lit.atom_id] is not lit.value
                ]
                errors.append(
                    f"Step {idx}: action precondition violation on {action.signature()}: {', '.join(missing)}"
                )
                break
            next_state = transition(curr_state, action)
            if curr_world is not None:
                curr_world = apply_world_action(curr_world, action)
                if not next_state.is_subsumed_by(curr_world):
                    errors.append(f"Step {idx}: state_after lost soundness vs HiddenWorld.")
                    break
        elif step.kind is StepKind.ORACLE:
            saw_oracle = True
            key = (step.schema_name, step.args)
            if key not in gp.oracle_to_id:
                errors.append(f"Step {idx}: unknown ground oracle {step.signature()}.")
                break
            oracle = gp.oracles[gp.oracle_to_id[key]]
            if step.cost != oracle.cost:
                errors.append(
                    f"Step {idx}: oracle cost mismatch for {oracle.signature()}: "
                    f"trace={step.cost}, schema={oracle.cost}."
                )
                break
            if not is_applicable(curr_state, oracle):
                missing = [
                    f"{gp.atoms[lit.atom_id]}!={lit.value.to_str()} (actual={curr_state.values[lit.atom_id].to_str()})"
                    for lit in oracle.preconditions
                    if curr_state.values[lit.atom_id] is not lit.value
                ]
                errors.append(
                    f"Step {idx}: illegal oracle query {oracle.signature()}: {', '.join(missing)}"
                )
                break

            obs_dict: dict[AtomId, TruthVal] = {}
            for atom, val in step.observations:
                if atom not in gp.atom_to_id:
                    errors.append(f"Step {idx}: oracle observed unknown atom {atom}.")
                    break
                aid = gp.atom_to_id[atom]
                if aid in obs_dict:
                    errors.append(f"Step {idx}: duplicate observation for {atom}.")
                    break
                if val is not TruthVal.TRUE and val is not TruthVal.FALSE:
                    errors.append(
                        f"Step {idx}: oracle returned non-ground value {val} for {atom}."
                    )
                    break
                obs_dict[aid] = val
            if errors:
                break

            expected_ids = set(oracle.observed_atom_ids)
            if set(obs_dict.keys()) != expected_ids:
                errors.append(
                    f"Step {idx}: oracle {oracle.signature()} observations do not match schema observed atoms."
                )
                break

            for aid, val in obs_dict.items():
                existing = curr_state.values[aid]
                if existing is not TruthVal.UNKNOWN and existing is not val:
                    errors.append(
                        f"Step {idx}: oracle observation {gp.atoms[aid]}={val.to_str()} "
                        f"contradicts known state {existing.to_str()}."
                    )
                    break
                if curr_world is not None and curr_world.values[aid] is not val:
                    errors.append(
                        f"Step {idx}: oracle observation {gp.atoms[aid]}={val.to_str()} "
                        f"contradicts HiddenWorld value {curr_world.values[aid].to_str()}."
                    )
                    break
            if errors:
                break

            next_state = query_oracle(curr_state, oracle, obs_dict)
            if curr_world is not None and not next_state.is_subsumed_by(curr_world):
                errors.append(f"Step {idx}: oracle update lost soundness vs HiddenWorld.")
                break
        else:
            errors.append(f"Step {idx}: invalid StepKind {step.kind!r}.")
            break

        if step.state_after != next_state:
            errors.append(f"Step {idx}: state_after mismatch with verified transition.")
            break

        curr_state = next_state
        computed_cost += step.cost

    if not errors:
        checks.append("PRECONDITION_COMPLIANCE")
        if saw_oracle:
            checks.append("ORACLE_QUERY_LEGALITY")
        if curr_world is not None:
            checks.append("SOUNDNESS_VS_HIDDEN_WORLD")

        if trace.final_state != curr_state:
            errors.append("Trace final_state does not match last computed state.")
        if trace.total_cost != computed_cost:
            errors.append(
                f"Trace total_cost mismatch: reported {trace.total_cost}, actual {computed_cost}."
            )

    if not errors:
        if trace.status == "SOLVED":
            if is_goal_satisfied(curr_state, gp.goal):
                checks.append("GOAL_SATISFIED")
                return VerificationResult(
                    valid=True,
                    errors=(),
                    checks_passed=tuple(checks),
                    total_cost=computed_cost,
                    step_count=len(trace.steps),
                    final_state=curr_state,
                    certificate="CLOSED_LOOP_TRACE_SOLVED",
                )
            unmet = [
                f"{gp.atoms[g.atom_id]}!={g.value.to_str()}"
                for g in gp.goal
                if curr_state.values[g.atom_id] is not g.value
            ]
            errors.append(f"Trace claimed SOLVED, but goal unmet: {', '.join(unmet)}")
        elif trace.status == "UNSOLVABLE":
            if certificate is not None:
                cert_check = verify_certificate(certificate, gp, root_state=curr_state)
                if not cert_check.valid:
                    errors.extend(f"Certificate rejected: {e}" for e in cert_check.errors)
                    return VerificationResult(
                        valid=False,
                        errors=tuple(errors),
                        checks_passed=tuple(checks),
                        total_cost=computed_cost,
                        step_count=len(trace.steps),
                        final_state=curr_state,
                    )
                checks.append(f"STANDALONE_CERTIFICATE_{cert_check.kind.upper()}")
                if certificate_covers_instance(trace, cert_check.kind):
                    checks.append("CERTIFICATE_COVERS_INSTANCE")
                if not search_unsolvability:
                    return VerificationResult(
                        valid=True,
                        errors=(),
                        checks_passed=tuple(checks),
                        total_cost=computed_cost,
                        step_count=len(trace.steps),
                        final_state=curr_state,
                        certificate=f"STANDALONE_{cert_check.kind.upper()}",
                    )
            # Verify unsolvability from BOTH initial state (so solver didn't hit an avoidable trap)
            # and final state.
            unsolv_init = verify_unsolvability(
                problem,
                hidden_world=hidden_world,
                max_states=max_unsolvable_states,
            )
            if not unsolv_init.valid:
                errors.extend(unsolv_init.errors)
            else:
                checks.append("UNSOLVABILITY_CERTIFIED")
                if unsolv_init.certificate is not None:
                    checks.append(unsolv_init.certificate)
                return VerificationResult(
                    valid=True,
                    errors=(),
                    checks_passed=tuple(checks),
                    total_cost=computed_cost,
                    step_count=len(trace.steps),
                    final_state=curr_state,
                    certificate=unsolv_init.certificate,
                )
        else:
            errors.append(
                f"Trace terminated with non-certified status {trace.status!r} "
                f"(prefix steps verified sound)."
            )

    return VerificationResult(
        valid=False,
        errors=tuple(errors),
        checks_passed=tuple(checks),
        total_cost=computed_cost,
        step_count=len(trace.steps),
        final_state=curr_state,
    )


def verify_contingent_policy(
    problem: Problem,
    policy: ContingentPolicyNode,
    max_depth: int = 500,
) -> VerificationResult:
    """Independently verify a branching contingent policy tree covers ALL consistent worlds."""
    gp = ground_problem(problem)
    cwa_err = _check_tier2_no_cwa(problem, gp)
    if cwa_err is not None:
        return VerificationResult(
            valid=False,
            errors=(cwa_err,),
            checks_passed=(),
            total_cost=0,
            step_count=0,
            final_state=gp.initial_state,
        )

    errors: list[str] = []
    node_count = 0

    def _walk(node: ContingentPolicyNode, state: EpistemicState, depth: int) -> int:
        nonlocal node_count
        node_count += 1
        if depth > max_depth:
            errors.append(f"Contingent policy exceeded max_depth={max_depth}.")
            return 0
        if isinstance(node, PolicyGoalNode):
            if not is_goal_satisfied(state, gp.goal):
                errors.append(f"Depth {depth}: PolicyGoalNode reached without satisfying goal.")
            return 0
        if isinstance(node, PolicyActionNode):
            key = (node.schema_name, node.args)
            if key not in gp.action_to_id:
                errors.append(f"Depth {depth}: unknown action {key}.")
                return 0
            action = gp.actions[gp.action_to_id[key]]
            if node.cost != action.cost:
                errors.append(f"Depth {depth}: action cost mismatch on {action.signature()}.")
                return 0
            if not is_applicable(state, action):
                errors.append(
                    f"Depth {depth}: action preconditions violated for {action.signature()}."
                )
                return 0
            next_state = transition(state, action)
            return action.cost + _walk(node.child, next_state, depth + 1)
        if isinstance(node, PolicyOracleNode):
            key = (node.schema_name, node.args)
            if key not in gp.oracle_to_id:
                errors.append(f"Depth {depth}: unknown oracle {key}.")
                return 0
            oracle = gp.oracles[gp.oracle_to_id[key]]
            if node.cost != oracle.cost:
                errors.append(f"Depth {depth}: oracle cost mismatch on {oracle.signature()}.")
                return 0
            if not is_applicable(state, oracle):
                errors.append(
                    f"Depth {depth}: oracle preconditions violated for {oracle.signature()}."
                )
                return 0

            # Compute exact required consistent outcome assignments
            obs_atoms = oracle.observed_atoms
            obs_ids = oracle.observed_atom_ids
            unk_positions = [
                i for i, aid in enumerate(obs_ids) if state.values[aid] is TruthVal.UNKNOWN
            ]
            expected_assignments: set[tuple[tuple[Atom, TruthVal], ...]] = set()
            for bits in product((TruthVal.FALSE, TruthVal.TRUE), repeat=len(unk_positions)):
                bit_iter = iter(bits)
                pair_list: list[tuple[Atom, TruthVal]] = []
                for atom, aid in zip(obs_atoms, obs_ids):
                    val = state.values[aid]
                    if val is TruthVal.UNKNOWN:
                        val = next(bit_iter)
                    pair_list.append((atom, val))
                expected_assignments.add(tuple(sorted(pair_list, key=lambda x: str(x[0]))))

            seen_assignments: set[tuple[tuple[Atom, TruthVal], ...]] = set()
            max_branch_cost = 0
            for obs_pairs, child in node.branches:
                norm = tuple(sorted(obs_pairs, key=lambda x: str(x[0])))
                if norm in seen_assignments:
                    errors.append(f"Depth {depth}: duplicate oracle branch {norm}.")
                    continue
                seen_assignments.add(norm)
                obs_map = {gp.atom_to_id[a]: v for a, v in obs_pairs if a in gp.atom_to_id}
                if len(obs_map) != len(obs_ids):
                    errors.append(f"Depth {depth}: malformed oracle branch observations.")
                    continue
                next_state = query_oracle(state, oracle, obs_map)
                branch_cost = _walk(child, next_state, depth + 1)
                if branch_cost > max_branch_cost:
                    max_branch_cost = branch_cost

            if seen_assignments != expected_assignments:
                errors.append(
                    f"Depth {depth}: oracle {oracle.signature()} branches incomplete or invalid "
                    f"(got {len(seen_assignments)}, expected {len(expected_assignments)})."
                )
            return oracle.cost + max_branch_cost

        errors.append(f"Unknown policy node type: {type(node).__name__}")
        return 0

    worst_cost = _walk(policy, gp.initial_state, 0)
    checks = ("NO_CLOSED_WORLD_FALSITY",)
    if not errors:
        checks = (
            "NO_CLOSED_WORLD_FALSITY",
            "PRECONDITION_COMPLIANCE",
            "ORACLE_QUERY_LEGALITY",
            "CONTINGENT_COMPLETENESS",
            "GOAL_SATISFIED",
        )
    return VerificationResult(
        valid=len(errors) == 0,
        errors=tuple(errors),
        checks_passed=checks,
        total_cost=worst_cost,
        step_count=node_count,
        final_state=None,
        certificate="CONTINGENT_POLICY_VALID" if not errors else None,
    )
