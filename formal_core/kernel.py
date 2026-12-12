"""Three-valued typed epistemic planning kernel, grounder, and trace/policy types."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import product
from types import MappingProxyType
from typing import Any

from formal_core.schema import ActionSchema, Domain, OracleSchema, Problem, is_subtype
from formal_core.types import (
    ActionId,
    Atom,
    AtomId,
    GroundLiteral,
    Literal,
    Object,
    ObjectId,
    OracleId,
    TruthVal,
    Type,
)


class KernelError(Exception):
    """Base error for epistemic planning kernel violations."""


class PreconditionError(KernelError, ValueError):
    """Raised when an operator's preconditions are not satisfied in the epistemic state."""


class SoundnessViolationError(KernelError, ValueError):
    """Raised when an operation violates three-valued epistemic soundness."""


class InvalidObservationError(KernelError, ValueError):
    """Raised when an oracle observation is missing, malformed, or UNKNOWN."""


class StepKind(Enum):
    """Execution step discriminator."""

    ACTION = "ACTION"
    ORACLE = "ORACLE"


@dataclass(frozen=True, slots=True)
class EpistemicState:
    """Immutable three-valued epistemic belief state over all interned ground atoms."""

    values: tuple[TruthVal, ...]

    @classmethod
    def validated(cls, values: Sequence[TruthVal]) -> EpistemicState:
        """Construct an EpistemicState validating every element is a TruthVal."""
        checked: list[TruthVal] = []
        for idx, v in enumerate(values):
            if not isinstance(v, TruthVal):
                raise ValueError(f"EpistemicState entry {idx} is not TruthVal: {v!r}")
            checked.append(v)
        return cls(tuple(checked))

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, atom_id: int) -> TruthVal:
        return self.values[atom_id]

    def at(self, atom_id: AtomId) -> TruthVal:
        return self.values[atom_id]

    def unknown_count(self) -> int:
        return sum(1 for v in self.values if v is TruthVal.UNKNOWN)

    def unknown_atom_ids(self) -> tuple[AtomId, ...]:
        return tuple(AtomId(i) for i, v in enumerate(self.values) if v is TruthVal.UNKNOWN)

    def is_complete(self) -> bool:
        return all(v is not TruthVal.UNKNOWN for v in self.values)

    def is_subsumed_by(self, world: HiddenWorld) -> bool:
        """Return True iff every known atom in this epistemic state matches `world`."""
        if len(self.values) != len(world.values):
            return False
        for sv, wv in zip(self.values, world.values):
            if sv is not TruthVal.UNKNOWN and sv is not wv:
                return False
        return True

    def with_updates(self, updates: Sequence[tuple[AtomId, TruthVal]]) -> EpistemicState:
        """Return a new EpistemicState with specified atom assignments updated."""
        buf = list(self.values)
        for atom_id, val in updates:
            buf[atom_id] = val
        return EpistemicState(tuple(buf))

    def to_dict(self, atoms: tuple[Atom, ...], include_unknown: bool = True) -> dict[str, str]:
        """Serialize epistemic state deterministically keyed by canonical atom strings."""
        out: dict[str, str] = {}
        for atom, val in zip(atoms, self.values):
            if include_unknown or val is not TruthVal.UNKNOWN:
                out[str(atom)] = val.to_str()
        return out


@dataclass(frozen=True, slots=True)
class HiddenWorld:
    """Complete two-valued underlying physical world (never exposed to solvers)."""

    values: tuple[TruthVal, ...]

    def __post_init__(self) -> None:
        for idx, v in enumerate(self.values):
            if v is not TruthVal.TRUE and v is not TruthVal.FALSE:
                raise ValueError(
                    f"HiddenWorld entry {idx} must be TRUE or FALSE, got {v!r}."
                )

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, atom_id: int) -> TruthVal:
        return self.values[atom_id]

    def is_consistent_with(self, state: EpistemicState) -> bool:
        """Return True iff `state` is a sound epistemic abstraction of this world."""
        return state.is_subsumed_by(self)

    def to_dict(self, atoms: tuple[Atom, ...]) -> dict[str, str]:
        return {str(atom): val.to_str() for atom, val in zip(atoms, self.values)}


@dataclass(frozen=True, slots=True)
class GroundAction:
    """Interned ground planning action."""

    id: ActionId
    schema_name: str
    args: tuple[str, ...]
    arg_ids: tuple[ObjectId, ...]
    preconditions: tuple[GroundLiteral, ...]
    effects: tuple[GroundLiteral, ...]
    cost: int

    def signature(self) -> str:
        return f"{self.schema_name}({', '.join(self.args)})"


@dataclass(frozen=True, slots=True)
class GroundOracle:
    """Interned ground epistemic sensing oracle."""

    id: OracleId
    schema_name: str
    args: tuple[str, ...]
    arg_ids: tuple[ObjectId, ...]
    preconditions: tuple[GroundLiteral, ...]
    observed_atom_ids: tuple[AtomId, ...]
    observed_atoms: tuple[Atom, ...]
    cost: int

    def signature(self) -> str:
        return f"{self.schema_name}({', '.join(self.args)})"


@dataclass(frozen=True, slots=True)
class GroundProblem:
    """Canonically grounded, integer-indexed planning problem."""

    problem: Problem
    domain: Domain
    objects: tuple[Object, ...]
    object_to_id: Mapping[str, ObjectId]
    atoms: tuple[Atom, ...]
    atom_to_id: Mapping[Atom, AtomId]
    actions: tuple[GroundAction, ...]
    action_to_id: Mapping[tuple[str, tuple[str, ...]], ActionId]
    oracles: tuple[GroundOracle, ...]
    oracle_to_id: Mapping[tuple[str, tuple[str, ...]], OracleId]
    initial_state: EpistemicState
    goal: tuple[GroundLiteral, ...]

    @property
    def num_atoms(self) -> int:
        return len(self.atoms)

    def atom_id(self, atom: Atom) -> AtomId:
        return self.atom_to_id[atom]

    def get_action(self, schema_name: str, args: tuple[str, ...]) -> GroundAction:
        return self.actions[self.action_to_id[(schema_name, args)]]

    def get_oracle(self, schema_name: str, args: tuple[str, ...]) -> GroundOracle:
        return self.oracles[self.oracle_to_id[(schema_name, args)]]


@dataclass(frozen=True, slots=True)
class PlanStep:
    """Single step in a planner's open-loop or optimistic plan."""

    kind: StepKind
    schema_name: str
    args: tuple[str, ...]
    cost: int
    expected_observations: tuple[tuple[Atom, TruthVal], ...] = ()

    def signature(self) -> str:
        return f"{self.schema_name}({', '.join(self.args)})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "schema": self.schema_name,
            "args": list(self.args),
            "cost": self.cost,
            "expected_observations": [
                {"atom": str(a), "value": v.to_str()} for a, v in self.expected_observations
            ],
        }


@dataclass(frozen=True, slots=True)
class TraceStep:
    """Single executed step inside a closed-loop execution trace."""

    step_index: int
    kind: StepKind
    schema_name: str
    args: tuple[str, ...]
    cost: int
    observations: tuple[tuple[Atom, TruthVal], ...]
    state_before: EpistemicState
    state_after: EpistemicState

    def signature(self) -> str:
        return f"{self.schema_name}({', '.join(self.args)})"

    def to_dict(self, atoms: tuple[Atom, ...]) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "kind": self.kind.value,
            "schema": self.schema_name,
            "args": list(self.args),
            "cost": self.cost,
            "observations": [
                {"atom": str(a), "value": v.to_str()} for a, v in self.observations
            ],
            "state_before": self.state_before.to_dict(atoms),
            "state_after": self.state_after.to_dict(atoms),
        }


@dataclass(frozen=True, slots=True)
class ExecutionTrace:
    """Complete closed-loop execution trace suitable for verification and training."""

    problem_name: str
    initial_state: EpistemicState
    steps: tuple[TraceStep, ...]
    final_state: EpistemicState
    status: str
    total_cost: int

    def to_dict(self, atoms: tuple[Atom, ...]) -> dict[str, Any]:
        return {
            "problem_name": self.problem_name,
            "status": self.status,
            "total_cost": self.total_cost,
            "step_count": len(self.steps),
            "initial_state": self.initial_state.to_dict(atoms),
            "steps": [step.to_dict(atoms) for step in self.steps],
            "final_state": self.final_state.to_dict(atoms),
        }


@dataclass(frozen=True, slots=True)
class PolicyGoalNode:
    """Leaf node of a contingent policy tree indicating goal satisfaction."""

    kind: str = "GOAL"


@dataclass(frozen=True, slots=True)
class PolicyActionNode:
    """Action node of a contingent policy tree."""

    schema_name: str
    args: tuple[str, ...]
    cost: int
    child: ContingentPolicyNode


@dataclass(frozen=True, slots=True)
class PolicyOracleNode:
    """Branching oracle node of a contingent policy tree."""

    schema_name: str
    args: tuple[str, ...]
    cost: int
    branches: tuple[tuple[tuple[tuple[Atom, TruthVal], ...], ContingentPolicyNode], ...]


ContingentPolicyNode = PolicyGoalNode | PolicyActionNode | PolicyOracleNode


def _objects_of_type(
    type_name: str,
    objects: tuple[Object, ...],
    type_map: dict[str, Type],
) -> tuple[Object, ...]:
    return tuple(obj for obj in objects if is_subtype(obj.type_name, type_name, type_map))


def _substitute_atom(
    atom: Atom,
    binding: dict[str, str],
) -> Atom:
    return Atom(
        predicate=atom.predicate,
        args=tuple(binding.get(arg, arg) for arg in atom.args),
    )


def _dedup_ground_literals(
    lits: Sequence[GroundLiteral],
) -> tuple[GroundLiteral, ...] | None:
    """Deduplicate literals deterministically; return None if contradictory."""
    seen: dict[AtomId, TruthVal] = {}
    ordered: list[GroundLiteral] = []
    for lit in lits:
        prev = seen.get(lit.atom_id)
        if prev is not None:
            if prev is not lit.value:
                return None
            continue
        seen[lit.atom_id] = lit.value
        ordered.append(lit)
    return tuple(ordered)


def ground_problem(problem: Problem) -> GroundProblem:
    """Canonically ground types, objects, atoms, actions, oracles, initial state, and goal."""
    domain = problem.domain
    type_map = domain.type_map()

    all_objects = tuple(sorted((*domain.constants, *problem.objects), key=lambda o: o.name))
    object_to_id: dict[str, ObjectId] = {
        obj.name: ObjectId(idx) for idx, obj in enumerate(all_objects)
    }

    # Enumerate all well-typed ground atoms in canonical sorted order.
    raw_atoms: list[Atom] = []
    for pred in sorted(domain.predicates, key=lambda p: p.name):
        if pred.arity == 0:
            raw_atoms.append(Atom(predicate=pred.name, args=()))
            continue
        arg_pools = [_objects_of_type(pt, all_objects, type_map) for pt in pred.param_types]
        if any(len(pool) == 0 for pool in arg_pools):
            continue
        for combo in product(*arg_pools):
            raw_atoms.append(Atom(predicate=pred.name, args=tuple(o.name for o in combo)))

    atoms = tuple(sorted(raw_atoms, key=lambda a: (a.predicate, a.args)))
    atom_to_id: dict[Atom, AtomId] = {atom: AtomId(idx) for idx, atom in enumerate(atoms)}

    # Ground action schemas in deterministic sorted order.
    ground_actions: list[GroundAction] = []
    action_to_id: dict[tuple[str, tuple[str, ...]], ActionId] = {}
    for schema in sorted(domain.actions, key=lambda a: a.name):
        if not schema.params:
            bindings_iter: list[tuple[Object, ...]] = [()]
        else:
            param_pools = [
                _objects_of_type(p.type_name, all_objects, type_map) for p in schema.params
            ]
            if any(len(pool) == 0 for pool in param_pools):
                continue
            bindings_iter = list(product(*param_pools))

        for combo in bindings_iter:
            binding = {p.name: obj.name for p, obj in zip(schema.params, combo)}
            pre_raw = [
                GroundLiteral(
                    atom_id=atom_to_id[_substitute_atom(lit.atom, binding)],
                    value=lit.value,
                )
                for lit in schema.preconditions
            ]
            eff_raw = [
                GroundLiteral(
                    atom_id=atom_to_id[_substitute_atom(lit.atom, binding)],
                    value=lit.value,
                )
                for lit in schema.effects
            ]
            pre = _dedup_ground_literals(pre_raw)
            eff = _dedup_ground_literals(eff_raw)
            if pre is None or eff is None:
                # Contradictory ground preconditions or ground effects are ill-formed/inapplicable.
                continue
            args = tuple(obj.name for obj in combo)
            arg_ids = tuple(object_to_id[obj.name] for obj in combo)
            act_id = ActionId(len(ground_actions))
            ga = GroundAction(
                id=act_id,
                schema_name=schema.name,
                args=args,
                arg_ids=arg_ids,
                preconditions=pre,
                effects=eff,
                cost=schema.cost,
            )
            ground_actions.append(ga)
            action_to_id[(schema.name, args)] = act_id

    # Ground oracle schemas in deterministic sorted order.
    ground_oracles: list[GroundOracle] = []
    oracle_to_id: dict[tuple[str, tuple[str, ...]], OracleId] = {}
    for o_schema in sorted(domain.oracles, key=lambda o: o.name):
        if not o_schema.params:
            o_bindings_iter: list[tuple[Object, ...]] = [()]
        else:
            o_pools = [
                _objects_of_type(p.type_name, all_objects, type_map) for p in o_schema.params
            ]
            if any(len(pool) == 0 for pool in o_pools):
                continue
            o_bindings_iter = list(product(*o_pools))

        for combo in o_bindings_iter:
            binding = {p.name: obj.name for p, obj in zip(o_schema.params, combo)}
            pre_raw = [
                GroundLiteral(
                    atom_id=atom_to_id[_substitute_atom(lit.atom, binding)],
                    value=lit.value,
                )
                for lit in o_schema.preconditions
            ]
            pre = _dedup_ground_literals(pre_raw)
            if pre is None:
                continue

            obs_ids: list[AtomId] = []
            obs_atoms: list[Atom] = []
            seen_obs: set[AtomId] = set()
            for raw_atom in o_schema.observed:
                g_atom = _substitute_atom(raw_atom, binding)
                aid = atom_to_id[g_atom]
                if aid not in seen_obs:
                    seen_obs.add(aid)
                    obs_ids.append(aid)
                    obs_atoms.append(g_atom)

            args = tuple(obj.name for obj in combo)
            arg_ids = tuple(object_to_id[obj.name] for obj in combo)
            oid = OracleId(len(ground_oracles))
            go = GroundOracle(
                id=oid,
                schema_name=o_schema.name,
                args=args,
                arg_ids=arg_ids,
                preconditions=pre,
                observed_atom_ids=tuple(obs_ids),
                observed_atoms=tuple(obs_atoms),
                cost=o_schema.cost,
            )
            ground_oracles.append(go)
            oracle_to_id[(o_schema.name, args)] = oid

    # Construct explicit initial EpistemicState (no Closed-World Falsity in Tier 2).
    if problem.tier == 2 and problem.default_truth is TruthVal.FALSE:
        raise SoundnessViolationError(
            "Closed-World Falsity (default_truth=FALSE) is strictly forbidden in Tier 2."
        )
    init_vals = [problem.default_truth] * len(atoms)
    for atom, val in problem.init_values:
        init_vals[atom_to_id[atom]] = val
    initial_state = EpistemicState(tuple(init_vals))

    goal_raw = [
        GroundLiteral(atom_id=atom_to_id[lit.atom], value=lit.value) for lit in problem.goal
    ]
    goal = _dedup_ground_literals(goal_raw)
    if goal is None:
        raise ValueError("Problem goal contains contradictory literals.")

    return GroundProblem(
        problem=problem,
        domain=domain,
        objects=all_objects,
        object_to_id=MappingProxyType(object_to_id),
        atoms=atoms,
        atom_to_id=MappingProxyType(atom_to_id),
        actions=tuple(ground_actions),
        action_to_id=MappingProxyType(action_to_id),
        oracles=tuple(ground_oracles),
        oracle_to_id=MappingProxyType(oracle_to_id),
        initial_state=initial_state,
        goal=goal,
    )


def is_literal_satisfied(state: EpistemicState, literal: GroundLiteral) -> bool:
    """Return True iff `state[literal.atom_id]` explicitly equals `literal.value`.

    When `state[literal.atom_id]` is UNKNOWN, always returns False.
    """
    return state.values[literal.atom_id] is literal.value


def is_applicable(state: EpistemicState, operator: GroundAction | GroundOracle) -> bool:
    """Return True iff every precondition literal holds in `state`."""
    vals = state.values
    for lit in operator.preconditions:
        if vals[lit.atom_id] is not lit.value:
            return False
    return True


def is_goal_satisfied(state: EpistemicState, goal: tuple[GroundLiteral, ...]) -> bool:
    """Return True iff every goal literal holds in `state`."""
    vals = state.values
    for lit in goal:
        if vals[lit.atom_id] is not lit.value:
            return False
    return True


def applicable_actions(state: EpistemicState, gp: GroundProblem) -> tuple[GroundAction, ...]:
    """Return all ground actions applicable in `state` in canonical order."""
    return tuple(act for act in gp.actions if is_applicable(state, act))


def applicable_oracles(
    state: EpistemicState,
    gp: GroundProblem,
    require_unknown: bool = False,
) -> tuple[GroundOracle, ...]:
    """Return all ground oracles applicable in `state` in canonical order."""
    result: list[GroundOracle] = []
    vals = state.values
    for oracle in gp.oracles:
        if not is_applicable(state, oracle):
            continue
        if require_unknown and not any(
            vals[aid] is TruthVal.UNKNOWN for aid in oracle.observed_atom_ids
        ):
            continue
        result.append(oracle)
    return tuple(result)


def transition(state: EpistemicState, action: GroundAction) -> EpistemicState:
    """Apply a ground action to an EpistemicState after verifying preconditions."""
    if not is_applicable(state, action):
        raise PreconditionError(
            f"Action {action.signature()} preconditions not satisfied in current EpistemicState."
        )
    if not action.effects:
        return state
    buf = list(state.values)
    for eff in action.effects:
        buf[eff.atom_id] = eff.value
    return EpistemicState(tuple(buf))


def apply_world_action(world: HiddenWorld, action: GroundAction) -> HiddenWorld:
    """Apply a ground action to the underlying physical HiddenWorld."""
    vals = world.values
    for lit in action.preconditions:
        if vals[lit.atom_id] is not lit.value:
            raise PreconditionError(
                f"Action {action.signature()} preconditions not satisfied in HiddenWorld."
            )
    if not action.effects:
        return world
    buf = list(vals)
    for eff in action.effects:
        buf[eff.atom_id] = eff.value
    return HiddenWorld(tuple(buf))


def query_oracle(
    state: EpistemicState,
    oracle: GroundOracle,
    source: HiddenWorld | Mapping[AtomId, TruthVal] | Sequence[TruthVal],
) -> EpistemicState:
    """Invoke a ground oracle to observe truth values into an EpistemicState.

    Verifies oracle precondition legality, non-UNKNOWN observations, and
    consistency with any already-known truth values in `state`.
    """
    if not is_applicable(state, oracle):
        raise PreconditionError(
            f"Oracle {oracle.signature()} preconditions not satisfied in current EpistemicState."
        )

    obs_pairs: list[tuple[AtomId, TruthVal]] = []
    if isinstance(source, HiddenWorld):
        if len(source.values) != len(state.values):
            raise InvalidObservationError("HiddenWorld size mismatch with EpistemicState.")
        for aid in oracle.observed_atom_ids:
            obs_pairs.append((aid, source.values[aid]))
    elif isinstance(source, Mapping):
        for aid in oracle.observed_atom_ids:
            if aid not in source:
                raise InvalidObservationError(
                    f"Missing observation for atom id {aid} in oracle {oracle.signature()}."
                )
            obs_pairs.append((aid, source[aid]))
    else:
        if len(source) != len(oracle.observed_atom_ids):
            raise InvalidObservationError(
                f"Expected {len(oracle.observed_atom_ids)} observations for "
                f"{oracle.signature()}, got {len(source)}."
            )
        obs_pairs = list(zip(oracle.observed_atom_ids, source))

    buf = list(state.values)
    for aid, val in obs_pairs:
        if val is not TruthVal.TRUE and val is not TruthVal.FALSE:
            raise InvalidObservationError(
                f"Oracle {oracle.signature()} returned non-ground truth value {val!r}."
            )
        existing = buf[aid]
        if existing is not TruthVal.UNKNOWN and existing is not val:
            raise SoundnessViolationError(
                f"Oracle {oracle.signature()} observation {val.to_str()} contradicts "
                f"known state value {existing.to_str()} for atom id {aid}."
            )
        buf[aid] = val
    return EpistemicState(tuple(buf))


def enumerate_consistent_worlds(
    initial_state: EpistemicState,
    limit: int | None = None,
) -> tuple[HiddenWorld, ...]:
    """Enumerate complete HiddenWorlds consistent with `initial_state` (for small spaces/tests)."""
    unknown_ids = initial_state.unknown_atom_ids()
    if not unknown_ids:
        return (HiddenWorld(initial_state.values),)
    worlds: list[HiddenWorld] = []
    base = list(initial_state.values)
    for assignment in product((TruthVal.FALSE, TruthVal.TRUE), repeat=len(unknown_ids)):
        buf = list(base)
        for aid, val in zip(unknown_ids, assignment):
            buf[aid] = val
        worlds.append(HiddenWorld(tuple(buf)))
        if limit is not None and len(worlds) >= limit:
            break
    return tuple(worlds)
