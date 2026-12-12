"""Domain schemas (ActionSchema, OracleSchema, Domain) and Problem specifications."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from formal_core.types import (
    Atom,
    Literal,
    Object,
    Parameter,
    Predicate,
    TruthVal,
    Type,
)


def _check_unique(names: list[str], label: str) -> None:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ValueError(f"Duplicate {label}: {name!r}")
        seen.add(name)


def _build_type_map(types: tuple[Type, ...]) -> dict[str, Type]:
    _check_unique([t.name for t in types], "type")
    type_map = {t.name: t for t in types}
    for t in types:
        if t.parent is not None and t.parent not in type_map:
            raise ValueError(f"Type {t.name!r} has unknown parent {t.parent!r}.")
    # Cycle detection in type hierarchy
    for t in types:
        visited: set[str] = set()
        curr: str | None = t.name
        while curr is not None:
            if curr in visited:
                raise ValueError(f"Cyclic type inheritance involving {curr!r}.")
            visited.add(curr)
            curr = type_map[curr].parent
    return type_map


def is_subtype(sub: str, sup: str, type_map: dict[str, Type]) -> bool:
    """Return True iff `sub` equals `sup` or inherits from `sup`."""
    curr: str | None = sub
    while curr is not None:
        if curr == sup:
            return True
        t = type_map.get(curr)
        if t is None:
            return False
        curr = t.parent
    return False


@dataclass(frozen=True, slots=True)
class ActionSchema:
    """Typed deterministic planning action schema."""

    name: str
    params: tuple[Parameter, ...]
    preconditions: tuple[Literal, ...]
    effects: tuple[Literal, ...]
    cost: int = 1

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ActionSchema name must be non-empty.")
        if self.cost < 0:
            raise ValueError(f"ActionSchema {self.name!r} cost must be >= 0, got {self.cost}.")
        _check_unique([p.name for p in self.params], f"parameter in action {self.name!r}")
        # Check for statically contradictory effects on the exact same term signature
        eff_map: dict[Atom, TruthVal] = {}
        for eff in self.effects:
            prev = eff_map.get(eff.atom)
            if prev is not None and prev is not eff.value:
                raise ValueError(
                    f"ActionSchema {self.name!r} has contradictory effects on {eff.atom}."
                )
            eff_map[eff.atom] = eff.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "params": [p.to_dict() for p in self.params],
            "preconditions": [lit.to_dict() for lit in self.preconditions],
            "effects": [lit.to_dict() for lit in self.effects],
            "cost": self.cost,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionSchema:
        return cls(
            name=str(data["name"]),
            params=tuple(Parameter.from_dict(p) for p in data["params"]),
            preconditions=tuple(Literal.from_dict(lit) for lit in data["preconditions"]),
            effects=tuple(Literal.from_dict(lit) for lit in data["effects"]),
            cost=int(data.get("cost", 1)),
        )


@dataclass(frozen=True, slots=True)
class OracleSchema:
    """Typed epistemic sensing oracle schema for resolving UNKNOWN atoms at a cost."""

    name: str
    params: tuple[Parameter, ...]
    preconditions: tuple[Literal, ...]
    observed: tuple[Atom, ...]
    cost: int = 1

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("OracleSchema name must be non-empty.")
        if self.cost < 0:
            raise ValueError(f"OracleSchema {self.name!r} cost must be >= 0, got {self.cost}.")
        if not self.observed:
            raise ValueError(f"OracleSchema {self.name!r} must observe at least one atom.")
        _check_unique([p.name for p in self.params], f"parameter in oracle {self.name!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "params": [p.to_dict() for p in self.params],
            "preconditions": [lit.to_dict() for lit in self.preconditions],
            "observed": [atom.to_dict() for atom in self.observed],
            "cost": self.cost,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OracleSchema:
        return cls(
            name=str(data["name"]),
            params=tuple(Parameter.from_dict(p) for p in data["params"]),
            preconditions=tuple(Literal.from_dict(lit) for lit in data["preconditions"]),
            observed=tuple(Atom.from_dict(a) for a in data["observed"]),
            cost=int(data.get("cost", 1)),
        )


@dataclass(frozen=True, slots=True)
class Domain:
    """Typed planning domain with predicates, action schemas, and optional oracle schemas."""

    name: str
    types: tuple[Type, ...]
    predicates: tuple[Predicate, ...]
    actions: tuple[ActionSchema, ...]
    oracles: tuple[OracleSchema, ...] = ()
    constants: tuple[Object, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Domain name must be non-empty.")
        type_map = _build_type_map(self.types)
        _check_unique([p.name for p in self.predicates], "predicate")
        pred_map = {p.name: p for p in self.predicates}
        for pred in self.predicates:
            for pt in pred.param_types:
                if pt not in type_map:
                    raise ValueError(
                        f"Predicate {pred.name!r} references unknown type {pt!r}."
                    )

        _check_unique([c.name for c in self.constants], "domain constant")
        const_map: dict[str, Object] = {}
        for const in self.constants:
            if const.type_name not in type_map:
                raise ValueError(
                    f"Constant {const.name!r} has unknown type {const.type_name!r}."
                )
            const_map[const.name] = const

        _check_unique([a.name for a in self.actions], "action schema")
        _check_unique([o.name for o in self.oracles], "oracle schema")
        overlap = {a.name for a in self.actions} & {o.name for o in self.oracles}
        if overlap:
            raise ValueError(f"Action and oracle names must be disjoint, overlap: {sorted(overlap)}")

        def _validate_atom(
            atom: Atom,
            param_map: dict[str, str],
            owner: str,
        ) -> None:
            pred = pred_map.get(atom.predicate)
            if pred is None:
                raise ValueError(f"{owner} references unknown predicate {atom.predicate!r}.")
            if len(atom.args) != pred.arity:
                raise ValueError(
                    f"{owner} atom {atom} arity mismatch: expected {pred.arity}, got {len(atom.args)}."
                )
            for arg_name, expected_type in zip(atom.args, pred.param_types):
                if arg_name in param_map:
                    arg_type = param_map[arg_name]
                elif arg_name in const_map:
                    arg_type = const_map[arg_name].type_name
                else:
                    raise ValueError(
                        f"{owner} atom {atom} references undeclared term {arg_name!r}."
                    )
                if not is_subtype(arg_type, expected_type, type_map):
                    raise ValueError(
                        f"{owner} atom {atom} term {arg_name!r} has type {arg_type!r}, "
                        f"incompatible with expected {expected_type!r}."
                    )

        for action in self.actions:
            for p in action.params:
                if p.type_name not in type_map:
                    raise ValueError(
                        f"Action {action.name!r} param {p.name!r} has unknown type {p.type_name!r}."
                    )
            param_map = {p.name: p.type_name for p in action.params}
            for lit in action.preconditions:
                _validate_atom(lit.atom, param_map, f"Action {action.name!r} precondition")
            for lit in action.effects:
                _validate_atom(lit.atom, param_map, f"Action {action.name!r} effect")

        for oracle in self.oracles:
            for p in oracle.params:
                if p.type_name not in type_map:
                    raise ValueError(
                        f"Oracle {oracle.name!r} param {p.name!r} has unknown type {p.type_name!r}."
                    )
            param_map = {p.name: p.type_name for p in oracle.params}
            for lit in oracle.preconditions:
                _validate_atom(lit.atom, param_map, f"Oracle {oracle.name!r} precondition")
            for atom in oracle.observed:
                _validate_atom(atom, param_map, f"Oracle {oracle.name!r} observed")

    def type_map(self) -> dict[str, Type]:
        return {t.name: t for t in self.types}

    def predicate_map(self) -> dict[str, Predicate]:
        return {p.name: p for p in self.predicates}

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "types": [t.to_dict() for t in self.types],
            "predicates": [p.to_dict() for p in self.predicates],
            "actions": [a.to_dict() for a in self.actions],
            "oracles": [o.to_dict() for o in self.oracles],
            "constants": [c.to_dict() for c in self.constants],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Domain:
        return cls(
            name=str(data["name"]),
            types=tuple(Type.from_dict(t) for t in data["types"]),
            predicates=tuple(Predicate.from_dict(p) for p in data["predicates"]),
            actions=tuple(ActionSchema.from_dict(a) for a in data["actions"]),
            oracles=tuple(OracleSchema.from_dict(o) for o in data.get("oracles", ())),
            constants=tuple(Object.from_dict(c) for c in data.get("constants", ())),
        )


@dataclass(frozen=True, slots=True)
class Problem:
    """Planning problem instance with explicit three-valued initial epistemic assignments."""

    name: str
    domain: Domain
    objects: tuple[Object, ...]
    init_values: tuple[tuple[Atom, TruthVal], ...]
    goal: tuple[Literal, ...]
    default_truth: TruthVal = TruthVal.UNKNOWN
    tier: int = 1
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Problem name must be non-empty.")
        if self.tier not in (1, 2):
            raise ValueError(f"Problem tier must be 1 or 2, got {self.tier}.")
        if self.tier == 2 and self.default_truth is TruthVal.FALSE:
            raise ValueError(
                "Soundness invariant violation: Closed-World Falsity (default_truth=FALSE) "
                "is strictly forbidden in Tier 2."
            )
        type_map = self.domain.type_map()
        pred_map = self.domain.predicate_map()
        const_names = {c.name for c in self.domain.constants}
        _check_unique([o.name for o in self.objects], "problem object")
        obj_map: dict[str, Object] = {c.name: c for c in self.domain.constants}
        for obj in self.objects:
            if obj.name in const_names:
                raise ValueError(
                    f"Problem object {obj.name!r} collides with domain constant."
                )
            if obj.type_name not in type_map:
                raise ValueError(
                    f"Problem object {obj.name!r} has unknown type {obj.type_name!r}."
                )
            obj_map[obj.name] = obj

        def _validate_ground_atom(atom: Atom, label: str) -> None:
            pred = pred_map.get(atom.predicate)
            if pred is None:
                raise ValueError(f"{label} references unknown predicate {atom.predicate!r}.")
            if len(atom.args) != pred.arity:
                raise ValueError(
                    f"{label} atom {atom} arity mismatch: expected {pred.arity}, got {len(atom.args)}."
                )
            for arg_name, expected_type in zip(atom.args, pred.param_types):
                obj = obj_map.get(arg_name)
                if obj is None:
                    raise ValueError(f"{label} atom {atom} references unknown object {arg_name!r}.")
                if not is_subtype(obj.type_name, expected_type, type_map):
                    raise ValueError(
                        f"{label} atom {atom} object {arg_name!r} has type {obj.type_name!r}, "
                        f"incompatible with {expected_type!r}."
                    )

        seen_init: dict[Atom, TruthVal] = {}
        for atom, val in self.init_values:
            if not isinstance(val, TruthVal):
                raise ValueError(f"init_values entry for {atom} has non-TruthVal {val!r}.")
            _validate_ground_atom(atom, "init_values")
            prev = seen_init.get(atom)
            if prev is not None and prev is not val:
                raise ValueError(f"Conflicting init_values for atom {atom}: {prev} vs {val}.")
            seen_init[atom] = val

        for lit in self.goal:
            _validate_ground_atom(lit.atom, "goal")

    def metadata_dict(self) -> dict[str, str]:
        return dict(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "domain": self.domain.to_dict(),
            "objects": [o.to_dict() for o in self.objects],
            "init_values": [
                {"atom": atom.to_dict(), "value": val.to_str()}
                for atom, val in self.init_values
            ],
            "goal": [lit.to_dict() for lit in self.goal],
            "default_truth": self.default_truth.to_str(),
            "tier": self.tier,
            "metadata": {k: v for k, v in self.metadata},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Problem:
        meta_raw = data.get("metadata", {})
        meta_items = tuple(sorted((str(k), str(v)) for k, v in meta_raw.items()))
        return cls(
            name=str(data["name"]),
            domain=Domain.from_dict(data["domain"]),
            objects=tuple(Object.from_dict(o) for o in data["objects"]),
            init_values=tuple(
                (Atom.from_dict(entry["atom"]), TruthVal.from_str(str(entry["value"])))
                for entry in data["init_values"]
            ),
            goal=tuple(Literal.from_dict(lit) for lit in data["goal"]),
            default_truth=TruthVal.from_str(str(data.get("default_truth", "UNKNOWN"))),
            tier=int(data.get("tier", 1)),
            metadata=meta_items,
        )
