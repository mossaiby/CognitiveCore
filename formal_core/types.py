"""Core typed symbolic primitives and interned ID types for formal_core."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, NewType

AtomId = NewType("AtomId", int)
ActionId = NewType("ActionId", int)
OracleId = NewType("OracleId", int)
ObjectId = NewType("ObjectId", int)
TypeId = NewType("TypeId", int)
PredicateId = NewType("PredicateId", int)


class TruthVal(Enum):
    """Explicit three-valued epistemic truth value (no Closed-World Falsity)."""

    FALSE = 0
    TRUE = 1
    UNKNOWN = 2

    def is_known(self) -> bool:
        """Return True iff the truth value is definitively TRUE or FALSE."""
        return self is not TruthVal.UNKNOWN

    def negate(self) -> TruthVal:
        """Kleene three-valued negation (UNKNOWN remains UNKNOWN)."""
        if self is TruthVal.TRUE:
            return TruthVal.FALSE
        if self is TruthVal.FALSE:
            return TruthVal.TRUE
        return TruthVal.UNKNOWN

    def to_str(self) -> str:
        """Return canonical string representation."""
        return self.name

    @classmethod
    def from_str(cls, raw: str) -> TruthVal:
        """Parse TruthVal from canonical string ('TRUE', 'FALSE', 'UNKNOWN')."""
        normalized = raw.strip().upper()
        if normalized == "TRUE":
            return cls.TRUE
        if normalized == "FALSE":
            return cls.FALSE
        if normalized == "UNKNOWN":
            return cls.UNKNOWN
        raise ValueError(f"Invalid TruthVal string: {raw!r}")

    @classmethod
    def from_bool(cls, flag: bool) -> TruthVal:
        """Convert a boolean to TruthVal.TRUE or TruthVal.FALSE."""
        return cls.TRUE if flag else cls.FALSE


@dataclass(frozen=True, slots=True)
class Type:
    """Symbolic sort/type with optional single-parent inheritance."""

    name: str
    parent: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Type name must be non-empty.")
        if self.parent is not None and self.parent == self.name:
            raise ValueError(f"Type {self.name!r} cannot inherit from itself.")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "parent": self.parent}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Type:
        return cls(name=str(data["name"]), parent=data.get("parent"))


@dataclass(frozen=True, slots=True)
class Parameter:
    """Typed formal parameter in an ActionSchema or OracleSchema."""

    name: str
    type_name: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Parameter name must be non-empty.")
        if not self.type_name:
            raise ValueError("Parameter type_name must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type_name": self.type_name}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Parameter:
        return cls(name=str(data["name"]), type_name=str(data["type_name"]))


@dataclass(frozen=True, slots=True)
class Predicate:
    """Typed relational predicate signature."""

    name: str
    param_types: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Predicate name must be non-empty.")
        for t in self.param_types:
            if not t:
                raise ValueError(f"Predicate {self.name!r} has an empty parameter type.")

    @property
    def arity(self) -> int:
        return len(self.param_types)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "param_types": list(self.param_types)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Predicate:
        return cls(
            name=str(data["name"]),
            param_types=tuple(str(t) for t in data["param_types"]),
        )


@dataclass(frozen=True, slots=True)
class Object:
    """Typed object constant in a domain or problem instance."""

    name: str
    type_name: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Object name must be non-empty.")
        if not self.type_name:
            raise ValueError("Object type_name must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type_name": self.type_name}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Object:
        return cls(name=str(data["name"]), type_name=str(data["type_name"]))


@dataclass(frozen=True, slots=True)
class Atom:
    """Atomic formula p(t1, ..., tk) with either parameter or object terms."""

    predicate: str
    args: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.predicate:
            raise ValueError("Atom predicate must be non-empty.")
        for a in self.args:
            if not a:
                raise ValueError(f"Atom {self.predicate!r} has an empty argument.")

    def __str__(self) -> str:
        return f"{self.predicate}({', '.join(self.args)})"

    def to_dict(self) -> dict[str, Any]:
        return {"predicate": self.predicate, "args": list(self.args)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Atom:
        return cls(
            predicate=str(data["predicate"]),
            args=tuple(str(a) for a in data["args"]),
        )


@dataclass(frozen=True, slots=True)
class Literal:
    """Signed atomic formula requiring or asserting TRUE or FALSE (never UNKNOWN)."""

    atom: Atom
    value: TruthVal = TruthVal.TRUE

    def __post_init__(self) -> None:
        if not isinstance(self.value, TruthVal) or self.value is TruthVal.UNKNOWN:
            raise ValueError(
                f"Literal value must be TruthVal.TRUE or TruthVal.FALSE, got {self.value!r}."
            )

    @property
    def positive(self) -> bool:
        return self.value is TruthVal.TRUE

    @classmethod
    def pos(cls, atom: Atom) -> Literal:
        return cls(atom=atom, value=TruthVal.TRUE)

    @classmethod
    def neg(cls, atom: Atom) -> Literal:
        return cls(atom=atom, value=TruthVal.FALSE)

    def negated(self) -> Literal:
        return Literal(atom=self.atom, value=self.value.negate())

    def __str__(self) -> str:
        prefix = "" if self.value is TruthVal.TRUE else "!"
        return f"{prefix}{self.atom}"

    def to_dict(self) -> dict[str, Any]:
        return {"atom": self.atom.to_dict(), "value": self.value.to_str()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Literal:
        return cls(
            atom=Atom.from_dict(data["atom"]),
            value=TruthVal.from_str(str(data["value"])),
        )


@dataclass(frozen=True, slots=True)
class GroundLiteral:
    """Interned ground literal for fast O(1) state evaluation and transitions."""

    atom_id: AtomId
    value: TruthVal

    def __post_init__(self) -> None:
        if self.value is TruthVal.UNKNOWN:
            raise ValueError("GroundLiteral value cannot be UNKNOWN.")
