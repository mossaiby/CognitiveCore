"""Procedural anonymized domain-family generator, alpha-renaming, and train/val/test split logic."""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

from formal_core.kernel import HiddenWorld, ground_problem
from formal_core.schema import ActionSchema, Domain, OracleSchema, Problem
from formal_core.types import Atom, Literal, Object, Parameter, Predicate, TruthVal, Type


class Split(Enum):
    """Dataset split with strictly disjoint domain rule-system families."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class UnsolvableMode(Enum):
    """Distinct structural unsolvability mechanisms for Tier 2 instances."""

    UNOBSERVABLE_UNKNOWN = "UNOBSERVABLE_UNKNOWN"
    LOCKED_ORACLE = "LOCKED_ORACLE"
    DEAD_END_OUTCOME = "DEAD_END_OUTCOME"


SPLIT_ARCHETYPES: dict[Split, tuple[str, ...]] = {
    Split.TRAIN: ("ARCH_GRAPH_LOCK", "ARCH_PIPELINE_CRAFT", "ARCH_RESOURCE_SWITCH"),
    Split.VAL: ("ARCH_CAUSAL_RELAY", "ARCH_LOCKED_CONVEYOR"),
    Split.TEST: ("ARCH_CONTINGENCY_GATE", "ARCH_COUPLED_PAIR"),
}


@dataclass(frozen=True, slots=True)
class AlphaRenamingMap:
    """Bijection mapping pre-anonymization symbols to opaque T*/P*/O*/A*/Q* names."""

    type_map: Mapping[str, str]
    pred_map: Mapping[str, str]
    obj_map: Mapping[str, str]
    action_map: Mapping[str, str]
    oracle_map: Mapping[str, str]

    def rename_atom(self, atom: Atom) -> Atom:
        return Atom(
            predicate=self.pred_map[atom.predicate],
            args=tuple(self.obj_map.get(a, a) for a in atom.args),
        )


@dataclass(frozen=True, slots=True)
class GeneratedInstance:
    """Complete generated domain, problem, hidden world, and split provenance."""

    domain: Domain
    problem: Problem
    hidden_world: HiddenWorld
    tier: int
    split: Split
    family_id: str
    archetype: str
    solvable: bool
    unsolvable_mode: UnsolvableMode | None
    seed: int
    renaming: AlphaRenamingMap
    min_oracles: int | None = None

    def to_dict(self, include_hidden_world: bool = True) -> dict[str, Any]:
        gp = ground_problem(self.problem)
        payload: dict[str, Any] = {
            "seed": self.seed,
            "tier": self.tier,
            "split": self.split.value,
            "family_id": self.family_id,
            "solvable": self.solvable,
            "unsolvable_mode": self.unsolvable_mode.value if self.unsolvable_mode else None,
            "min_oracles": self.min_oracles,
            "domain": self.domain.to_dict(),
            "problem": self.problem.to_dict(),
        }
        if include_hidden_world:
            payload["hidden_world"] = self.hidden_world.to_dict(gp.atoms)
        return payload


def _type_depth(t_name: str, type_map: dict[str, Type]) -> int:
    depth = 0
    curr = type_map[t_name].parent
    while curr is not None:
        depth += 1
        curr = type_map[curr].parent
    return depth


def canonical_family_signature(domain: Domain) -> tuple[Any, ...]:
    """Isomorphism-invariant structural fingerprint of a Domain's typed rule system."""
    t_map = domain.type_map()
    type_sig = tuple(sorted(_type_depth(t.name, t_map) for t in domain.types))
    pred_sig = tuple(sorted(p.arity for p in domain.predicates))
    act_sig = tuple(
        sorted(
            (
                len(a.params),
                len(a.preconditions),
                sum(1 for e in a.effects if e.positive),
                sum(1 for e in a.effects if not e.positive),
            )
            for a in domain.actions
        )
    )
    oracle_sig = tuple(
        sorted(
            (len(o.params), len(o.preconditions), len(o.observed))
            for o in domain.oracles
        )
    )
    return (len(domain.types), type_sig, pred_sig, act_sig, oracle_sig)


def alpha_rename(
    domain: Domain,
    problem: Problem,
    hidden_world: HiddenWorld | None = None,
    seed: int = 0,
) -> tuple[Domain, Problem, HiddenWorld | None, AlphaRenamingMap]:
    """Strictly anonymize all symbols into T0..Tk, P0..Pm, O0..On, A0..Ar, Q0..Qs."""
    rng = random.Random(seed)

    old_types = sorted(t.name for t in domain.types)
    type_indices = list(range(len(old_types)))
    rng.shuffle(type_indices)
    type_map = {old: f"T{idx}" for old, idx in zip(old_types, type_indices)}

    old_preds = sorted(p.name for p in domain.predicates)
    pred_indices = list(range(len(old_preds)))
    rng.shuffle(pred_indices)
    pred_map = {old: f"P{idx}" for old, idx in zip(old_preds, pred_indices)}

    old_objs = sorted(
        [c.name for c in domain.constants] + [o.name for o in problem.objects]
    )
    obj_indices = list(range(len(old_objs)))
    rng.shuffle(obj_indices)
    obj_map = {old: f"O{idx}" for old, idx in zip(old_objs, obj_indices)}

    old_acts = sorted(a.name for a in domain.actions)
    act_indices = list(range(len(old_acts)))
    rng.shuffle(act_indices)
    action_map = {old: f"A{idx}" for old, idx in zip(old_acts, act_indices)}

    old_oracles = sorted(o.name for o in domain.oracles)
    oracle_indices = list(range(len(old_oracles)))
    rng.shuffle(oracle_indices)
    oracle_map = {old: f"Q{idx}" for old, idx in zip(old_oracles, oracle_indices)}

    def _rename_atom_schema(atom: Atom, param_map: dict[str, str]) -> Atom:
        return Atom(
            predicate=pred_map[atom.predicate],
            args=tuple(param_map[a] if a in param_map else obj_map[a] for a in atom.args),
        )

    def _rename_lit_schema(lit: Literal, param_map: dict[str, str]) -> Literal:
        return Literal(atom=_rename_atom_schema(lit.atom, param_map), value=lit.value)

    def _rename_ground_atom(atom: Atom) -> Atom:
        return Atom(
            predicate=pred_map[atom.predicate],
            args=tuple(obj_map[a] for a in atom.args),
        )

    new_types = tuple(
        sorted(
            (
                Type(
                    name=type_map[t.name],
                    parent=type_map[t.parent] if t.parent is not None else None,
                )
                for t in domain.types
            ),
            key=lambda t: t.name,
        )
    )
    new_preds = tuple(
        sorted(
            (
                Predicate(
                    name=pred_map[p.name],
                    param_types=tuple(type_map[pt] for pt in p.param_types),
                )
                for p in domain.predicates
            ),
            key=lambda p: p.name,
        )
    )
    new_consts = tuple(
        sorted(
            (Object(name=obj_map[c.name], type_name=type_map[c.type_name]) for c in domain.constants),
            key=lambda c: c.name,
        )
    )

    new_actions: list[ActionSchema] = []
    for act in domain.actions:
        p_idx = list(range(len(act.params)))
        rng.shuffle(p_idx)
        param_map = {p.name: f"V{i}" for p, i in zip(act.params, p_idx)}
        new_params = tuple(
            Parameter(name=param_map[p.name], type_name=type_map[p.type_name])
            for p in act.params
        )
        new_actions.append(
            ActionSchema(
                name=action_map[act.name],
                params=new_params,
                preconditions=tuple(_rename_lit_schema(lit, param_map) for lit in act.preconditions),
                effects=tuple(_rename_lit_schema(lit, param_map) for lit in act.effects),
                cost=act.cost,
            )
        )
    new_actions_sorted = tuple(sorted(new_actions, key=lambda a: a.name))

    new_oracles: list[OracleSchema] = []
    for orc in domain.oracles:
        p_idx = list(range(len(orc.params)))
        rng.shuffle(p_idx)
        param_map = {p.name: f"V{i}" for p, i in zip(orc.params, p_idx)}
        new_params = tuple(
            Parameter(name=param_map[p.name], type_name=type_map[p.type_name])
            for p in orc.params
        )
        new_oracles.append(
            OracleSchema(
                name=oracle_map[orc.name],
                params=new_params,
                preconditions=tuple(_rename_lit_schema(lit, param_map) for lit in orc.preconditions),
                observed=tuple(_rename_atom_schema(a, param_map) for a in orc.observed),
                cost=orc.cost,
            )
        )
    new_oracles_sorted = tuple(sorted(new_oracles, key=lambda o: o.name))

    dom_id = f"D_{seed}"
    new_domain = Domain(
        name=dom_id,
        types=new_types,
        predicates=new_preds,
        actions=new_actions_sorted,
        oracles=new_oracles_sorted,
        constants=new_consts,
    )

    new_objects = tuple(
        sorted(
            (Object(name=obj_map[o.name], type_name=type_map[o.type_name]) for o in problem.objects),
            key=lambda o: o.name,
        )
    )
    new_init = tuple(
        sorted(
            ((_rename_ground_atom(atom), val) for atom, val in problem.init_values),
            key=lambda pair: (pair[0].predicate, pair[0].args),
        )
    )
    new_goal = tuple(
        sorted(
            (Literal(atom=_rename_ground_atom(lit.atom), value=lit.value) for lit in problem.goal),
            key=lambda lit: (lit.atom.predicate, lit.atom.args),
        )
    )

    new_problem = Problem(
        name=f"Prob_{seed}",
        domain=new_domain,
        objects=new_objects,
        init_values=new_init,
        goal=new_goal,
        default_truth=problem.default_truth,
        tier=problem.tier,
        metadata=problem.metadata,
    )

    new_world: HiddenWorld | None = None
    if hidden_world is not None:
        old_gp = ground_problem(problem)
        new_gp = ground_problem(new_problem)
        new_vals = [TruthVal.FALSE] * new_gp.num_atoms
        for old_aid, old_atom in enumerate(old_gp.atoms):
            renamed_atom = _rename_ground_atom(old_atom)
            new_aid = new_gp.atom_to_id[renamed_atom]
            new_vals[new_aid] = hidden_world.values[old_aid]
        new_world = HiddenWorld(tuple(new_vals))
        if not new_world.is_consistent_with(new_gp.initial_state):
            raise RuntimeError("Alpha-renaming broke HiddenWorld consistency.")

    renaming_map = AlphaRenamingMap(
        type_map=MappingProxyType(type_map),
        pred_map=MappingProxyType(pred_map),
        obj_map=MappingProxyType(obj_map),
        action_map=MappingProxyType(action_map),
        oracle_map=MappingProxyType(oracle_map),
    )
    return new_domain, new_problem, new_world, renaming_map


def _build_complete_init_and_world(
    domain: Domain,
    objects: tuple[Object, ...],
    true_atoms: set[Atom],
    unknown_atoms: set[Atom],
    goal: tuple[Literal, ...],
    tier: int,
    rng: random.Random,
    forced_world_vals: dict[Atom, TruthVal] | None = None,
    metadata: tuple[tuple[str, str], ...] = (),
    name: str = "raw_prob",
) -> tuple[Problem, HiddenWorld]:
    """Build explicit init_values (Tier 1 complete FALSE/TRUE; Tier 2 explicit TRUE/FALSE/UNKNOWN)."""
    temp_prob = Problem(
        name=name,
        domain=domain,
        objects=objects,
        init_values=(),
        goal=goal,
        default_truth=TruthVal.UNKNOWN,
        tier=tier,
        metadata=metadata,
    )
    gp = ground_problem(temp_prob)

    init_pairs: list[tuple[Atom, TruthVal]] = []
    world_vals = [TruthVal.FALSE] * gp.num_atoms

    for aid, atom in enumerate(gp.atoms):
        if atom in unknown_atoms:
            if tier == 1:
                raise ValueError("Tier 1 problem cannot contain UNKNOWN atoms.")
            init_pairs.append((atom, TruthVal.UNKNOWN))
            if forced_world_vals and atom in forced_world_vals:
                world_vals[aid] = forced_world_vals[atom]
            else:
                world_vals[aid] = TruthVal.TRUE if rng.random() < 0.5 else TruthVal.FALSE
        elif atom in true_atoms:
            init_pairs.append((atom, TruthVal.TRUE))
            world_vals[aid] = TruthVal.TRUE
        else:
            init_pairs.append((atom, TruthVal.FALSE))
            world_vals[aid] = TruthVal.FALSE

    problem = Problem(
        name=name,
        domain=domain,
        objects=objects,
        init_values=tuple(init_pairs),
        goal=goal,
        default_truth=TruthVal.UNKNOWN,
        tier=tier,
        metadata=metadata,
    )
    return problem, HiddenWorld(tuple(world_vals))


def _pos(pred: str, *args: str) -> Literal:
    return Literal.pos(Atom(pred, args))


def _neg(pred: str, *args: str) -> Literal:
    return Literal.neg(Atom(pred, args))


def _atom(pred: str, *args: str) -> Atom:
    return Atom(pred, args)


def _param(name: str, type_name: str) -> Parameter:
    return Parameter(name=name, type_name=type_name)


def _sample_active_bits(
    rng: random.Random,
    k_active: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
) -> list[TruthVal]:
    """Sample K active bits guaranteeing at least one FALSE and one TRUE on solvable K>=2."""
    bits = [TruthVal.TRUE if rng.random() < 0.5 else TruthVal.FALSE for _ in range(k_active)]
    if solvable and k_active >= 2:
        if all(b is TruthVal.TRUE for b in bits):
            bits[rng.randrange(k_active)] = TruthVal.FALSE
        elif all(b is TruthVal.FALSE for b in bits):
            bits[rng.randrange(k_active)] = TruthVal.TRUE
    if not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME:
        bits[0] = TruthVal.FALSE
    return bits


def _add_charge_ladder(
    true_atoms: set[Atom],
    charge_pred: str,
    step1_pred: str,
    step2_pred: str,
    charge_objs: list[str],
    initial_idx: int,
    rush_step: int = 2,
) -> None:
    """Populate discrete charge ladder `c_0 .. c_B` with 1-step and rush-step decrements."""
    true_atoms.add(_atom(charge_pred, charge_objs[initial_idx]))
    for idx in range(1, len(charge_objs)):
        true_atoms.add(_atom(step1_pred, charge_objs[idx], charge_objs[idx - 1]))
    for idx in range(rush_step, len(charge_objs)):
        true_atoms.add(_atom(step2_pred, charge_objs[idx], charge_objs[idx - rush_step]))


# ==============================================================================
# Difficulty <= 1 Legacy Fast Builders (backward-compatible sanity tier)
# ==============================================================================


def _build_graph_lock(
    rng: random.Random,
    tier: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
    difficulty: int,
) -> tuple[Domain, Problem, HiddenWorld, int | None]:
    if difficulty >= 2:
        return _build_graph_lock_hard(rng, tier, solvable, unsolvable_mode, difficulty)
    types = (Type("agent"), Type("loc"), Type("key"))
    preds = (
        Predicate("at", ("agent", "loc")),
        Predicate("link", ("loc", "loc")),
        Predicate("key_at", ("key", "loc")),
        Predicate("holds", ("agent", "key")),
        Predicate("unlocks", ("key", "loc")),
        Predicate("open_loc", ("loc",)),
        Predicate("gate_bit", ("loc",)),
        Predicate("sensor_ready", ("loc",)),
        Predicate("key_pol_pos", ("key",)),
        Predicate("key_pol_neg", ("key",)),
    )
    c_move = rng.randint(1, 2)
    c_pick = rng.randint(1, 2)
    c_unl = rng.randint(1, 3)
    c_scan = rng.randint(1, 3)

    actions = [
        ActionSchema(
            "move",
            (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
            (_pos("at", "a", "l1"), _pos("link", "l1", "l2"), _pos("open_loc", "l2")),
            (_neg("at", "a", "l1"), _pos("at", "a", "l2")),
            cost=c_move,
        ),
        ActionSchema(
            "pickup",
            (_param("a", "agent"), _param("k", "key"), _param("l", "loc")),
            (_pos("at", "a", "l"), _pos("key_at", "k", "l")),
            (_neg("key_at", "k", "l"), _pos("holds", "a", "k")),
            cost=c_pick,
        ),
        ActionSchema(
            "prime_sensor",
            (_param("a", "agent"), _param("l", "loc")),
            (_pos("at", "a", "l"),),
            (_pos("sensor_ready", "l"),),
            cost=1,
        ),
        ActionSchema(
            "unlock_pos",
            (_param("a", "agent"), _param("k", "key"), _param("l1", "loc"), _param("l2", "loc")),
            (
                _pos("at", "a", "l1"),
                _pos("link", "l1", "l2"),
                _pos("holds", "a", "k"),
                _pos("unlocks", "k", "l2"),
                _pos("key_pol_pos", "k"),
                _pos("gate_bit", "l2"),
            ),
            (_pos("open_loc", "l2"),),
            cost=c_unl,
        ),
        ActionSchema(
            "unlock_neg",
            (_param("a", "agent"), _param("k", "key"), _param("l1", "loc"), _param("l2", "loc")),
            (
                _pos("at", "a", "l1"),
                _pos("link", "l1", "l2"),
                _pos("holds", "a", "k"),
                _pos("unlocks", "k", "l2"),
                _pos("key_pol_neg", "k"),
                _neg("gate_bit", "l2"),
            ),
            (_pos("open_loc", "l2"),),
            cost=c_unl,
        ),
    ]

    oracles: list[OracleSchema] = []
    if tier == 2:
        if unsolvable_mode is UnsolvableMode.UNOBSERVABLE_UNKNOWN:
            oracles.append(
                OracleSchema(
                    "scan_gate",
                    (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
                    (_pos("at", "a", "l1"), _pos("link", "l1", "l2"), _pos("sensor_ready", "l1")),
                    (_atom("sensor_ready", "l2"),),
                    cost=c_scan,
                )
            )
        elif unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            oracles.append(
                OracleSchema(
                    "scan_gate",
                    (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
                    (
                        _pos("at", "a", "l1"),
                        _pos("link", "l1", "l2"),
                        _pos("sensor_ready", "l1"),
                        _pos("gate_bit", "l1"),
                    ),
                    (_atom("gate_bit", "l2"),),
                    cost=c_scan,
                )
            )
        else:
            oracles.append(
                OracleSchema(
                    "scan_gate",
                    (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
                    (_pos("at", "a", "l1"), _pos("link", "l1", "l2"), _pos("sensor_ready", "l1")),
                    (_atom("gate_bit", "l2"),),
                    cost=c_scan,
                )
            )

    domain = Domain(
        name="raw_graph_lock",
        types=types,
        predicates=preds,
        actions=tuple(actions),
        oracles=tuple(oracles),
    )

    n_extra = max(0, difficulty)
    locs = ["l0", "l1", "l2", "l_hub", "l_goal"] + [f"l_ext{i}" for i in range(n_extra)]
    objs = (
        [Object("ag0", "agent")]
        + [Object(l, "loc") for l in locs]
        + [Object("k_pos", "key"), Object("k_neg", "key"), Object("k_dec", "key")]
    )

    true_atoms: set[Atom] = {
        _atom("at", "ag0", "l0"),
        _atom("link", "l0", "l_hub"),
        _atom("link", "l_hub", "l1"),
        _atom("link", "l1", "l_hub"),
        _atom("link", "l_hub", "l2"),
        _atom("link", "l2", "l_hub"),
        _atom("link", "l_hub", "l_goal"),
        _atom("open_loc", "l0"),
        _atom("open_loc", "l_hub"),
        _atom("open_loc", "l1"),
        _atom("open_loc", "l2"),
        _atom("key_at", "k_pos", "l1"),
        _atom("key_at", "k_neg", "l2"),
        _atom("key_at", "k_dec", "l0"),
        _atom("unlocks", "k_pos", "l_goal"),
        _atom("unlocks", "k_neg", "l_goal"),
        _atom("key_pol_pos", "k_pos"),
    }
    if not (tier == 2 and not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME):
        true_atoms.add(_atom("key_pol_neg", "k_neg"))

    for i in range(n_extra):
        ext = f"l_ext{i}"
        true_atoms.add(_atom("link", "l_hub", ext))
        true_atoms.add(_atom("open_loc", ext))

    unknown_atoms: set[Atom] = set()
    forced_world: dict[Atom, TruthVal] = {}
    if tier == 1:
        if solvable:
            if rng.random() < 0.5:
                true_atoms.add(_atom("gate_bit", "l_goal"))
        else:
            true_atoms.discard(_atom("unlocks", "k_pos", "l_goal"))
            true_atoms.discard(_atom("unlocks", "k_neg", "l_goal"))
    else:
        unknown_atoms.add(_atom("gate_bit", "l_goal"))
        if unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            unknown_atoms.add(_atom("gate_bit", "l_hub"))
        if unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME:
            forced_world[_atom("gate_bit", "l_goal")] = TruthVal.FALSE
        else:
            forced_world[_atom("gate_bit", "l_goal")] = (
                TruthVal.TRUE if rng.random() < 0.5 else TruthVal.FALSE
            )

    prob, world = _build_complete_init_and_world(
        domain=domain,
        objects=tuple(objs),
        true_atoms=true_atoms,
        unknown_atoms=unknown_atoms,
        goal=(_pos("at", "ag0", "l_goal"),),
        tier=tier,
        rng=rng,
        forced_world_vals=forced_world,
    )
    return domain, prob, world, (1 if tier == 2 and solvable else None)


def _build_pipeline_craft(
    rng: random.Random,
    tier: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
    difficulty: int,
) -> tuple[Domain, Problem, HiddenWorld, int | None]:
    if difficulty >= 2:
        return _build_pipeline_craft_hard(rng, tier, solvable, unsolvable_mode, difficulty)
    types = (Type("item"), Type("stage"), Type("tool"))
    preds = (
        Predicate("at_stage", ("item", "stage")),
        Predicate("next_stage", ("stage", "stage")),
        Predicate("active_tool", ("tool",)),
        Predicate("needs_tool", ("stage", "tool")),
        Predicate("calibrated", ("stage",)),
        Predicate("item_spec", ("item",)),
        Predicate("done", ("item",)),
    )
    actions = (
        ActionSchema(
            "switch_tool",
            (_param("t1", "tool"), _param("t2", "tool")),
            (_pos("active_tool", "t1"),),
            (_neg("active_tool", "t1"), _pos("active_tool", "t2")),
            cost=1,
        ),
        ActionSchema(
            "calibrate_stage",
            (_param("s", "stage"), _param("t", "tool")),
            (_pos("active_tool", "t"), _pos("needs_tool", "s", "t")),
            (_pos("calibrated", "s"),),
            cost=rng.randint(1, 2),
        ),
        ActionSchema(
            "advance_item",
            (_param("i", "item"), _param("s1", "stage"), _param("s2", "stage"), _param("t", "tool")),
            (
                _pos("at_stage", "i", "s1"),
                _pos("next_stage", "s1", "s2"),
                _pos("calibrated", "s2"),
                _pos("active_tool", "t"),
                _pos("needs_tool", "s2", "t"),
            ),
            (_neg("at_stage", "i", "s1"), _pos("at_stage", "i", "s2")),
            cost=1,
        ),
        ActionSchema(
            "finish_pos",
            (_param("i", "item"), _param("s", "stage"), _param("t", "tool")),
            (
                _pos("at_stage", "i", "s"),
                _pos("calibrated", "s"),
                _pos("active_tool", "t"),
                _pos("needs_tool", "s", "t"),
                _pos("item_spec", "i"),
            ),
            (_pos("done", "i"),),
            cost=2,
        ),
        ActionSchema(
            "finish_neg",
            (_param("i", "item"), _param("s", "stage"), _param("t", "tool")),
            (
                _pos("at_stage", "i", "s"),
                _pos("calibrated", "s"),
                _pos("active_tool", "t"),
                _pos("needs_tool", "s", "t"),
                _neg("item_spec", "i"),
            ),
            (_pos("done", "i"),),
            cost=2,
        ),
    )

    oracles: list[OracleSchema] = []
    if tier == 2:
        if unsolvable_mode is UnsolvableMode.UNOBSERVABLE_UNKNOWN:
            oracles.append(
                OracleSchema(
                    "probe_item",
                    (_param("i", "item"), _param("s", "stage")),
                    (_pos("at_stage", "i", "s"), _pos("calibrated", "s")),
                    (_atom("done", "i"),),
                    cost=rng.randint(1, 3),
                )
            )
        elif unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            oracles.append(
                OracleSchema(
                    "probe_item",
                    (_param("i", "item"), _param("s", "stage")),
                    (_pos("at_stage", "i", "s"), _pos("done", "i")),
                    (_atom("item_spec", "i"),),
                    cost=rng.randint(1, 3),
                )
            )
        else:
            oracles.append(
                OracleSchema(
                    "probe_item",
                    (_param("i", "item"), _param("s", "stage")),
                    (_pos("at_stage", "i", "s"), _pos("calibrated", "s")),
                    (_atom("item_spec", "i"),),
                    cost=rng.randint(1, 3),
                )
            )

    if tier == 2 and not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME:
        actions_use = tuple(a for a in actions if a.name != "finish_neg")
    else:
        actions_use = actions

    domain = Domain(
        name="raw_pipeline_craft",
        types=types,
        predicates=preds,
        actions=actions_use,
        oracles=tuple(oracles),
    )
    stages = ["s0", "s1", "s2"] + [f"s_ext{i}" for i in range(max(0, difficulty))]
    objs = (
        [Object("it0", "item")]
        + [Object(s, "stage") for s in stages]
        + [Object("tl0", "tool"), Object("tl1", "tool"), Object("tl_dec", "tool")]
    )
    true_atoms: set[Atom] = {
        _atom("at_stage", "it0", "s0"),
        _atom("next_stage", "s0", "s1"),
        _atom("next_stage", "s1", "s2"),
        _atom("active_tool", "tl0"),
        _atom("needs_tool", "s1", "tl0"),
        _atom("needs_tool", "s2", "tl1"),
        _atom("calibrated", "s0"),
    }

    unknown_atoms: set[Atom] = set()
    forced_world: dict[Atom, TruthVal] = {}
    if tier == 1:
        if solvable:
            if rng.random() < 0.5:
                true_atoms.add(_atom("item_spec", "it0"))
        else:
            true_atoms.discard(_atom("needs_tool", "s2", "tl1"))
    else:
        unknown_atoms.add(_atom("item_spec", "it0"))
        if unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME:
            forced_world[_atom("item_spec", "it0")] = TruthVal.FALSE
        else:
            forced_world[_atom("item_spec", "it0")] = (
                TruthVal.TRUE if rng.random() < 0.5 else TruthVal.FALSE
            )

    prob, world = _build_complete_init_and_world(
        domain=domain,
        objects=tuple(objs),
        true_atoms=true_atoms,
        unknown_atoms=unknown_atoms,
        goal=(_pos("done", "it0"),),
        tier=tier,
        rng=rng,
        forced_world_vals=forced_world,
    )
    return domain, prob, world, (1 if tier == 2 and solvable else None)


def _build_resource_switch(
    rng: random.Random,
    tier: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
    difficulty: int,
) -> tuple[Domain, Problem, HiddenWorld, int | None]:
    if difficulty >= 2:
        return _build_resource_switch_hard(rng, tier, solvable, unsolvable_mode, difficulty)
    types = (Type("unit"), Type("slot"), Type("mode"))
    preds = (
        Predicate("in_slot", ("unit", "slot")),
        Predicate("slot_free", ("slot",)),
        Predicate("adj", ("slot", "slot")),
        Predicate("has_mode", ("unit", "mode")),
        Predicate("mode_pos", ("mode",)),
        Predicate("mode_neg", ("mode",)),
        Predicate("powered", ("slot",)),
        Predicate("slot_polarity", ("slot",)),
    )
    actions_clean = [
        ActionSchema(
            "slide_unit",
            (_param("u", "unit"), _param("s1", "slot"), _param("s2", "slot")),
            (_pos("in_slot", "u", "s1"), _pos("adj", "s1", "s2"), _pos("slot_free", "s2")),
            (
                _neg("in_slot", "u", "s1"),
                _pos("slot_free", "s1"),
                _pos("in_slot", "u", "s2"),
                _neg("slot_free", "s2"),
            ),
            cost=1,
        ),
        ActionSchema(
            "power_target",
            (_param("u", "unit"), _param("s1", "slot"), _param("s2", "slot")),
            (_pos("in_slot", "u", "s1"), _pos("adj", "s1", "s2")),
            (_pos("powered", "s2"),),
            cost=1,
        ),
        ActionSchema(
            "tune_mode",
            (_param("u", "unit"), _param("m1", "mode"), _param("m2", "mode")),
            (_pos("has_mode", "u", "m1"),),
            (_neg("has_mode", "u", "m1"), _pos("has_mode", "u", "m2")),
            cost=1,
        ),
        ActionSchema(
            "dock_pos",
            (_param("u", "unit"), _param("s1", "slot"), _param("s2", "slot"), _param("m", "mode")),
            (
                _pos("in_slot", "u", "s1"),
                _pos("adj", "s1", "s2"),
                _pos("powered", "s2"),
                _pos("has_mode", "u", "m"),
                _pos("mode_pos", "m"),
                _pos("slot_polarity", "s2"),
            ),
            (_neg("in_slot", "u", "s1"), _pos("slot_free", "s1"), _pos("in_slot", "u", "s2")),
            cost=2,
        ),
    ]
    if not (tier == 2 and not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME):
        actions_clean.append(
            ActionSchema(
                "dock_neg",
                (
                    _param("u", "unit"),
                    _param("s1", "slot"),
                    _param("s2", "slot"),
                    _param("m", "mode"),
                ),
                (
                    _pos("in_slot", "u", "s1"),
                    _pos("adj", "s1", "s2"),
                    _pos("powered", "s2"),
                    _pos("has_mode", "u", "m"),
                    _pos("mode_neg", "m"),
                    _neg("slot_polarity", "s2"),
                ),
                (_neg("in_slot", "u", "s1"), _pos("slot_free", "s1"), _pos("in_slot", "u", "s2")),
                cost=2,
            )
        )

    oracles: list[OracleSchema] = []
    if tier == 2:
        if unsolvable_mode is UnsolvableMode.UNOBSERVABLE_UNKNOWN:
            oracles.append(
                OracleSchema(
                    "check_slot",
                    (_param("s", "slot"),),
                    (_pos("powered", "s"),),
                    (_atom("powered", "s"),),
                    cost=2,
                )
            )
        elif unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            oracles.append(
                OracleSchema(
                    "check_slot",
                    (_param("s", "slot"),),
                    (_pos("powered", "s"), _pos("slot_polarity", "s")),
                    (_atom("slot_polarity", "s"),),
                    cost=2,
                )
            )
        else:
            oracles.append(
                OracleSchema(
                    "check_slot",
                    (_param("s", "slot"),),
                    (_pos("powered", "s"),),
                    (_atom("slot_polarity", "s"),),
                    cost=2,
                )
            )

    domain = Domain(
        name="raw_resource_switch",
        types=types,
        predicates=preds,
        actions=tuple(actions_clean),
        oracles=tuple(oracles),
    )

    slots = ["sl0", "sl1", "sl2", "sl_goal"] + [f"sl_ext{i}" for i in range(max(0, difficulty))]
    objs = (
        [Object("u0", "unit"), Object("u_blk", "unit")]
        + [Object(s, "slot") for s in slots]
        + [Object("m_init", "mode"), Object("m_pos", "mode"), Object("m_neg", "mode")]
    )
    true_atoms: set[Atom] = {
        _atom("in_slot", "u0", "sl0"),
        _atom("in_slot", "u_blk", "sl1"),
        _atom("slot_free", "sl2"),
        _atom("adj", "sl0", "sl1"),
        _atom("adj", "sl1", "sl0"),
        _atom("adj", "sl1", "sl2"),
        _atom("adj", "sl2", "sl1"),
        _atom("adj", "sl1", "sl_goal"),
        _atom("has_mode", "u0", "m_init"),
        _atom("mode_pos", "m_pos"),
        _atom("mode_neg", "m_neg"),
    }
    unknown_atoms: set[Atom] = set()
    forced_world: dict[Atom, TruthVal] = {}
    if tier == 1:
        if solvable:
            if rng.random() < 0.5:
                true_atoms.add(_atom("slot_polarity", "sl_goal"))
        else:
            true_atoms.discard(_atom("adj", "sl1", "sl_goal"))
    else:
        unknown_atoms.add(_atom("slot_polarity", "sl_goal"))
        if unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME:
            forced_world[_atom("slot_polarity", "sl_goal")] = TruthVal.FALSE
        else:
            forced_world[_atom("slot_polarity", "sl_goal")] = (
                TruthVal.TRUE if rng.random() < 0.5 else TruthVal.FALSE
            )

    prob, world = _build_complete_init_and_world(
        domain=domain,
        objects=tuple(objs),
        true_atoms=true_atoms,
        unknown_atoms=unknown_atoms,
        goal=(_pos("in_slot", "u0", "sl_goal"),),
        tier=tier,
        rng=rng,
        forced_world_vals=forced_world,
    )
    return domain, prob, world, (1 if tier == 2 and solvable else None)


def _build_causal_relay(
    rng: random.Random,
    tier: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
    difficulty: int,
) -> tuple[Domain, Problem, HiddenWorld, int | None]:
    if difficulty >= 2:
        return _build_causal_relay_hard(rng, tier, solvable, unsolvable_mode, difficulty)
    types = (Type("node"), Type("channel"))
    preds = (
        Predicate("active", ("node",)),
        Predicate("cleared", ("node",)),
        Predicate("edge", ("node", "node")),
        Predicate("on_ch", ("node", "channel")),
        Predicate("inhibited", ("node",)),
        Predicate("sink_bit", ("node",)),
        Predicate("goal_latched", ("node",)),
    )
    actions = [
        ActionSchema(
            "clear_node",
            (_param("n", "node"),),
            (_neg("active", "n"), _neg("inhibited", "n")),
            (_pos("cleared", "n"),),
            cost=1,
        ),
        ActionSchema(
            "disinhibit",
            (_param("n1", "node"), _param("n2", "node")),
            (_pos("active", "n1"), _pos("edge", "n1", "n2"), _pos("inhibited", "n2")),
            (_neg("inhibited", "n2"),),
            cost=2,
        ),
        ActionSchema(
            "propagate",
            (_param("n1", "node"), _param("n2", "node"), _param("c", "channel")),
            (_pos("active", "n1"), _pos("edge", "n1", "n2"), _pos("cleared", "n2"), _pos("on_ch", "n2", "c")),
            (_pos("active", "n2"),),
            cost=1,
        ),
        ActionSchema(
            "latch_pos",
            (_param("n1", "node"), _param("n2", "node")),
            (_pos("active", "n1"), _pos("edge", "n1", "n2"), _pos("sink_bit", "n1")),
            (_pos("goal_latched", "n2"),),
            cost=2,
        ),
    ]
    if not (tier == 2 and not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME):
        actions.append(
            ActionSchema(
                "latch_neg",
                (_param("n1", "node"), _param("n2", "node")),
                (_pos("active", "n1"), _pos("edge", "n1", "n2"), _neg("sink_bit", "n1")),
                (_pos("goal_latched", "n2"),),
                cost=2,
            )
        )

    oracles: list[OracleSchema] = []
    if tier == 2:
        if unsolvable_mode is UnsolvableMode.UNOBSERVABLE_UNKNOWN:
            oracles.append(
                OracleSchema(
                    "read_telemetry",
                    (_param("n", "node"),),
                    (_pos("active", "n"),),
                    (_atom("cleared", "n"),),
                    cost=2,
                )
            )
        elif unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            oracles.append(
                OracleSchema(
                    "read_telemetry",
                    (_param("n", "node"),),
                    (_pos("active", "n"), _pos("sink_bit", "n")),
                    (_atom("sink_bit", "n"),),
                    cost=2,
                )
            )
        else:
            oracles.append(
                OracleSchema(
                    "read_telemetry",
                    (_param("n", "node"),),
                    (_pos("active", "n"),),
                    (_atom("sink_bit", "n"),),
                    cost=2,
                )
            )

    domain = Domain(
        name="raw_causal_relay",
        types=types,
        predicates=preds,
        actions=tuple(actions),
        oracles=tuple(oracles),
    )
    nodes = ["n0", "n1", "n2", "n_sink"] + [f"n_ext{i}" for i in range(max(0, difficulty))]
    objs = [Object(n, "node") for n in nodes] + [Object("ch0", "channel")]
    true_atoms: set[Atom] = {
        _atom("active", "n0"),
        _atom("edge", "n0", "n1"),
        _atom("edge", "n1", "n2"),
        _atom("edge", "n2", "n_sink"),
        _atom("inhibited", "n1"),
        _atom("on_ch", "n1", "ch0"),
        _atom("on_ch", "n2", "ch0"),
    }
    unknown_atoms: set[Atom] = set()
    forced_world: dict[Atom, TruthVal] = {}
    if tier == 1:
        if solvable:
            if rng.random() < 0.5:
                true_atoms.add(_atom("sink_bit", "n2"))
        else:
            true_atoms.discard(_atom("edge", "n2", "n_sink"))
    else:
        unknown_atoms.add(_atom("sink_bit", "n2"))
        if unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME:
            forced_world[_atom("sink_bit", "n2")] = TruthVal.FALSE
        else:
            forced_world[_atom("sink_bit", "n2")] = (
                TruthVal.TRUE if rng.random() < 0.5 else TruthVal.FALSE
            )

    prob, world = _build_complete_init_and_world(
        domain=domain,
        objects=tuple(objs),
        true_atoms=true_atoms,
        unknown_atoms=unknown_atoms,
        goal=(_pos("goal_latched", "n_sink"),),
        tier=tier,
        rng=rng,
        forced_world_vals=forced_world,
    )
    return domain, prob, world, (1 if tier == 2 and solvable else None)


def _build_locked_conveyor(
    rng: random.Random,
    tier: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
    difficulty: int,
) -> tuple[Domain, Problem, HiddenWorld, int | None]:
    if difficulty >= 2:
        return _build_locked_conveyor_hard(rng, tier, solvable, unsolvable_mode, difficulty)
    types = (Type("pallet"), Type("station"), Type("polarity"), Type("gate"))
    preds = (
        Predicate("at_st", ("pallet", "station")),
        Predicate("conveyor", ("station", "station", "gate")),
        Predicate("gate_pol", ("gate", "polarity")),
        Predicate("has_pol", ("pallet", "polarity")),
        Predicate("checked", ("gate",)),
        Predicate("fault_bit", ("gate",)),
        Predicate("delivered", ("pallet",)),
    )
    actions = [
        ActionSchema(
            "flip_pol",
            (_param("p", "pallet"), _param("q1", "polarity"), _param("q2", "polarity")),
            (_pos("has_pol", "p", "q1"),),
            (_neg("has_pol", "p", "q1"), _pos("has_pol", "p", "q2")),
            cost=1,
        ),
        ActionSchema(
            "run_belt",
            (
                _param("p", "pallet"),
                _param("s1", "station"),
                _param("s2", "station"),
                _param("g", "gate"),
                _param("q", "polarity"),
            ),
            (
                _pos("at_st", "p", "s1"),
                _pos("conveyor", "s1", "s2", "g"),
                _pos("gate_pol", "g", "q"),
                _pos("has_pol", "p", "q"),
            ),
            (_neg("at_st", "p", "s1"), _pos("at_st", "p", "s2")),
            cost=1,
        ),
        ActionSchema(
            "arm_gate",
            (_param("p", "pallet"), _param("s", "station"), _param("g", "gate")),
            (_pos("at_st", "p", "s"), _pos("conveyor", "s", "s", "g")),
            (_pos("checked", "g"),),
            cost=1,
        ),
        ActionSchema(
            "deliver_pos",
            (_param("p", "pallet"), _param("s", "station"), _param("g", "gate")),
            (_pos("at_st", "p", "s"), _pos("checked", "g"), _pos("fault_bit", "g")),
            (_pos("delivered", "p"),),
            cost=2,
        ),
    ]
    if not (tier == 2 and not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME):
        actions.append(
            ActionSchema(
                "deliver_neg",
                (_param("p", "pallet"), _param("s", "station"), _param("g", "gate")),
                (_pos("at_st", "p", "s"), _pos("checked", "g"), _neg("fault_bit", "g")),
                (_pos("delivered", "p"),),
                cost=2,
            )
        )

    oracles: list[OracleSchema] = []
    if tier == 2:
        if unsolvable_mode is UnsolvableMode.UNOBSERVABLE_UNKNOWN:
            oracles.append(
                OracleSchema(
                    "sense_gate",
                    (_param("g", "gate"),),
                    (_pos("checked", "g"),),
                    (_atom("checked", "g"),),
                    cost=2,
                )
            )
        elif unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            oracles.append(
                OracleSchema(
                    "sense_gate",
                    (_param("g", "gate"),),
                    (_pos("checked", "g"), _pos("fault_bit", "g")),
                    (_atom("fault_bit", "g"),),
                    cost=2,
                )
            )
        else:
            oracles.append(
                OracleSchema(
                    "sense_gate",
                    (_param("g", "gate"),),
                    (_pos("checked", "g"),),
                    (_atom("fault_bit", "g"),),
                    cost=2,
                )
            )

    domain = Domain(
        name="raw_locked_conveyor",
        types=types,
        predicates=preds,
        actions=tuple(actions),
        oracles=tuple(oracles),
    )
    stations = ["st0", "st1", "st2"] + [f"st_ext{i}" for i in range(max(0, difficulty))]
    objs = (
        [Object("pal0", "pallet")]
        + [Object(s, "station") for s in stations]
        + [Object("pol_a", "polarity"), Object("pol_b", "polarity")]
        + [Object("g0", "gate"), Object("g1", "gate")]
    )
    true_atoms: set[Atom] = {
        _atom("at_st", "pal0", "st0"),
        _atom("has_pol", "pal0", "pol_a"),
        _atom("conveyor", "st0", "st1", "g0"),
        _atom("conveyor", "st1", "st2", "g1"),
        _atom("conveyor", "st2", "st2", "g1"),
        _atom("gate_pol", "g0", "pol_a"),
        _atom("gate_pol", "g1", "pol_b"),
    }
    unknown_atoms: set[Atom] = set()
    forced_world: dict[Atom, TruthVal] = {}
    if tier == 1:
        if solvable:
            if rng.random() < 0.5:
                true_atoms.add(_atom("fault_bit", "g1"))
        else:
            true_atoms.discard(_atom("conveyor", "st1", "st2", "g1"))
    else:
        unknown_atoms.add(_atom("fault_bit", "g1"))
        if unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME:
            forced_world[_atom("fault_bit", "g1")] = TruthVal.FALSE
        else:
            forced_world[_atom("fault_bit", "g1")] = (
                TruthVal.TRUE if rng.random() < 0.5 else TruthVal.FALSE
            )

    prob, world = _build_complete_init_and_world(
        domain=domain,
        objects=tuple(objs),
        true_atoms=true_atoms,
        unknown_atoms=unknown_atoms,
        goal=(_pos("delivered", "pal0"),),
        tier=tier,
        rng=rng,
        forced_world_vals=forced_world,
    )
    return domain, prob, world, (1 if tier == 2 and solvable else None)


def _build_contingency_gate(
    rng: random.Random,
    tier: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
    difficulty: int,
) -> tuple[Domain, Problem, HiddenWorld, int | None]:
    if difficulty >= 2:
        return _build_contingency_gate_hard(rng, tier, solvable, unsolvable_mode, difficulty)
    types = (Type("agent"), Type("zone"), Type("token"), Type("probe"), Type("badge"))
    preds = (
        Predicate("in_zone", ("agent", "zone")),
        Predicate("corridor", ("zone", "zone")),
        Predicate("zone_open", ("zone",)),
        Predicate("has_token", ("agent", "token")),
        Predicate("token_at", ("token", "zone")),
        Predicate("tok_pos", ("token",)),
        Predicate("tok_neg", ("token",)),
        Predicate("probe_armed", ("probe", "zone")),
        Predicate("gate_secret", ("zone",)),
        Predicate("minted", ("agent", "badge")),
        Predicate("vault", ("zone",)),
    )
    actions = [
        ActionSchema(
            "walk",
            (_param("a", "agent"), _param("z1", "zone"), _param("z2", "zone")),
            (_pos("in_zone", "a", "z1"), _pos("corridor", "z1", "z2"), _pos("zone_open", "z2")),
            (_neg("in_zone", "a", "z1"), _pos("in_zone", "a", "z2")),
            cost=1,
        ),
        ActionSchema(
            "take_token",
            (_param("a", "agent"), _param("t", "token"), _param("z", "zone")),
            (_pos("in_zone", "a", "z"), _pos("token_at", "t", "z")),
            (_neg("token_at", "t", "z"), _pos("has_token", "a", "t")),
            cost=1,
        ),
        ActionSchema(
            "arm_probe",
            (_param("a", "agent"), _param("pr", "probe"), _param("z", "zone")),
            (_pos("in_zone", "a", "z"),),
            (_pos("probe_armed", "pr", "z"),),
            cost=1,
        ),
        ActionSchema(
            "open_pos",
            (_param("a", "agent"), _param("z1", "zone"), _param("z2", "zone"), _param("t", "token")),
            (
                _pos("in_zone", "a", "z1"),
                _pos("corridor", "z1", "z2"),
                _pos("has_token", "a", "t"),
                _pos("tok_pos", "t"),
                _pos("gate_secret", "z2"),
            ),
            (_pos("zone_open", "z2"),),
            cost=2,
        ),
        ActionSchema(
            "mint_badge",
            (_param("a", "agent"), _param("b", "badge"), _param("z", "zone")),
            (_pos("in_zone", "a", "z"), _pos("zone_open", "z"), _pos("vault", "z")),
            (_pos("minted", "a", "b"),),
            cost=1,
        ),
    ]
    if not (tier == 2 and not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME):
        actions.append(
            ActionSchema(
                "open_neg",
                (
                    _param("a", "agent"),
                    _param("z1", "zone"),
                    _param("z2", "zone"),
                    _param("t", "token"),
                ),
                (
                    _pos("in_zone", "a", "z1"),
                    _pos("corridor", "z1", "z2"),
                    _pos("has_token", "a", "t"),
                    _pos("tok_neg", "t"),
                    _neg("gate_secret", "z2"),
                ),
                (_pos("zone_open", "z2"),),
                cost=2,
            )
        )

    oracles: list[OracleSchema] = []
    if tier == 2:
        if unsolvable_mode is UnsolvableMode.UNOBSERVABLE_UNKNOWN:
            oracles.append(
                OracleSchema(
                    "scan_secret",
                    (_param("a", "agent"), _param("pr", "probe"), _param("z1", "zone"), _param("z2", "zone")),
                    (_pos("in_zone", "a", "z1"), _pos("corridor", "z1", "z2"), _pos("probe_armed", "pr", "z1")),
                    (_atom("zone_open", "z2"),),
                    cost=2,
                )
            )
        elif unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            oracles.append(
                OracleSchema(
                    "scan_secret",
                    (_param("a", "agent"), _param("pr", "probe"), _param("z1", "zone"), _param("z2", "zone")),
                    (
                        _pos("in_zone", "a", "z1"),
                        _pos("corridor", "z1", "z2"),
                        _pos("probe_armed", "pr", "z1"),
                        _pos("zone_open", "z2"),
                    ),
                    (_atom("gate_secret", "z2"),),
                    cost=2,
                )
            )
        else:
            oracles.append(
                OracleSchema(
                    "scan_secret",
                    (_param("a", "agent"), _param("pr", "probe"), _param("z1", "zone"), _param("z2", "zone")),
                    (_pos("in_zone", "a", "z1"), _pos("corridor", "z1", "z2"), _pos("probe_armed", "pr", "z1")),
                    (_atom("gate_secret", "z2"),),
                    cost=2,
                )
            )

    domain = Domain(
        name="raw_contingency_gate",
        types=types,
        predicates=preds,
        actions=tuple(actions),
        oracles=tuple(oracles),
    )

    zones = ["z0", "z_hub", "z_a", "z_b", "z_vault"] + [f"z_ext{i}" for i in range(max(0, difficulty))]
    objs = (
        [Object("ag0", "agent")]
        + [Object(z, "zone") for z in zones]
        + [Object("tk_pos", "token"), Object("tk_neg", "token")]
        + [Object("pr0", "probe"), Object("bd0", "badge")]
    )
    true_atoms: set[Atom] = {
        _atom("in_zone", "ag0", "z0"),
        _atom("corridor", "z0", "z_hub"),
        _atom("corridor", "z_hub", "z_a"),
        _atom("corridor", "z_a", "z_hub"),
        _atom("corridor", "z_hub", "z_b"),
        _atom("corridor", "z_b", "z_hub"),
        _atom("corridor", "z_hub", "z_vault"),
        _atom("zone_open", "z0"),
        _atom("zone_open", "z_hub"),
        _atom("zone_open", "z_a"),
        _atom("zone_open", "z_b"),
        _atom("token_at", "tk_pos", "z_a"),
        _atom("token_at", "tk_neg", "z_b"),
        _atom("tok_pos", "tk_pos"),
        _atom("tok_neg", "tk_neg"),
        _atom("vault", "z_vault"),
    }
    unknown_atoms: set[Atom] = set()
    forced_world: dict[Atom, TruthVal] = {}
    if tier == 1:
        if solvable:
            if rng.random() < 0.5:
                true_atoms.add(_atom("gate_secret", "z_vault"))
        else:
            true_atoms.discard(_atom("corridor", "z_hub", "z_vault"))
    else:
        unknown_atoms.add(_atom("gate_secret", "z_vault"))
        if unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME:
            forced_world[_atom("gate_secret", "z_vault")] = TruthVal.FALSE
        else:
            forced_world[_atom("gate_secret", "z_vault")] = (
                TruthVal.TRUE if rng.random() < 0.5 else TruthVal.FALSE
            )

    prob, world = _build_complete_init_and_world(
        domain=domain,
        objects=tuple(objs),
        true_atoms=true_atoms,
        unknown_atoms=unknown_atoms,
        goal=(_pos("minted", "ag0", "bd0"),),
        tier=tier,
        rng=rng,
        forced_world_vals=forced_world,
    )
    return domain, prob, world, (1 if tier == 2 and solvable else None)


def _build_coupled_pair(
    rng: random.Random,
    tier: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
    difficulty: int,
) -> tuple[Domain, Problem, HiddenWorld, int | None]:
    if difficulty >= 2:
        return _build_coupled_pair_hard(rng, tier, solvable, unsolvable_mode, difficulty)
    types = (Type("worker"), Type("station"), Type("part"), Type("spec"))
    preds = (
        Predicate("w_at", ("worker", "station")),
        Predicate("p_at", ("part", "station")),
        Predicate("w_free", ("worker",)),
        Predicate("carrying", ("worker", "part")),
        Predicate("connected", ("station", "station")),
        Predicate("cal_spec", ("station", "spec")),
        Predicate("spec_pos", ("spec",)),
        Predicate("spec_neg", ("spec",)),
        Predicate("defect_bit", ("part",)),
        Predicate("assembled", ("part",)),
    )
    actions = [
        ActionSchema(
            "move_w",
            (_param("w", "worker"), _param("s1", "station"), _param("s2", "station")),
            (_pos("w_at", "w", "s1"), _pos("connected", "s1", "s2")),
            (_neg("w_at", "w", "s1"), _pos("w_at", "w", "s2")),
            cost=1,
        ),
        ActionSchema(
            "pick_p",
            (_param("w", "worker"), _param("p", "part"), _param("s", "station")),
            (_pos("w_at", "w", "s"), _pos("p_at", "p", "s"), _pos("w_free", "w")),
            (_neg("w_free", "w"), _neg("p_at", "p", "s"), _pos("carrying", "w", "p")),
            cost=1,
        ),
        ActionSchema(
            "drop_p",
            (_param("w", "worker"), _param("p", "part"), _param("s", "station")),
            (_pos("w_at", "w", "s"), _pos("carrying", "w", "p")),
            (_pos("w_free", "w"), _pos("p_at", "p", "s"), _neg("carrying", "w", "p")),
            cost=1,
        ),
        ActionSchema(
            "calibrate",
            (_param("w", "worker"), _param("s", "station"), _param("sp", "spec")),
            (_pos("w_at", "w", "s"), _pos("w_free", "w")),
            (_pos("cal_spec", "s", "sp"),),
            cost=1,
        ),
        ActionSchema(
            "assemble_pos",
            (_param("w", "worker"), _param("p", "part"), _param("s", "station"), _param("sp", "spec")),
            (
                _pos("w_at", "w", "s"),
                _pos("carrying", "w", "p"),
                _pos("cal_spec", "s", "sp"),
                _pos("spec_pos", "sp"),
                _pos("defect_bit", "p"),
            ),
            (_pos("assembled", "p"),),
            cost=2,
        ),
    ]
    if not (tier == 2 and not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME):
        actions.append(
            ActionSchema(
                "assemble_neg",
                (
                    _param("w", "worker"),
                    _param("p", "part"),
                    _param("s", "station"),
                    _param("sp", "spec"),
                ),
                (
                    _pos("w_at", "w", "s"),
                    _pos("carrying", "w", "p"),
                    _pos("cal_spec", "s", "sp"),
                    _pos("spec_neg", "sp"),
                    _neg("defect_bit", "p"),
                ),
                (_pos("assembled", "p"),),
                cost=2,
            )
        )

    oracles: list[OracleSchema] = []
    if tier == 2:
        if unsolvable_mode is UnsolvableMode.UNOBSERVABLE_UNKNOWN:
            oracles.append(
                OracleSchema(
                    "inspect_part",
                    (_param("w", "worker"), _param("p", "part"), _param("s", "station")),
                    (_pos("w_at", "w", "s"), _pos("carrying", "w", "p")),
                    (_atom("assembled", "p"),),
                    cost=2,
                )
            )
        elif unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            oracles.append(
                OracleSchema(
                    "inspect_part",
                    (_param("w", "worker"), _param("p", "part"), _param("s", "station")),
                    (_pos("w_at", "w", "s"), _pos("carrying", "w", "p"), _pos("assembled", "p")),
                    (_atom("defect_bit", "p"),),
                    cost=2,
                )
            )
        else:
            oracles.append(
                OracleSchema(
                    "inspect_part",
                    (_param("w", "worker"), _param("p", "part"), _param("s", "station")),
                    (_pos("w_at", "w", "s"), _pos("carrying", "w", "p")),
                    (_atom("defect_bit", "p"),),
                    cost=2,
                )
            )

    domain = Domain(
        name="raw_coupled_pair",
        types=types,
        predicates=preds,
        actions=tuple(actions),
        oracles=tuple(oracles),
    )

    stations = ["st0", "st1", "st2"] + [f"st_ext{i}" for i in range(max(0, difficulty))]
    objs = (
        [Object("wk0", "worker")]
        + [Object(s, "station") for s in stations]
        + [Object("pt0", "part")]
        + [Object("sp_pos", "spec"), Object("sp_neg", "spec")]
    )
    true_atoms: set[Atom] = {
        _atom("w_at", "wk0", "st0"),
        _atom("w_free", "wk0"),
        _atom("p_at", "pt0", "st1"),
        _atom("connected", "st0", "st1"),
        _atom("connected", "st1", "st2"),
        _atom("connected", "st2", "st1"),
        _atom("spec_pos", "sp_pos"),
        _atom("spec_neg", "sp_neg"),
    }
    unknown_atoms: set[Atom] = set()
    forced_world: dict[Atom, TruthVal] = {}
    if tier == 1:
        if solvable:
            if rng.random() < 0.5:
                true_atoms.add(_atom("defect_bit", "pt0"))
        else:
            true_atoms.discard(_atom("connected", "st0", "st1"))
    else:
        unknown_atoms.add(_atom("defect_bit", "pt0"))
        if unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME:
            forced_world[_atom("defect_bit", "pt0")] = TruthVal.FALSE
        else:
            forced_world[_atom("defect_bit", "pt0")] = (
                TruthVal.TRUE if rng.random() < 0.5 else TruthVal.FALSE
            )

    prob, world = _build_complete_init_and_world(
        domain=domain,
        objects=tuple(objs),
        true_atoms=true_atoms,
        unknown_atoms=unknown_atoms,
        goal=(_pos("assembled", "pt0"),),
        tier=tier,
        rng=rng,
        forced_world_vals=forced_world,
    )
    return domain, prob, world, (1 if tier == 2 and solvable else None)


# ==============================================================================
# Difficulty >= 2 Hardened Delete-Relaxation-Resistant Builders
# ==============================================================================


def _build_graph_lock_hard(
    rng: random.Random,
    tier: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
    difficulty: int,
) -> tuple[Domain, Problem, HiddenWorld, int | None]:
    """TRAIN F0 Hard: Sequential multi-gate locks + capacity-1 keys + charge trap + decoys."""
    types = (Type("agent"), Type("loc"), Type("key"))
    preds = (
        Predicate("at", ("agent", "loc")),
        Predicate("link", ("loc", "loc")),
        Predicate("next_gate", ("loc", "loc")),
        Predicate("key_at", ("key", "loc")),
        Predicate("holds", ("agent", "key")),
        Predicate("hand_free", ("agent",)),
        Predicate("open_loc", ("loc",)),
        Predicate("gate_bit", ("loc",)),
        Predicate("sensor_ready", ("loc",)),
        Predicate("armed", ("agent",)),
        Predicate("decoy_bit", ("loc",)),
        Predicate("key_pol_pos", ("key",)),
        Predicate("key_pol_neg", ("key",)),
        Predicate("charge", ("key",)),
        Predicate("dec1", ("key", "key")),
        Predicate("dec2", ("key", "key")),
        Predicate("permit_safe", ("agent",)),
        Predicate("permit_rush", ("agent",)),
        Predicate("key_matched_pos", ("agent",)),
        Predicate("key_matched_neg", ("agent",)),
    )

    k_active = min(difficulty, 4)
    d_decoys = k_active
    c_objs = [f"ch{i}" for i in range(k_active + 1)]

    actions_hard = [
        ActionSchema(
            "move",
            (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
            (_pos("at", "a", "l1"), _pos("link", "l1", "l2"), _pos("open_loc", "l2")),
            (_neg("at", "a", "l1"), _pos("at", "a", "l2")),
            cost=1,
        ),
        ActionSchema(
            "pickup",
            (_param("a", "agent"), _param("k", "key"), _param("l", "loc")),
            (_pos("at", "a", "l"), _pos("key_at", "k", "l"), _pos("hand_free", "a")),
            (_neg("hand_free", "a"), _neg("key_at", "k", "l"), _pos("holds", "a", "k")),
            cost=1,
        ),
        ActionSchema(
            "drop",
            (_param("a", "agent"), _param("k", "key"), _param("l", "loc")),
            (_pos("at", "a", "l"), _pos("holds", "a", "k")),
            (_pos("hand_free", "a"), _pos("key_at", "k", "l"), _neg("holds", "a", "k")),
            cost=1,
        ),
        ActionSchema(
            "toggle_arm",
            (_param("a", "agent"),),
            (_neg("armed", "a"),),
            (_pos("armed", "a"),),
            cost=1,
        ),
        ActionSchema(
            "match_pos",
            (_param("a", "agent"), _param("k", "key")),
            (_pos("holds", "a", "k"), _pos("key_pol_pos", "k")),
            (_neg("key_matched_neg", "a"), _pos("key_matched_pos", "a")),
            cost=2,
        ),
        ActionSchema(
            "match_neg",
            (_param("a", "agent"), _param("k", "key")),
            (_pos("holds", "a", "k"), _pos("key_pol_neg", "k")),
            (_neg("key_matched_pos", "a"), _pos("key_matched_neg", "a")),
            cost=2,
        ),
        ActionSchema(
            "pay_safe",
            (_param("a", "agent"), _param("c1", "key"), _param("c2", "key")),
            (_pos("charge", "c1"), _pos("dec1", "c1", "c2"), _neg("permit_safe", "a"), _neg("permit_rush", "a")),
            (_neg("charge", "c1"), _pos("charge", "c2"), _pos("permit_safe", "a")),
            cost=1,
        ),
        ActionSchema(
            "pay_rush",
            (_param("a", "agent"), _param("c1", "key"), _param("c2", "key")),
            (_pos("charge", "c1"), _pos("dec2", "c1", "c2"), _neg("permit_rush", "a"), _neg("permit_safe", "a")),
            (_neg("charge", "c1"), _pos("charge", "c2"), _pos("permit_rush", "a")),
            cost=1,
        ),
        ActionSchema(
            "unlock_pos",
            (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
            (
                _pos("at", "a", "l1"),
                _pos("next_gate", "l1", "l2"),
                _pos("permit_safe", "a"),
                _pos("key_matched_pos", "a"),
                _pos("gate_bit", "l2"),
            ),
            (_neg("permit_safe", "a"), _pos("open_loc", "l2")),
            cost=3,
        ),
        ActionSchema(
            "rush_unlock",
            (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
            (
                _pos("at", "a", "l1"),
                _pos("next_gate", "l1", "l2"),
                _pos("permit_rush", "a"),
                _pos("armed", "a"),
                _pos("gate_bit", "l2"),
            ),
            (_neg("permit_rush", "a"), _pos("open_loc", "l2")),
            cost=1,
        ),
        ActionSchema(
            "decoy_shortcut",
            (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
            (
                _pos("at", "a", "l1"),
                _pos("decoy_bit", "l1"),
                _pos("permit_safe", "a"),
                _pos("next_gate", "l1", "l2"),
            ),
            (_neg("permit_safe", "a"), _pos("open_loc", "l2")),
            cost=5,
        ),
    ]
    if tier == 2:
        actions_hard.append(
            ActionSchema(
                "prime_sensor",
                (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
                (_pos("at", "a", "l1"), _pos("next_gate", "l1", "l2")),
                (_pos("sensor_ready", "l1"),),
                cost=1,
            )
        )
    if not (tier == 2 and not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME):
        actions_hard.append(
            ActionSchema(
                "unlock_neg",
                (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
                (
                    _pos("at", "a", "l1"),
                    _pos("next_gate", "l1", "l2"),
                    _pos("permit_safe", "a"),
                    _pos("key_matched_neg", "a"),
                    _neg("gate_bit", "l2"),
                ),
                (_neg("permit_safe", "a"), _pos("open_loc", "l2")),
                cost=3,
            )
        )
        actions_hard.append(
            ActionSchema(
                "rush_unlock_neg",
                (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
                (
                    _pos("at", "a", "l1"),
                    _pos("next_gate", "l1", "l2"),
                    _pos("permit_rush", "a"),
                    _pos("armed", "a"),
                    _neg("gate_bit", "l2"),
                ),
                (_neg("permit_rush", "a"), _pos("open_loc", "l2")),
                cost=1,
            )
        )

    oracles: list[OracleSchema] = []
    if tier == 2:
        if unsolvable_mode is UnsolvableMode.UNOBSERVABLE_UNKNOWN:
            oracles.append(
                OracleSchema(
                    "scan_gate",
                    (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
                    (_pos("at", "a", "l1"), _pos("next_gate", "l1", "l2"), _pos("sensor_ready", "l1")),
                    (_atom("sensor_ready", "l2"),),
                    cost=1,
                )
            )
        elif unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            oracles.append(
                OracleSchema(
                    "scan_gate",
                    (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
                    (
                        _pos("at", "a", "l1"),
                        _pos("next_gate", "l1", "l2"),
                        _pos("sensor_ready", "l1"),
                        _pos("gate_bit", "l2"),
                    ),
                    (_atom("gate_bit", "l2"),),
                    cost=1,
                )
            )
        else:
            oracles.append(
                OracleSchema(
                    "scan_gate",
                    (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
                    (_pos("at", "a", "l1"), _pos("next_gate", "l1", "l2"), _pos("sensor_ready", "l1")),
                    (_atom("gate_bit", "l2"),),
                    cost=1,
                )
            )
        oracles.append(
            OracleSchema(
                "probe_decoy",
                (_param("a", "agent"), _param("l1", "loc"), _param("l2", "loc")),
                (_pos("at", "a", "l1"), _pos("next_gate", "l1", "l2")),
                (_atom("decoy_bit", "l1"),),
                cost=1,
            )
        )

    domain = Domain(
        name="raw_graph_lock_hard",
        types=types,
        predicates=preds,
        actions=tuple(actions_hard),
        oracles=tuple(oracles),
    )

    gate_locs = [f"l_g{i}" for i in range(k_active)]
    locs = ["l0", "l_k"] + gate_locs
    objs = (
        [Object("ag0", "agent")]
        + [Object(l, "loc") for l in locs]
        + [Object("k_pos", "key"), Object("k_neg", "key")]
        + [Object(c, "key") for c in c_objs]
    )

    true_atoms: set[Atom] = {
        _atom("at", "ag0", "l0"),
        _atom("hand_free", "ag0"),
        _atom("open_loc", "l0"),
        _atom("open_loc", "l_k"),
        _atom("link", "l0", "l_k"),
        _atom("link", "l_k", "l0"),
        _atom("key_at", "k_pos", "l_k"),
        _atom("key_at", "k_neg", "l_k"),
        _atom("key_pol_pos", "k_pos"),
        _atom("key_pol_neg", "k_neg"),
    }

    prev = "l0"
    for g in gate_locs:
        true_atoms.add(_atom("link", prev, g))
        true_atoms.add(_atom("link", g, prev))
        true_atoms.add(_atom("next_gate", prev, g))
        prev = g

    _add_charge_ladder(true_atoms, "charge", "dec1", "dec2", c_objs, initial_idx=k_active, rush_step=max(2, k_active - 1))

    unknown_atoms: set[Atom] = set()
    forced_world: dict[Atom, TruthVal] = {}
    active_bits = _sample_active_bits(rng, k_active, solvable, unsolvable_mode)

    if tier == 1:
        if solvable:
            for g, b in zip(gate_locs, active_bits):
                if b is TruthVal.TRUE:
                    true_atoms.add(_atom("gate_bit", g))
        else:
            true_atoms.discard(_atom("next_gate", gate_locs[-2], gate_locs[-1]))
    else:
        for g, b in zip(gate_locs, active_bits):
            ga = _atom("gate_bit", g)
            unknown_atoms.add(ga)
            forced_world[ga] = b
        decoy_candidates = (["l0"] + gate_locs[:-1])[:d_decoys]
        for dl in decoy_candidates:
            da = _atom("decoy_bit", dl)
            unknown_atoms.add(da)
            forced_world[da] = TruthVal.FALSE

    prob, world = _build_complete_init_and_world(
        domain=domain,
        objects=tuple(objs),
        true_atoms=true_atoms,
        unknown_atoms=unknown_atoms,
        goal=(_pos("at", "ag0", gate_locs[-1]),),
        tier=tier,
        rng=rng,
        forced_world_vals=forced_world,
    )
    return domain, prob, world, (k_active if tier == 2 and solvable else None)


def _build_pipeline_craft_hard(
    rng: random.Random,
    tier: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
    difficulty: int,
) -> tuple[Domain, Problem, HiddenWorld, int | None]:
    """TRAIN F1 Hard: Multi-item coupled pipeline + exclusive tools + charge ladder + decoys."""
    types = (Type("item"), Type("stage"), Type("tool"))
    constants = (
        Object("it_init", "item"),
        Object("s_in", "stage"),
        Object("s_mid", "stage"),
        Object("s_out", "stage"),
        Object("tl0", "tool"),
        Object("tl1", "tool"),
    )
    preds = (
        Predicate("at_stage", ("item", "stage")),
        Predicate("next_stage", ("stage", "stage")),
        Predicate("next_item", ("item", "item")),
        Predicate("stage_free", ("stage",)),
        Predicate("terminal", ("stage",)),
        Predicate("active_tool", ("tool",)),
        Predicate("needs_tool", ("stage", "tool")),
        Predicate("calibrated", ("stage",)),
        Predicate("item_spec", ("item",)),
        Predicate("decoy_flag", ("item",)),
        Predicate("done", ("item",)),
        Predicate("charge", ("tool",)),
        Predicate("dec1", ("tool", "tool")),
        Predicate("dec2", ("tool", "tool")),
        Predicate("permit_safe", ("stage",)),
        Predicate("permit_rush", ("stage",)),
    )

    k_active = min(difficulty, 4)
    c_objs = [f"tc{i}" for i in range(k_active + 1)]

    actions = [
        ActionSchema(
            "use_tl0",
            (),
            (_pos("active_tool", "tl1"),),
            (_neg("active_tool", "tl1"), _pos("active_tool", "tl0")),
            cost=1,
        ),
        ActionSchema(
            "use_tl1",
            (),
            (_pos("active_tool", "tl0"),),
            (_neg("active_tool", "tl0"), _pos("active_tool", "tl1")),
            cost=1,
        ),
        ActionSchema(
            "calibrate",
            (_param("s", "stage"), _param("t", "tool")),
            (_pos("active_tool", "t"), _pos("needs_tool", "s", "t")),
            (_pos("calibrated", "s"),),
            cost=2,
        ),
        ActionSchema(
            "advance_mid",
            (_param("prev", "item"), _param("i", "item")),
            (
                _pos("at_stage", "i", "s_in"),
                _pos("next_item", "prev", "i"),
                _pos("done", "prev"),
                _pos("stage_free", "s_mid"),
                _pos("calibrated", "s_mid"),
            ),
            (
                _neg("at_stage", "i", "s_in"),
                _pos("at_stage", "i", "s_mid"),
                _neg("stage_free", "s_mid"),
            ),
            cost=2,
        ),
        ActionSchema(
            "advance_out",
            (_param("i", "item"),),
            (
                _pos("at_stage", "i", "s_mid"),
                _pos("next_stage", "s_mid", "s_out"),
                _pos("stage_free", "s_out"),
                _pos("calibrated", "s_out"),
            ),
            (
                _neg("at_stage", "i", "s_mid"),
                _pos("stage_free", "s_mid"),
                _pos("at_stage", "i", "s_out"),
                _neg("stage_free", "s_out"),
            ),
            cost=2,
        ),
        ActionSchema(
            "pay_safe",
            (_param("c1", "tool"), _param("c2", "tool")),
            (_pos("charge", "c1"), _pos("dec1", "c1", "c2"), _neg("permit_safe", "s_out"), _neg("permit_rush", "s_out")),
            (_neg("charge", "c1"), _pos("charge", "c2"), _pos("permit_safe", "s_out")),
            cost=1,
        ),
        ActionSchema(
            "pay_rush",
            (_param("c1", "tool"), _param("c2", "tool")),
            (_pos("charge", "c1"), _pos("dec2", "c1", "c2"), _neg("permit_rush", "s_out"), _neg("permit_safe", "s_out")),
            (_neg("charge", "c1"), _pos("charge", "c2"), _pos("permit_rush", "s_out")),
            cost=1,
        ),
        ActionSchema(
            "finish_pos",
            (_param("i", "item"), _param("t", "tool")),
            (
                _pos("at_stage", "i", "s_out"),
                _pos("terminal", "s_out"),
                _pos("calibrated", "s_out"),
                _pos("active_tool", "t"),
                _pos("needs_tool", "s_out", "t"),
                _pos("permit_safe", "s_out"),
                _pos("item_spec", "i"),
            ),
            (_neg("permit_safe", "s_out"), _pos("stage_free", "s_out"), _pos("done", "i")),
            cost=5,
        ),
        ActionSchema(
            "rush_finish",
            (_param("i", "item"),),
            (
                _pos("at_stage", "i", "s_out"),
                _pos("terminal", "s_out"),
                _pos("permit_rush", "s_out"),
                _pos("item_spec", "i"),
            ),
            (_neg("permit_rush", "s_out"), _pos("stage_free", "s_out"), _pos("done", "i")),
            cost=1,
        ),
        ActionSchema(
            "decoy_finish",
            (_param("i", "item"),),
            (
                _pos("decoy_flag", "i"),
                _pos("permit_safe", "s_out"),
                _pos("at_stage", "i", "s_out"),
            ),
            (_neg("permit_safe", "s_out"), _pos("stage_free", "s_out"), _pos("done", "i")),
            cost=4,
        ),
    ]
    if not (tier == 2 and not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME):
        actions.append(
            ActionSchema(
                "finish_neg",
                (_param("i", "item"), _param("t", "tool")),
                (
                    _pos("at_stage", "i", "s_out"),
                    _pos("terminal", "s_out"),
                    _pos("calibrated", "s_out"),
                    _pos("active_tool", "t"),
                    _pos("needs_tool", "s_out", "t"),
                    _pos("permit_safe", "s_out"),
                    _neg("item_spec", "i"),
                ),
                (_neg("permit_safe", "s_out"), _pos("stage_free", "s_out"), _pos("done", "i")),
                cost=5,
            )
        )
        actions.append(
            ActionSchema(
                "rush_finish_neg",
                (_param("i", "item"),),
                (
                    _pos("at_stage", "i", "s_out"),
                    _pos("terminal", "s_out"),
                    _pos("permit_rush", "s_out"),
                    _neg("item_spec", "i"),
                ),
                (_neg("permit_rush", "s_out"), _pos("stage_free", "s_out"), _pos("done", "i")),
                cost=1,
            )
        )

    oracles: list[OracleSchema] = []
    if tier == 2:
        if unsolvable_mode is UnsolvableMode.UNOBSERVABLE_UNKNOWN:
            oracles.append(
                OracleSchema(
                    "probe_item",
                    (_param("i", "item"), _param("s", "stage")),
                    (_pos("at_stage", "i", "s"), _pos("calibrated", "s")),
                    (_atom("done", "i"),),
                    cost=1,
                )
            )
        elif unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            oracles.append(
                OracleSchema(
                    "probe_item",
                    (_param("i", "item"), _param("s", "stage")),
                    (_pos("at_stage", "i", "s"), _pos("done", "i")),
                    (_atom("item_spec", "i"),),
                    cost=1,
                )
            )
        else:
            oracles.append(
                OracleSchema(
                    "probe_item",
                    (_param("i", "item"), _param("s", "stage")),
                    (_pos("at_stage", "i", "s"), _pos("calibrated", "s")),
                    (_atom("item_spec", "i"),),
                    cost=1,
                )
            )
        oracles.append(
            OracleSchema(
                "probe_decoy",
                (_param("i", "item"),),
                (_pos("at_stage", "i", "s_mid"), _pos("calibrated", "s_mid")),
                (_atom("decoy_flag", "i"),),
                cost=1,
            )
        )

    domain = Domain(
        name="raw_pipeline_craft_hard",
        types=types,
        predicates=preds,
        actions=tuple(actions),
        oracles=tuple(oracles),
        constants=constants,
    )

    items = [f"it{i}" for i in range(k_active)]
    objs = [Object(it, "item") for it in items] + [Object(t, "tool") for t in c_objs]

    true_atoms: set[Atom] = {
        _atom("next_stage", "s_in", "s_mid"),
        _atom("next_stage", "s_mid", "s_out"),
        _atom("stage_free", "s_mid"),
        _atom("stage_free", "s_out"),
        _atom("terminal", "s_out"),
        _atom("active_tool", "tl0"),
        _atom("needs_tool", "s_mid", "tl0"),
        _atom("needs_tool", "s_out", "tl1"),
        _atom("done", "it_init"),
    }
    prev_it = "it_init"
    for it in items:
        true_atoms.add(_atom("at_stage", it, "s_in"))
        true_atoms.add(_atom("next_item", prev_it, it))
        prev_it = it
    _add_charge_ladder(true_atoms, "charge", "dec1", "dec2", c_objs, initial_idx=k_active, rush_step=max(2, k_active - 1))

    unknown_atoms: set[Atom] = set()
    forced_world: dict[Atom, TruthVal] = {}
    active_bits = _sample_active_bits(rng, k_active, solvable, unsolvable_mode)

    if tier == 1:
        if solvable:
            for it, b in zip(items, active_bits):
                if b is TruthVal.TRUE:
                    true_atoms.add(_atom("item_spec", it))
        else:
            true_atoms.discard(_atom("needs_tool", "s_out", "tl1"))
    else:
        for it, b in zip(items, active_bits):
            ia = _atom("item_spec", it)
            unknown_atoms.add(ia)
            forced_world[ia] = b
            da = _atom("decoy_flag", it)
            unknown_atoms.add(da)
            forced_world[da] = TruthVal.FALSE

    goal = tuple(_pos("done", it) for it in items)
    prob, world = _build_complete_init_and_world(
        domain=domain,
        objects=tuple(objs),
        true_atoms=true_atoms,
        unknown_atoms=unknown_atoms,
        goal=goal,
        tier=tier,
        rng=rng,
        forced_world_vals=forced_world,
    )
    return domain, prob, world, (k_active if tier == 2 and solvable else None)


def _build_resource_switch_hard(
    rng: random.Random,
    tier: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
    difficulty: int,
) -> tuple[Domain, Problem, HiddenWorld, int | None]:
    """TRAIN F2 Hard: Multi-unit slot contention + sliding blockers + charge traps + decoys."""
    types = (Type("unit"), Type("slot"), Type("mode"))
    constants = (
        Object("u0", "unit"),
        Object("sl_hub", "slot"),
        Object("m_pos", "mode"),
        Object("m_neg", "mode"),
    )
    preds = (
        Predicate("in_slot", ("unit", "slot")),
        Predicate("slot_free", ("slot",)),
        Predicate("adj", ("slot", "slot")),
        Predicate("next_bay", ("slot", "slot")),
        Predicate("has_mode", ("unit", "mode")),
        Predicate("powered", ("slot",)),
        Predicate("slot_polarity", ("slot",)),
        Predicate("decoy_slot", ("slot",)),
        Predicate("docked", ("unit", "slot")),
        Predicate("charge", ("mode",)),
        Predicate("dec1", ("mode", "mode")),
        Predicate("dec2", ("mode", "mode")),
        Predicate("permit_safe", ("unit",)),
        Predicate("permit_rush", ("unit",)),
    )

    k_active = min(difficulty, 4)
    c_objs = [f"mc{i}" for i in range(k_active + 1)]

    actions = [
        ActionSchema(
            "slide_unit",
            (_param("u", "unit"), _param("s1", "slot"), _param("s2", "slot")),
            (_pos("in_slot", "u", "s1"), _pos("adj", "s1", "s2"), _pos("slot_free", "s2")),
            (
                _neg("in_slot", "u", "s1"),
                _pos("slot_free", "s1"),
                _pos("in_slot", "u", "s2"),
                _neg("slot_free", "s2"),
            ),
            cost=1,
        ),
        ActionSchema(
            "power_slot",
            (_param("s_prev", "slot"), _param("s", "slot")),
            (_pos("in_slot", "u0", "sl_hub"), _pos("next_bay", "s_prev", "s"), _pos("docked", "u0", "s_prev")),
            (_pos("powered", "s"),),
            cost=2,
        ),
        ActionSchema(
            "set_mode_pos",
            (),
            (_pos("has_mode", "u0", "m_neg"),),
            (_neg("has_mode", "u0", "m_neg"), _pos("has_mode", "u0", "m_pos")),
            cost=2,
        ),
        ActionSchema(
            "set_mode_neg",
            (),
            (_pos("has_mode", "u0", "m_pos"),),
            (_neg("has_mode", "u0", "m_pos"), _pos("has_mode", "u0", "m_neg")),
            cost=2,
        ),
        ActionSchema(
            "pay_safe",
            (_param("c1", "mode"), _param("c2", "mode")),
            (_pos("charge", "c1"), _pos("dec1", "c1", "c2"), _neg("permit_safe", "u0"), _neg("permit_rush", "u0")),
            (_neg("charge", "c1"), _pos("charge", "c2"), _pos("permit_safe", "u0")),
            cost=1,
        ),
        ActionSchema(
            "pay_rush",
            (_param("c1", "mode"), _param("c2", "mode")),
            (_pos("charge", "c1"), _pos("dec2", "c1", "c2"), _neg("permit_rush", "u0"), _neg("permit_safe", "u0")),
            (_neg("charge", "c1"), _pos("charge", "c2"), _pos("permit_rush", "u0")),
            cost=1,
        ),
        ActionSchema(
            "dock_pos",
            (_param("s", "slot"),),
            (
                _pos("in_slot", "u0", "sl_hub"),
                _pos("adj", "sl_hub", "s"),
                _pos("powered", "s"),
                _pos("permit_safe", "u0"),
                _pos("has_mode", "u0", "m_pos"),
                _pos("slot_polarity", "s"),
            ),
            (_neg("permit_safe", "u0"), _pos("docked", "u0", "s")),
            cost=4,
        ),
        ActionSchema(
            "rush_dock",
            (_param("s", "slot"),),
            (
                _pos("in_slot", "u0", "sl_hub"),
                _pos("adj", "sl_hub", "s"),
                _pos("permit_rush", "u0"),
                _pos("slot_polarity", "s"),
            ),
            (_neg("permit_rush", "u0"), _pos("docked", "u0", "s")),
            cost=1,
        ),
        ActionSchema(
            "decoy_dock",
            (_param("s", "slot"),),
            (_pos("decoy_slot", "s"), _pos("powered", "s"), _pos("permit_safe", "u0")),
            (_neg("permit_safe", "u0"), _pos("docked", "u0", "s")),
            cost=3,
        ),
    ]
    if not (tier == 2 and not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME):
        actions.append(
            ActionSchema(
                "dock_neg",
                (_param("s", "slot"),),
                (
                    _pos("in_slot", "u0", "sl_hub"),
                    _pos("adj", "sl_hub", "s"),
                    _pos("powered", "s"),
                    _pos("permit_safe", "u0"),
                    _pos("has_mode", "u0", "m_neg"),
                    _neg("slot_polarity", "s"),
                ),
                (_neg("permit_safe", "u0"), _pos("docked", "u0", "s")),
                cost=4,
            )
        )
        actions.append(
            ActionSchema(
                "rush_dock_neg",
                (_param("s", "slot"),),
                (
                    _pos("in_slot", "u0", "sl_hub"),
                    _pos("adj", "sl_hub", "s"),
                    _pos("permit_rush", "u0"),
                    _neg("slot_polarity", "s"),
                ),
                (_neg("permit_rush", "u0"), _pos("docked", "u0", "s")),
                cost=1,
            )
        )

    oracles: list[OracleSchema] = []
    if tier == 2:
        if unsolvable_mode is UnsolvableMode.UNOBSERVABLE_UNKNOWN:
            oracles.append(
                OracleSchema(
                    "check_slot",
                    (_param("s", "slot"),),
                    (_pos("powered", "s"),),
                    (_atom("powered", "s"),),
                    cost=1,
                )
            )
        elif unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            oracles.append(
                OracleSchema(
                    "check_slot",
                    (_param("s", "slot"),),
                    (_pos("powered", "s"), _pos("slot_polarity", "s")),
                    (_atom("slot_polarity", "s"),),
                    cost=1,
                )
            )
        else:
            oracles.append(
                OracleSchema(
                    "check_slot",
                    (_param("s", "slot"),),
                    (_pos("powered", "s"),),
                    (_atom("slot_polarity", "s"),),
                    cost=1,
                )
            )
        oracles.append(
            OracleSchema(
                "probe_decoy",
                (_param("s", "slot"),),
                (_pos("in_slot", "u0", "sl_hub"), _pos("powered", "s")),
                (_atom("decoy_slot", "s"),),
                cost=1,
            )
        )

    domain = Domain(
        name="raw_resource_switch_hard",
        types=types,
        predicates=preds,
        actions=tuple(actions),
        oracles=tuple(oracles),
        constants=constants,
    )

    n_blockers = 1 if difficulty <= 3 else 2
    blk_units = [f"u_blk{i}" for i in range(n_blockers)]
    bay_slots = [f"sl_bay{i}" for i in range(k_active)]
    ring_slots = ["sl0"] + [f"sl_r{i}" for i in range(n_blockers)] + ["sl_buf"]
    slots = ring_slots + bay_slots
    objs = (
        [Object(u, "unit") for u in blk_units]
        + [Object(s, "slot") for s in slots]
        + [Object(m, "mode") for m in c_objs]
    )

    true_atoms: set[Atom] = {
        _atom("in_slot", "u0", "sl0"),
        _atom("slot_free", "sl_buf"),
        _atom("slot_free", "sl_hub"),
        _atom("adj", "sl0", "sl_r0"),
        _atom("adj", "sl_r0", "sl0"),
        _atom("has_mode", "u0", "m_pos"),
        _atom("docked", "u0", "sl_hub"),
    }
    for i in range(n_blockers):
        true_atoms.add(_atom("in_slot", f"u_blk{i}", f"sl_r{i}"))
        if i + 1 < n_blockers:
            true_atoms.add(_atom("adj", f"sl_r{i}", f"sl_r{i+1}"))
            true_atoms.add(_atom("adj", f"sl_r{i+1}", f"sl_r{i}"))
    last_r = f"sl_r{n_blockers - 1}"
    true_atoms.add(_atom("adj", last_r, "sl_hub"))
    true_atoms.add(_atom("adj", "sl_hub", last_r))
    true_atoms.add(_atom("adj", "sl_r0", "sl_buf"))
    true_atoms.add(_atom("adj", "sl_buf", "sl_r0"))
    true_atoms.add(_atom("adj", "sl_hub", "sl_buf"))
    true_atoms.add(_atom("adj", "sl_buf", "sl_hub"))
    prev_b = "sl_hub"
    for bay in bay_slots:
        true_atoms.add(_atom("adj", "sl_hub", bay))
        true_atoms.add(_atom("next_bay", prev_b, bay))
        prev_b = bay

    _add_charge_ladder(true_atoms, "charge", "dec1", "dec2", c_objs, initial_idx=k_active, rush_step=max(2, k_active - 1))

    unknown_atoms: set[Atom] = set()
    forced_world: dict[Atom, TruthVal] = {}
    active_bits = _sample_active_bits(rng, k_active, solvable, unsolvable_mode)

    if tier == 1:
        if solvable:
            for bay, b in zip(bay_slots, active_bits):
                if b is TruthVal.TRUE:
                    true_atoms.add(_atom("slot_polarity", bay))
        else:
            true_atoms.discard(_atom("adj", "sl_hub", bay_slots[0]))
    else:
        for bay, b in zip(bay_slots, active_bits):
            ba = _atom("slot_polarity", bay)
            unknown_atoms.add(ba)
            forced_world[ba] = b
            da = _atom("decoy_slot", bay)
            unknown_atoms.add(da)
            forced_world[da] = TruthVal.FALSE

    goal = tuple(_pos("docked", "u0", bay) for bay in bay_slots)
    prob, world = _build_complete_init_and_world(
        domain=domain,
        objects=tuple(objs),
        true_atoms=true_atoms,
        unknown_atoms=unknown_atoms,
        goal=goal,
        tier=tier,
        rng=rng,
        forced_world_vals=forced_world,
    )
    return domain, prob, world, (k_active if tier == 2 and solvable else None)


def _build_causal_relay_hard(
    rng: random.Random,
    tier: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
    difficulty: int,
) -> tuple[Domain, Problem, HiddenWorld, int | None]:
    """VAL F3 Hard: 2-type multi-checkpoint relay with mutual inhibition, charge trap & decoys."""
    types = (Type("node"), Type("channel"))
    constants = (Object("ch0", "channel"),)
    preds = (
        Predicate("active", ("node",)),
        Predicate("cleared", ("node",)),
        Predicate("edge", ("node", "node")),
        Predicate("on_ch", ("node", "channel")),
        Predicate("inhibited", ("node",)),
        Predicate("sink_bit", ("node",)),
        Predicate("decoy_bit", ("node",)),
        Predicate("goal_latched", ("node",)),
        Predicate("charge", ("channel",)),
        Predicate("dec1", ("channel", "channel")),
        Predicate("dec2", ("channel", "channel")),
        Predicate("permit_safe", ("channel",)),
        Predicate("permit_rush", ("channel",)),
    )

    k_active = min(difficulty, 4)
    c_objs = [f"cc{i}" for i in range(k_active + 1)]

    actions = [
        ActionSchema(
            "clear_node",
            (_param("n", "node"),),
            (_neg("active", "n"), _neg("inhibited", "n")),
            (_pos("cleared", "n"),),
            cost=2,
        ),
        ActionSchema(
            "disinhibit",
            (_param("n1", "node"), _param("n2", "node")),
            (_pos("active", "n1"), _pos("goal_latched", "n1"), _pos("edge", "n1", "n2"), _pos("inhibited", "n2")),
            (_neg("inhibited", "n2"),),
            cost=2,
        ),
        ActionSchema(
            "propagate",
            (_param("n1", "node"), _param("n2", "node")),
            (_pos("active", "n1"), _pos("edge", "n1", "n2"), _pos("cleared", "n2"), _pos("on_ch", "n2", "ch0")),
            (_pos("active", "n2"),),
            cost=2,
        ),
        ActionSchema(
            "pay_safe",
            (_param("c1", "channel"), _param("c2", "channel")),
            (_pos("charge", "c1"), _pos("dec1", "c1", "c2"), _neg("permit_safe", "ch0")),
            (_neg("charge", "c1"), _pos("charge", "c2"), _pos("permit_safe", "ch0")),
            cost=1,
        ),
        ActionSchema(
            "pay_rush",
            (_param("c1", "channel"), _param("c2", "channel")),
            (_pos("charge", "c1"), _pos("dec2", "c1", "c2"), _neg("permit_rush", "ch0")),
            (_neg("charge", "c1"), _pos("charge", "c2"), _pos("permit_rush", "ch0")),
            cost=1,
        ),
        ActionSchema(
            "latch_pos",
            (_param("n", "node"),),
            (_pos("active", "n"), _pos("permit_safe", "ch0"), _pos("sink_bit", "n")),
            (_neg("permit_safe", "ch0"), _pos("goal_latched", "n")),
            cost=3,
        ),
        ActionSchema(
            "rush_latch",
            (_param("n", "node"),),
            (_pos("active", "n"), _pos("permit_rush", "ch0"), _pos("sink_bit", "n")),
            (_neg("permit_rush", "ch0"), _pos("goal_latched", "n")),
            cost=1,
        ),
        ActionSchema(
            "decoy_latch",
            (_param("n", "node"),),
            (_pos("active", "n"), _pos("decoy_bit", "n"), _pos("permit_safe", "ch0")),
            (_neg("permit_safe", "ch0"), _pos("goal_latched", "n")),
            cost=3,
        ),
    ]
    if not (tier == 2 and not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME):
        actions.append(
            ActionSchema(
                "latch_neg",
                (_param("n", "node"),),
                (_pos("active", "n"), _pos("permit_safe", "ch0"), _neg("sink_bit", "n")),
                (_neg("permit_safe", "ch0"), _pos("goal_latched", "n")),
                cost=3,
            )
        )
        actions.append(
            ActionSchema(
                "rush_latch_neg",
                (_param("n", "node"),),
                (_pos("active", "n"), _pos("permit_rush", "ch0"), _neg("sink_bit", "n")),
                (_neg("permit_rush", "ch0"), _pos("goal_latched", "n")),
                cost=1,
            )
        )

    oracles: list[OracleSchema] = []
    if tier == 2:
        if unsolvable_mode is UnsolvableMode.UNOBSERVABLE_UNKNOWN:
            oracles.append(
                OracleSchema(
                    "read_telemetry",
                    (_param("n", "node"),),
                    (_pos("active", "n"),),
                    (_atom("cleared", "n"),),
                    cost=1,
                )
            )
        elif unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            oracles.append(
                OracleSchema(
                    "read_telemetry",
                    (_param("n", "node"),),
                    (_pos("active", "n"), _pos("sink_bit", "n")),
                    (_atom("sink_bit", "n"),),
                    cost=1,
                )
            )
        else:
            oracles.append(
                OracleSchema(
                    "read_telemetry",
                    (_param("n", "node"),),
                    (_pos("active", "n"),),
                    (_atom("sink_bit", "n"),),
                    cost=1,
                )
            )
        oracles.append(
            OracleSchema(
                "probe_decoy",
                (_param("n", "node"),),
                (_pos("active", "n"),),
                (_atom("decoy_bit", "n"),),
                cost=1,
            )
        )

    domain = Domain(
        name="raw_causal_relay_hard",
        types=types,
        predicates=preds,
        actions=tuple(actions),
        oracles=tuple(oracles),
        constants=constants,
    )

    chk_nodes = [f"n_c{i}" for i in range(k_active)]
    nodes = ["n0"] + chk_nodes
    objs = [Object(n, "node") for n in nodes] + [Object(c, "channel") for c in c_objs]

    true_atoms: set[Atom] = {_atom("active", "n0"), _atom("goal_latched", "n0")}
    prev = "n0"
    for c_n in chk_nodes:
        true_atoms.add(_atom("edge", prev, c_n))
        true_atoms.add(_atom("inhibited", c_n))
        true_atoms.add(_atom("on_ch", c_n, "ch0"))
        prev = c_n
    _add_charge_ladder(true_atoms, "charge", "dec1", "dec2", c_objs, initial_idx=k_active, rush_step=max(2, k_active - 1))

    unknown_atoms: set[Atom] = set()
    forced_world: dict[Atom, TruthVal] = {}
    active_bits = _sample_active_bits(rng, k_active, solvable, unsolvable_mode)

    if tier == 1:
        if solvable:
            for c_n, b in zip(chk_nodes, active_bits):
                if b is TruthVal.TRUE:
                    true_atoms.add(_atom("sink_bit", c_n))
        else:
            true_atoms.discard(_atom("edge", "n0", chk_nodes[0]))
    else:
        for c_n, b in zip(chk_nodes, active_bits):
            ca = _atom("sink_bit", c_n)
            unknown_atoms.add(ca)
            forced_world[ca] = b
            da = _atom("decoy_bit", c_n)
            unknown_atoms.add(da)
            forced_world[da] = TruthVal.FALSE

    goal = tuple(_pos("goal_latched", c_n) for c_n in chk_nodes)
    prob, world = _build_complete_init_and_world(
        domain=domain,
        objects=tuple(objs),
        true_atoms=true_atoms,
        unknown_atoms=unknown_atoms,
        goal=goal,
        tier=tier,
        rng=rng,
        forced_world_vals=forced_world,
    )
    return domain, prob, world, (k_active if tier == 2 and solvable else None)


def _build_locked_conveyor_hard(
    rng: random.Random,
    tier: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
    difficulty: int,
) -> tuple[Domain, Problem, HiddenWorld, int | None]:
    """VAL F4 Hard: 4 types (12 preds), multi-pallet slot contention + charge trap + decoys."""
    types = (Type("pallet"), Type("station"), Type("polarity"), Type("gate"))
    constants = (
        Object("pal0", "pallet"),
        Object("st_end", "station"),
        Object("g_init", "gate"),
        Object("pol_a", "polarity"),
        Object("pol_b", "polarity"),
        Object("pol_safe", "polarity"),
        Object("pol_rush", "polarity"),
    )
    preds = (
        Predicate("at_st", ("pallet", "station")),
        Predicate("st_free", ("station",)),
        Predicate("belt", ("station", "station")),
        Predicate("gate_at", ("gate", "station")),
        Predicate("next_gate", ("gate", "gate")),
        Predicate("has_pol", ("pallet", "polarity")),
        Predicate("checked", ("gate",)),
        Predicate("fault_bit", ("gate",)),
        Predicate("decoy_gate", ("gate",)),
        Predicate("delivered", ("pallet", "gate")),
        Predicate("charge", ("polarity",)),
        Predicate("dec1", ("polarity", "polarity")),
        Predicate("dec2", ("polarity", "polarity")),
    )

    k_active = min(difficulty, 4)
    c_objs = [f"pc{i}" for i in range(k_active + 1)]

    actions = [
        ActionSchema(
            "run_belt",
            (_param("p", "pallet"), _param("s1", "station"), _param("s2", "station")),
            (_pos("at_st", "p", "s1"), _pos("belt", "s1", "s2"), _pos("st_free", "s2")),
            (_neg("at_st", "p", "s1"), _pos("st_free", "s1"), _pos("at_st", "p", "s2"), _neg("st_free", "s2")),
            cost=1,
        ),
        ActionSchema(
            "set_pol_a",
            (),
            (_pos("has_pol", "pal0", "pol_b"),),
            (_neg("has_pol", "pal0", "pol_b"), _pos("has_pol", "pal0", "pol_a")),
            cost=2,
        ),
        ActionSchema(
            "set_pol_b",
            (),
            (_pos("has_pol", "pal0", "pol_a"),),
            (_neg("has_pol", "pal0", "pol_a"), _pos("has_pol", "pal0", "pol_b")),
            cost=2,
        ),
        ActionSchema(
            "arm_gate",
            (_param("g_prev", "gate"), _param("g", "gate")),
            (_pos("at_st", "pal0", "st_end"), _pos("gate_at", "g", "st_end"), _pos("next_gate", "g_prev", "g"), _pos("delivered", "pal0", "g_prev")),
            (_pos("checked", "g"),),
            cost=1,
        ),
        ActionSchema(
            "pay_safe",
            (_param("c1", "polarity"), _param("c2", "polarity")),
            (_pos("charge", "c1"), _pos("dec1", "c1", "c2"), _neg("has_pol", "pal0", "pol_safe"), _neg("has_pol", "pal0", "pol_rush")),
            (_neg("charge", "c1"), _pos("charge", "c2"), _pos("has_pol", "pal0", "pol_safe")),
            cost=1,
        ),
        ActionSchema(
            "pay_rush",
            (_param("c1", "polarity"), _param("c2", "polarity")),
            (_pos("charge", "c1"), _pos("dec2", "c1", "c2"), _neg("has_pol", "pal0", "pol_rush"), _neg("has_pol", "pal0", "pol_safe")),
            (_neg("charge", "c1"), _pos("charge", "c2"), _pos("has_pol", "pal0", "pol_rush")),
            cost=1,
        ),
        ActionSchema(
            "deliver_pos",
            (_param("g", "gate"),),
            (
                _pos("at_st", "pal0", "st_end"),
                _pos("gate_at", "g", "st_end"),
                _pos("checked", "g"),
                _pos("has_pol", "pal0", "pol_a"),
                _pos("has_pol", "pal0", "pol_safe"),
                _pos("fault_bit", "g"),
            ),
            (_neg("has_pol", "pal0", "pol_safe"), _pos("delivered", "pal0", "g")),
            cost=3,
        ),
        ActionSchema(
            "rush_deliver",
            (_param("g", "gate"),),
            (
                _pos("at_st", "pal0", "st_end"),
                _pos("gate_at", "g", "st_end"),
                _pos("has_pol", "pal0", "pol_rush"),
                _pos("fault_bit", "g"),
            ),
            (_neg("has_pol", "pal0", "pol_rush"), _pos("delivered", "pal0", "g")),
            cost=1,
        ),
        ActionSchema(
            "decoy_deliver",
            (_param("g", "gate"),),
            (_pos("decoy_gate", "g"), _pos("checked", "g"), _pos("has_pol", "pal0", "pol_safe"), _pos("at_st", "pal0", "st_end"), _pos("gate_at", "g", "st_end")),
            (_neg("has_pol", "pal0", "pol_safe"), _pos("delivered", "pal0", "g")),
            cost=3,
        ),
    ]
    if not (tier == 2 and not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME):
        actions.append(
            ActionSchema(
                "deliver_neg",
                (_param("g", "gate"),),
                (
                    _pos("at_st", "pal0", "st_end"),
                    _pos("gate_at", "g", "st_end"),
                    _pos("checked", "g"),
                    _pos("has_pol", "pal0", "pol_b"),
                    _pos("has_pol", "pal0", "pol_safe"),
                    _neg("fault_bit", "g"),
                ),
                (_neg("has_pol", "pal0", "pol_safe"), _pos("delivered", "pal0", "g")),
                cost=3,
            )
        )
        actions.append(
            ActionSchema(
                "rush_deliver_neg",
                (_param("g", "gate"),),
                (
                    _pos("at_st", "pal0", "st_end"),
                    _pos("gate_at", "g", "st_end"),
                    _pos("has_pol", "pal0", "pol_rush"),
                    _neg("fault_bit", "g"),
                ),
                (_neg("has_pol", "pal0", "pol_rush"), _pos("delivered", "pal0", "g")),
                cost=1,
            )
        )

    oracles: list[OracleSchema] = []
    if tier == 2:
        if unsolvable_mode is UnsolvableMode.UNOBSERVABLE_UNKNOWN:
            oracles.append(
                OracleSchema(
                    "sense_gate",
                    (_param("g", "gate"),),
                    (_pos("checked", "g"),),
                    (_atom("checked", "g"),),
                    cost=1,
                )
            )
        elif unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            oracles.append(
                OracleSchema(
                    "sense_gate",
                    (_param("g", "gate"),),
                    (_pos("checked", "g"), _pos("fault_bit", "g")),
                    (_atom("fault_bit", "g"),),
                    cost=1,
                )
            )
        else:
            oracles.append(
                OracleSchema(
                    "sense_gate",
                    (_param("g", "gate"),),
                    (_pos("checked", "g"),),
                    (_atom("fault_bit", "g"),),
                    cost=1,
                )
            )
        oracles.append(
            OracleSchema(
                "probe_decoy",
                (_param("g", "gate"),),
                (_pos("at_st", "pal0", "st_end"), _pos("checked", "g")),
                (_atom("decoy_gate", "g"),),
                cost=1,
            )
        )

    domain = Domain(
        name="raw_locked_conveyor_hard",
        types=types,
        predicates=preds,
        actions=tuple(actions),
        oracles=tuple(oracles),
        constants=constants,
    )

    stations = ["st0", "st1", "st_buf"]
    gates = [f"g{i}" for i in range(k_active)]
    objs = (
        [Object("pal_blk", "pallet")]
        + [Object(s, "station") for s in stations]
        + [Object(g, "gate") for g in gates]
        + [Object(c, "polarity") for c in c_objs]
    )

    true_atoms: set[Atom] = {
        _atom("at_st", "pal0", "st0"),
        _atom("at_st", "pal_blk", "st1"),
        _atom("st_free", "st_buf"),
        _atom("st_free", "st_end"),
        _atom("has_pol", "pal0", "pol_a"),
        _atom("belt", "st0", "st1"),
        _atom("belt", "st1", "st0"),
        _atom("belt", "st1", "st_buf"),
        _atom("belt", "st_buf", "st1"),
        _atom("belt", "st1", "st_end"),
        _atom("belt", "st_end", "st1"),
        _atom("delivered", "pal0", "g_init"),
    }
    prev_g = "g_init"
    for g in gates:
        true_atoms.add(_atom("gate_at", g, "st_end"))
        true_atoms.add(_atom("next_gate", prev_g, g))
        prev_g = g
    _add_charge_ladder(true_atoms, "charge", "dec1", "dec2", c_objs, initial_idx=k_active, rush_step=max(2, k_active - 1))

    unknown_atoms: set[Atom] = set()
    forced_world: dict[Atom, TruthVal] = {}
    active_bits = _sample_active_bits(rng, k_active, solvable, unsolvable_mode)

    if tier == 1:
        if solvable:
            for g, b in zip(gates, active_bits):
                if b is TruthVal.TRUE:
                    true_atoms.add(_atom("fault_bit", g))
        else:
            true_atoms.discard(_atom("belt", "st1", "st_end"))
    else:
        for g, b in zip(gates, active_bits):
            fa = _atom("fault_bit", g)
            unknown_atoms.add(fa)
            forced_world[fa] = b
            da = _atom("decoy_gate", g)
            unknown_atoms.add(da)
            forced_world[da] = TruthVal.FALSE

    goal = tuple(_pos("delivered", "pal0", g) for g in gates)
    prob, world = _build_complete_init_and_world(
        domain=domain,
        objects=tuple(objs),
        true_atoms=true_atoms,
        unknown_atoms=unknown_atoms,
        goal=goal,
        tier=tier,
        rng=rng,
        forced_world_vals=forced_world,
    )
    return domain, prob, world, (k_active if tier == 2 and solvable else None)


def _build_contingency_gate_hard(
    rng: random.Random,
    tier: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
    difficulty: int,
) -> tuple[Domain, Problem, HiddenWorld, int | None]:
    """TEST F5 Hard: 5 types, sequential security zones + capacity-1 tokens + charge trap + decoys."""
    types = (Type("agent"), Type("zone"), Type("token"), Type("probe"), Type("badge"))
    constants = (
        Object("ag0", "agent"),
        Object("pr0", "probe"),
        Object("bd0", "badge"),
    )
    preds = (
        Predicate("in_zone", ("agent", "zone")),
        Predicate("corridor", ("zone", "zone")),
        Predicate("next_sec", ("zone", "zone")),
        Predicate("zone_open", ("zone",)),
        Predicate("has_token", ("agent", "token")),
        Predicate("hand_free", ("agent",)),
        Predicate("token_at", ("token", "zone")),
        Predicate("tok_pos", ("token",)),
        Predicate("tok_neg", ("token",)),
        Predicate("probe_armed", ("probe", "zone")),
        Predicate("gate_secret", ("zone",)),
        Predicate("decoy_secret", ("zone",)),
        Predicate("minted", ("agent", "badge")),
        Predicate("vault", ("zone",)),
        Predicate("charge", ("token",)),
        Predicate("dec1", ("token", "token")),
        Predicate("dec2", ("token", "token")),
        Predicate("permit_safe", ("agent",)),
        Predicate("permit_rush", ("agent",)),
        Predicate("matched_pos", ("agent",)),
        Predicate("matched_neg", ("agent",)),
    )

    k_active = min(difficulty, 4)
    d_decoys = k_active
    c_objs = [f"tc{i}" for i in range(k_active + 1)]

    actions = [
        ActionSchema(
            "walk",
            (_param("z1", "zone"), _param("z2", "zone")),
            (_pos("in_zone", "ag0", "z1"), _pos("corridor", "z1", "z2"), _pos("zone_open", "z2")),
            (_neg("in_zone", "ag0", "z1"), _pos("in_zone", "ag0", "z2")),
            cost=1,
        ),
        ActionSchema(
            "take_token",
            (_param("t", "token"), _param("z", "zone")),
            (_pos("in_zone", "ag0", "z"), _pos("token_at", "t", "z"), _pos("hand_free", "ag0")),
            (_neg("hand_free", "ag0"), _neg("token_at", "t", "z"), _pos("has_token", "ag0", "t")),
            cost=1,
        ),
        ActionSchema(
            "drop_token",
            (_param("t", "token"), _param("z", "zone")),
            (_pos("in_zone", "ag0", "z"), _pos("has_token", "ag0", "t")),
            (_pos("hand_free", "ag0"), _pos("token_at", "t", "z"), _neg("has_token", "ag0", "t")),
            cost=1,
        ),
        ActionSchema(
            "match_pos",
            (_param("t", "token"),),
            (_pos("has_token", "ag0", "t"), _pos("tok_pos", "t")),
            (_neg("matched_neg", "ag0"), _pos("matched_pos", "ag0")),
            cost=2,
        ),
        ActionSchema(
            "match_neg",
            (_param("t", "token"),),
            (_pos("has_token", "ag0", "t"), _pos("tok_neg", "t")),
            (_neg("matched_pos", "ag0"), _pos("matched_neg", "ag0")),
            cost=2,
        ),
        ActionSchema(
            "pay_safe",
            (_param("c1", "token"), _param("c2", "token")),
            (_pos("charge", "c1"), _pos("dec1", "c1", "c2"), _neg("permit_safe", "ag0"), _neg("permit_rush", "ag0")),
            (_neg("charge", "c1"), _pos("charge", "c2"), _pos("permit_safe", "ag0")),
            cost=1,
        ),
        ActionSchema(
            "pay_rush",
            (_param("c1", "token"), _param("c2", "token")),
            (_pos("charge", "c1"), _pos("dec2", "c1", "c2"), _neg("permit_rush", "ag0"), _neg("permit_safe", "ag0")),
            (_neg("charge", "c1"), _pos("charge", "c2"), _pos("permit_rush", "ag0")),
            cost=1,
        ),
        ActionSchema(
            "open_pos",
            (_param("z1", "zone"), _param("z2", "zone")),
            (
                _pos("in_zone", "ag0", "z1"),
                _pos("next_sec", "z1", "z2"),
                _pos("permit_safe", "ag0"),
                _pos("matched_pos", "ag0"),
                _pos("gate_secret", "z2"),
            ),
            (_neg("permit_safe", "ag0"), _pos("zone_open", "z2")),
            cost=3,
        ),
        ActionSchema(
            "rush_open",
            (_param("z1", "zone"), _param("z2", "zone")),
            (
                _pos("in_zone", "ag0", "z1"),
                _pos("next_sec", "z1", "z2"),
                _pos("permit_rush", "ag0"),
                _pos("gate_secret", "z2"),
            ),
            (_neg("permit_rush", "ag0"), _pos("zone_open", "z2")),
            cost=1,
        ),
        ActionSchema(
            "decoy_open",
            (_param("z1", "zone"), _param("z2", "zone")),
            (
                _pos("in_zone", "ag0", "z1"),
                _pos("decoy_secret", "z1"),
                _pos("permit_safe", "ag0"),
                _pos("next_sec", "z1", "z2"),
            ),
            (_neg("permit_safe", "ag0"), _pos("zone_open", "z2")),
            cost=3,
        ),
        ActionSchema(
            "mint_badge",
            (_param("z", "zone"),),
            (_pos("in_zone", "ag0", "z"), _pos("zone_open", "z"), _pos("vault", "z")),
            (_pos("minted", "ag0", "bd0"),),
            cost=1,
        ),
    ]
    if tier == 2:
        actions.append(
            ActionSchema(
                "arm_probe",
                (_param("z1", "zone"), _param("z2", "zone")),
                (_pos("in_zone", "ag0", "z1"), _pos("next_sec", "z1", "z2")),
                (_pos("probe_armed", "pr0", "z1"),),
                cost=1,
            )
        )
    if not (tier == 2 and not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME):
        actions.append(
            ActionSchema(
                "open_neg",
                (_param("z1", "zone"), _param("z2", "zone")),
                (
                    _pos("in_zone", "ag0", "z1"),
                    _pos("next_sec", "z1", "z2"),
                    _pos("permit_safe", "ag0"),
                    _pos("matched_neg", "ag0"),
                    _neg("gate_secret", "z2"),
                ),
                (_neg("permit_safe", "ag0"), _pos("zone_open", "z2")),
                cost=3,
            )
        )
        actions.append(
            ActionSchema(
                "rush_open_neg",
                (_param("z1", "zone"), _param("z2", "zone")),
                (
                    _pos("in_zone", "ag0", "z1"),
                    _pos("next_sec", "z1", "z2"),
                    _pos("permit_rush", "ag0"),
                    _neg("gate_secret", "z2"),
                ),
                (_neg("permit_rush", "ag0"), _pos("zone_open", "z2")),
                cost=1,
            )
        )

    oracles: list[OracleSchema] = []
    if tier == 2:
        if unsolvable_mode is UnsolvableMode.UNOBSERVABLE_UNKNOWN:
            oracles.append(
                OracleSchema(
                    "scan_secret",
                    (_param("z1", "zone"), _param("z2", "zone")),
                    (_pos("in_zone", "ag0", "z1"), _pos("next_sec", "z1", "z2"), _pos("probe_armed", "pr0", "z1")),
                    (_atom("zone_open", "z2"),),
                    cost=1,
                )
            )
        elif unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            oracles.append(
                OracleSchema(
                    "scan_secret",
                    (_param("z1", "zone"), _param("z2", "zone")),
                    (
                        _pos("in_zone", "ag0", "z1"),
                        _pos("next_sec", "z1", "z2"),
                        _pos("probe_armed", "pr0", "z1"),
                        _pos("zone_open", "z2"),
                    ),
                    (_atom("gate_secret", "z2"),),
                    cost=1,
                )
            )
        else:
            oracles.append(
                OracleSchema(
                    "scan_secret",
                    (_param("z1", "zone"), _param("z2", "zone")),
                    (_pos("in_zone", "ag0", "z1"), _pos("next_sec", "z1", "z2"), _pos("probe_armed", "pr0", "z1")),
                    (_atom("gate_secret", "z2"),),
                    cost=1,
                )
            )
        oracles.append(
            OracleSchema(
                "probe_decoy",
                (_param("z1", "zone"), _param("z2", "zone")),
                (_pos("in_zone", "ag0", "z1"), _pos("next_sec", "z1", "z2")),
                (_atom("decoy_secret", "z1"),),
                cost=1,
            )
        )

    domain = Domain(
        name="raw_contingency_gate_hard",
        types=types,
        predicates=preds,
        actions=tuple(actions),
        oracles=tuple(oracles),
        constants=constants,
    )

    sec_zones = [f"z_g{i}" for i in range(k_active)]
    zones = ["z0", "z_tok"] + sec_zones
    tokens = ["tk_pos", "tk_neg"] + c_objs
    objs = [Object(z, "zone") for z in zones] + [Object(t, "token") for t in tokens]

    true_atoms: set[Atom] = {
        _atom("in_zone", "ag0", "z0"),
        _atom("hand_free", "ag0"),
        _atom("zone_open", "z0"),
        _atom("zone_open", "z_tok"),
        _atom("corridor", "z0", "z_tok"),
        _atom("corridor", "z_tok", "z0"),
        _atom("token_at", "tk_pos", "z_tok"),
        _atom("token_at", "tk_neg", "z_tok"),
        _atom("tok_pos", "tk_pos"),
        _atom("tok_neg", "tk_neg"),
        _atom("vault", sec_zones[-1]),
    }
    prev = "z0"
    for z in sec_zones:
        true_atoms.add(_atom("corridor", prev, z))
        true_atoms.add(_atom("corridor", z, prev))
        true_atoms.add(_atom("next_sec", prev, z))
        prev = z

    _add_charge_ladder(true_atoms, "charge", "dec1", "dec2", c_objs, initial_idx=k_active, rush_step=max(2, k_active - 1))

    unknown_atoms: set[Atom] = set()
    forced_world: dict[Atom, TruthVal] = {}
    active_bits = _sample_active_bits(rng, k_active, solvable, unsolvable_mode)

    if tier == 1:
        if solvable:
            for z, b in zip(sec_zones, active_bits):
                if b is TruthVal.TRUE:
                    true_atoms.add(_atom("gate_secret", z))
        else:
            true_atoms.discard(_atom("next_sec", sec_zones[-2], sec_zones[-1]))
    else:
        for z, b in zip(sec_zones, active_bits):
            za = _atom("gate_secret", z)
            unknown_atoms.add(za)
            forced_world[za] = b
        decoy_zones = (["z0"] + sec_zones[:-1])[:d_decoys]
        for dz in decoy_zones:
            da = _atom("decoy_secret", dz)
            unknown_atoms.add(da)
            forced_world[da] = TruthVal.FALSE

    prob, world = _build_complete_init_and_world(
        domain=domain,
        objects=tuple(objs),
        true_atoms=true_atoms,
        unknown_atoms=unknown_atoms,
        goal=(_pos("minted", "ag0", "bd0"),),
        tier=tier,
        rng=rng,
        forced_world_vals=forced_world,
    )
    return domain, prob, world, (k_active if tier == 2 and solvable else None)


def _build_coupled_pair_hard(
    rng: random.Random,
    tier: int,
    solvable: bool,
    unsolvable_mode: UnsolvableMode | None,
    difficulty: int,
) -> tuple[Domain, Problem, HiddenWorld, int | None]:
    """TEST F6 Hard: 4 types (16 preds), multi-part worker assembly + exclusive cal + charge trap."""
    types = (Type("worker"), Type("station"), Type("part"), Type("spec"))
    constants = (Object("wk0", "worker"), Object("pt_init", "part"))
    preds = (
        Predicate("w_at", ("worker", "station")),
        Predicate("p_at", ("part", "station")),
        Predicate("w_free", ("worker",)),
        Predicate("carrying", ("worker", "part")),
        Predicate("connected", ("station", "station")),
        Predicate("bench", ("station",)),
        Predicate("next_part", ("part", "part")),
        Predicate("cal_pos", ("station",)),
        Predicate("cal_neg", ("station",)),
        Predicate("defect_bit", ("part",)),
        Predicate("decoy_bit", ("part",)),
        Predicate("assembled", ("part",)),
        Predicate("charge", ("spec",)),
        Predicate("dec1", ("spec", "spec")),
        Predicate("dec2", ("spec", "spec")),
        Predicate("permit_safe", ("worker",)),
        Predicate("permit_rush", ("worker",)),
    )

    k_active = min(difficulty, 4)
    c_objs = [f"sc{i}" for i in range(k_active + 1)]

    actions = [
        ActionSchema(
            "move_w",
            (_param("s1", "station"), _param("s2", "station")),
            (_pos("w_at", "wk0", "s1"), _pos("connected", "s1", "s2")),
            (_neg("w_at", "wk0", "s1"), _pos("w_at", "wk0", "s2")),
            cost=1,
        ),
        ActionSchema(
            "pick_p",
            (_param("p_prev", "part"), _param("p", "part"), _param("s", "station")),
            (_pos("w_at", "wk0", "s"), _pos("p_at", "p", "s"), _pos("w_free", "wk0"), _pos("next_part", "p_prev", "p"), _pos("assembled", "p_prev")),
            (_neg("w_free", "wk0"), _neg("p_at", "p", "s"), _pos("carrying", "wk0", "p")),
            cost=1,
        ),
        ActionSchema(
            "drop_p",
            (_param("p", "part"), _param("s", "station")),
            (_pos("w_at", "wk0", "s"), _pos("carrying", "wk0", "p")),
            (_pos("w_free", "wk0"), _pos("p_at", "p", "s"), _neg("carrying", "wk0", "p")),
            cost=1,
        ),
        ActionSchema(
            "cal_station_pos",
            (_param("s", "station"),),
            (_pos("w_at", "wk0", "s"), _pos("bench", "s"), _pos("w_free", "wk0")),
            (_neg("cal_neg", "s"), _pos("cal_pos", "s")),
            cost=2,
        ),
        ActionSchema(
            "cal_station_neg",
            (_param("s", "station"),),
            (_pos("w_at", "wk0", "s"), _pos("bench", "s"), _pos("w_free", "wk0")),
            (_neg("cal_pos", "s"), _pos("cal_neg", "s")),
            cost=2,
        ),
        ActionSchema(
            "pay_safe",
            (_param("c1", "spec"), _param("c2", "spec")),
            (_pos("charge", "c1"), _pos("dec1", "c1", "c2"), _neg("permit_safe", "wk0"), _neg("permit_rush", "wk0")),
            (_neg("charge", "c1"), _pos("charge", "c2"), _pos("permit_safe", "wk0")),
            cost=1,
        ),
        ActionSchema(
            "pay_rush",
            (_param("c1", "spec"), _param("c2", "spec")),
            (_pos("charge", "c1"), _pos("dec2", "c1", "c2"), _neg("permit_rush", "wk0"), _neg("permit_safe", "wk0")),
            (_neg("charge", "c1"), _pos("charge", "c2"), _pos("permit_rush", "wk0")),
            cost=1,
        ),
        ActionSchema(
            "assemble_pos",
            (_param("p", "part"), _param("s", "station")),
            (
                _pos("w_at", "wk0", "s"),
                _pos("carrying", "wk0", "p"),
                _pos("cal_pos", "s"),
                _pos("permit_safe", "wk0"),
                _pos("defect_bit", "p"),
            ),
            (_neg("permit_safe", "wk0"), _neg("carrying", "wk0", "p"), _pos("w_free", "wk0"), _pos("assembled", "p")),
            cost=3,
        ),
        ActionSchema(
            "rush_assemble",
            (_param("p", "part"), _param("s", "station")),
            (_pos("w_at", "wk0", "s"), _pos("carrying", "wk0", "p"), _pos("permit_rush", "wk0"), _pos("defect_bit", "p")),
            (_neg("permit_rush", "wk0"), _neg("carrying", "wk0", "p"), _pos("w_free", "wk0"), _pos("assembled", "p")),
            cost=1,
        ),
        ActionSchema(
            "decoy_assemble",
            (_param("p", "part"),),
            (_pos("decoy_bit", "p"), _pos("permit_safe", "wk0"), _pos("carrying", "wk0", "p")),
            (_neg("permit_safe", "wk0"), _neg("carrying", "wk0", "p"), _pos("w_free", "wk0"), _pos("assembled", "p")),
            cost=3,
        ),
    ]
    if not (tier == 2 and not solvable and unsolvable_mode is UnsolvableMode.DEAD_END_OUTCOME):
        actions.append(
            ActionSchema(
                "assemble_neg",
                (_param("p", "part"), _param("s", "station")),
                (
                    _pos("w_at", "wk0", "s"),
                    _pos("carrying", "wk0", "p"),
                    _pos("cal_neg", "s"),
                    _pos("permit_safe", "wk0"),
                    _neg("defect_bit", "p"),
                ),
                (_neg("permit_safe", "wk0"), _neg("carrying", "wk0", "p"), _pos("w_free", "wk0"), _pos("assembled", "p")),
                cost=3,
            )
        )
        actions.append(
            ActionSchema(
                "rush_assemble_neg",
                (_param("p", "part"), _param("s", "station")),
                (_pos("w_at", "wk0", "s"), _pos("carrying", "wk0", "p"), _pos("permit_rush", "wk0"), _neg("defect_bit", "p")),
                (_neg("permit_rush", "wk0"), _neg("carrying", "wk0", "p"), _pos("w_free", "wk0"), _pos("assembled", "p")),
                cost=1,
            )
        )

    oracles: list[OracleSchema] = []
    if tier == 2:
        if unsolvable_mode is UnsolvableMode.UNOBSERVABLE_UNKNOWN:
            oracles.append(
                OracleSchema(
                    "inspect_part",
                    (_param("p", "part"), _param("s", "station")),
                    (_pos("w_at", "wk0", "s"), _pos("carrying", "wk0", "p")),
                    (_atom("assembled", "p"),),
                    cost=1,
                )
            )
        elif unsolvable_mode is UnsolvableMode.LOCKED_ORACLE:
            oracles.append(
                OracleSchema(
                    "inspect_part",
                    (_param("p", "part"), _param("s", "station")),
                    (_pos("w_at", "wk0", "s"), _pos("carrying", "wk0", "p"), _pos("assembled", "p")),
                    (_atom("defect_bit", "p"),),
                    cost=1,
                )
            )
        else:
            oracles.append(
                OracleSchema(
                    "inspect_part",
                    (_param("p", "part"), _param("s", "station")),
                    (_pos("w_at", "wk0", "s"), _pos("carrying", "wk0", "p")),
                    (_atom("defect_bit", "p"),),
                    cost=1,
                )
            )
        oracles.append(
            OracleSchema(
                "probe_decoy",
                (_param("p_prev", "part"), _param("p", "part"), _param("s", "station")),
                (_pos("w_at", "wk0", "s"), _pos("p_at", "p", "s"), _pos("next_part", "p_prev", "p"), _pos("assembled", "p_prev")),
                (_atom("decoy_bit", "p"),),
                cost=1,
            )
        )

    domain = Domain(
        name="raw_coupled_pair_hard",
        types=types,
        predicates=preds,
        actions=tuple(actions),
        oracles=tuple(oracles),
        constants=constants,
    )

    stations = ["st0", "st1", "st2"]
    parts = [f"pt{i}" for i in range(k_active)]
    objs = (
        [Object(s, "station") for s in stations]
        + [Object(p, "part") for p in parts]
        + [Object(c, "spec") for c in c_objs]
    )

    true_atoms: set[Atom] = {
        _atom("w_at", "wk0", "st0"),
        _atom("w_free", "wk0"),
        _atom("bench", "st2"),
        _atom("assembled", "pt_init"),
        _atom("connected", "st0", "st1"),
        _atom("connected", "st1", "st0"),
        _atom("connected", "st1", "st2"),
        _atom("connected", "st2", "st1"),
    }
    prev_p = "pt_init"
    for idx, p in enumerate(parts):
        true_atoms.add(_atom("p_at", p, stations[1 + (idx % 2)]))
        true_atoms.add(_atom("next_part", prev_p, p))
        prev_p = p
    _add_charge_ladder(true_atoms, "charge", "dec1", "dec2", c_objs, initial_idx=k_active, rush_step=max(2, k_active - 1))

    unknown_atoms: set[Atom] = set()
    forced_world: dict[Atom, TruthVal] = {}
    active_bits = _sample_active_bits(rng, k_active, solvable, unsolvable_mode)

    if tier == 1:
        if solvable:
            for p, b in zip(parts, active_bits):
                if b is TruthVal.TRUE:
                    true_atoms.add(_atom("defect_bit", p))
        else:
            true_atoms.discard(_atom("connected", "st0", "st1"))
    else:
        for p, b in zip(parts, active_bits):
            pa = _atom("defect_bit", p)
            unknown_atoms.add(pa)
            forced_world[pa] = b
            da = _atom("decoy_bit", p)
            unknown_atoms.add(da)
            forced_world[da] = TruthVal.FALSE

    goal = tuple(_pos("assembled", p) for p in parts)
    prob, world = _build_complete_init_and_world(
        domain=domain,
        objects=tuple(objs),
        true_atoms=true_atoms,
        unknown_atoms=unknown_atoms,
        goal=goal,
        tier=tier,
        rng=rng,
        forced_world_vals=forced_world,
    )
    return domain, prob, world, (k_active if tier == 2 and solvable else None)


_ARCHETYPE_BUILDERS = {
    "ARCH_GRAPH_LOCK": _build_graph_lock,
    "ARCH_PIPELINE_CRAFT": _build_pipeline_craft,
    "ARCH_RESOURCE_SWITCH": _build_resource_switch,
    "ARCH_CAUSAL_RELAY": _build_causal_relay,
    "ARCH_LOCKED_CONVEYOR": _build_locked_conveyor,
    "ARCH_CONTINGENCY_GATE": _build_contingency_gate,
    "ARCH_COUPLED_PAIR": _build_coupled_pair,
}


class BenchmarkGenerator:
    """Deterministic generator producing anonymized Tier 1 & Tier 2 problems across disjoint splits."""

    def generate_instance(
        self,
        *,
        seed: int,
        tier: int = 1,
        split: Split = Split.TRAIN,
        family_index: int = 0,
        solvable: bool = True,
        unsolvable_mode: UnsolvableMode | None = None,
        difficulty: int = 0,
    ) -> GeneratedInstance:
        if tier not in (1, 2):
            raise ValueError(f"tier must be 1 or 2, got {tier}.")
        if solvable and unsolvable_mode is not None:
            raise ValueError("unsolvable_mode must be None when solvable=True.")

        rng = random.Random(seed)
        archetypes = SPLIT_ARCHETYPES[split]
        archetype = archetypes[family_index % len(archetypes)]
        family_id = f"{split.value}_f{family_index % len(archetypes)}_{archetype}"

        chosen_mode = unsolvable_mode
        if not solvable and tier == 2 and chosen_mode is None:
            modes = (
                UnsolvableMode.UNOBSERVABLE_UNKNOWN,
                UnsolvableMode.LOCKED_ORACLE,
                UnsolvableMode.DEAD_END_OUTCOME,
            )
            chosen_mode = modes[seed % len(modes)]

        builder = _ARCHETYPE_BUILDERS[archetype]
        raw_domain, raw_prob, raw_world, min_oracles = builder(
            rng=rng,
            tier=tier,
            solvable=solvable,
            unsolvable_mode=chosen_mode,
            difficulty=difficulty,
        )

        meta_items = tuple(
            sorted(
                {
                    "split": split.value,
                    "family_id": family_id,
                    "tier": str(tier),
                    "solvable": str(solvable).lower(),
                    "seed": str(seed),
                    "unsolvable_mode": chosen_mode.value if chosen_mode else "none",
                }.items()
            )
        )
        raw_prob_with_meta = Problem(
            name=raw_prob.name,
            domain=raw_prob.domain,
            objects=raw_prob.objects,
            init_values=raw_prob.init_values,
            goal=raw_prob.goal,
            default_truth=raw_prob.default_truth,
            tier=raw_prob.tier,
            metadata=meta_items,
        )

        alpha_seed = rng.randint(0, 2**31 - 1)
        anon_domain, anon_prob, anon_world, renaming = alpha_rename(
            raw_domain,
            raw_prob_with_meta,
            raw_world,
            seed=alpha_seed,
        )
        assert anon_world is not None

        return GeneratedInstance(
            domain=anon_domain,
            problem=anon_prob,
            hidden_world=anon_world,
            tier=tier,
            split=split,
            family_id=family_id,
            archetype=archetype,
            solvable=solvable,
            unsolvable_mode=chosen_mode,
            seed=seed,
            renaming=renaming,
            min_oracles=min_oracles,
        )

    def generate_dataset(
        self,
        *,
        seed: int,
        split: Split,
        num_tier1: int = 4,
        num_tier2_solvable: int = 4,
        num_tier2_unsolvable: int = 3,
        difficulty: int = 0,
    ) -> tuple[GeneratedInstance, ...]:
        """Generate a balanced deterministic dataset slice for a given split."""
        instances: list[GeneratedInstance] = []
        archetypes = SPLIT_ARCHETYPES[split]
        cursor = seed * 1000

        for i in range(num_tier1):
            instances.append(
                self.generate_instance(
                    seed=cursor + i,
                    tier=1,
                    split=split,
                    family_index=i % len(archetypes),
                    solvable=True,
                    difficulty=difficulty,
                )
            )
        cursor += 100
        for i in range(num_tier2_solvable):
            instances.append(
                self.generate_instance(
                    seed=cursor + i,
                    tier=2,
                    split=split,
                    family_index=i % len(archetypes),
                    solvable=True,
                    difficulty=difficulty,
                )
            )
        cursor += 100
        modes = (
            UnsolvableMode.UNOBSERVABLE_UNKNOWN,
            UnsolvableMode.LOCKED_ORACLE,
            UnsolvableMode.DEAD_END_OUTCOME,
        )
        for i in range(num_tier2_unsolvable):
            instances.append(
                self.generate_instance(
                    seed=cursor + i,
                    tier=2,
                    split=split,
                    family_index=i % len(archetypes),
                    solvable=False,
                    unsolvable_mode=modes[i % len(modes)],
                    difficulty=difficulty,
                )
            )
        return tuple(instances)
