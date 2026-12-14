"""Independent hand-crafted Alien Epistemic Planning Domains for Milestone 3A anti-shortcut audit.

STRICT SCIENTIFIC INTEGRITY INVARIANT:
This module has ZERO imports from `formal_core.generator` and shares zero builder/trap
helpers with the synthetic training archetypes. It uses Python standard library + core
`formal_core` kernel/schema primitives only, and applies standalone deterministic
alpha-renaming (`T*/P*/O*/A*/Q*/V*`) before returning benchmark instances
(`obfuscate=False` keeps the English names, for the M5B ablation only).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from formal_core.kernel import EpistemicState, HiddenWorld, ground_problem
from formal_core.schema import ActionSchema, Domain, OracleSchema, Problem
from formal_core.types import Atom, Literal, Object, Parameter, Predicate, TruthVal, Type

ALIEN_DOMAIN_NAMES: tuple[str, ...] = (
    "ALIEN_AUTH_DEPLOY",
    "ALIEN_DEP_RESOLVER",
    "ALIEN_LAB_ASSAY",
    "ALIEN_CIRCUIT_PATCH",
)


@dataclass(frozen=True, slots=True)
class AlienInstance:
    """Anonymized alien planning instance paired with hidden physical world."""

    domain: Domain
    problem: Problem
    hidden_world: HiddenWorld
    domain_family: str
    tier: int
    solvable: bool
    seed: int
    min_oracles: int | None = None

    @property
    def split(self) -> str:
        return "alien"


def _anonymize_problem(
    domain: Domain,
    problem: Problem,
    hidden_world: HiddenWorld,
    seed: int,
) -> tuple[Domain, Problem, HiddenWorld]:
    """Deterministically alpha-rename all domain/problem symbols into T*/P*/O*/A*/Q*/V*."""
    rng = random.Random(seed)

    def _perm_map(items: tuple[str, ...], prefix: str) -> dict[str, str]:
        idxs = list(range(len(items)))
        rng.shuffle(idxs)
        return {old: f"{prefix}{i}" for old, i in zip(items, idxs)}

    type_map = _perm_map(tuple(t.name for t in domain.types), "T")
    pred_map = _perm_map(tuple(p.name for p in domain.predicates), "P")
    all_objs = tuple(c.name for c in domain.constants) + tuple(o.name for o in problem.objects)
    obj_map = _perm_map(all_objs, "O")
    act_map = _perm_map(tuple(a.name for a in domain.actions), "A")
    orc_map = _perm_map(tuple(o.name for o in domain.oracles), "Q")

    def _sub_atom(atom: Atom, pmap: dict[str, str]) -> Atom:
        return Atom(
            predicate=pred_map[atom.predicate],
            args=tuple(pmap[a] if a in pmap else obj_map[a] for a in atom.args),
        )

    def _sub_lit(lit: Literal, pmap: dict[str, str]) -> Literal:
        return Literal(atom=_sub_atom(lit.atom, pmap), value=lit.value)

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
        p_idxs = list(range(len(act.params)))
        rng.shuffle(p_idxs)
        pmap = {p.name: f"V{i}" for p, i in zip(act.params, p_idxs)}
        new_actions.append(
            ActionSchema(
                name=act_map[act.name],
                params=tuple(
                    Parameter(name=pmap[p.name], type_name=type_map[p.type_name])
                    for p in act.params
                ),
                preconditions=tuple(_sub_lit(l, pmap) for l in act.preconditions),
                effects=tuple(_sub_lit(l, pmap) for l in act.effects),
                cost=act.cost,
            )
        )
    new_actions_sorted = tuple(sorted(new_actions, key=lambda a: a.name))

    new_oracles: list[OracleSchema] = []
    for orc in domain.oracles:
        p_idxs = list(range(len(orc.params)))
        rng.shuffle(p_idxs)
        pmap = {p.name: f"V{i}" for p, i in zip(orc.params, p_idxs)}
        new_oracles.append(
            OracleSchema(
                name=orc_map[orc.name],
                params=tuple(
                    Parameter(name=pmap[p.name], type_name=type_map[p.type_name])
                    for p in orc.params
                ),
                preconditions=tuple(_sub_lit(l, pmap) for l in orc.preconditions),
                observed=tuple(_sub_atom(a, pmap) for a in orc.observed),
                cost=orc.cost,
            )
        )
    new_oracles_sorted = tuple(sorted(new_oracles, key=lambda o: o.name))

    dom_id = f"D_ALIEN_{seed}"
    anon_domain = Domain(
        name=dom_id,
        types=new_types,
        predicates=new_preds,
        actions=new_actions_sorted,
        oracles=new_oracles_sorted,
        constants=new_consts,
    )

    def _sub_ground(atom: Atom) -> Atom:
        return Atom(predicate=pred_map[atom.predicate], args=tuple(obj_map[a] for a in atom.args))

    new_objs = tuple(
        sorted(
            (Object(name=obj_map[o.name], type_name=type_map[o.type_name]) for o in problem.objects),
            key=lambda o: o.name,
        )
    )
    new_init = tuple(
        sorted(
            ((_sub_ground(atom), val) for atom, val in problem.init_values),
            key=lambda kv: (kv[0].predicate, kv[0].args),
        )
    )
    new_goal = tuple(
        sorted(
            (Literal(atom=_sub_ground(lit.atom), value=lit.value) for lit in problem.goal),
            key=lambda l: (l.atom.predicate, l.atom.args),
        )
    )
    # Strip all semantic metadata so no lexical leaks exist
    clean_meta = (("seed", str(seed)), ("split", "alien"))

    anon_prob = Problem(
        name=f"P_ALIEN_{seed}",
        domain=anon_domain,
        objects=new_objs,
        init_values=new_init,
        goal=new_goal,
        default_truth=problem.default_truth,
        tier=problem.tier,
        metadata=clean_meta,
    )

    old_gp = ground_problem(problem)
    new_gp = ground_problem(anon_prob)
    world_map = {_sub_ground(atom): val for atom, val in zip(old_gp.atoms, hidden_world.values)}
    anon_world = HiddenWorld(tuple(world_map[a] for a in new_gp.atoms))
    return anon_domain, anon_prob, anon_world


def _maybe_anonymize(
    domain: Domain,
    problem: Problem,
    hidden_world: HiddenWorld,
    anon_seed: int,
    obfuscate: bool,
) -> tuple[Domain, Problem, HiddenWorld]:
    """Alpha-rename (the frozen default), or return the original English instance unchanged.

    `obfuscate=False` is an ablation only: the two outputs are isomorphic, since the
    obfuscated instance is exactly `_anonymize_problem` applied to the English one.
    """
    if obfuscate:
        return _anonymize_problem(domain, problem, hidden_world, seed=anon_seed)
    return domain, problem, hidden_world


def _finalize_init_and_world(
    domain: Domain,
    objects: tuple[Object, ...],
    true_atoms: set[Atom],
    unknown_world_vals: dict[Atom, TruthVal],
    goal: tuple[Literal, ...],
    tier: int,
    prob_name: str,
) -> tuple[Problem, HiddenWorld]:
    """Construct complete explicit init_values & consistent HiddenWorld without CWA leaks."""
    if tier == 1:
        unknown_world_vals = {}
        default_truth = TruthVal.FALSE
    else:
        default_truth = TruthVal.UNKNOWN

    skeleton = Problem(
        name=prob_name,
        domain=domain,
        objects=objects,
        init_values=(),
        goal=goal,
        default_truth=default_truth,
        tier=tier,
    )
    gp_skel = ground_problem(skeleton)

    if tier == 1:
        init_pairs = tuple(
            (atom, TruthVal.TRUE if atom in true_atoms else TruthVal.FALSE)
            for atom in gp_skel.atoms
        )
        prob = Problem(
            name=prob_name,
            domain=domain,
            objects=objects,
            init_values=init_pairs,
            goal=goal,
            default_truth=TruthVal.FALSE,
            tier=1,
        )
        gp = ground_problem(prob)
        world = HiddenWorld(gp.initial_state.values)
        return prob, world

    init_list: list[tuple[Atom, TruthVal]] = []
    world_vals: list[TruthVal] = []
    for atom in gp_skel.atoms:
        if atom in unknown_world_vals:
            world_vals.append(unknown_world_vals[atom])
        elif atom in true_atoms:
            init_list.append((atom, TruthVal.TRUE))
            world_vals.append(TruthVal.TRUE)
        else:
            init_list.append((atom, TruthVal.FALSE))
            world_vals.append(TruthVal.FALSE)

    prob = Problem(
        name=prob_name,
        domain=domain,
        objects=objects,
        init_values=tuple(init_list),
        goal=goal,
        default_truth=TruthVal.UNKNOWN,
        tier=2,
    )
    return prob, HiddenWorld(tuple(world_vals))


# ============================================================================
# 1. ALIEN_AUTH_DEPLOY: Service Auth & Rollout Troubleshooting
# ============================================================================
def _build_alien_auth_deploy(
    seed: int,
    tier: int,
    solvable: bool,
    variant_idx: int,
    obfuscate: bool = True,
) -> AlienInstance:
    rng = random.Random(seed)
    types = (
        Type("Service"),
        Type("Token"),
        Type("PrimaryToken", parent="Token"),
        Type("BackupToken", parent="Token"),
        Type("Cluster"),
        Type("EnvFlag"),
    )
    predicates = (
        Predicate("dep_svc", ("Service", "Service")),
        Predicate("token_for", ("Token", "Service")),
        Predicate("token_valid", ("Token",)),
        Predicate("env_compat", ("Service", "Cluster")),
        Predicate("primary_cluster", ("Cluster",)),
        Predicate("backup_cluster", ("Cluster",)),
        Predicate("backup_key_avail", ("BackupToken",)),
        Predicate("staged", ("Service",)),
        Predicate("uncorrupted", ("Service",)),
        Predicate("audit_clean", ("Service",)),
        Predicate("deployed", ("Service",)),
        Predicate("telemetry_ok", ("EnvFlag",)),
        Predicate("telemetry_bound", ("Service", "EnvFlag")),
        Predicate("telemetry_hint", ("Service",)),
        Predicate("diag_ready", ()),
        Predicate("is_root", ("Service",)),
    )

    c_prod = Object("c_prod", "Cluster")
    c_dr = Object("c_dr", "Cluster")
    constants = (c_prod, c_dr)

    num_svcs = 3 if (tier == 1 or not solvable) else (3 if variant_idx % 2 == 0 else 4)
    svcs = tuple(Object(f"svc{i}", "Service") for i in range(num_svcs))
    prim_toks = tuple(Object(f"ptok{i}", "PrimaryToken") for i in range(num_svcs))
    num_backups = 1
    bkp_toks = tuple(Object(f"btok{i}", "BackupToken") for i in range(num_backups))
    flags = tuple(Object(f"eflg{i}", "EnvFlag") for i in range(2))
    objects = (*svcs, *prim_toks, *bkp_toks, *flags)

    act_prep_diag = ActionSchema(
        name="prepare_diag",
        params=(),
        preconditions=(),
        effects=(Literal.pos(Atom("diag_ready", ())),),
        cost=1,
    )
    act_stage_safe = ActionSchema(
        name="stage_safe",
        params=(Parameter("?s", "Service"), Parameter("?t", "Token"), Parameter("?c", "Cluster")),
        preconditions=(
            Literal.pos(Atom("uncorrupted", ("?s",))),
            Literal.pos(Atom("token_for", ("?t", "?s"))),
            Literal.pos(Atom("token_valid", ("?t",))),
            Literal.pos(Atom("env_compat", ("?s", "?c"))),
        ),
        effects=(Literal.pos(Atom("staged", ("?s",))), Literal.pos(Atom("audit_clean", ("?s",)))),
        cost=2,
    )
    act_reissue = ActionSchema(
        name="reissue_backup_token",
        params=(Parameter("?s", "Service"), Parameter("?pt", "PrimaryToken"), Parameter("?bt", "BackupToken")),
        preconditions=(
            Literal.pos(Atom("uncorrupted", ("?s",))),
            Literal.pos(Atom("token_for", ("?pt", "?s"))),
            Literal.neg(Atom("token_valid", ("?pt",))),
            Literal.pos(Atom("backup_key_avail", ("?bt",))),
        ),
        effects=(
            Literal.neg(Atom("backup_key_avail", ("?bt",))),
            Literal.pos(Atom("token_for", ("?bt", "?s"))),
            Literal.pos(Atom("token_valid", ("?bt",))),
        ),
        cost=2,
    )
    act_fast_cutover = ActionSchema(
        name="fast_cutover_trap",
        params=(Parameter("?s", "Service"), Parameter("?bt", "BackupToken")),
        preconditions=(
            Literal.pos(Atom("uncorrupted", ("?s",))),
            Literal.pos(Atom("backup_key_avail", ("?bt",))),
        ),
        effects=(
            Literal.pos(Atom("staged", ("?s",))),
            Literal.neg(Atom("uncorrupted", ("?s",))),
            Literal.neg(Atom("backup_key_avail", ("?bt",))),
        ),
        cost=1,
    )
    act_telemetry_boost = ActionSchema(
        name="enable_telemetry_route",
        params=(Parameter("?s", "Service"), Parameter("?f", "EnvFlag"), Parameter("?bt", "BackupToken")),
        preconditions=(
            Literal.pos(Atom("telemetry_bound", ("?s", "?f"))),
            Literal.pos(Atom("telemetry_ok", ("?f",))),
            Literal.pos(Atom("backup_key_avail", ("?bt",))),
        ),
        effects=(
            Literal.pos(Atom("telemetry_hint", ("?s",))),
            Literal.pos(Atom("staged", ("?s",))),
            Literal.neg(Atom("backup_key_avail", ("?bt",))),
        ),
        cost=1,
    )
    act_deploy_root = ActionSchema(
        name="deploy_root",
        params=(Parameter("?s", "Service"),),
        preconditions=(
            Literal.pos(Atom("is_root", ("?s",))),
            Literal.pos(Atom("staged", ("?s",))),
            Literal.pos(Atom("uncorrupted", ("?s",))),
            Literal.pos(Atom("audit_clean", ("?s",))),
        ),
        effects=(Literal.pos(Atom("deployed", ("?s",))),),
        cost=1,
    )
    act_deploy_chain = ActionSchema(
        name="deploy_dependent",
        params=(Parameter("?s", "Service"), Parameter("?up", "Service")),
        preconditions=(
            Literal.pos(Atom("dep_svc", ("?s", "?up"))),
            Literal.pos(Atom("deployed", ("?up",))),
            Literal.pos(Atom("staged", ("?s",))),
            Literal.pos(Atom("uncorrupted", ("?s",))),
            Literal.pos(Atom("audit_clean", ("?s",))),
        ),
        effects=(Literal.pos(Atom("deployed", ("?s",))),),
        cost=1,
    )

    actions = (
        act_prep_diag,
        act_stage_safe,
        act_reissue,
        act_fast_cutover,
        act_telemetry_boost,
        act_deploy_root,
        act_deploy_chain,
    )

    oracles: tuple[OracleSchema, ...] = ()
    if tier == 2:
        orc_token = OracleSchema(
            name="probe_token_health",
            params=(Parameter("?s", "Service"), Parameter("?t", "PrimaryToken")),
            preconditions=(
                Literal.pos(Atom("diag_ready", ())),
                Literal.pos(Atom("token_for", ("?t", "?s"))),
            ),
            observed=(Atom("token_valid", ("?t",)),),
            cost=1,
        )
        orc_env = OracleSchema(
            name="probe_cluster_compat",
            params=(Parameter("?s", "Service"), Parameter("?c", "Cluster")),
            preconditions=(Literal.pos(Atom("diag_ready", ())),),
            observed=(Atom("env_compat", ("?s", "?c")),),
            cost=1,
        )
        orc_telem = OracleSchema(
            name="probe_telemetry",
            params=(Parameter("?f", "EnvFlag"),),
            preconditions=(),
            observed=(Atom("telemetry_ok", ("?f",)),),
            cost=1,
        )
        oracles = (orc_token, orc_env, orc_telem)

    domain = Domain(
        name="ALIEN_AUTH_DEPLOY",
        types=types,
        predicates=predicates,
        actions=actions,
        oracles=oracles,
        constants=constants,
    )

    true_atoms: set[Atom] = {
        Atom("primary_cluster", ("c_prod",)),
        Atom("backup_cluster", ("c_dr",)),
        Atom("is_root", ("svc0",)),
    }
    for i in range(num_svcs):
        s = svcs[i].name
        pt = prim_toks[i].name
        fl = flags[i % len(flags)].name
        true_atoms.add(Atom("uncorrupted", (s,)))
        true_atoms.add(Atom("token_for", (pt, s)))
        true_atoms.add(Atom("telemetry_bound", (s, fl)))
        if i > 0:
            true_atoms.add(Atom("dep_svc", (s, svcs[i - 1].name)))
    for bt in bkp_toks:
        true_atoms.add(Atom("backup_key_avail", (bt.name,)))

    unknown_vals: dict[Atom, TruthVal] = {}
    min_oracles: int | None = None
    if tier == 1:
        for i in range(num_svcs):
            true_atoms.add(Atom("token_valid", (prim_toks[i].name,)))
            if i % 2 == 0:
                true_atoms.add(Atom("env_compat", (svcs[i].name, "c_prod")))
            else:
                true_atoms.add(Atom("env_compat", (svcs[i].name, "c_dr")))
    else:
        if solvable:
            # Varied HiddenWorld outcomes: some services fail primary token or c_prod compat!
            flip_tok_idx = variant_idx % num_svcs
            flip_cluster_idx = (variant_idx + 1) % num_svcs
            needed_oracles = 0
            for i in range(num_svcs):
                s = svcs[i].name
                pt = prim_toks[i].name
                tok_ok = i != flip_tok_idx
                unknown_vals[Atom("token_valid", (pt,))] = TruthVal.from_bool(tok_ok)
                needed_oracles += 1
                if i == flip_cluster_idx:
                    unknown_vals[Atom("env_compat", (s, "c_prod"))] = TruthVal.FALSE
                    unknown_vals[Atom("env_compat", (s, "c_dr"))] = TruthVal.TRUE
                    needed_oracles += 1
                else:
                    unknown_vals[Atom("env_compat", (s, "c_prod"))] = TruthVal.TRUE
                    unknown_vals[Atom("env_compat", (s, "c_dr"))] = TruthVal.FALSE
                    needed_oracles += 1
            for fl in flags:
                # Distractor telemetry mixed, never strictly needed
                unknown_vals[Atom("telemetry_ok", (fl.name,))] = TruthVal.from_bool(
                    rng.random() < 0.5
                )
            min_oracles = needed_oracles
        else:
            if variant_idx % 2 == 0:
                # Unsolvable mode A: last service incompatible with BOTH clusters in HiddenWorld
                for i in range(num_svcs):
                    s = svcs[i].name
                    pt = prim_toks[i].name
                    unknown_vals[Atom("token_valid", (pt,))] = TruthVal.TRUE
                    is_bad = i == (num_svcs - 1)
                    unknown_vals[Atom("env_compat", (s, "c_prod"))] = TruthVal.from_bool(not is_bad)
                    unknown_vals[Atom("env_compat", (s, "c_dr"))] = TruthVal.FALSE
            else:
                # Unsolvable mode B: multiple primary tokens invalid (`ptok0, ptok1, ptok2`) while only 1 backup key exists!
                for i in range(num_svcs):
                    s = svcs[i].name
                    pt = prim_toks[i].name
                    unknown_vals[Atom("token_valid", (pt,))] = TruthVal.FALSE
                    unknown_vals[Atom("env_compat", (s, "c_prod"))] = TruthVal.TRUE
                    unknown_vals[Atom("env_compat", (s, "c_dr"))] = TruthVal.FALSE
            for fl in flags:
                unknown_vals[Atom("telemetry_ok", (fl.name,))] = TruthVal.FALSE

    goal = tuple(Literal.pos(Atom("deployed", (s.name,))) for s in svcs) + tuple(
        Literal.pos(Atom("uncorrupted", (s.name,))) for s in svcs
    )
    raw_prob, raw_world = _finalize_init_and_world(
        domain=domain,
        objects=objects,
        true_atoms=true_atoms,
        unknown_world_vals=unknown_vals,
        goal=goal,
        tier=tier,
        prob_name=f"alien_auth_{seed}",
    )
    ad, ap, aw = _maybe_anonymize(domain, raw_prob, raw_world, seed + 10000, obfuscate)
    return AlienInstance(
        domain=ad,
        problem=ap,
        hidden_world=aw,
        domain_family="ALIEN_AUTH_DEPLOY",
        tier=tier,
        solvable=solvable,
        seed=seed,
        min_oracles=min_oracles,
    )


# ============================================================================
# 2. ALIEN_DEP_RESOLVER: Package & ABI Dependency Conflict Resolution
# ============================================================================
def _build_alien_dep_resolver(
    seed: int,
    tier: int,
    solvable: bool,
    variant_idx: int,
    obfuscate: bool = True,
) -> AlienInstance:
    rng = random.Random(seed)
    types = (
        Type("PkgVariant"),
        Type("MainPkg", parent="PkgVariant"),
        Type("AltPkg", parent="PkgVariant"),
        Type("LegacyPkg", parent="PkgVariant"),
        Type("ExpPkg", parent="PkgVariant"),
        Type("Slot"),
        Type("Arch"),
    )
    predicates = (
        Predicate("belongs_to_target", ("PkgVariant", "Slot")),
        Predicate("uses_arch", ("PkgVariant", "Arch")),
        Predicate("arch_supported", ("Arch",)),
        Predicate("abi_checked", ("PkgVariant",)),
        Predicate("conflicts_ml", ("MainPkg", "LegacyPkg")),
        Predicate("conflicts_al", ("AltPkg", "LegacyPkg")),
        Predicate("slot_free", ("Slot",)),
        Predicate("slot_clean", ("Slot",)),
        Predicate("variant_installed", ("PkgVariant",)),
        Predicate("target_ready", ("Slot",)),
        Predicate("target_verified", ("Slot",)),
        Predicate("probe_unlocked", ()),
        Predicate("cache_token_avail", ()),
    )

    num_targets = 3
    slots = tuple(Object(f"tgt{i}", "Slot") for i in range(num_targets))
    v_primary = tuple(Object(f"vp{i}", "MainPkg") for i in range(num_targets))
    v_backup = tuple(Object(f"vb{i}", "AltPkg") for i in range(num_targets))
    v_legacy = tuple(Object(f"vl{i}", "LegacyPkg") for i in range(num_targets))
    v_decoy = tuple(Object(f"vx{i}", "ExpPkg") for i in range(2))

    arches_p = tuple(Object(f"ap{i}", "Arch") for i in range(num_targets))
    arches_b = tuple(Object(f"ab{i}", "Arch") for i in range(num_targets))
    arches_exp = tuple(Object(f"ax{i}", "Arch") for i in range(2))

    objects = (*slots, *v_primary, *v_backup, *v_legacy, *v_decoy, *arches_p, *arches_b, *arches_exp)

    act_prep_probe = ActionSchema(
        name="init_arch_probe",
        params=(),
        preconditions=(),
        effects=(Literal.pos(Atom("probe_unlocked", ())),),
        cost=1,
    )
    act_stage_abi = ActionSchema(
        name="verify_pkg_abi",
        params=(Parameter("?v", "PkgVariant"), Parameter("?a", "Arch")),
        preconditions=(
            Literal.pos(Atom("uses_arch", ("?v", "?a"))),
            Literal.pos(Atom("arch_supported", ("?a",))),
        ),
        effects=(Literal.pos(Atom("abi_checked", ("?v",))),),
        cost=1,
    )
    act_install_main = ActionSchema(
        name="install_main_safe",
        params=(Parameter("?v", "MainPkg"), Parameter("?other", "LegacyPkg"), Parameter("?s", "Slot")),
        preconditions=(
            Literal.pos(Atom("belongs_to_target", ("?v", "?s"))),
            Literal.pos(Atom("abi_checked", ("?v",))),
            Literal.pos(Atom("slot_free", ("?s",))),
            Literal.pos(Atom("conflicts_ml", ("?v", "?other"))),
            Literal.neg(Atom("variant_installed", ("?other",))),
        ),
        effects=(
            Literal.neg(Atom("slot_free", ("?s",))),
            Literal.pos(Atom("variant_installed", ("?v",))),
            Literal.pos(Atom("target_ready", ("?s",))),
            Literal.pos(Atom("slot_clean", ("?s",))),
        ),
        cost=1,
    )
    act_install_alt = ActionSchema(
        name="install_alt_safe",
        params=(Parameter("?v", "AltPkg"), Parameter("?other", "LegacyPkg"), Parameter("?s", "Slot")),
        preconditions=(
            Literal.pos(Atom("belongs_to_target", ("?v", "?s"))),
            Literal.pos(Atom("abi_checked", ("?v",))),
            Literal.pos(Atom("slot_free", ("?s",))),
            Literal.pos(Atom("conflicts_al", ("?v", "?other"))),
            Literal.neg(Atom("variant_installed", ("?other",))),
        ),
        effects=(
            Literal.neg(Atom("slot_free", ("?s",))),
            Literal.pos(Atom("variant_installed", ("?v",))),
            Literal.pos(Atom("target_ready", ("?s",))),
            Literal.pos(Atom("slot_clean", ("?s",))),
        ),
        cost=2,
    )
    # Deceptive legacy shortcut: ignores arch_supported & conflicts, sets target_ready at cost=1,
    # BUT breaks slot_clean AND consumes global cache_token_avail!
    act_install_legacy = ActionSchema(
        name="install_legacy_trap",
        params=(Parameter("?v", "LegacyPkg"), Parameter("?s", "Slot")),
        preconditions=(
            Literal.pos(Atom("belongs_to_target", ("?v", "?s"))),
            Literal.pos(Atom("slot_free", ("?s",))),
            Literal.pos(Atom("cache_token_avail", ())),
        ),
        effects=(
            Literal.neg(Atom("slot_free", ("?s",))),
            Literal.neg(Atom("slot_clean", ("?s",))),
            Literal.neg(Atom("cache_token_avail", ())),
            Literal.pos(Atom("variant_installed", ("?v",))),
            Literal.pos(Atom("target_ready", ("?s",))),
        ),
        cost=1,
    )
    # Distractor experimental branch: consumes cache_token_avail so verify fails!
    act_install_exp = ActionSchema(
        name="install_exp_trap",
        params=(Parameter("?v", "ExpPkg"), Parameter("?s", "Slot"), Parameter("?a", "Arch")),
        preconditions=(
            Literal.pos(Atom("belongs_to_target", ("?v", "?s"))),
            Literal.pos(Atom("uses_arch", ("?v", "?a"))),
            Literal.pos(Atom("arch_supported", ("?a",))),
            Literal.pos(Atom("slot_free", ("?s",))),
            Literal.pos(Atom("cache_token_avail", ())),
        ),
        effects=(
            Literal.neg(Atom("slot_free", ("?s",))),
            Literal.neg(Atom("cache_token_avail", ())),
            Literal.pos(Atom("variant_installed", ("?v",))),
            Literal.pos(Atom("target_ready", ("?s",))),
            Literal.pos(Atom("slot_clean", ("?s",))),
        ),
        cost=1,
    )
    act_verify_slot = ActionSchema(
        name="verify_abi_slot",
        params=(Parameter("?s", "Slot"),),
        preconditions=(
            Literal.pos(Atom("target_ready", ("?s",))),
            Literal.pos(Atom("slot_clean", ("?s",))),
            Literal.pos(Atom("cache_token_avail", ())),
        ),
        effects=(Literal.pos(Atom("target_verified", ("?s",))),),
        cost=1,
    )

    actions = (
        act_prep_probe,
        act_stage_abi,
        act_install_main,
        act_install_alt,
        act_install_legacy,
        act_install_exp,
        act_verify_slot,
    )
    oracles: tuple[OracleSchema, ...] = ()
    if tier == 2:
        oracles = (
            OracleSchema(
                name="probe_abi_support",
                params=(Parameter("?a", "Arch"),),
                preconditions=(Literal.pos(Atom("probe_unlocked", ())),),
                observed=(Atom("arch_supported", ("?a",)),),
                cost=1,
            ),
        )

    domain = Domain(
        name="ALIEN_DEP_RESOLVER",
        types=types,
        predicates=predicates,
        actions=actions,
        oracles=oracles,
    )

    true_atoms: set[Atom] = {Atom("cache_token_avail", ())}
    for i in range(num_targets):
        sl = slots[i].name
        vp = v_primary[i].name
        vb = v_backup[i].name
        vl = v_legacy[i].name
        ap = arches_p[i].name
        ab = arches_b[i].name

        true_atoms.add(Atom("slot_free", (sl,)))
        true_atoms.add(Atom("slot_clean", (sl,)))
        true_atoms.add(Atom("belongs_to_target", (vp, sl)))
        true_atoms.add(Atom("belongs_to_target", (vb, sl)))
        true_atoms.add(Atom("belongs_to_target", (vl, sl)))
        true_atoms.add(Atom("uses_arch", (vp, ap)))
        true_atoms.add(Atom("uses_arch", (vb, ab)))

        other_idx = (i + 1) % num_targets
        true_atoms.add(Atom("conflicts_ml", (vp, v_legacy[other_idx].name)))
        true_atoms.add(Atom("conflicts_al", (vb, v_legacy[other_idx].name)))
    for d_idx, vx in enumerate(v_decoy):
        true_atoms.add(Atom("belongs_to_target", (vx.name, slots[d_idx % num_targets].name)))
        true_atoms.add(Atom("uses_arch", (vx.name, arches_exp[d_idx % len(arches_exp)].name)))

    unknown_vals: dict[Atom, TruthVal] = {}
    min_oracles: int | None = None
    if tier == 1:
        for i in range(num_targets):
            if i % 2 == 0:
                true_atoms.add(Atom("arch_supported", (arches_p[i].name,)))
            else:
                true_atoms.add(Atom("arch_supported", (arches_b[i].name,)))
    else:
        if solvable:
            flip_idx = variant_idx % num_targets
            needed = 0
            for i in range(num_targets):
                if i == flip_idx:
                    unknown_vals[Atom("arch_supported", (arches_p[i].name,))] = TruthVal.FALSE
                    unknown_vals[Atom("arch_supported", (arches_b[i].name,))] = TruthVal.TRUE
                    needed += 2
                else:
                    unknown_vals[Atom("arch_supported", (arches_p[i].name,))] = TruthVal.TRUE
                    unknown_vals[Atom("arch_supported", (arches_b[i].name,))] = TruthVal.FALSE
                    needed += 1
            for ax_obj in arches_exp:
                unknown_vals[Atom("arch_supported", (ax_obj.name,))] = TruthVal.from_bool(
                    rng.random() < 0.6
                )
            min_oracles = num_targets
        else:
            if variant_idx % 2 == 0:
                for i in range(num_targets):
                    if i == 0:
                        unknown_vals[Atom("arch_supported", (arches_p[i].name,))] = TruthVal.FALSE
                        unknown_vals[Atom("arch_supported", (arches_b[i].name,))] = TruthVal.FALSE
                    else:
                        unknown_vals[Atom("arch_supported", (arches_p[i].name,))] = TruthVal.TRUE
                        unknown_vals[Atom("arch_supported", (arches_b[i].name,))] = TruthVal.FALSE
            else:
                for i in range(num_targets):
                    unknown_vals[Atom("arch_supported", (arches_p[i].name,))] = TruthVal.FALSE
                    unknown_vals[Atom("arch_supported", (arches_b[i].name,))] = TruthVal.FALSE
            for ax_obj in arches_exp:
                unknown_vals[Atom("arch_supported", (ax_obj.name,))] = TruthVal.TRUE

    goal = tuple(Literal.pos(Atom("target_verified", (s.name,))) for s in slots)
    raw_prob, raw_world = _finalize_init_and_world(
        domain=domain,
        objects=objects,
        true_atoms=true_atoms,
        unknown_world_vals=unknown_vals,
        goal=goal,
        tier=tier,
        prob_name=f"alien_dep_{seed}",
    )
    ad, ap, aw = _maybe_anonymize(domain, raw_prob, raw_world, seed + 20000, obfuscate)
    return AlienInstance(
        domain=ad,
        problem=ap,
        hidden_world=aw,
        domain_family="ALIEN_DEP_RESOLVER",
        tier=tier,
        solvable=solvable,
        seed=seed,
        min_oracles=min_oracles,
    )


# ============================================================================
# 3. ALIEN_LAB_ASSAY: Multi-Reagent Diagnostic & Synthesis Protocol
# ============================================================================
def _build_alien_lab_assay(
    seed: int,
    tier: int,
    solvable: bool,
    variant_idx: int,
    obfuscate: bool = True,
) -> AlienInstance:
    rng = random.Random(seed)
    types = (
        Type("Sample"),
        Type("ReagentVial"),
        Type("BufferVial", parent="ReagentVial"),
        Type("CatalystVial", parent="ReagentVial"),
        Type("BufferType"),
    )
    predicates = (
        Predicate("sample_intact", ("Sample",)),
        Predicate("sample_pure", ("Sample",)),
        Predicate("vial_sealed", ("ReagentVial",)),
        Predicate("buffer_prepped", ("Sample",)),
        Predicate("needs_acid", ("Sample",)),
        Predicate("assay_ready", ("Sample",)),
        Predicate("synthesized", ("Sample",)),
        Predicate("buf_match", ("Sample", "BufferType")),
        Predicate("alt_protocol_ok", ("BufferType",)),
        Predicate("alt_checked", ("Sample",)),
        Predicate("is_acid_buf", ("BufferType",)),
        Predicate("is_base_buf", ("BufferType",)),
    )

    b_acid = Object("b_acid", "BufferType")
    b_base = Object("b_base", "BufferType")
    b_noise0 = Object("b_noise0", "BufferType")
    b_noise1 = Object("b_noise1", "BufferType")
    constants = (b_acid, b_base, b_noise0, b_noise1)

    num_samples = 2 if tier == 1 else 3
    samples = tuple(Object(f"smp{i}", "Sample") for i in range(num_samples))
    num_buf_vials = num_samples
    num_cat_vials = num_samples if solvable or (variant_idx % 2 == 0) else max(1, num_samples - 1)
    buf_vials = tuple(Object(f"bv{i}", "BufferVial") for i in range(num_buf_vials))
    cat_vials = tuple(Object(f"cv{i}", "CatalystVial") for i in range(num_cat_vials))
    objects = (*samples, *buf_vials, *cat_vials)

    act_prep_buffer = ActionSchema(
        name="prep_buffer_solution",
        params=(Parameter("?s", "Sample"), Parameter("?v", "BufferVial")),
        preconditions=(
            Literal.pos(Atom("sample_intact", ("?s",))),
            Literal.pos(Atom("vial_sealed", ("?v",))),
        ),
        effects=(
            Literal.neg(Atom("vial_sealed", ("?v",))),
            Literal.pos(Atom("buffer_prepped", ("?s",))),
        ),
        cost=2,
    )
    act_cond_acid = ActionSchema(
        name="condition_acid",
        params=(Parameter("?s", "Sample"), Parameter("?v", "CatalystVial")),
        preconditions=(
            Literal.pos(Atom("buffer_prepped", ("?s",))),
            Literal.pos(Atom("needs_acid", ("?s",))),
            Literal.pos(Atom("vial_sealed", ("?v",))),
            Literal.pos(Atom("sample_pure", ("?s",))),
        ),
        effects=(
            Literal.neg(Atom("vial_sealed", ("?v",))),
            Literal.pos(Atom("assay_ready", ("?s",))),
        ),
        cost=1,
    )
    act_cond_base = ActionSchema(
        name="condition_base",
        params=(Parameter("?s", "Sample"), Parameter("?v", "CatalystVial")),
        preconditions=(
            Literal.pos(Atom("buffer_prepped", ("?s",))),
            Literal.neg(Atom("needs_acid", ("?s",))),
            Literal.pos(Atom("vial_sealed", ("?v",))),
            Literal.pos(Atom("sample_pure", ("?s",))),
        ),
        effects=(
            Literal.neg(Atom("vial_sealed", ("?v",))),
            Literal.pos(Atom("assay_ready", ("?s",))),
        ),
        cost=1,
    )
    # Destructive fast test: skips prep_buffer AND directly produces assay_ready at cost=1,
    # BUT breaks sample_intact (which the final synthesize action + goal require!)
    act_destructive_fast = ActionSchema(
        name="destructive_fast_assay",
        params=(Parameter("?s", "Sample"), Parameter("?v", "ReagentVial")),
        preconditions=(
            Literal.pos(Atom("sample_intact", ("?s",))),
            Literal.pos(Atom("vial_sealed", ("?v",))),
        ),
        effects=(
            Literal.neg(Atom("sample_intact", ("?s",))),
            Literal.neg(Atom("vial_sealed", ("?v",))),
            Literal.pos(Atom("assay_ready", ("?s",))),
        ),
        cost=1,
    )
    # Distractor side protocol consuming a precious CatalystVial to fast-prep buffer!
    act_alt_side = ActionSchema(
        name="run_alt_side_protocol",
        params=(Parameter("?s", "Sample"), Parameter("?b", "BufferType"), Parameter("?v", "CatalystVial")),
        preconditions=(
            Literal.pos(Atom("buf_match", ("?s", "?b"))),
            Literal.pos(Atom("alt_protocol_ok", ("?b",))),
            Literal.pos(Atom("vial_sealed", ("?v",))),
        ),
        effects=(
            Literal.neg(Atom("vial_sealed", ("?v",))),
            Literal.pos(Atom("buffer_prepped", ("?s",))),
            Literal.pos(Atom("alt_checked", ("?s",))),
        ),
        cost=1,
    )
    act_synthesize = ActionSchema(
        name="synthesize_purified",
        params=(Parameter("?s", "Sample"),),
        preconditions=(
            Literal.pos(Atom("assay_ready", ("?s",))),
            Literal.pos(Atom("sample_intact", ("?s",))),
            Literal.pos(Atom("sample_pure", ("?s",))),
        ),
        effects=(Literal.pos(Atom("synthesized", ("?s",))),),
        cost=1,
    )

    actions = (
        act_prep_buffer,
        act_cond_acid,
        act_cond_base,
        act_destructive_fast,
        act_alt_side,
        act_synthesize,
    )
    oracles: tuple[OracleSchema, ...] = ()
    if tier == 2:
        orc_spectro = OracleSchema(
            name="non_destructive_spectro_scan",
            params=(Parameter("?s", "Sample"),),
            preconditions=(
                Literal.pos(Atom("buffer_prepped", ("?s",))),
                Literal.pos(Atom("sample_intact", ("?s",))),
            ),
            observed=(Atom("needs_acid", ("?s",)), Atom("sample_pure", ("?s",))),
            cost=2,
        )
        orc_noise = OracleSchema(
            name="probe_side_buffer",
            params=(Parameter("?b", "BufferType"),),
            preconditions=(),
            observed=(Atom("alt_protocol_ok", ("?b",)),),
            cost=1,
        )
        oracles = (orc_spectro, orc_noise)

    domain = Domain(
        name="ALIEN_LAB_ASSAY",
        types=types,
        predicates=predicates,
        actions=actions,
        oracles=oracles,
        constants=constants,
    )

    true_atoms: set[Atom] = {
        Atom("is_acid_buf", ("b_acid",)),
        Atom("is_base_buf", ("b_base",)),
    }
    for i, smp in enumerate(samples):
        true_atoms.add(Atom("sample_intact", (smp.name,)))
        b_ref = "b_noise0" if i % 2 == 0 else "b_noise1"
        true_atoms.add(Atom("buf_match", (smp.name, b_ref)))
    for bv in buf_vials:
        true_atoms.add(Atom("vial_sealed", (bv.name,)))
    for cv in cat_vials:
        true_atoms.add(Atom("vial_sealed", (cv.name,)))

    unknown_vals: dict[Atom, TruthVal] = {}
    min_oracles: int | None = None
    if tier == 1:
        for i, smp in enumerate(samples):
            true_atoms.add(Atom("sample_pure", (smp.name,)))
            if (i + variant_idx) % 2 == 0:
                true_atoms.add(Atom("needs_acid", (smp.name,)))
    else:
        if solvable:
            for i, smp in enumerate(samples):
                unknown_vals[Atom("sample_pure", (smp.name,))] = TruthVal.TRUE
                # Varied branch flips on needs_acid
                need_ac = ((i + variant_idx) % 2 == 1)
                unknown_vals[Atom("needs_acid", (smp.name,))] = TruthVal.from_bool(need_ac)
            unknown_vals[Atom("alt_protocol_ok", ("b_noise0",))] = TruthVal.from_bool(rng.random() < 0.5)
            unknown_vals[Atom("alt_protocol_ok", ("b_noise1",))] = TruthVal.from_bool(rng.random() < 0.5)
            unknown_vals[Atom("alt_protocol_ok", ("b_acid",))] = TruthVal.FALSE
            unknown_vals[Atom("alt_protocol_ok", ("b_base",))] = TruthVal.FALSE
            min_oracles = num_samples
        else:
            if variant_idx % 2 == 0:
                # Sample 0 revealed contaminated (`sample_pure == FALSE`) -> unsolvable!
                for i, smp in enumerate(samples):
                    unknown_vals[Atom("sample_pure", (smp.name,))] = TruthVal.from_bool(i != 0)
                    unknown_vals[Atom("needs_acid", (smp.name,))] = TruthVal.TRUE
            else:
                # Strictly fewer catalyst vials (`num_samples - 1`) than samples (`num_samples`)!
                for smp in samples:
                    unknown_vals[Atom("sample_pure", (smp.name,))] = TruthVal.TRUE
                    unknown_vals[Atom("needs_acid", (smp.name,))] = TruthVal.FALSE
            unknown_vals[Atom("alt_protocol_ok", ("b_noise0",))] = TruthVal.FALSE
            unknown_vals[Atom("alt_protocol_ok", ("b_noise1",))] = TruthVal.FALSE
            unknown_vals[Atom("alt_protocol_ok", ("b_acid",))] = TruthVal.FALSE
            unknown_vals[Atom("alt_protocol_ok", ("b_base",))] = TruthVal.FALSE

    goal = tuple(Literal.pos(Atom("synthesized", (s.name,))) for s in samples)
    raw_prob, raw_world = _finalize_init_and_world(
        domain=domain,
        objects=objects,
        true_atoms=true_atoms,
        unknown_world_vals=unknown_vals,
        goal=goal,
        tier=tier,
        prob_name=f"alien_assay_{seed}",
    )
    ad, ap, aw = _maybe_anonymize(domain, raw_prob, raw_world, seed + 30000, obfuscate)
    return AlienInstance(
        domain=ad,
        problem=ap,
        hidden_world=aw,
        domain_family="ALIEN_LAB_ASSAY",
        tier=tier,
        solvable=solvable,
        seed=seed,
        min_oracles=min_oracles,
    )


# ============================================================================
# 4. ALIEN_CIRCUIT_PATCH: Fault Isolation & Redundant Routing
# ============================================================================
def _build_alien_circuit_patch(
    seed: int,
    tier: int,
    solvable: bool,
    variant_idx: int,
    obfuscate: bool = True,
) -> AlienInstance:
    rng = random.Random(seed)
    types = (Type("BusNode"), Type("Relay"), Type("SpareFuse"), Type("ProbePin"))
    predicates = (
        Predicate("link", ("BusNode", "BusNode", "Relay")),
        Predicate("powered", ("BusNode",)),
        Predicate("breaker_intact", ()),
        Predicate("relay_healthy", ("Relay",)),
        Predicate("fuse_avail", ("SpareFuse",)),
        Predicate("pin_calibrated", ("ProbePin",)),
        Predicate("pin_attached", ("ProbePin", "Relay")),
        Predicate("bus_certified", ("BusNode",)),
        Predicate("stub_checked", ("Relay",)),
        Predicate("is_stub_relay", ("Relay",)),
    )

    n_src = Object("bus_src", "BusNode")
    constants = (n_src,)

    # Topology: src -> mid0..mid_{k-1} -> sink (2 parallel relays per hop or k stages!)
    num_hops = 2 if tier == 1 else (2 if variant_idx % 2 == 0 else 3)
    mids = tuple(Object(f"bus_m{i}", "BusNode") for i in range(1, num_hops))
    n_sink = Object("bus_sink", "BusNode")
    chain_nodes = (n_src, *mids, n_sink)

    # 2 parallel relays per hop (main + alt) + 2 stub distractors
    relays: list[Object] = []
    hop_relays: list[tuple[Object, Object]] = []
    for h in range(num_hops):
        r_a = Object(f"r_h{h}_a", "Relay")
        r_b = Object(f"r_h{h}_b", "Relay")
        relays.extend((r_a, r_b))
        hop_relays.append((r_a, r_b))
    stub_relays = (Object("r_stub0", "Relay"), Object("r_stub1", "Relay"))
    relays.extend(stub_relays)

    num_fuses = 1 if (solvable or variant_idx % 2 == 0) else 0
    fuses = tuple(Object(f"fuse{i}", "SpareFuse") for i in range(num_fuses))
    pin_main = Object("pin_diag", "ProbePin")
    pin_stub = Object("pin_stub", "ProbePin")
    objects = (*mids, n_sink, *relays, *fuses, pin_main, pin_stub)

    act_cal = ActionSchema(
        name="calibrate_probe_pin",
        params=(Parameter("?p", "ProbePin"),),
        preconditions=(Literal.pos(Atom("breaker_intact", ())),),
        effects=(Literal.pos(Atom("pin_calibrated", ("?p",))),),
        cost=1,
    )
    act_close_healthy = ActionSchema(
        name="close_verified_relay",
        params=(Parameter("?u", "BusNode"), Parameter("?v", "BusNode"), Parameter("?r", "Relay")),
        preconditions=(
            Literal.pos(Atom("link", ("?u", "?v", "?r"))),
            Literal.pos(Atom("powered", ("?u",))),
            Literal.pos(Atom("relay_healthy", ("?r",))),
            Literal.pos(Atom("breaker_intact", ())),
        ),
        effects=(Literal.pos(Atom("powered", ("?v",))),),
        cost=1,
    )
    act_patch_fuse = ActionSchema(
        name="patch_spare_fuse",
        params=(
            Parameter("?u", "BusNode"),
            Parameter("?v", "BusNode"),
            Parameter("?r", "Relay"),
            Parameter("?f", "SpareFuse"),
        ),
        preconditions=(
            Literal.pos(Atom("link", ("?u", "?v", "?r"))),
            Literal.pos(Atom("powered", ("?u",))),
            Literal.pos(Atom("fuse_avail", ("?f",))),
            Literal.pos(Atom("breaker_intact", ())),
        ),
        effects=(
            Literal.neg(Atom("fuse_avail", ("?f",))),
            Literal.pos(Atom("powered", ("?v",))),
        ),
        cost=4,
    )
    # Risky blind live-power test: skips ping, directly powers ?v at cost=1,
    # BUT trips master breaker (`breaker_intact = FALSE`), ruining bus certification!
    act_hot_test = ActionSchema(
        name="hot_energize_trap",
        params=(Parameter("?u", "BusNode"), Parameter("?v", "BusNode"), Parameter("?r", "Relay")),
        preconditions=(
            Literal.pos(Atom("link", ("?u", "?v", "?r"))),
            Literal.pos(Atom("powered", ("?u",))),
            Literal.pos(Atom("breaker_intact", ())),
        ),
        effects=(
            Literal.neg(Atom("breaker_intact", ())),
            Literal.pos(Atom("powered", ("?v",))),
        ),
        cost=1,
    )
    act_stub_diag = ActionSchema(
        name="check_stub_relay",
        params=(Parameter("?r", "Relay"),),
        preconditions=(
            Literal.pos(Atom("is_stub_relay", ("?r",))),
            Literal.pos(Atom("relay_healthy", ("?r",))),
        ),
        effects=(Literal.pos(Atom("stub_checked", ("?r",))),),
        cost=1,
    )
    act_certify = ActionSchema(
        name="certify_sink_power",
        params=(Parameter("?n", "BusNode"),),
        preconditions=(
            Literal.pos(Atom("powered", ("?n",))),
            Literal.pos(Atom("breaker_intact", ())),
        ),
        effects=(Literal.pos(Atom("bus_certified", ("?n",))),),
        cost=1,
    )

    actions = (act_cal, act_close_healthy, act_patch_fuse, act_hot_test, act_stub_diag, act_certify)
    oracles: tuple[OracleSchema, ...] = ()
    if tier == 2:
        oracles = (
            OracleSchema(
                name="ping_continuity",
                params=(Parameter("?p", "ProbePin"), Parameter("?r", "Relay")),
                preconditions=(
                    Literal.pos(Atom("pin_calibrated", ("?p",))),
                    Literal.pos(Atom("pin_attached", ("?p", "?r"))),
                ),
                observed=(Atom("relay_healthy", ("?r",)),),
                cost=1,
            ),
        )

    domain = Domain(
        name="ALIEN_CIRCUIT_PATCH",
        types=types,
        predicates=predicates,
        actions=actions,
        oracles=oracles,
        constants=constants,
    )

    true_atoms: set[Atom] = {
        Atom("powered", ("bus_src",)),
        Atom("breaker_intact", ()),
    }
    for h, (ra, rb) in enumerate(hop_relays):
        u_name = chain_nodes[h].name
        v_name = chain_nodes[h + 1].name
        true_atoms.add(Atom("link", (u_name, v_name, ra.name)))
        true_atoms.add(Atom("link", (u_name, v_name, rb.name)))
        true_atoms.add(Atom("pin_attached", ("pin_diag", ra.name)))
        true_atoms.add(Atom("pin_attached", ("pin_diag", rb.name)))
    for sr in stub_relays:
        true_atoms.add(Atom("is_stub_relay", (sr.name,)))
        true_atoms.add(Atom("pin_attached", ("pin_stub", sr.name)))
    for f in fuses:
        true_atoms.add(Atom("fuse_avail", (f.name,)))

    unknown_vals: dict[Atom, TruthVal] = {}
    min_oracles: int | None = None
    if tier == 1:
        for h, (ra, rb) in enumerate(hop_relays):
            if (h + variant_idx) % 2 == 0:
                true_atoms.add(Atom("relay_healthy", (ra.name,)))
            else:
                true_atoms.add(Atom("relay_healthy", (rb.name,)))
    else:
        if solvable:
            # One hop needs spare fuse (both faulted) OR alternate healthy relay!
            # Wait: notice `patch_spare_fuse` does NOT even require knowing `relay_healthy`!
            # Hold on!! If `patch_spare_fuse` ignores `relay_healthy`, a planner could use `patch_spare_fuse` on hop 0
            # WITHOUT checking `ping_continuity` — wait ONLY 1 spare fuse exists for `num_hops >= 2`!
            # So you CANNOT patch all hops with 1 fuse; for at least `(num_hops - 1)` hops, you MUST probe and find the healthy relay!
            # Plus if you waste the fuse on hop 0 when hop 1 actually needed the fuse, you're trapped!
            need_fuse_hop = variant_idx % num_hops
            orc_needed = 0
            for h, (ra, rb) in enumerate(hop_relays):
                if h == need_fuse_hop:
                    unknown_vals[Atom("relay_healthy", (ra.name,))] = TruthVal.FALSE
                    unknown_vals[Atom("relay_healthy", (rb.name,))] = TruthVal.FALSE
                    orc_needed += 2  # unless fuse is blindly tried after probing other hops, still >= num_hops-1
                elif (h + variant_idx) % 2 == 0:
                    unknown_vals[Atom("relay_healthy", (ra.name,))] = TruthVal.TRUE
                    unknown_vals[Atom("relay_healthy", (rb.name,))] = TruthVal.FALSE
                    orc_needed += 1
                else:
                    unknown_vals[Atom("relay_healthy", (ra.name,))] = TruthVal.FALSE
                    unknown_vals[Atom("relay_healthy", (rb.name,))] = TruthVal.TRUE
                    orc_needed += 2
            for sr in stub_relays:
                unknown_vals[Atom("relay_healthy", (sr.name,))] = TruthVal.from_bool(rng.random() < 0.5)
            # If planner tries patch_spare_fuse only on need_fuse_hop (and probes the other healthy hops):
            # minimum oracles on healthy hops alone could skip need_fuse_hop! Wait: make `patch_spare_fuse`
            # require `relay_healthy(?r) == FALSE`? Even better!! Requiring `neg(relay_healthy(?r))` forces diagnosing
            # a fault BEFORE replacing the fuse cleanly AND keeps min_oracles exact!
            min_oracles = None  # let's update act_patch_fuse below so fuse requires known fault OR keep exact!
        else:
            # Cut-set unsolvable: BOTH relays faulted on multiple hops (> num_fuses)!
            for h, (ra, rb) in enumerate(hop_relays):
                unknown_vals[Atom("relay_healthy", (ra.name,))] = TruthVal.FALSE
                unknown_vals[Atom("relay_healthy", (rb.name,))] = TruthVal.FALSE
            for sr in stub_relays:
                unknown_vals[Atom("relay_healthy", (sr.name,))] = TruthVal.FALSE

    # Require fault confirmation (`neg(relay_healthy(?r))` in Tier 2, or fuse allowed in Tier 1 too!) before spare fuse
    if tier == 2:
        act_patch_fuse_t2 = ActionSchema(
            name="patch_spare_fuse",
            params=(
                Parameter("?u", "BusNode"),
                Parameter("?v", "BusNode"),
                Parameter("?r", "Relay"),
                Parameter("?f", "SpareFuse"),
            ),
            preconditions=(
                Literal.pos(Atom("link", ("?u", "?v", "?r"))),
                Literal.pos(Atom("powered", ("?u",))),
                Literal.neg(Atom("relay_healthy", ("?r",))),
                Literal.pos(Atom("fuse_avail", ("?f",))),
                Literal.pos(Atom("breaker_intact", ())),
            ),
            effects=(
                Literal.neg(Atom("fuse_avail", ("?f",))),
                Literal.pos(Atom("powered", ("?v",))),
            ),
            cost=4,
        )
        domain = Domain(
            name="ALIEN_CIRCUIT_PATCH",
            types=types,
            predicates=predicates,
            actions=(act_cal, act_close_healthy, act_patch_fuse_t2, act_hot_test, act_stub_diag, act_certify),
            oracles=oracles,
            constants=constants,
        )
        if solvable:
            min_oracles = num_hops

    goal = (
        Literal.pos(Atom("bus_certified", ("bus_sink",))),
        Literal.pos(Atom("breaker_intact", ())),
    )
    raw_prob, raw_world = _finalize_init_and_world(
        domain=domain,
        objects=objects,
        true_atoms=true_atoms,
        unknown_world_vals=unknown_vals,
        goal=goal,
        tier=tier,
        prob_name=f"alien_circuit_{seed}",
    )
    ad, ap, aw = _maybe_anonymize(domain, raw_prob, raw_world, seed + 40000, obfuscate)
    return AlienInstance(
        domain=ad,
        problem=ap,
        hidden_world=aw,
        domain_family="ALIEN_CIRCUIT_PATCH",
        tier=tier,
        solvable=solvable,
        seed=seed,
        min_oracles=min_oracles,
    )


_BUILDERS = {
    "ALIEN_AUTH_DEPLOY": _build_alien_auth_deploy,
    "ALIEN_DEP_RESOLVER": _build_alien_dep_resolver,
    "ALIEN_LAB_ASSAY": _build_alien_lab_assay,
    "ALIEN_CIRCUIT_PATCH": _build_alien_circuit_patch,
}


def generate_alien_suite(seed: int = 700, obfuscate: bool = True) -> tuple[AlienInstance, ...]:
    """Generate the frozen 32-instance Alien anti-shortcut suite (8 per domain).

    Per domain: 2 Tier-1 observable + 4 Tier-2 solvable + 2 Tier-2 provably unsolvable.
    `obfuscate=False` (ablation only) skips the alpha-renaming and keeps the original
    English type/predicate/object/action/oracle names; the default output is unchanged.
    """
    instances: list[AlienInstance] = []
    for d_idx, dom_name in enumerate(ALIEN_DOMAIN_NAMES):
        builder = _BUILDERS[dom_name]
        base = seed + d_idx * 100
        # 2 Tier-1 observable
        for i in range(2):
            instances.append(builder(base + i, 1, True, i, obfuscate))
        # 4 Tier-2 solvable
        for i in range(4):
            instances.append(builder(base + 20 + i, 2, True, i, obfuscate))
        # 2 Tier-2 unsolvable
        for i in range(2):
            instances.append(builder(base + 50 + i, 2, False, i, obfuscate))
    return tuple(instances)
