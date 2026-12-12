"""Verified lifted macro-operator discovery and exact symbolic composition (`formal_core.macros`).

100% pure Python standard library (zero ML imports). Supports:
1. Exact symbolic composition of contiguous k-step (k in {2, 3}) primitive action slices
   into typed lifted `ActionSchema` macros (`compose_lifted_macro`).
2. Parameter-aliasing safety checks & anti-bloat MDL utility pruning (`extract_verified_macros`).
3. Lossless macro expansion (`expand_macro_trace`) verified by `verify_closed_loop_trace`.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from formal_core.kernel import (
    EpistemicState,
    ExecutionTrace,
    GroundAction,
    GroundProblem,
    StepKind,
    TraceStep,
    ground_problem,
    is_applicable,
    transition,
)
from formal_core.schema import ActionSchema, Domain, Problem, is_subtype
from formal_core.types import ActionId, Atom, Literal, Parameter, TruthVal, Type


@dataclass(frozen=True, slots=True)
class MacroDefinition:
    """Verified lifted macro-operator paired with its constituent primitive step template."""

    schema: ActionSchema
    constituent_steps: tuple[tuple[str, tuple[str, ...]], ...]
    all_distinct_params: bool = True


def _tightest_common_subtype(
    req_types: list[str],
    type_map: dict[str, Type],
) -> str | None:
    """Return the most specific type `t` in `req_types` that is a subtype of all others, or None."""
    unique = list(dict.fromkeys(req_types))
    if len(unique) == 1:
        return unique[0]
    for cand in unique:
        if all(is_subtype(cand, other, type_map) for other in unique):
            return cand
    return None


def _simulate_symbolic_sequence(
    steps_with_schemas: Sequence[tuple[ActionSchema, tuple[str, ...]]],
) -> tuple[tuple[Literal, ...], tuple[Literal, ...], int] | None:
    """Symbolically regress/compose lifted `(ActionSchema, lifted_arg_names)` steps.

    Rejects:
    - internal precondition clobbers (`written[atom] != req_val`),
    - contradictory external preconditions,
    - no-op / identity macros,
    - macros whose net effects merely duplicate a single constituent step's effects.
    """
    ext_pre: dict[Atom, TruthVal] = {}
    written: dict[Atom, TruthVal] = {}
    total_cost = 0
    single_step_effs: list[dict[Atom, TruthVal]] = []

    for schema, arg_vars in steps_with_schemas:
        if len(arg_vars) != len(schema.params):
            return None
        total_cost += schema.cost
        pmap = {pm.name: vname for pm, vname in zip(schema.params, arg_vars)}

        def _sub(atom: Atom) -> Atom:
            return Atom(
                predicate=atom.predicate,
                args=tuple(pmap[a] if a in pmap else a for a in atom.args),
            )

        for pre in schema.preconditions:
            la = _sub(pre.atom)
            if la in written:
                if written[la] is not pre.value:
                    return None
            else:
                prev_ext = ext_pre.get(la)
                if prev_ext is not None and prev_ext is not pre.value:
                    return None
                ext_pre[la] = pre.value

        step_eff: dict[Atom, TruthVal] = {}
        for eff in schema.effects:
            la = _sub(eff.atom)
            written[la] = eff.value
            step_eff[la] = eff.value
        single_step_effs.append(step_eff)

    if not written:
        return None

    # Reject no-op where every written atom was already required with the exact same value
    if all(ext_pre.get(atom) is val for atom, val in written.items()):
        return None

    # Reject degenerate macros whose net effects are identical to one constituent primitive step
    if len(steps_with_schemas) >= 2 and any(written == se for se in single_step_effs):
        return None

    pre_lits = tuple(
        sorted(
            (Literal(atom=a, value=v) for a, v in ext_pre.items()),
            key=lambda l: (l.atom.predicate, l.atom.args, l.value.value),
        )
    )
    eff_lits = tuple(
        sorted(
            (Literal(atom=a, value=v) for a, v in written.items()),
            key=lambda l: (l.atom.predicate, l.atom.args, l.value.value),
        )
    )
    return pre_lits, eff_lits, total_cost


def is_macro_aliasing_safe(macro: MacroDefinition, domain: Domain) -> bool:
    """Return True iff no compatible parameter aliasing can break composition soundness."""
    type_map = {t.name: t for t in domain.types}
    act_by_name = {a.name: a for a in domain.actions}
    params = macro.schema.params
    base_pre = set(macro.schema.preconditions)
    base_eff = set(macro.schema.effects)

    for i in range(len(params)):
        for j in range(i + 1, len(params)):
            ti = params[i].type_name
            tj = params[j].type_name
            if not (is_subtype(ti, tj, type_map) or is_subtype(tj, ti, type_map)):
                continue
            vi = params[i].name
            vj = params[j].name
            aliased_seq: list[tuple[ActionSchema, tuple[str, ...]]] = []
            for sname, sargs in macro.constituent_steps:
                schema = act_by_name[sname]
                mapped = tuple(vi if a == vj else a for a in sargs)
                aliased_seq.append((schema, mapped))
            sim = _simulate_symbolic_sequence(aliased_seq)
            if sim is None:
                return False
            al_pre, al_eff, _ = sim

            # Unify vj -> vi on base schema to confirm exact equivalence
            def _u(lit: Literal) -> Literal:
                return Literal(
                    atom=Atom(
                        predicate=lit.atom.predicate,
                        args=tuple(vi if a == vj else a for a in lit.atom.args),
                    ),
                    value=lit.value,
                )

            exp_pre = {_u(l) for l in base_pre}
            exp_eff = {_u(l) for l in base_eff}
            # Contradictory unified preconditions/effects or changed semantics -> unsafe aliasing
            if set(al_pre) != exp_pre or set(al_eff) != exp_eff:
                return False
    return True


def compose_lifted_macro(
    slice_steps: Sequence[TraceStep],
    domain: Domain,
    problem: Problem,
    *,
    macro_name: str = "A_macro_0",
    all_distinct_params: bool = True,
) -> MacroDefinition | None:
    """Compose a contiguous length-k (k in {2, 3}) ACTION slice into a lifted MacroDefinition."""
    if len(slice_steps) not in (2, 3):
        return None
    if any(st.kind is not StepKind.ACTION for st in slice_steps):
        return None

    act_by_name = {a.name: a for a in domain.actions}
    type_map = {t.name: t for t in domain.types}
    const_names = {c.name for c in domain.constants}

    obj_to_var: dict[str, str] = {}
    var_req_types: dict[str, list[str]] = {}
    lifted_steps: list[tuple[ActionSchema, tuple[str, ...]]] = []
    constituent: list[tuple[str, tuple[str, ...]]] = []

    for st in slice_steps:
        schema = act_by_name.get(st.schema_name)
        if schema is None or len(st.args) != len(schema.params):
            return None
        lifted_args: list[str] = []
        for pm, arg_obj in zip(schema.params, st.args):
            vname = obj_to_var.get(arg_obj)
            if vname is None:
                vname = f"V{len(obj_to_var)}"
                obj_to_var[arg_obj] = vname
                var_req_types[vname] = []
            var_req_types[vname].append(pm.type_name)
            lifted_args.append(vname)
        lifted_steps.append((schema, tuple(lifted_args)))
        constituent.append((schema.name, tuple(lifted_args)))

    params_list: list[Parameter] = []
    for vname in obj_to_var.values():
        tight_type = _tightest_common_subtype(var_req_types[vname], type_map)
        if tight_type is None:
            return None
        params_list.append(Parameter(name=vname, type_name=tight_type))

    sim = _simulate_symbolic_sequence(lifted_steps)
    if sim is None:
        return None
    pre_lits, eff_lits, total_cost = sim

    try:
        macro_schema = ActionSchema(
            name=macro_name,
            params=tuple(params_list),
            preconditions=pre_lits,
            effects=eff_lits,
            cost=total_cost,
        )
    except ValueError:
        return None

    return MacroDefinition(
        schema=macro_schema,
        constituent_steps=tuple(constituent),
        all_distinct_params=all_distinct_params,
    )


def _canonical_macro_signature(macro: MacroDefinition) -> tuple[object, ...]:
    """Canonical signature identifying lifted macros up to schema name."""
    s = macro.schema
    return (
        tuple(p.type_name for p in s.params),
        tuple((l.atom.predicate, l.atom.args, l.value.value) for l in s.preconditions),
        tuple((l.atom.predicate, l.atom.args, l.value.value) for l in s.effects),
        macro.constituent_steps,
    )


def _estimate_macro_groundings(
    macro: MacroDefinition,
    problem: Problem,
    domain: Domain,
) -> int:
    """Count exact type-compatible ground bindings for `macro` on `problem`."""
    type_map = {t.name: t for t in domain.types}
    all_objs = (*domain.constants, *problem.objects)
    total = 1
    for pm in macro.schema.params:
        cnt = sum(1 for o in all_objs if is_subtype(o.type_name, pm.type_name, type_map))
        total *= cnt
        if total == 0:
            return 0
    return total


def _type_depth(t_name: str | None, type_map: dict[str, Type]) -> int:
    d = 0
    curr = t_name
    while curr is not None:
        d += 1
        curr = type_map[curr].parent
    return d


def find_domain_isomorphism(
    src: Domain,
    dst: Domain,
) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]] | None:
    """Find a structural symbol bijection (type_map, pred_map, act_map, const_map) from `src` to `dst`.

    Purely structural (arity, type hierarchy, preconditions/effects, costs); zero semantic names used.
    """
    if (
        len(src.types) != len(dst.types)
        or len(src.predicates) != len(dst.predicates)
        or len(src.actions) != len(dst.actions)
        or len(src.constants) != len(dst.constants)
    ):
        return None

    src_tmap = {t.name: t for t in src.types}
    dst_tmap = {t.name: t for t in dst.types}
    src_pmap = {p.name: p for p in src.predicates}
    dst_pmap = {p.name: p for p in dst.predicates}

    def _act_sig(a: ActionSchema, tmap: dict[str, Type]) -> tuple[object, ...]:
        return (
            len(a.params),
            a.cost,
            len(a.preconditions),
            len(a.effects),
            sum(1 for l in a.preconditions if l.value is TruthVal.TRUE),
            sum(1 for e in a.effects if e.value is TruthVal.TRUE),
            tuple(sorted(_type_depth(pm.type_name, tmap) for pm in a.params)),
        )

    dst_by_sig: dict[tuple[object, ...], list[ActionSchema]] = {}
    for da in dst.actions:
        dst_by_sig.setdefault(_act_sig(da, dst_tmap), []).append(da)

    src_actions_sorted = sorted(
        src.actions,
        key=lambda a: len(dst_by_sig.get(_act_sig(a, src_tmap), ())),
    )
    if any(len(dst_by_sig.get(_act_sig(a, src_tmap), ())) == 0 for a in src_actions_sorted):
        return None

    # Pre-index literal fingerprints within an action for fast structural matching
    def _lit_sig(lit: Literal, pmap: dict[str, object], param_idx: dict[str, int]) -> tuple[object, ...]:
        p = pmap[lit.atom.predicate]
        arg_kind = tuple(param_idx[a] if a in param_idx else -1 for a in lit.atom.args)
        return (len(p.param_types), lit.value.value, arg_kind)  # type: ignore[attr-defined]

    t_fwd: dict[str, str] = {}
    t_rev: dict[str, str] = {}
    p_fwd: dict[str, str] = {}
    p_rev: dict[str, str] = {}
    c_fwd: dict[str, str] = {}
    c_rev: dict[str, str] = {}
    a_fwd: dict[str, str] = {}

    def _bind(fwd: dict[str, str], rev: dict[str, str], k: str, v: str, undo: list[tuple[dict[str, str], dict[str, str], str, str]]) -> bool:
        if k in fwd:
            return fwd[k] == v
        if v in rev:
            return False
        fwd[k] = v
        rev[v] = k
        undo.append((fwd, rev, k, v))
        return True

    def _rollback(undo: list[tuple[dict[str, str], dict[str, str], str, str]]) -> None:
        for fwd, rev, k, v in reversed(undo):
            del fwd[k]
            del rev[v]

    def _bind_type(st: str, dt: str, undo: list[tuple[dict[str, str], dict[str, str], str, str]]) -> bool:
        if _type_depth(st, src_tmap) != _type_depth(dt, dst_tmap):
            return False
        if not _bind(t_fwd, t_rev, st, dt, undo):
            return False
        sp = src_tmap[st].parent
        dp = dst_tmap[dt].parent
        if (sp is None) != (dp is None):
            return False
        if sp is not None and dp is not None:
            return _bind_type(sp, dp, undo)
        return True

    def _bind_pred(sp_name: str, dp_name: str, undo: list[tuple[dict[str, str], dict[str, str], str, str]]) -> bool:
        sp = src_pmap[sp_name]
        dp = dst_pmap[dp_name]
        if len(sp.param_types) != len(dp.param_types):
            return False
        if not _bind(p_fwd, p_rev, sp_name, dp_name, undo):
            return False
        for st, dt in zip(sp.param_types, dp.param_types):
            if not _bind_type(st, dt, undo):
                return False
        return True

    src_const_map = {c.name: c.type_name for c in src.constants}
    dst_const_map = {c.name: c.type_name for c in dst.constants}

    def _match_action_literals(
        s_lits: tuple[Literal, ...],
        d_lits: tuple[Literal, ...],
        s_pidx: dict[str, int],
        d_pidx: dict[str, int],
        s_pperm: dict[int, int],
        undo: list[tuple[dict[str, str], dict[str, str], str, str]],
    ) -> list[list[tuple[str, str]]] | None:
        # Match literals recursively in small actions
        if len(s_lits) != len(d_lits):
            return None
        d_used = [False] * len(d_lits)

        def _rec_lit(li: int) -> bool:
            if li == len(s_lits):
                return True
            sl = s_lits[li]
            for di, dl in enumerate(d_lits):
                if d_used[di] or sl.value is not dl.value:
                    continue
                if len(sl.atom.args) != len(dl.atom.args):
                    continue
                ok = True
                local_undo: list[tuple[dict[str, str], dict[str, str], str, str]] = []
                if not _bind_pred(sl.atom.predicate, dl.atom.predicate, local_undo):
                    _rollback(local_undo)
                    continue
                for sa, da in zip(sl.atom.args, dl.atom.args):
                    if sa in s_pidx and da in d_pidx:
                        if s_pperm.get(s_pidx[sa]) != d_pidx[da]:
                            ok = False
                            break
                    elif sa in src_const_map and da in dst_const_map:
                        if not (
                            _bind(c_fwd, c_rev, sa, da, local_undo)
                            and _bind_type(src_const_map[sa], dst_const_map[da], local_undo)
                        ):
                            ok = False
                            break
                    else:
                        ok = False
                        break
                if not ok:
                    _rollback(local_undo)
                    continue
                d_used[di] = True
                if _rec_lit(li + 1):
                    undo.extend(local_undo)
                    return True
                d_used[di] = False
                _rollback(local_undo)
            return False

        return [] if _rec_lit(0) else None

    def _solve(ai: int) -> bool:
        if ai == len(src_actions_sorted):
            return True
        sa = src_actions_sorted[ai]
        s_pidx = {pm.name: idx for idx, pm in enumerate(sa.params)}
        sig = _act_sig(sa, src_tmap)
        for da in dst_by_sig[sig]:
            if da.name in a_fwd.values():
                continue
            d_pidx = {pm.name: idx for idx, pm in enumerate(da.params)}
            # Backtrack over parameter alignment for `sa` -> `da`
            n_p = len(sa.params)
            used_dp = [False] * n_p
            pperm: dict[int, int] = {}

            def _bt_param(pi: int) -> bool:
                if pi == n_p:
                    undo: list[tuple[dict[str, str], dict[str, str], str, str]] = []
                    for k_p, v_p in pperm.items():
                        if not _bind_type(sa.params[k_p].type_name, da.params[v_p].type_name, undo):
                            _rollback(undo)
                            return False
                    if _match_action_literals(sa.preconditions, da.preconditions, s_pidx, d_pidx, pperm, undo) is None:
                        _rollback(undo)
                        return False
                    if _match_action_literals(sa.effects, da.effects, s_pidx, d_pidx, pperm, undo) is None:
                        _rollback(undo)
                        return False
                    a_fwd[sa.name] = da.name
                    if _solve(ai + 1):
                        return True
                    del a_fwd[sa.name]
                    _rollback(undo)
                    return False

                st_i = sa.params[pi].type_name
                for dp_i in range(n_p):
                    if used_dp[dp_i]:
                        continue
                    dt_i = da.params[dp_i].type_name
                    if _type_depth(st_i, src_tmap) != _type_depth(dt_i, dst_tmap):
                        continue
                    if st_i in t_fwd and t_fwd[st_i] != dt_i:
                        continue
                    used_dp[dp_i] = True
                    pperm[pi] = dp_i
                    if _bt_param(pi + 1):
                        return True
                    del pperm[pi]
                    used_dp[dp_i] = False
                return False

            if _bt_param(0):
                return True
        return False

    if _solve(0):
        return dict(t_fwd), dict(p_fwd), dict(a_fwd), dict(c_fwd)
    return None


def remap_macro_to_domain(
    macro: MacroDefinition,
    src_domain: Domain,
    dst_domain: Domain,
) -> MacroDefinition | None:
    """Translate a lifted `MacroDefinition` from `src_domain` symbols into `dst_domain` symbols."""
    if src_domain.types == dst_domain.types and src_domain.predicates == dst_domain.predicates:
        return macro
    iso = find_domain_isomorphism(src_domain, dst_domain)
    if iso is None:
        return None
    tmap, pmap, amap, cmap = iso
    param_names = {pm.name for pm in macro.schema.params}
    dst_const_names = {c.name for c in dst_domain.constants}

    def _map_lit(lit: Literal) -> Literal | None:
        new_args: list[str] = []
        for a in lit.atom.args:
            if a in param_names:
                new_args.append(a)
            elif a in cmap:
                new_args.append(cmap[a])
            elif a in dst_const_names:
                new_args.append(a)
            else:
                return None
        return Literal(
            atom=Atom(
                predicate=pmap[lit.atom.predicate],
                args=tuple(new_args),
            ),
            value=lit.value,
        )

    new_params = tuple(
        Parameter(name=pm.name, type_name=tmap[pm.type_name]) for pm in macro.schema.params
    )
    mapped_pres = [_map_lit(l) for l in macro.schema.preconditions]
    mapped_effs = [_map_lit(l) for l in macro.schema.effects]
    if any(m is None for m in mapped_pres) or any(m is None for m in mapped_effs):
        return None
    new_schema = ActionSchema(
        name=macro.schema.name,
        params=new_params,
        preconditions=tuple(m for m in mapped_pres if m is not None),
        effects=tuple(m for m in mapped_effs if m is not None),
        cost=macro.schema.cost,
    )
    new_const_steps = tuple(
        (amap[sname], tuple(cmap.get(a, a) for a in sargs))
        for sname, sargs in macro.constituent_steps
    )
    return MacroDefinition(
        schema=new_schema,
        constituent_steps=new_const_steps,
        all_distinct_params=macro.all_distinct_params,
    )


def _remap_trace_steps(
    trace: ExecutionTrace,
    amap: dict[str, str],
    cmap: dict[str, str] | None = None,
) -> ExecutionTrace:
    """Remap action schema names (and constant args) in `trace` onto a reference domain's symbol table."""
    c_dict = cmap or {}
    remapped = tuple(
        TraceStep(
            step_index=st.step_index,
            kind=st.kind,
            schema_name=amap[st.schema_name] if st.kind is StepKind.ACTION else st.schema_name,
            args=tuple(c_dict.get(a, a) for a in st.args),
            cost=st.cost,
            observations=st.observations,
            state_before=st.state_before,
            state_after=st.state_after,
        )
        for st in trace.steps
    )
    return ExecutionTrace(
        problem_name=trace.problem_name,
        initial_state=trace.initial_state,
        steps=remapped,
        final_state=trace.final_state,
        status=trace.status,
        total_cost=trace.total_cost,
    )


def extract_verified_macros(
    episodes: Sequence[tuple[Problem, ExecutionTrace]],
    *,
    max_macros: int = 3,
    max_arity: int = 4,
    max_groundings: int = 60,
    min_frequency: int = 2,
    require_aliasing_safe: bool = True,
) -> tuple[MacroDefinition, ...]:
    """Extract top-K MDL-pruned verified lifted macros from solved warmup traces.

    Automatically aligns alpha-renamed domains onto `episodes[0][0].domain` structurally.
    """
    if not episodes or max_macros <= 0:
        return ()

    ref_problem = episodes[0][0]
    ref_domain = ref_problem.domain

    sig_freq: Counter[tuple[object, ...]] = Counter()
    sig_rep: dict[tuple[object, ...], MacroDefinition] = {}
    sig_k_sum: Counter[tuple[object, ...]] = Counter()

    for prob, trace in episodes:
        # Structurally align `prob.domain` onto `ref_domain` when alpha-renamed per seed
        work_trace = trace
        if prob.domain != ref_domain:
            iso = find_domain_isomorphism(prob.domain, ref_domain)
            if iso is None:
                continue
            _, _, amap, cmap = iso
            work_trace = _remap_trace_steps(trace, amap, cmap)

        seen_in_trace: set[tuple[object, ...]] = set()
        steps = work_trace.steps
        n = len(steps)
        for k in (2, 3):
            for i in range(0, n - k + 1):
                sl = steps[i : i + k]
                if any(st.kind is not StepKind.ACTION for st in sl):
                    continue
                m = compose_lifted_macro(
                    sl,
                    ref_domain,
                    prob,
                    macro_name="A_cand",
                    all_distinct_params=True,
                )
                if m is None:
                    continue
                if len(m.schema.params) > max_arity:
                    continue
                if require_aliasing_safe and not is_macro_aliasing_safe(m, ref_domain):
                    continue
                sig = _canonical_macro_signature(m)
                if sig not in sig_rep:
                    sig_rep[sig] = m
                if sig not in seen_in_trace:
                    seen_in_trace.add(sig)
                    sig_freq[sig] += 1
                    sig_k_sum[sig] += k

    scored: list[tuple[float, MacroDefinition]] = []
    for sig, freq in sig_freq.items():
        if freq < min_frequency:
            continue
        rep = sig_rep[sig]
        g_cnt = _estimate_macro_groundings(rep, ref_problem, ref_domain)
        if g_cnt <= 0 or g_cnt > max_groundings:
            continue
        k_avg = sig_k_sum[sig] / float(freq)
        score = float(freq) * (k_avg - 1.0) / math.log2(2.0 + float(g_cnt))
        scored.append((score, rep))

    scored.sort(key=lambda item: (-item[0], len(item[1].schema.params), item[1].schema.cost))

    existing_names = {a.name for a in ref_domain.actions}
    selected: list[MacroDefinition] = []
    idx = 0
    for _, rep in scored[:max_macros]:
        m_name = f"A_macro_{idx}"
        while m_name in existing_names:
            idx += 1
            m_name = f"A_macro_{idx}"
        existing_names.add(m_name)
        idx += 1
        named_schema = ActionSchema(
            name=m_name,
            params=rep.schema.params,
            preconditions=rep.schema.preconditions,
            effects=rep.schema.effects,
            cost=rep.schema.cost,
        )
        selected.append(
            MacroDefinition(
                schema=named_schema,
                constituent_steps=rep.constituent_steps,
                all_distinct_params=rep.all_distinct_params,
            )
        )
    return tuple(selected)


def augment_problem_with_macros(
    problem: Problem,
    macros: Sequence[MacroDefinition],
) -> tuple[Problem, dict[str, MacroDefinition]]:
    """Return `(augmented_problem, macro_registry)` appending `macros` to `problem.domain`."""
    if not macros:
        return problem, {}
    registry = {m.schema.name: m for m in macros}
    aug_domain = Domain(
        name=problem.domain.name,
        types=problem.domain.types,
        predicates=problem.domain.predicates,
        actions=(*problem.domain.actions, *(m.schema for m in macros)),
        oracles=problem.domain.oracles,
        constants=problem.domain.constants,
    )
    aug_problem = Problem(
        name=problem.name,
        domain=aug_domain,
        objects=problem.objects,
        init_values=problem.init_values,
        goal=problem.goal,
        default_truth=problem.default_truth,
        tier=problem.tier,
        metadata=problem.metadata,
    )
    return aug_problem, registry


def filter_aliased_macro_groundings(
    gp: GroundProblem,
    macro_registry: dict[str, MacroDefinition],
) -> GroundProblem:
    """Drop any ground macro action with repeated arguments when `all_distinct_params=True`."""
    if not macro_registry:
        return gp
    kept: list[GroundAction] = []
    for act in gp.actions:
        m = macro_registry.get(act.schema_name)
        if m is not None and m.all_distinct_params and len(set(act.args)) != len(act.args):
            continue
        kept.append(
            GroundAction(
                id=ActionId(len(kept)),
                schema_name=act.schema_name,
                args=act.args,
                arg_ids=act.arg_ids,
                preconditions=act.preconditions,
                effects=act.effects,
                cost=act.cost,
            )
        )
    return GroundProblem(
        problem=gp.problem,
        domain=gp.domain,
        objects=gp.objects,
        object_to_id=gp.object_to_id,
        atoms=gp.atoms,
        atom_to_id=gp.atom_to_id,
        actions=tuple(kept),
        action_to_id={(a.schema_name, a.args): a.id for a in kept},
        oracles=gp.oracles,
        oracle_to_id=gp.oracle_to_id,
        initial_state=gp.initial_state,
        goal=gp.goal,
    )


def expand_macro_trace(
    trace: ExecutionTrace,
    macro_registry: dict[str, MacroDefinition],
    original_problem: Problem,
) -> ExecutionTrace:
    """Expand every macro step in `trace` into exact constituent primitive `Action` steps."""
    gp = ground_problem(original_problem)
    curr_s: EpistemicState = gp.initial_state
    expanded_steps: list[TraceStep] = []
    total_cost = 0

    for step in trace.steps:
        if step.kind is StepKind.ACTION and step.schema_name in macro_registry:
            macro = macro_registry[step.schema_name]
            if macro.all_distinct_params and len(set(step.args)) != len(step.args):
                raise ValueError(
                    f"Macro {step.schema_name!r} violated all_distinct_params with args={step.args}."
                )
            vmap = {pm.name: arg for pm, arg in zip(macro.schema.params, step.args)}
            for prim_name, prim_arg_vars in macro.constituent_steps:
                prim_args = tuple(vmap[v] if v in vmap else v for v in prim_arg_vars)
                aid = gp.action_to_id.get((prim_name, prim_args))
                if aid is None:
                    raise ValueError(
                        f"Expanded primitive action {(prim_name, prim_args)} not found in ground problem."
                    )
                ga = gp.actions[aid]
                if not is_applicable(curr_s, ga):
                    raise ValueError(
                        f"Expanded primitive action {ga.schema_name}{ga.args} is not applicable!"
                    )
                next_s = transition(curr_s, ga)
                expanded_steps.append(
                    TraceStep(
                        step_index=len(expanded_steps),
                        kind=StepKind.ACTION,
                        schema_name=ga.schema_name,
                        args=ga.args,
                        cost=ga.cost,
                        observations=(),
                        state_before=curr_s,
                        state_after=next_s,
                    )
                )
                curr_s = next_s
                total_cost += ga.cost
        elif step.kind is StepKind.ACTION:
            aid = gp.action_to_id[(step.schema_name, step.args)]
            ga = gp.actions[aid]
            if not is_applicable(curr_s, ga):
                raise ValueError(f"Primitive action {ga.schema_name}{ga.args} is not applicable.")
            next_s = transition(curr_s, ga)
            expanded_steps.append(
                TraceStep(
                    step_index=len(expanded_steps),
                    kind=StepKind.ACTION,
                    schema_name=ga.schema_name,
                    args=ga.args,
                    cost=ga.cost,
                    observations=(),
                    state_before=curr_s,
                    state_after=next_s,
                )
            )
            curr_s = next_s
            total_cost += ga.cost
        else:
            # ORACLE step: preserve exact observations and updated epistemic values
            vals = list(curr_s.values)
            for atom, tv in step.observations:
                vals[gp.atom_to_id[atom]] = tv
            next_s = EpistemicState(tuple(vals))
            expanded_steps.append(
                TraceStep(
                    step_index=len(expanded_steps),
                    kind=StepKind.ORACLE,
                    schema_name=step.schema_name,
                    args=step.args,
                    cost=step.cost,
                    observations=step.observations,
                    state_before=curr_s,
                    state_after=next_s,
                )
            )
            curr_s = next_s
            total_cost += step.cost

    return ExecutionTrace(
        problem_name=original_problem.name,
        initial_state=gp.initial_state,
        steps=tuple(expanded_steps),
        final_state=curr_s,
        status=trace.status,
        total_cost=total_cost,
    )
