"""Milestone 4: Obfuscated Epistemic LLM Showdown.

Head-to-head on the fixed balanced 16 + 16 slice (TEST d=3 seed=42, ALIEN seed=700):
  * Classical: EpistemicAStar(h_max), EpistemicGBFS(h_add)
  * MinFeat_L6 (1.1M params, seed=42): Rollout+Fallback, AdaptiveSearch(tau=0.50, cert_only)
  * Per local LLM: LLM-FreeAction and LLM-ShieldedMenu (closed loop inside formal_core.kernel)

Every trace is independently checked with `formal_core.verifier.verify_closed_loop_trace`.

Usage:
    python -m neural_core.eval_m4_llm                         # auto-detect up to 2 local models
    python -m neural_core.eval_m4_llm --model qwen3:8b --model llama3.2:3b
    python -m neural_core.eval_m4_llm --base-url https://api.example.com/v1 --model X --api-key-env MY_KEY
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from formal_core.alien_domains import ALIEN_DOMAIN_NAMES, generate_alien_suite
from formal_core.certificates import (
    KIND_FACT_CLOSURE,
    KIND_WEAK_INDUCTIVE,
    CertificateBudget,
    extract_unsolvability_certificate,
    verify_certificate,
)
from formal_core.generator import BenchmarkGenerator, Split
from formal_core.solvers import (
    BasePlanner,
    ContingentClosedLoopRunner,
    EpistemicAStar,
    EpistemicGBFS,
    SolverBudget,
    SolverStatus,
    attach_unsolvability_certificate,
)
from formal_core.kernel import StepKind, apply_world_action, ground_problem, query_oracle, transition
from formal_core.verifier import verify_closed_loop_trace, verify_unsolvability
from neural_core.llm_baseline import (
    DEFAULT_BASE_URL,
    ERR_PARSE,
    ERR_SYMBOL,
    ERR_UNKNOWN_PRE,
    ERR_VIOLATED_PRE,
    HISTORY_CHAT,
    HISTORY_MODES,
    MAX_TOKENS_FIELDS,
    PROTOCOL_FREE,
    PROTOCOL_MENU,
    ST_SOLVED,
    ST_TRANSPORT,
    ST_UNSOLVABLE,
    ChatClient,
    LLMConfig,
    LLMTransportError,
    OpenAICompatClient,
    compact_trace,
    detect_context_window,
    list_models,
    run_llm_episode,
)

CATEGORIES = ("Tier1", "Tier2-Solvable", "Tier2-Unsolvable")
MINFEAT_CKPT = "checkpoints/m3a_ablation_min_feat.pt"


# ============================================================================
# Fixed benchmark slices
# ============================================================================
def _category(inst: Any) -> str:
    if inst.tier == 1:
        return "Tier1"
    return "Tier2-Solvable" if inst.solvable else "Tier2-Unsolvable"


def _family(inst: Any) -> str:
    return getattr(inst, "domain_family", None) or inst.family_id


def build_test_slice(full: bool = False) -> list[Any]:
    """TEST d=3 seed=42 (26). Slice: 4 T1, 8 T2S (4 CONTINGENCY_GATE + 4 COUPLED_PAIR), 4 T2U."""
    insts = BenchmarkGenerator().generate_dataset(
        seed=42, split=Split.TEST, num_tier1=10, num_tier2_solvable=10, num_tier2_unsolvable=6, difficulty=3
    )
    if full:
        return list(insts)
    t1 = [i for i in insts if i.tier == 1][:4]
    t2s: list[Any] = []
    for fam in ("ARCH_CONTINGENCY_GATE", "ARCH_COUPLED_PAIR"):
        t2s.extend([i for i in insts if i.tier == 2 and i.solvable and i.family_id.endswith(fam)][:4])
    t2u = [i for i in insts if i.tier == 2 and not i.solvable][:4]
    return [*t1, *t2s, *t2u]


def build_alien_slice(full: bool = False, obfuscate: bool = True) -> list[Any]:
    """ALIEN seed=700 (32). Slice per domain: 1 T1, 2 T2S, 1 T2U.

    `obfuscate=False` (M5B ablation) gives the same instances with their English names."""
    insts = generate_alien_suite(seed=700, obfuscate=obfuscate)
    if full:
        return list(insts)
    out: list[Any] = []
    for cat, k in (("Tier1", 1), ("Tier2-Solvable", 2), ("Tier2-Unsolvable", 1)):
        for dom in ALIEN_DOMAIN_NAMES:
            out.extend([i for i in insts if i.domain_family == dom and _category(i) == cat][:k])
    return out


def build_alien_english_slice(full: bool = False) -> list[Any]:
    """The ALIEN slice with `obfuscate=False` (identical instances, English names)."""
    return build_alien_slice(full, obfuscate=False)


SUITE_BUILDERS = {
    "test_d3": build_test_slice,
    "alien": build_alien_slice,
    "alien_en": build_alien_english_slice,
}
SUITE_SEEDS = {"test_d3": 42, "alien": 700, "alien_en": 700}


# ============================================================================
# Verification + per-episode record
# ============================================================================
_UNSOLV_CACHE: dict[int, tuple[bool, list[str]]] = {}


def _unsolvability_verdict(inst: Any) -> tuple[bool, list[str]]:
    """`verify_unsolvability` depends only on (problem, hidden_world): memoize it per instance.

    Disproving a FALSE unsolvable claim can take tens of seconds of exhaustive search, and the
    same instance is claimed UNSOLVABLE by many rows (protocols x models)."""
    key = id(inst)
    if key not in _UNSOLV_CACHE:
        vr = verify_unsolvability(inst.problem, hidden_world=inst.hidden_world)
        _UNSOLV_CACHE[key] = (vr.valid, list(vr.errors)[:3])
    return _UNSOLV_CACHE[key]


def _verify(inst: Any, trace: Any) -> dict[str, Any]:
    """Independent verification of a closed-loop trace (strictly via formal_core.verifier).

    Step legality / HiddenWorld soundness / SOLVED claims: `verify_closed_loop_trace`.
    UNSOLVABLE claims: identical to `verify_closed_loop_trace`'s own unsolvability branch
    (`verify_unsolvability` from the initial state), but cached per instance.
    """
    claimed_unsolv = trace.status == ST_UNSOLVABLE
    probe = replace(trace, status="CLAIM_UNDER_REVIEW") if claimed_unsolv else trace
    vr = verify_closed_loop_trace(inst.problem, probe, hidden_world=inst.hidden_world)
    prefix_ok = "PRECONDITION_COMPLIANCE" in vr.checks_passed and (
        not vr.errors or all("non-certified status" in e for e in vr.errors)
    )
    errors = list(vr.errors)[:3]
    if claimed_unsolv:
        u_ok, u_err = _unsolvability_verdict(inst)
        valid = prefix_ok and u_ok
        errors = [] if valid else (u_err or errors)
    else:
        valid = vr.valid
    claimed = trace.status in (ST_SOLVED, ST_UNSOLVABLE)
    # Sound := every executed step verified legal & world-consistent AND no false terminal claim.
    sound = prefix_ok and (valid or not claimed)
    return {"valid": valid, "prefix_ok": prefix_ok, "sound": sound, "errors": errors}


CERT_BUDGET = CertificateBudget(max_states=200_000, max_time_sec=30.0)


def _certificate_record(gp: Any, cert: Any, final_state: Any, only_oracles: bool, emit_ms: float | None) -> dict[str, Any]:
    """Check a standalone certificate with zero search and summarize it for the report."""
    if cert is None:
        return {"kind": None, "size": None, "valid": False, "verify_ms": None, "emit_ms": emit_ms, "covers_instance": False}
    chk = verify_certificate(cert, gp, root_state=final_state)
    return {
        "kind": cert.kind,
        "size": cert.size(),
        "valid": chk.valid,
        "verify_ms": round(chk.elapsed_ms, 3),
        "emit_ms": None if emit_ms is None else round(emit_ms, 3),
        # FactClosure / WeakInductiveSet after an oracle-only prefix also prove the instance itself
        "covers_instance": chk.valid and only_oracles and cert.kind in (KIND_FACT_CLOSURE, KIND_WEAK_INDUCTIVE),
    }


def replay_final_state(inst: Any, steps: list[dict[str, Any]]) -> tuple[Any, Any]:
    """Re-execute a `compact_trace` step list in the kernel; return (ground problem, final state)."""
    gp = ground_problem(inst.problem)
    state, world = gp.initial_state, inst.hidden_world
    for st in steps:
        name, _, rest = st["op"].partition("(")
        args = tuple(a for a in rest.rstrip(")").split(",") if a)
        if st["kind"] == StepKind.ACTION.value:
            act = gp.get_action(name, args)
            state, world = transition(state, act), apply_world_action(world, act)
        else:
            state = query_oracle(state, gp.get_oracle(name, args), world)
    return gp, state


def certify_planner_episode(inst: Any, rec: dict[str, Any]) -> dict[str, Any]:
    """Post-hoc standalone certificate for a recorded planner UNSOLVABLE claim (replays its trace)."""
    gp, final = replay_final_state(inst, rec["trace"])
    t0 = time.perf_counter()
    cert = extract_unsolvability_certificate(gp, final, mode="weak", budget=CERT_BUDGET)
    if cert is None:
        cert = extract_unsolvability_certificate(gp, final, mode="contingent", budget=CERT_BUDGET)
    emit_ms = (time.perf_counter() - t0) * 1000.0
    only_oracles = all(st["kind"] == StepKind.ORACLE.value for st in rec["trace"])
    return _certificate_record(gp, cert, final, only_oracles, emit_ms)


def ensure_certificates(payload: dict[str, Any]) -> int:
    """Attach a standalone certificate to every planner UNSOLVABLE episode lacking one. Returns # added."""
    todo = [
        e for e in payload["episodes"]
        if e["solver_kind"] != "llm" and e["status"] == SolverStatus.UNSOLVABLE.value and "certificate" not in e
    ]
    if not todo:
        return 0
    full = bool(payload.get("config", {}).get("full"))
    slices: dict[str, list[Any]] = {}
    for e in todo:
        if e["suite"] not in slices:
            slices[e["suite"]] = SUITE_BUILDERS[e["suite"]](full)
        e["certificate"] = certify_planner_episode(slices[e["suite"]][e["index"]], e)
        e["standalone_certified"] = bool(e["self_certified"] and e["certificate"]["valid"])
    return len(todo)


def _base_record(suite: str, idx: int, inst: Any, solver: str, kind: str) -> dict[str, Any]:
    return {
        "suite": suite,
        "index": idx,
        "category": _category(inst),
        "family": _family(inst),  # results-only bookkeeping, never shown to any solver
        "solvable": inst.solvable,
        "min_oracles": inst.min_oracles,
        "solver": solver,
        "solver_kind": kind,
    }


def run_planner_episode(
    suite: str, idx: int, inst: Any, solver: BasePlanner, budget: SolverBudget, seed: int, kind: str
) -> dict[str, Any]:
    res = ContingentClosedLoopRunner().run(inst.problem, inst.hidden_world, solver, budget=budget, seed=seed)
    cert_rec = None
    if res.status is SolverStatus.UNSOLVABLE:
        gp = ground_problem(inst.problem)
        res = attach_unsolvability_certificate(gp, res, CERT_BUDGET)
        only_oracles = all(st.kind is StepKind.ORACLE for st in res.trace.steps)
        cert_rec = _certificate_record(gp, res.certificate, res.trace.final_state, only_oracles, res.certificate_emit_ms)
    expected = SolverStatus.SOLVED if inst.solvable else SolverStatus.UNSOLVABLE
    v = _verify(inst, res.trace)  # budget/timeout traces: executed prefix is still verified
    ok = res.status is expected and v["valid"]
    rec = _base_record(suite, idx, inst, solver.name, kind)
    rec.update(
        status=res.status.value,
        passed=ok,
        unsolvable_claim=res.status is SolverStatus.UNSOLVABLE,
        claim_correct=res.status is SolverStatus.UNSOLVABLE and not inst.solvable,
        self_certified=res.status is SolverStatus.UNSOLVABLE and v["valid"],
        standalone_certified=bool(res.status is SolverStatus.UNSOLVABLE and v["valid"] and cert_rec and cert_rec["valid"]),
        **({"certificate": cert_rec} if cert_rec is not None else {}),
        verify=v,
        total_cost=res.total_cost,
        oracle_steps=res.oracle_steps,
        steps=len(res.trace.steps),
        errors={ERR_PARSE: 0, ERR_SYMBOL: 0, ERR_UNKNOWN_PRE: 0, ERR_VIOLATED_PRE: 0},
        blocked_illegal=0,
        tokens={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0},
        llm_calls=0,
        nodes_expanded=res.nodes_expanded,
        wall_sec=round(res.elapsed_sec, 4),
        trace=compact_trace(res.trace),
    )
    return rec


def llm_row_label(
    protocol: str, model: str, reasoning_effort: str | None = None, history_mode: str = HISTORY_CHAT
) -> str:
    """Row label; the default chat history mode keeps the M4 labels (and checkpoint keys) unchanged."""
    hist = "" if history_mode == HISTORY_CHAT else f", history={history_mode}"
    return f"{protocol} [{model}, reasoning={reasoning_effort or 'default'}{hist}]"


def run_llm_row_episode(
    suite: str, idx: int, inst: Any, client: ChatClient, protocol: str, cfg: LLMConfig, model: str
) -> dict[str, Any]:
    ep = run_llm_episode(inst.problem, inst.hidden_world, client, protocol, cfg, solvable=inst.solvable, model_name=model)
    v = _verify(inst, ep.trace)
    if inst.solvable:
        ok = ep.status == ST_SOLVED and v["valid"]
    else:
        ok = ep.status == ST_UNSOLVABLE  # heuristic claim; NOT a certificate (see self_certified)
    rec = _base_record(suite, idx, inst, llm_row_label(protocol, model, cfg.reasoning_effort, cfg.history_mode), "llm")
    rec.update(
        protocol=protocol,
        model=model,
        history_mode=cfg.history_mode,
        status=ep.status,
        passed=ok,
        unsolvable_claim=ep.unsolvable_claim,
        claim_correct=ep.true_unsolvable_claims == 1,
        self_certified=False,  # an LLM never emits a symbolic unsolvability certificate
        standalone_certified=False,
        verifier_confirms_claim=bool(ep.unsolvable_claim and v["valid"]),
        verify=v,
        total_cost=ep.total_cost,
        oracle_steps=ep.oracle_steps,
        steps=len(ep.trace.steps),
        errors=dict(ep.errors),
        blocked_illegal=ep.blocked_illegal,
        retries=ep.retries,
        tokens=dict(ep.tokens),
        llm_calls=ep.llm_calls,
        true_unsolvable_claims=ep.true_unsolvable_claims,
        false_unsolvable_claims=ep.false_unsolvable_claims,
        transport_error=ep.transport_error,
        warnings=list(ep.warnings),
        context_warning_calls=ep.context_warning_calls,
        wall_sec=round(ep.elapsed_sec, 4),
        trace=compact_trace(ep.trace),
        llm_log=ep.log,
    )
    return rec


# ============================================================================
# Aggregation & Markdown
# ============================================================================
def _standalone(r: dict[str, Any]) -> bool:
    if "standalone_certified" in r:
        return bool(r["standalone_certified"])
    return bool(r["self_certified"] and r.get("certificate", {}).get("valid"))


def summarize(records: list[dict[str, Any]], solver_order: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for solver in solver_order:
        recs = [r for r in records if r["solver"] == solver]
        if not recs:
            continue
        n = len(recs)
        by_cat = {c: [r for r in recs if r["category"] == c] for c in CATEGORIES}
        solv = [r for r in recs if r["solvable"]]
        passed_solv = [r for r in solv if r["passed"]]
        t2s_ok = [r for r in by_cat["Tier2-Solvable"] if r["passed"] and r["min_oracles"] is not None]
        unsolv = by_cat["Tier2-Unsolvable"]
        truly_unsolv = [r for r in recs if not r["solvable"]]
        claims = [r for r in recs if r["unsolvable_claim"]]
        true_claims = sum(1 for r in claims if not r["solvable"])
        precision = 100.0 * true_claims / len(claims) if claims else None
        recall = 100.0 * true_claims / len(truly_unsolv) if truly_unsolv else None
        if precision is None or recall is None:
            f1 = None
        else:
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "solver": solver,
                "kind": recs[0]["solver_kind"],
                "episodes": n,
                "tier1": f"{sum(r['passed'] for r in by_cat['Tier1'])}/{len(by_cat['Tier1'])}",
                "tier2_solvable": f"{sum(r['passed'] for r in by_cat['Tier2-Solvable'])}/{len(by_cat['Tier2-Solvable'])}",
                "tier2_unsolv_claim_correct": f"{sum(r['claim_correct'] for r in unsolv)}/{len(unsolv)}",
                "tier2_unsolv_self_certified": f"{sum(r['self_certified'] for r in unsolv)}/{len(unsolv)}",
                # (a) solvable tasks reaching a verifier-accepted SOLVED trace
                "verified_solvable": f"{len(passed_solv)}/{len(solv)}",
                # (b) unsolvable tasks with a solver-produced, exactly re-certified proof (never an LLM guess)
                # that also carries a standalone certificate accepted by `verify_certificate` (zero search)
                "certified_unsolvable": f"{sum(_standalone(r) for r in truly_unsolv)}/{len(truly_unsolv)}",
                "search_certified_unsolvable": f"{sum(r['self_certified'] for r in truly_unsolv)}/{len(truly_unsolv)}",
                "certificate_kinds": dict(
                    sorted(Counter(r["certificate"]["kind"] for r in recs if r.get("certificate") and r["certificate"]["valid"]).items())
                ),
                # (c) UNSOLVABLE declarations as a classifier, certified or not
                "unsolvable_claims": len(claims),
                "unsolvable_claims_correct": true_claims,
                "unsolv_claim_precision_pct": None if precision is None else round(precision, 1),
                "unsolv_claim_recall_pct": None if recall is None else round(recall, 1),
                "unsolv_claim_f1_pct": None if f1 is None else round(f1, 1),
                # executed steps legal and HiddenWorld-consistent (says nothing about terminal claims)
                "legal_trace_pct": round(100.0 * sum(r["verify"]["prefix_ok"] for r in recs) / n, 1),
                "blocked_illegal_per_ep": round(sum(r["blocked_illegal"] for r in recs) / n, 2),
                "unknown_precond_per_ep": round(sum(r["errors"][ERR_UNKNOWN_PRE] for r in recs) / n, 2),
                "parse_errors_per_ep": round(sum(r["errors"][ERR_PARSE] for r in recs) / n, 2),
                "unknown_symbol_per_ep": round(sum(r["errors"][ERR_SYMBOL] for r in recs) / n, 2),
                "violated_precond_per_ep": round(sum(r["errors"][ERR_VIOLATED_PRE] for r in recs) / n, 2),
                "false_unsolvable_rate_pct": (
                    round(100.0 * sum(r["unsolvable_claim"] for r in solv) / len(solv), 1) if solv else None
                ),
                "excess_oracles": (
                    round(statistics.mean(r["oracle_steps"] - r["min_oracles"] for r in t2s_ok), 2) if t2s_ok else None
                ),
                "avg_cost": round(statistics.mean(r["total_cost"] for r in passed_solv), 2) if passed_solv else None,
                "avg_tokens_per_ep": round(statistics.mean(r["tokens"]["total_tokens"] for r in recs), 1),
                "avg_reasoning_tokens_per_ep": round(statistics.mean(r["tokens"]["reasoning_tokens"] for r in recs), 1),
                "avg_llm_calls_per_ep": round(statistics.mean(r["llm_calls"] for r in recs), 2),
                "context_warning_eps": sum(1 for r in recs if r.get("warnings")),
                "avg_wall_sec": round(statistics.mean(r["wall_sec"] for r in recs), 3),
                "statuses": {s: sum(1 for r in recs if r["status"] == s) for s in sorted({r["status"] for r in recs})},
            }
        )
    return rows


def _f(v: Any, fmt: str = "{:.2f}") -> str:
    return "-" if v is None else fmt.format(v)


def format_markdown(title: str, rows: list[dict[str, Any]]) -> str:
    n_solv = max((int(r["verified_solvable"].split("/")[1]) for r in rows), default="?")
    n_unsolv = max((int(r["certified_unsolvable"].split("/")[1]) for r in rows), default="?")
    lines = [
        f"### {title}",
        "",
        f"| Solver | Tier1 | Tier2-Solvable | Verified Solvable (x/{n_solv}) "
        f"| Certified Unsolvable (x/{n_unsolv}, standalone search-free proof) "
        "| Unsolv Claims (correct/made) | Unsolv Claim Precision | Unsolv Claim F1 | False-Unsolvable Rate "
        "| Legal Trace % | Blocked Illegal / Ep | UNKNOWN-Precond Violations / Ep "
        "| Excess Oracles | Avg Cost | Avg Tokens / Ep | Avg Wall (s) |",
        "| --- |" + " ---: |" * 15,
    ]
    for r in rows:
        tok = "-" if r["kind"] != "llm" else f"{r['avg_tokens_per_ep']:.0f}"
        pct = "{:.1f}%"
        lines.append(
            f"| {r['solver']} | {r['tier1']} | {r['tier2_solvable']} | {r['verified_solvable']} "
            f"| {r['certified_unsolvable']} | {r['unsolvable_claims_correct']}/{r['unsolvable_claims']} "
            f"| {_f(r['unsolv_claim_precision_pct'], pct)} | {_f(r['unsolv_claim_f1_pct'], pct)} "
            f"| {_f(r['false_unsolvable_rate_pct'], pct)} | {r['legal_trace_pct']:.1f} "
            f"| {r['blocked_illegal_per_ep']:.2f} | {r['unknown_precond_per_ep']:.2f} "
            f"| {_f(r['excess_oracles'])} | {_f(r['avg_cost'])} | {tok} | {r['avg_wall_sec']:.2f} |"
        )
    return "\n".join(lines)


def format_llm_error_markdown(title: str, rows: list[dict[str, Any]]) -> str:
    llm = [r for r in rows if r["kind"] == "llm"]
    if not llm:
        return ""
    lines = [
        f"### {title}: LLM referee error breakdown (per episode)",
        "",
        "| Solver | Parse | Unknown Symbol | UNKNOWN-Precond | Violated Precond | LLM Calls / Ep | Reasoning Tok / Ep "
        "| Ctx-Warn Eps | Statuses |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in llm:
        st = ", ".join(f"{k}={v}" for k, v in r["statuses"].items())
        lines.append(
            f"| {r['solver']} | {r['parse_errors_per_ep']:.2f} | {r['unknown_symbol_per_ep']:.2f} "
            f"| {r['unknown_precond_per_ep']:.2f} | {r['violated_precond_per_ep']:.2f} "
            f"| {r['avg_llm_calls_per_ep']:.2f} | {r['avg_reasoning_tokens_per_ep']:.0f} "
            f"| {r['context_warning_eps']} | {st} |"
        )
    return "\n".join(lines)


LEGEND = """Legend:
- *Verified Solvable*: solvable tasks (Tier1 + Tier2-Solvable) ending in a SOLVED trace accepted by
  `verify_closed_loop_trace` (every step legal under three-valued semantics, goal KNOWN-true in the HiddenWorld).
- *Certified Unsolvable*: truly unsolvable tasks where the solver's UNSOLVABLE claim (i) is re-certified by
  `verify_unsolvability` and (ii) carries a standalone certificate (`formal_core.certificates`: FactClosure,
  WeakInductiveSet or ContingentInductiveSet) for the solver's final state that `verify_certificate` accepts
  with zero search. An LLM UNSOLVABLE declaration is a heuristic guess, never a proof, so LLM rows are always
  0 here even when the guess happens to be right. Certificates of runs made before M5A were attached post hoc
  by replaying the recorded trace in the kernel (see the certificate summary).
- *Unsolv Claims (correct/made)*: every UNSOLVABLE declaration, certified or not; "correct" = the task is truly
  unsolvable. *Unsolv Claim Precision* = correct / made; *Unsolv Claim F1* = F1 of precision and recall
  (correct / truly unsolvable tasks). These score claims as a classifier and are **not** proofs.
- *False-Unsolvable Rate*: UNSOLVABLE declarations on solvable tasks (Tier1 + Tier2-Solvable).
- *Legal Trace %*: episodes whose every executed step passes `verify_closed_loop_trace` (precondition legality +
  HiddenWorld consistency). It does not score terminal claims; see the four columns above for those.
- *Blocked Illegal / Ep*: free-form steps refused by the kernel referee (unknown symbol/type/arity + precondition violations).
- *Excess Oracles*: oracle calls minus the instance's minimum, over passed Tier2-Solvable episodes.
- *Ctx-Warn Eps*: LLM episodes with a possible silent truncation: prompt_tokens >= 90% of the server
  context window, prompt+completion filling it, or finish_reason == "length".
- *Avg Cost*: mean total cost over passed solvable episodes."""


# ============================================================================
# Driver
# ============================================================================
def _build_neural_solvers(device_str: str, tau: float) -> tuple[list[BasePlanner], dict[str, Any]]:
    from neural_core.eval_m3b import _warmup_model  # lazy: torch only when needed
    from neural_core.search import AdaptiveNeuralPolicySearch, NeuralPolicyRollout
    from neural_core.train import load_checkpoint, resolve_device

    dev = resolve_device(device_str)
    model, meta = load_checkpoint(MINFEAT_CKPT, device=dev)
    _warmup_model(model, generate_alien_suite(seed=700)[0].problem, dev)
    solvers: list[BasePlanner] = [
        NeuralPolicyRollout(model=model, device=dev, name="MinFeat_L6 Rollout+Fallback"),
        AdaptiveNeuralPolicySearch(
            model=model,
            device=dev,
            tau_unsolv=tau,
            probe_max_nodes=400,
            probe_max_time_sec=0.15,
            probe_heuristic="max",
            certify_unsolvable_only=True,
            name=f"MinFeat_L6 AdaptiveSearch(tau={tau:.2f},cert_only)",
        ),
    ]
    return solvers, {
        "device": str(dev),
        "device_name": _device_name(dev),
        "checkpoint": MINFEAT_CKPT,
        "param_count": meta.get("param_count"),
    }


def _device_name(dev: Any) -> str:
    """Human-readable accelerator name for the report (e.g. the exact GPU model, not just "cuda")."""
    if getattr(dev, "type", str(dev)).startswith("cuda"):
        import torch  # lazy: only reached when the neural rows actually run

        return torch.cuda.get_device_name(dev)
    return f"CPU ({platform.processor() or platform.machine()})"


SUITE_LABELS = {"test_d3": "TEST d=3", "alien": "ALIEN", "alien_en": "ALIEN English (obfuscate=False)"}


def _header_lines(payload: dict[str, Any]) -> list[str]:
    cfg = payload["config"]
    llm_models = sorted({e["model"] for e in payload["episodes"] if e.get("solver_kind") == "llm"})
    lines = [
        "## Milestone 4: Obfuscated Epistemic LLM Showdown",
        "",
        f"- Slice: {'FULL (26 TEST + 32 ALIEN)' if cfg['full'] else 'balanced 16 + 16'}; planners budget "
        f"n{cfg['planner_nodes']}/{cfg['planner_time']:.0f}s; LLM closed loop max_steps={cfg['max_steps']}, "
        f"retries/step={cfg['max_retries']}, max_time={cfg['max_time']:.0f}s, temperature=0.0, "
        f"json_mode={cfg['json_mode']}, reasoning_effort={cfg['reasoning_effort'] or 'model default'}, "
        f"max_tokens={cfg['max_tokens'] or 'server default'}"
        + (f" ({cfg['max_tokens_field']})" if cfg["max_tokens"] else "")
        + " (settings of the last run; rows merged from earlier runs keep their own, see each row's label)",
        "- Context window (truncation telemetry): "
        + (", ".join(f"{m}={c['tokens']} [{c['source']}]" for m, c in payload["context_windows"].items()) or "n/a"),
        f"- LLM endpoint: {payload['llm']['base_url']}; LLM rows in this report: {', '.join(llm_models) or 'none'}",
    ]
    nm = payload.get("neural")
    if nm:
        where = nm.get("device_name") or "unrecorded device"
        lines.append(
            f"- MinFeat_L6 reference rows: device `{nm['device']}` = **{where}**; checkpoint "
            f"`{nm['checkpoint']}` ({nm.get('param_count') or '?'} params). Wall times of neural/classical rows "
            "come from that machine; LLM rows are timed on whatever machine serves the endpoint."
        )
    return lines + [""]


def render_report(payload: dict[str, Any], solver_order: list[str]) -> tuple[dict[str, Any], str]:
    """Per-suite tables, plus an Overall table (all suites pooled) when more than one suite ran."""
    records = payload["episodes"]
    suites = list(payload["slices"])
    tables: dict[str, Any] = {}
    md_parts = _header_lines(payload)
    groups = [(s, f"{SUITE_LABELS.get(s, s)} ({len(payload['slices'][s])})") for s in suites]
    if len(suites) > 1:
        n_all = sum(len(payload["slices"][s]) for s in suites)
        groups.append(("overall", f"Overall: {' + '.join(SUITE_LABELS.get(s, s) for s in suites)} ({n_all})"))
    for key, label in groups:
        recs = records if key == "overall" else [r for r in records if r["suite"] == key]
        rows = summarize(recs, solver_order)
        tables[key] = rows
        md_parts += [format_markdown(label, rows), ""]
        err_md = format_llm_error_markdown(label, rows)
        if err_md:
            md_parts += [err_md, ""]
    cert_md = format_certificate_markdown(records)
    if cert_md:
        md_parts += [cert_md, ""]
    md_parts.append(LEGEND)
    return tables, "\n".join(md_parts)


def format_certificate_markdown(records: list[dict[str, Any]]) -> str:
    """Per-solver stats of the standalone certificates attached to planner UNSOLVABLE claims."""
    by_solver: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        if r.get("certificate"):
            by_solver.setdefault(r["solver"], []).append(r["certificate"])
    if not by_solver:
        return ""
    lines = [
        "### Standalone unsolvability certificates (all suites; planner UNSOLVABLE claims)",
        "",
        "| Solver | Claims | Valid certs | FactClosure | WeakInductiveSet | ContingentInductiveSet "
        "| Cover instance | Avg size | Avg verify (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for solver, certs in by_solver.items():
        ok = [c for c in certs if c["valid"]]
        kinds = Counter(c["kind"] for c in ok)
        lines.append(
            f"| {solver} | {len(certs)} | {len(ok)} | {kinds.get(KIND_FACT_CLOSURE, 0)} "
            f"| {kinds.get(KIND_WEAK_INDUCTIVE, 0)} | {kinds.get('ContingentInductiveSet', 0)} "
            f"| {sum(c['covers_instance'] for c in ok)} "
            f"| {_f(statistics.mean(c['size'] for c in ok) if ok else None, '{:.1f}')} "
            f"| {_f(statistics.mean(c['verify_ms'] for c in ok) if ok else None)} |"
        )
    return "\n".join(lines)


def _solver_order_of(payload: dict[str, Any]) -> list[str]:
    order: list[str] = []
    for rows in payload.get("tables", {}).values():
        for r in rows:
            if r["solver"] not in order:
                order.append(r["solver"])
    for e in payload["episodes"]:
        if e["solver"] not in order:
            order.append(e["solver"])
    return order


def rerender(json_path: str, md_path: str | None = None) -> int:
    """Rebuild tables + Markdown of an existing results JSON with the current metric code (no solver runs)."""
    path = Path(json_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    added = ensure_certificates(payload)
    if added:
        print(f"[M4] Attached standalone certificates to {added} planner UNSOLVABLE episodes (trace replay)", flush=True)
    payload["tables"], payload["markdown"] = render_report(payload, _solver_order_of(payload))
    path.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    out_md = Path(md_path) if md_path else path.with_suffix(".md")
    out_md.write_text(payload["markdown"] + "\n", encoding="utf-8")
    print(payload["markdown"])
    print(f"\n[M4] Re-rendered -> {path} and {out_md}")
    return 0


EXIT_TRANSPORT = 3


def _positive_int(v: str) -> int:
    n = int(v)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def _shard_spec(v: str) -> tuple[int, int]:
    """'K/N' -> (K, N) with 0 <= K < N."""
    try:
        k, n = (int(x) for x in v.split("/"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected K/N, e.g. 0/2") from exc
    if n <= 0 or not 0 <= k < n:
        raise argparse.ArgumentTypeError("need 0 <= K < N")
    return k, n


def _resolve_context_window(spec: str, base_url: str, model: str, cfg: LLMConfig) -> tuple[int | None, str]:
    """-> (context_window, provenance). 'auto' warms the model up (1 token) then reads /api/ps."""
    spec = str(spec).strip().lower()
    if spec == "off":
        return None, "off"
    if spec != "auto":
        return _positive_int(spec), "cli"
    warm = OpenAICompatClient(LLMConfig(**{**cfg.__dict__, "model": model, "max_tokens": 1, "http_retries": 0}))
    try:
        warm.complete([{"role": "user", "content": "ok"}], timeout=cfg.request_timeout)
    except LLMTransportError:
        pass
    ctx = detect_context_window(base_url, model)
    return (ctx, "ollama /api/ps") if ctx else (FALLBACK_CONTEXT_WINDOW, "fallback (not detected)")


FALLBACK_CONTEXT_WINDOW = 4096


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="neural_core.eval_m4_llm", description=__doc__.split("\n")[0])
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--model", action="append", default=None, help="Model id (repeatable). Default: auto-detect up to 2.")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the bearer key (fallback 'ollama').")
    p.add_argument("--max-steps", type=int, default=60)
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--max-time", type=float, default=60.0, help="Per-instance wall-clock limit (s) for LLM episodes.")
    p.add_argument(
        "--max-tokens",
        type=_positive_int,
        default=None,
        help="Completion-token budget per call (default: server default). Reasoning models need room for "
        "hidden thinking: e.g. 8192+ with a large --context-window.",
    )
    p.add_argument(
        "--history-mode",
        choices=HISTORY_MODES,
        default=HISTORY_CHAT,
        help="Per-decision prompt: chat = M4 prompt (last 16 steps, verbose); markovian = compact one-line-per-step "
        "full history + state once + menu + current-step feedback. Non-chat modes are tagged in the row label.",
    )
    p.add_argument(
        "--max-tokens-field",
        choices=MAX_TOKENS_FIELDS,
        default="max_tokens",
        help='Request field for --max-tokens. OpenAI reasoning models require "max_completion_tokens".',
    )
    p.add_argument(
        "--context-window",
        default="auto",
        help='Server context window for truncation warnings: an integer, "auto" (warm up the model and read '
        'Ollama /api/ps context_length; fallback 4096) or "off".',
    )
    p.add_argument("--request-timeout", type=float, default=300.0)
    p.add_argument(
        "--reasoning-effort",
        default=None,
        help='Forwarded as reasoning_effort (e.g. "none" disables thinking on Ollama/Qwen). Default: not sent.',
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help="Per-episode JSONL checkpoint (default: <output-json>.partial.jsonl). Removed after a complete run.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse episodes already in the checkpoint (same suite/index/solver) instead of re-running them.",
    )
    p.add_argument(
        "--shard",
        type=_shard_spec,
        default=None,
        metavar="K/N",
        help="Run only instances whose suite index i satisfies i %% N == K (indices are those of the unsharded "
        "slice, so shard checkpoints/exports stay key-compatible for a later --resume merge).",
    )
    p.add_argument(
        "--keep-transport-errors",
        action="store_true",
        help="Record LLM episodes that hit a transport error. Default: stop the run (exit code 3) so a dropped "
        "connection never masquerades as model failures; rerun with --resume.",
    )
    p.add_argument("--json-mode", action="store_true", default=False, help="Send response_format=json_object.")
    p.add_argument("--protocols", default=f"{PROTOCOL_FREE},{PROTOCOL_MENU}")
    p.add_argument("--full", action="store_true", help="Run all 26 TEST + 32 ALIEN instead of the 16 + 16 slice.")
    p.add_argument(
        "--suites",
        default="test_d3,alien",
        help="Comma list of test_d3, alien, alien_en (M5B: the ALIEN slice with English names, obfuscate=False).",
    )
    p.add_argument("--limit", type=int, default=None, help="Debug: cap instances per suite.")
    p.add_argument("--categories", default=",".join(CATEGORIES), help="Subset of Tier1,Tier2-Solvable,Tier2-Unsolvable.")
    p.add_argument("--skip-classical", action="store_true")
    p.add_argument("--skip-neural", action="store_true")
    p.add_argument("--skip-llm", action="store_true")
    p.add_argument("--planner-nodes", type=int, default=5_000)
    p.add_argument("--planner-time", type=float, default=10.0)
    p.add_argument("--tau", type=float, default=0.50)
    p.add_argument("--device", default="auto")
    p.add_argument("--output-json", default="results/m4_llm_showdown.json")
    p.add_argument("--output-md", default=None, help="Default: <output-json stem>.md")
    p.add_argument(
        "--rerender",
        default=None,
        metavar="JSON",
        help="Only rebuild the tables + Markdown of an existing results JSON with the current metrics; run nothing.",
    )
    p.add_argument(
        "--merge-with",
        default=None,
        help="Prior results JSON: reuse its episodes for solvers not run now (e.g. planners) in the tables.",
    )
    return p.parse_args(argv)


def pick_default_models(available: list[str], k: int = 2) -> list[str]:
    """Pick up to k models: the largest-looking reasoning/instruct model + the smallest one."""
    import re

    chat = [m for m in available if not re.search(r"embed|bge|nomic|minilm|rerank|whisper|clip|vision-only", m, re.I)]
    if not chat:
        return []

    def size_b(m: str) -> float:
        mm = re.search(r"(\d+(?:\.\d+)?)\s*b\b", m.lower().replace(":", " ").replace("-", " "))
        return float(mm.group(1)) if mm else 7.0

    ranked = sorted(chat, key=lambda m: (-size_b(m), m))
    picks = [ranked[0]]
    if len(ranked) > 1 and k > 1:
        smallest = sorted(chat, key=lambda m: (size_b(m), m))[0]
        picks.append(smallest if smallest != ranked[0] else ranked[1])
    return picks[:k]


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:  # Windows consoles default to cp1252; never let printing kill a long run.
        sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    if args.rerender:
        return rerender(args.rerender, args.output_md)
    t_start = time.perf_counter()
    suites_all = {k: (SUITE_LABELS[k], b) for k, b in SUITE_BUILDERS.items()}
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    cats = {c.strip() for c in args.categories.split(",") if c.strip()}
    data: dict[str, list[Any]] = {}
    for s in suites:
        insts = [i for i in suites_all[s][1](args.full) if _category(i) in cats]
        data[s] = insts[: args.limit] if args.limit else insts
    seeds = SUITE_SEEDS

    # ---- LLM discovery -------------------------------------------------------
    cfg_base = LLMConfig(
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        max_steps=args.max_steps,
        max_retries_per_step=args.max_retries,
        max_time=args.max_time,
        max_tokens=args.max_tokens,
        max_tokens_field=args.max_tokens_field,
        json_mode=args.json_mode,
        reasoning_effort=args.reasoning_effort,
        request_timeout=args.request_timeout,
        history_mode=args.history_mode,
    )
    available: list[str] = []
    models: list[str] = []
    if not args.skip_llm:
        available = list_models(args.base_url, api_key=cfg_base.api_key())
        models = args.model or pick_default_models(available)
        print(f"[M4] LLM endpoint {args.base_url}: available={available or 'NONE'} -> evaluating {models or 'no LLM'}", flush=True)
    ctx_windows: dict[str, tuple[int | None, str]] = {}
    for model in models:
        ctx_windows[model] = _resolve_context_window(args.context_window, args.base_url, model, cfg_base)
        print(f"[M4] {model}: context_window={ctx_windows[model][0]} ({ctx_windows[model][1]})", flush=True)
    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]

    # ---- Solvers -------------------------------------------------------------
    planner_budget = SolverBudget(max_nodes=args.planner_nodes, max_time_sec=args.planner_time)
    planners: list[tuple[BasePlanner, str]] = []
    if not args.skip_classical:
        planners += [(EpistemicAStar(heuristic_mode="max"), "classical"), (EpistemicGBFS(heuristic_mode="add"), "classical")]
        planners[0][0].name = "EpistemicAStar(h_max)"
        planners[1][0].name = "EpistemicGBFS(h_add)"
    neural_meta: dict[str, Any] | None = None
    if not args.skip_neural:
        n_solvers, neural_meta = _build_neural_solvers(args.device, args.tau)
        planners += [(s, "neural") for s in n_solvers]

    records: list[dict[str, Any]] = []
    solver_order: list[str] = [s.name for s, _ in planners]
    ckpt = Path(args.checkpoint) if args.checkpoint else Path(args.output_json).with_suffix(".partial.jsonl")
    done_eps: dict[tuple[str, int, str], dict[str, Any]] = {}
    if args.resume and ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                done_eps[(e["suite"], e["index"], e["solver"])] = e
        print(f"[M4] Resume: {len(done_eps)} checkpointed episodes in {ckpt}", flush=True)
    elif ckpt.exists():
        ckpt.unlink()
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    def _checkpoint(rec: dict[str, Any]) -> None:
        with ckpt.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    for suite in suites:
        insts = data[suite]
        print(f"[M4] Suite {suite}: {len(insts)} instances", flush=True)
        for idx, inst in enumerate(insts):
            if args.shard and idx % args.shard[1] != args.shard[0]:
                continue
            for solver, kind in planners:
                prev = done_eps.get((suite, idx, solver.name))
                rec = prev or run_planner_episode(suite, idx, inst, solver, planner_budget, seeds[suite] + idx, kind)
                records.append(rec)
                if prev is None:
                    _checkpoint(rec)
            for model in models:
                cfg = LLMConfig(**{**cfg_base.__dict__, "model": model, "context_window": ctx_windows[model][0]})
                client = OpenAICompatClient(cfg)
                for proto in protocols:
                    prev = done_eps.get((suite, idx, llm_row_label(proto, model, cfg.reasoning_effort, cfg.history_mode)))
                    if prev is not None:
                        records.append(prev)
                        continue
                    rec = run_llm_row_episode(suite, idx, inst, client, proto, cfg, model)
                    if rec["status"] == ST_TRANSPORT and not args.keep_transport_errors:
                        print(
                            f"[M4] ABORT: transport error on {suite} #{idx:02d} {rec['solver']}: {rec['transport_error']}\n"
                            f"[M4] {len(records)} episodes are checkpointed in {ckpt}; rerun with --resume.",
                            flush=True,
                        )
                        return EXIT_TRANSPORT
                    records.append(rec)
                    _checkpoint(rec)
                    print(
                        f"  [{suite} #{idx:02d} {rec['category']:<16}] {rec['solver']}: {rec['status']} "
                        f"passed={rec['passed']} blocked={rec['blocked_illegal']} tok={rec['tokens']['total_tokens']} "
                        f"t={rec['wall_sec']:.1f}s",
                        flush=True,
                    )
                    if rec["warnings"]:
                        print(f"    WARNING ({rec['context_warning_calls']} call(s)): {'; '.join(rec['warnings'])}", flush=True)
                    if rec["status"] == ST_TRANSPORT:
                        print(f"    transport error: {rec['transport_error']}", flush=True)
            done = [r for r in records if r["suite"] == suite and r["index"] == idx and r["solver_kind"] != "llm"]
            if done:
                print(
                    f"  [{suite} #{idx:02d} {_category(inst):<16}] planners: "
                    + ", ".join(f"{r['solver']}={r['status']}" for r in done),
                    flush=True,
                )
    for model in models:
        for proto in protocols:
            solver_order.append(llm_row_label(proto, model, args.reasoning_effort, args.history_mode))

    if args.merge_with:
        prior = json.loads(Path(args.merge_with).read_text(encoding="utf-8"))
        ran_now = set(solver_order)
        keep = [
            e for e in prior.get("episodes", [])
            if e["solver"] not in ran_now and e["suite"] in data and e["category"] in cats
        ]
        prior_order: list[str] = []
        for e in keep:
            if e["solver"] not in prior_order:
                prior_order.append(e["solver"])
        # Planner / neural rows first, then LLM rows (prior LLM rows before new ones).
        non_llm = [s for s in prior_order if not s.startswith("LLM-")] + [s for s in solver_order if not s.startswith("LLM-")]
        llm = [s for s in prior_order if s.startswith("LLM-")] + [s for s in solver_order if s.startswith("LLM-")]
        solver_order = non_llm + llm
        records = keep + records
        if neural_meta is None:
            neural_meta = prior.get("neural")
        print(f"[M4] Merged {len(keep)} prior episodes from {args.merge_with} ({', '.join(prior_order)})", flush=True)

    payload: dict[str, Any] = {
        "milestone": "M4",
        "wall_sec": round(time.perf_counter() - t_start, 2),
        "config": {k: v for k, v in vars(args).items()},
        "context_windows": {m: {"tokens": c[0], "source": c[1]} for m, c in ctx_windows.items()},
        "llm": {"base_url": args.base_url, "available_models": available, "evaluated_models": models, "protocols": protocols},
        "neural": neural_meta,
        "slices": {
            s: [{"index": i, "category": _category(x), "family": _family(x), "seed": x.seed} for i, x in enumerate(data[s])]
            for s in suites
        },
        "tables": {},
        "markdown": "",
        "episodes": records,
    }
    payload["tables"], markdown = render_report(payload, solver_order)
    payload["markdown"] = markdown
    print("\n" + markdown)

    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    md_path = Path(args.output_md) if args.output_md else out.with_suffix(".md")
    md_path.write_text(markdown + "\n", encoding="utf-8")
    print(f"\n[M4] Exported -> {out} and {md_path} ({payload['wall_sec']}s)")
    ckpt.unlink(missing_ok=True)  # the full export now supersedes the per-episode checkpoint
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
