"""Milestone 5D: offline forensics on the stored result logs (CPU only, no new LLM calls).

Part A  LLM claim states. Every LLM episode that ended in UNSOLVABLE (M4 showdown, M5C markovian,
        M5C 28k, M5B spoiler English, M5C neutral English) is replayed in the kernel to its claim
        state s_t, together with the hidden world after the executed actions. The claim state is
        classified in that world by `verify_unsolvability(start_state=s_t)`:
          dead_end      no closed-loop run from s_t reaches the goal (post-trap recognition when
                        the instance was solvable),
          solvable      a run to the goal exists from s_t (premature surrender),
          inconclusive  the state cap was hit (kept apart; never counted as either).
        A standalone certificate is then extracted post hoc at s_t and checked independently.
        This separates what the model emitted (no certificate, by design of the protocol) from
        what the referee can certify about the state the model stopped in.

Part B  Instance-level certificates for the 40 Tier-2 unsolvable instances of the 184-instance
        M5A benchmark, extracted (1) at the initial state s0 and (2) at the sensing closure of
        s0 in the hidden world: every oracle that is applicable without any action is queried
        until nothing changes. A sensing-only prefix leaves the world unchanged, so a valid
        FactClosure / WeakInductiveSet certificate at either root proves the instance
        unsolvable (`certificate_covers_instance`). Default cap 200k states / 30 s, and a
        larger cap (2M states / 300 s) for roots the default cap misses.

Part C  FD-K0 on the 32-instance LLM slice, taken from the M5A episodes when the instances are
        identical (matched by problem fingerprint and hidden world).

Writes results/m5d_forensics.json and results/m5d_forensics.md.
Run:  python -m benchmarks.diag_m5d_forensics
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from benchmarks.eval_m5_scaled import build_benchmark, category_of
from formal_core.certificates import (
    CertificateBudget,
    KIND_FACT_CLOSURE,
    KIND_WEAK_INDUCTIVE,
    extract_unsolvability_certificate,
    problem_fingerprint,
    verify_certificate,
)
from formal_core.kernel import (
    StepKind,
    apply_world_action,
    applicable_oracles,
    ground_problem,
    query_oracle,
    transition,
)
from formal_core.verifier import verify_unsolvability
from neural_core.eval_m4_llm import build_alien_english_slice, build_alien_slice, build_test_slice

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CAP = CertificateBudget(max_states=200_000, max_time_sec=30.0)
BIG_CAP = CertificateBudget(max_states=2_000_000, max_time_sec=300.0)
DEADEND_MAX_STATES = 1_000_000

LLM_FILES = {
    "m4_llm_showdown.json": "M4 (opaque, chat history)",
    "m5c_markovian_35b.json": "M5C markovian",
    "m5c_maxtok28k_35b.json": "M5C max_tokens 28000",
    "m5b_alien_en_27b.json": "M5B spoiler English",
    "m5c_alien_neutral_27b.json": "M5C neutral English",
}
SPOILER_RENAMES = {
    "fast_cutover_trap": "fast_cutover",
    "install_legacy_trap": "install_legacy",
    "install_exp_trap": "install_exp",
    "hot_energize_trap": "hot_energize",
}


def _slices() -> dict[str, list[Any]]:
    return {"test_d3": build_test_slice(), "alien": build_alien_slice(), "alien_en": build_alien_english_slice()}


def replay(inst: Any, steps: list[dict[str, Any]], renames: dict[str, str] | None = None) -> tuple[Any, Any, Any]:
    """Re-execute a stored trace; return (ground problem, claim state, hidden world at the claim)."""
    gp = ground_problem(inst.problem)
    state, world = gp.initial_state, inst.hidden_world
    for st in steps:
        name, _, rest = st["op"].partition("(")
        name = (renames or {}).get(name, name)
        args = tuple(a for a in rest.rstrip(")").split(",") if a)
        if st["kind"] == StepKind.ACTION.value:
            act = gp.get_action(name, args)
            state, world = transition(state, act), apply_world_action(world, act)
        else:
            state = query_oracle(state, gp.get_oracle(name, args), world)
    return gp, state, world


def certify(gp: Any, root: Any, budget: CertificateBudget) -> dict[str, Any]:
    t0 = time.perf_counter()
    cert = extract_unsolvability_certificate(gp, root, mode="weak", budget=budget)
    emit_ms = (time.perf_counter() - t0) * 1000.0
    if cert is None:
        return {"kind": None, "valid": False, "size": None, "emit_ms": round(emit_ms, 1), "verify_ms": None}
    chk = verify_certificate(cert, gp, root_state=root)
    return {"kind": cert.kind, "valid": chk.valid, "size": cert.size(),
            "emit_ms": round(emit_ms, 1), "verify_ms": round(chk.elapsed_ms, 3)}


def dead_end_verdict(inst: Any, state: Any, world: Any) -> str:
    vr = verify_unsolvability(inst.problem, hidden_world=world, max_states=DEADEND_MAX_STATES, start_state=state)
    if vr.valid:
        return "dead_end"
    err = " ".join(vr.errors)
    if "disproved" in err or "trivially solvable" in err:
        return "solvable"
    return "inconclusive"


# ---------------------------------------------------------------------------
# Part A
# ---------------------------------------------------------------------------
def part_a(slices: dict[str, list[Any]]) -> list[dict[str, Any]]:
    out = []
    for fname, label in LLM_FILES.items():
        d = json.loads((RES / fname).read_text(encoding="utf-8"))
        renames = SPOILER_RENAMES if fname.startswith("m5b_") else None
        for e in d["episodes"]:
            if e.get("solver_kind") != "llm" or e.get("status") != "UNSOLVABLE":
                continue
            inst = slices[e["suite"]][e["index"]]
            gp, s_t, w_t = replay(inst, e["trace"], renames)
            n_act = sum(1 for st in e["trace"] if st["kind"] == StepKind.ACTION.value)
            sensing_only = n_act == 0
            verdict = dead_end_verdict(inst, s_t, w_t)
            cert = certify(gp, s_t, CAP)
            covers = bool(cert["valid"] and sensing_only and cert["kind"] in (KIND_FACT_CLOSURE, KIND_WEAK_INDUCTIVE))
            rec = {
                "file": fname, "run": label, "solver": e["solver"], "suite": e["suite"], "index": e["index"],
                "category": e["category"], "solvable": e["solvable"], "steps": len(e["trace"]),
                "action_steps": n_act, "sensing_only_prefix": sensing_only,
                "claim_state": verdict, "posthoc_certificate": cert, "covers_instance": covers,
            }
            if e["solvable"]:
                rec["false_claim_type"] = {"solvable": "premature_surrender", "dead_end": "post_trap",
                                           "inconclusive": "inconclusive"}[verdict]
            out.append(rec)
            print(f"[A] {fname} {e['solver'][:48]:48s} {e['suite']}#{e['index']:<3d} "
                  f"solvable={e['solvable']!s:5s} acts={n_act:<2d} -> {verdict:12s} cert={cert['kind']}", flush=True)
    return out


def summarize_a(recs: list[dict[str, Any]]) -> dict[str, Any]:
    by = defaultdict(Counter)
    for r in recs:
        k = f"{r['run']} | {r['solver']}"
        c = by[k]
        c["claims"] += 1
        if r["solvable"]:
            c["false_claims"] += 1
            c["false_" + r["false_claim_type"]] += 1
        else:
            c["true_claims"] += 1
            c["true_posthoc_cert_valid"] += r["posthoc_certificate"]["valid"]
            c["true_covers_instance"] += r["covers_instance"]
            c["true_claim_state_" + r["claim_state"]] += 1
        c["posthoc_cert_valid"] += r["posthoc_certificate"]["valid"]
    tot = Counter()
    for c in by.values():
        tot.update(c)
    return {"by_row": {k: dict(v) for k, v in by.items()}, "total": dict(tot)}


# ---------------------------------------------------------------------------
# Part B
# ---------------------------------------------------------------------------
def sensing_closure(gp: Any, world: Any) -> tuple[Any, int]:
    state = gp.initial_state
    n = 0
    changed = True
    while changed:
        changed = False
        for o in applicable_oracles(state, gp):
            new = query_oracle(state, o, world)
            if new != state:
                state, n, changed = new, n + 1, True
    return state, n


def part_b(bench: dict[str, list[Any]]) -> list[dict[str, Any]]:
    out = []
    for suite, insts in bench.items():
        for idx, inst in enumerate(insts):
            if category_of(inst) != "Tier2-Unsolvable":
                continue
            gp = ground_problem(inst.problem)
            rec: dict[str, Any] = {"suite": suite, "index": idx, "family": getattr(inst, "domain_family", None) or inst.family_id}
            rec["s0"] = certify(gp, gp.initial_state, CAP)
            if not rec["s0"]["valid"]:
                rec["s0_big"] = certify(gp, gp.initial_state, BIG_CAP)
            sc, n_q = sensing_closure(gp, inst.hidden_world)
            rec["sensing_closure_queries"] = n_q
            rec["sc"] = certify(gp, sc, CAP)
            if not rec["sc"]["valid"]:
                rec["sc_big"] = certify(gp, sc, BIG_CAP)
            rec["instance_certified_default_cap"] = rec["s0"]["valid"] or rec["sc"]["valid"]
            rec["instance_certified_big_cap"] = rec["instance_certified_default_cap"] or \
                rec.get("s0_big", {}).get("valid", False) or rec.get("sc_big", {}).get("valid", False)
            out.append(rec)
            print(f"[B] {suite}#{idx:<3d} {rec['family'][:28]:28s} s0={rec['s0']['kind']} "
                  f"s0_big={rec.get('s0_big', {}).get('kind')} sc(q={n_q})={rec['sc']['kind']} "
                  f"sc_big={rec.get('sc_big', {}).get('kind')}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Part C
# ---------------------------------------------------------------------------
def _key(inst: Any) -> tuple[str, tuple]:
    return problem_fingerprint(inst.problem), tuple(inst.hidden_world.values)


def part_c(slices: dict[str, list[Any]], bench: dict[str, list[Any]]) -> dict[str, Any]:
    m5a = json.loads((RES / "m5a_scaled_eval.json").read_text(encoding="utf-8"))
    eps = {(e["suite"], e["index"], e["solver"]): e for e in m5a["episodes"]
           if e["solver"].startswith("FD-K0")}
    mapping: dict[str, list[int | None]] = {}
    for suite in ("test_d3", "alien"):
        idx_of = {_key(inst): i for i, inst in enumerate(bench[suite])}
        mapping[suite] = [idx_of.get(_key(inst)) for inst in slices[suite]]
    rows = {}
    for solver in ("FD-K0 (LAMA-first)", "FD-K0 (GBFS-FF)"):
        c = Counter()
        for suite in ("test_d3", "alien"):
            for j, m_idx in enumerate(mapping[suite]):
                if m_idx is None:
                    c["unmatched"] += 1
                    continue
                e = eps[(suite, m_idx, solver)]
                inst = slices[suite][j]
                c["episodes"] += 1
                c["wall_ms_sum"] += e["wall_ms"]
                if inst.solvable:
                    c["solvable"] += 1
                    c["verified_solved"] += e["passed"]
                    c["false_claims"] += e["status"] == "UNSOLVABLE"
                    c[f"solved_{suite}"] += e["passed"]
                else:
                    c["unsolvable"] += 1
                    cert = e.get("certificate") or {}
                    c["claims_correct"] += e["status"] == "UNSOLVABLE"
                    c["certified_final_state"] += bool(cert.get("valid"))
                    c["certified_instance"] += bool(cert.get("valid") and cert.get("covers_instance"))
                c["claims"] += e["status"] == "UNSOLVABLE"
                if e["passed"] and inst.solvable and e.get("excess_oracles") is not None:
                    c["excess_sum"] += e["excess_oracles"]
                    c["excess_n"] += 1
        rows[solver] = dict(c)
    return {"mapping": mapping, "rows": rows}


def render_md(a: list[dict[str, Any]], sa: dict[str, Any], b: list[dict[str, Any]], c: dict[str, Any]) -> str:
    L = ["## Milestone 5D: offline forensics (LLM claim states, instance-level certificates, FD-K0 on the LLM slice)", ""]
    L += ["### A. LLM UNSOLVABLE claims replayed to the claim state", "",
          "| run / row | claims | false | premature surrender | post-trap | inconclusive | true | post-hoc cert (true) | covers instance (true) |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k, v in sa["by_row"].items():
        L.append(f"| {k} | {v.get('claims', 0)} | {v.get('false_claims', 0)} | {v.get('false_premature_surrender', 0)} | "
                 f"{v.get('false_post_trap', 0)} | {v.get('false_inconclusive', 0)} | {v.get('true_claims', 0)} | "
                 f"{v.get('true_posthoc_cert_valid', 0)} | {v.get('true_covers_instance', 0)} |")
    t = sa["total"]
    L.append(f"| **total** | {t.get('claims', 0)} | {t.get('false_claims', 0)} | {t.get('false_premature_surrender', 0)} | "
             f"{t.get('false_post_trap', 0)} | {t.get('false_inconclusive', 0)} | {t.get('true_claims', 0)} | "
             f"{t.get('true_posthoc_cert_valid', 0)} | {t.get('true_covers_instance', 0)} |")
    L += ["", "### B. Instance-level certificates for the 40 Tier-2 unsolvable instances", "",
          "| suite | n | s0 (200k) | s0 (2M) | sensing closure (200k) | sensing closure (2M) | certified (200k) | certified (2M) |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for suite in ("test_d3", "test_d4", "alien"):
        rs = [r for r in b if r["suite"] == suite]
        L.append(f"| {suite} | {len(rs)} | {sum(r['s0']['valid'] for r in rs)} | "
                 f"{sum(r['s0']['valid'] or r.get('s0_big', {}).get('valid', False) for r in rs)} | "
                 f"{sum(r['sc']['valid'] for r in rs)} | "
                 f"{sum(r['sc']['valid'] or r.get('sc_big', {}).get('valid', False) for r in rs)} | "
                 f"{sum(r['instance_certified_default_cap'] for r in rs)} | {sum(r['instance_certified_big_cap'] for r in rs)} |")
    L += ["", "### C. FD-K0 on the 32-instance LLM slice (from M5A episodes)", "", "```", json.dumps(c, indent=1), "```", ""]
    return "\n".join(L)


def main() -> int:
    t0 = time.time()
    slices = _slices()
    bench = build_benchmark()
    a = part_a(slices)
    sa = summarize_a(a)
    b = part_b(bench)
    c = part_c(slices, bench)
    payload = {"milestone": "M5D forensics", "wall_sec": round(time.time() - t0, 1),
               "caps": {"default": [CAP.max_states, CAP.max_time_sec], "big": [BIG_CAP.max_states, BIG_CAP.max_time_sec],
                        "dead_end_max_states": DEADEND_MAX_STATES},
               "llm_claims": a, "llm_claims_summary": sa, "instance_certificates": b, "fd_on_llm_slice": c}
    (RES / "m5d_forensics.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    (RES / "m5d_forensics.md").write_text(render_md(a, sa, b, c), encoding="utf-8")
    print("wrote results/m5d_forensics.json and .md", f"({payload['wall_sec']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
