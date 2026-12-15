"""Export the committed result JSON files into LaTeX tables and gnuplot CSV data.

Run from anywhere:  python paper/scripts/export_results.py
Reads   results/*.json (the committed artifacts; never modified)
Writes  paper/tables/*.tex       (booktabs tabular bodies, \\input by main.tex)
        paper/Figures/*.csv      (data for the gnuplot scripts in paper/Figures)

Every number printed in a table of the manuscript comes from this script, so the paper
stays in sync with the JSON files. Python standard library only.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
TAB = ROOT / "paper" / "tables"
FIG = ROOT / "paper" / "Figures"


def load(name: str) -> dict:
    with open(RES / name, encoding="utf-8") as fh:
        return json.load(fh)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("wrote", path.relative_to(ROOT))


def m(x: str) -> str:
    """Wrap a cell in math mode."""
    return "$" + x + "$"


def frac(d: dict) -> str:
    return m(f"{d['passed']}/{d['total']}")


def num(x, nd: int = 2) -> str:
    if x is None:
        return "--"
    return m(f"{x:,.{nd}f}".replace(",", "{,}"))


def thousands(x: float) -> str:
    s = f"{x:,.0f}"
    return m(s.replace(",", "{,}"))


def pm(text: str) -> tuple[float, float | None]:
    """Parse '91.67 ± 7.22' (or a plain number) from the M3 summaries."""
    parts = re.split(r"\s*(?:±|\+/-)\s*", text.strip())
    mean = float(parts[0])
    std = float(parts[1]) if len(parts) > 1 else None
    return mean, std


def fmt_pm(text: str, nd: int = 1) -> str:
    mean, std = pm(text)
    if std is None:
        return m(f"{mean:.{nd}f}")
    return m(f"{mean:.{nd}f} \\pm {std:.{nd}f}")


# ---------------------------------------------------------------------------
# RQ1: feature ablation and out-of-family transfer (M3A / M3B)
# ---------------------------------------------------------------------------
def export_ood() -> None:
    a = load("m3a_audit.json")
    b = load("m3b_lockin_macros.json")
    full = {(r["suite"], r["budget"]): r for r in a["summary_comparison"]
            if r["variant"].startswith("Full_L6") and r["solver"] == "Rollout+Fallback"}
    shallow = {(r["suite"], r["budget"]): r for r in a["summary_comparison"]
               if r["variant"].startswith("Shallow_L1") and r["solver"] == "Rollout+Fallback"}
    minf = {(r["suite"], r["budget"]): r for r in b["part1_minfeat_3seed"]["summary"]
            if r["solver"] == "Rollout+Fallback"}
    params = {
        "Shallow_L1": a["train_summaries"]["ablation_depth1"]["param_count"],
        "Full_L6": a["train_summaries"]["full_seed101"]["param_count"],
        "MinFeat_L6": a["train_summaries"]["ablation_min_feat"]["param_count"],
    }
    rows = [
        ("Shallow\\_L1", "1", params["Shallow_L1"], shallow),
        ("Full\\_L6", "3", params["Full_L6"], full),
        ("MinFeat\\_L6", "3", params["MinFeat_L6"], minf),
    ]
    lines = []
    for name, seeds, npar, src in rows:
        cells = [name, m(seeds), thousands(npar)]
        for suite in ("test_d3", "test_d4", "alien"):
            cells.append(fmt_pm(src[(suite, "n5000")]["tier2_solv_pct"]))
        cells.append(fmt_pm(src[("alien", "n5000")]["all_pct"]))
        cells.append(fmt_pm(src[("alien", "n5000")]["excess_oracles"], 2))
        lines.append(" & ".join(cells) + r" \\")
    write(TAB / "ood.tex", "\n".join(lines) + "\n")

    with open(FIG / "OodTransfer.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "test_d3_mean", "test_d3_std", "test_d4_mean", "test_d4_std",
                    "alien_mean", "alien_std"])
        for label, _, _, src in rows:
            vals = []
            for suite in ("test_d3", "test_d4", "alien"):
                mean, std = pm(src[(suite, "n5000")]["tier2_solv_pct"])
                vals += [f"{mean:.2f}", f"{(std or 0.0):.2f}"]
            w.writerow([label.replace("\\_", "_")] + vals)
    print("wrote paper/Figures/OodTransfer.csv")


# ---------------------------------------------------------------------------
# RQ2 / RQ3: 184-instance evaluation and certificates (M5A)
# ---------------------------------------------------------------------------
SCALED_ROWS = [
    ("FD-K0 (LAMA-first)", "t2s", "FD-K0 (LAMA-first) [2 s]"),
    ("FD-K0 (GBFS-FF)", "t2s", "FD-K0 (GBFS-FF) [2 s]"),
    ("EpistemicAStar(h_max)", "t2s", "$A^*$ ($h_{\\max}$) [2 s]"),
    ("EpistemicGBFS(h_add)", "t2s", "GBFS ($h_{\\mathrm{add}}$) [2 s]"),
    ("MinFeat_L6 Rollout+Fallback", "t2s", "MinFeat\\_L6 rollout [2 s]"),
    ("MinFeat_L6 Rollout+Fallback", "n5000", "MinFeat\\_L6 rollout [5k nodes]"),
    ("MinFeat_L6 AdaptiveSearch(cert_only)", "n5000", "MinFeat\\_L6 adaptive [5k nodes]"),
]


def export_scaled() -> None:
    d = load("m5a_scaled_eval.json")
    rows = {(r["suite"], r["solver"], r["budget"]): r for r in d["summary"]["rows"]}

    def cat(r: dict, key: str) -> str:
        c = r[key]
        if r.get("n_seeds", 1) > 1:
            return m(f"{c['passed'] / r['n_seeds']:.1f}/{c['total'] // r['n_seeds']}")
        return frac(c)

    # certified passes on Tier-2 unsolvable instances, from the episodes
    cert_final: dict[tuple[str, str], int] = {}
    cert_inst: dict[tuple[str, str], int] = {}
    for e in d["episodes"]:
        if e["category"] != "Tier2-Unsolvable" or e["status"] != "UNSOLVABLE":
            continue
        c = e.get("certificate") or {}
        k = (e["solver"], e["budget"])
        cert_final[k] = cert_final.get(k, 0) + bool(c.get("valid"))
        cert_inst[k] = cert_inst.get(k, 0) + bool(c.get("valid") and c.get("covers_instance"))

    lines = []
    for solver, budget, label in SCALED_ROWS:
        r = rows[("overall", solver, budget)]
        ns = r.get("n_seeds", 1)

        def per_seed(x: int) -> str:
            return m(f"{x / ns:.1f}") if (ns > 1 and x) else m(str(x))
        a = r["all"]
        if r.get("n_seeds", 1) > 1:
            allc = m(f"{a['seed_mean']:.1f} \\pm {a['seed_std']:.1f}")
        else:
            allc = m(f"{a['pct']:.1f}")
        false_claims = r["unsolv_claims_on_solvable"]
        if r.get("n_seeds", 1) > 1:
            false_claims = false_claims / r["n_seeds"]
        cells = [label, cat(r, "Tier1-Observable"), cat(r, "Tier2-Solvable"),
                 cat(r, "Tier2-Unsolvable"), per_seed(cert_final.get((solver, budget), 0)),
                 per_seed(cert_inst.get((solver, budget), 0)), allc, num(r["excess_oracles"]),
                 thousands(r["wall_ms_median"]), num(false_claims, 0 if false_claims == int(false_claims) else 1)]
        lines.append(" & ".join(cells) + r" \\")
        if label.startswith("FD-K0 (GBFS") or label.startswith("GBFS"):
            lines.append(r"\midrule")
    write(TAB / "scaled.tex", "\n".join(lines) + "\n")

    # per-suite breakdown (Tier-2 solvable passed and all instances passed)
    lines = []
    for solver, budget, label in SCALED_ROWS:
        cells = [label]
        for suite in ("test_d3", "test_d4", "alien"):
            r = rows[(suite, solver, budget)]
            a = r["all"]
            cells.append(cat(r, "Tier2-Solvable"))
            if r.get("n_seeds", 1) > 1:
                cells.append(m(f"{a['seed_mean']:.1f} \\pm {a['seed_std']:.1f}"))
            else:
                cells.append(m(f"{a['pct']:.1f}"))
        lines.append(" & ".join(cells) + r" \\")
        if label.startswith("FD-K0 (GBFS") or label.startswith("GBFS"):
            lines.append(r"\midrule")
    write(TAB / "scaled_suites.tex", "\n".join(lines) + "\n")

    # excess oracles per suite (figure data)
    with open(FIG / "ExcessOracles.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["suite", "fd_lama", "fd_gbfs", "minfeat_5k"])
        for suite, lab in (("test_d3", "TEST d=3"), ("test_d4", "TEST d=4"), ("alien", "ALIEN"),
                           ("overall", "all")):
            w.writerow([lab,
                        f"{rows[(suite, 'FD-K0 (LAMA-first)', 't2s')]['excess_oracles']:.3f}",
                        f"{rows[(suite, 'FD-K0 (GBFS-FF)', 't2s')]['excess_oracles']:.3f}",
                        f"{rows[(suite, 'MinFeat_L6 Rollout+Fallback', 'n5000')]['excess_oracles']:.3f}"])
    print("wrote paper/Figures/ExcessOracles.csv")

    c = d["summary"]["certificates"]
    inst_by_kind: dict[str, int] = {}
    for e in d["episodes"]:
        ce = e.get("certificate") or {}
        if e.get("unsolvable_claim") and ce.get("valid") and ce.get("covers_instance"):
            inst_by_kind[ce["kind"]] = inst_by_kind.get(ce["kind"], 0) + 1
    lines = []
    for kind, label, unit in (("FactClosure", "FactClosure", "literals"),
                              ("WeakInductiveSet", "WeakInductiveSet", "states")):
        k = c["by_kind"][kind]
        lines.append(" & ".join([
            label, m(str(k["count"])), m(str(inst_by_kind.get(kind, 0))),
            thousands(k["size_mean"]), thousands(k["size_max"]), unit,
            num(k["verify_ms_median"]), num(k["verify_ms_mean"]), num(k["verify_ms_max"]),
            thousands(k["json_bytes_mean"])]) + r" \\")
    write(TAB / "certs.tex", "\n".join(lines) + "\n")

    facts = {
        "claims": c["unsolvable_claims"],
        "claims_on_unsolvable": c["claims_on_unsolvable_instances"],
        "valid": c["certificates_valid"],
        "pct": round(c["certified_pct"], 1),
        "median_ms": c["verify_ms_median"],
        "covers": c["covers_instance"],
        "sensing_only_claims": sum(1 for e in d["episodes"]
                                   if e.get("unsolvable_claim") and e.get("action_steps") == 0),
        "valid_on_solvable": sum(1 for e in d["episodes"] if e.get("unsolvable_claim") and e["solvable"]
                                 and (e.get("certificate") or {}).get("valid")),
    }
    write(TAB / "certs_facts.json", json.dumps(facts, indent=1) + "\n")


# ---------------------------------------------------------------------------
# RQ4: LLM showdown (M4), overall 32 episodes per solver
# ---------------------------------------------------------------------------
def llm_label(solver: str) -> str:
    mm = re.match(r"LLM-(\w+) \[([^,\]]+), reasoning=(\w+)", solver)
    if not mm:
        return solver.replace("_", "\\_").replace("(", " (")
    proto, model, reasoning = mm.groups()
    proto = "menu" if proto == "ShieldedMenu" else "free"
    mode = "no thinking" if reasoning == "none" else "thinking"
    return f"\\texttt{{{model}}}, {proto}, {mode}"


def export_llm() -> None:
    d = load("m4_llm_showdown.json")
    f = load("m5d_forensics.json")
    rows = d["tables"]["overall"]
    # LLM rows by model size, then no thinking before thinking, then free before menu
    size = {"qwen3.5:4b": 0, "qwen3.8:27b": 1, "qwen4:35b-a3b": 2}

    def llm_key(r: dict) -> tuple:
        mm = re.match(r"LLM-(\w+) \[([^,\]]+), reasoning=(\w+)", r["solver"])
        proto, model, reasoning = mm.groups()
        return (size.get(model, 9), reasoning != "none", proto == "ShieldedMenu")
    order = ([r for r in rows if r["kind"] != "llm"]
             + sorted((r for r in rows if r["kind"] == "llm"), key=llm_key))
    # M5D: per LLM row, false claims split by the claim state, and post-hoc certificates on true claims
    split: dict[str, dict[str, int]] = {}
    for c in f["llm_claims"]:
        if c["file"] != "m4_llm_showdown.json":
            continue
        s = split.setdefault(c["solver"], {"surrender": 0, "trap": 0, "inconclusive": 0, "posthoc": 0})
        if c["solvable"]:
            s[{"premature_surrender": "surrender", "post_trap": "trap"}.get(c["false_claim_type"], "inconclusive")] += 1
        else:
            s["posthoc"] += bool(c["posthoc_certificate"]["valid"])
    lines = []
    for solver, label in (("FD-K0 (LAMA-first)", "FD-K0 (LAMA-first)"), ("FD-K0 (GBFS-FF)", "FD-K0 (GBFS-FF)")):
        r = f["fd_on_llm_slice"]["rows"][solver]
        lines.append(" & ".join([
            label, m(f"{r.get('verified_solved', 0)}/{r['solvable']}"),
            m(f"{r.get('claims_correct', 0)}/{r.get('claims', 0)}"),
            m(f"{r.get('certified_final_state', 0)}/{r['unsolvable']}"),
            num(100.0 * r.get("false_claims", 0) / r["solvable"], 1), m("0"), m(str(r.get("false_claims", 0))), "--",
            num(r["wall_ms_sum"] / r["episodes"] / 1000.0, 1)]) + r" \\")
    seen_llm = False
    for r in order:
        if r["kind"] == "llm" and not seen_llm:
            lines.append(r"\midrule")
            seen_llm = True
        name = r["solver"]
        if r["kind"] != "llm":
            name = (name.replace("EpistemicAStar(h_max)", "$A^*$ ($h_{\\max}$)")
                        .replace("EpistemicGBFS(h_add)", "GBFS ($h_{\\mathrm{add}}$)")
                        .replace("MinFeat_L6 Rollout+Fallback", "MinFeat\\_L6 rollout")
                        .replace("MinFeat_L6 AdaptiveSearch(tau=0.50,cert_only)", "MinFeat\\_L6 adaptive"))
        else:
            name = llm_label(name)
        claims = m(f"{r['unsolvable_claims_correct']}/{r['unsolvable_claims']}")
        tok = thousands(r["avg_tokens_per_ep"]) if r["avg_tokens_per_ep"] else "--"
        n_unsolv = r["certified_unsolvable"].split("/")[1]
        if r["kind"] == "llm":
            s = split.get(r["solver"], {"surrender": 0, "trap": 0, "inconclusive": 0, "posthoc": 0})
            cert = m(f"{s['posthoc']}/{n_unsolv}") + r"$^{\dagger}$"
            sur = m(str(s["surrender"])) + (m(f"+{s['inconclusive']}") + "?" if s["inconclusive"] else "")
            trap = m(str(s["trap"]))
        else:
            n_false = round(r["false_unsolvable_rate_pct"] * 24 / 100)
            cert, sur, trap = m(r["certified_unsolvable"]), m("0"), m(str(n_false))
        cells = [name, m(r["verified_solvable"]), claims, cert,
                 num(r["false_unsolvable_rate_pct"], 1), sur, trap, tok, num(r["avg_wall_sec"], 1)]
        lines.append(" & ".join(cells) + r" \\")
    write(TAB / "llm.tex", "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# RQ5: English ablation (M5B/M5C) and completion budget (M5C)
# ---------------------------------------------------------------------------
def export_english() -> None:
    d = load("m5b_alien_english_ablation.json")
    conds = ("obfuscated", "english", "spoiler_english")
    R = d["rows"]
    # M5D: referee (post-hoc) certificates on the correct claims, as in Table llm; the model emits none
    f = load("m5d_forensics.json")
    run_of = {"obfuscated": ("M4 (opaque, chat history)", "alien"),
              "english": ("M5C neutral English", "alien_en"),
              "spoiler_english": ("M5B spoiler English", "alien_en")}
    posthoc = {k: sum(1 for c in f["llm_claims"]
                      if c["run"] == run and c["suite"] == suite and not c["solvable"]
                      and c["solver"] == "LLM-FreeAction [qwen3.8:27b, reasoning=default]"
                      and c["posthoc_certificate"]["valid"])
               for k, (run, suite) in run_of.items()}
    spec = [
        ("verified solved (of 12)", lambda k: m(R[k]["verified_solvable"].split("/")[0])),
        ("UNSOLVABLE claims, correct/made", lambda k: m(f"{R[k]['unsolvable_claims_correct']}/{R[k]['unsolvable_claims']}")),
        ("false-unsolvable rate [\\%]", lambda k: num(R[k]["false_unsolvable_rate_pct"], 1)),
        ("certified UNSOLVABLE$^{\\dagger}$ (of 4)", lambda k: m(str(posthoc[k]))),
        ("excess oracle calls", lambda k: num(R[k]["excess_oracles"])),
        ("LLM calls per episode", lambda k: num(R[k]["avg_llm_calls_per_ep"])),
        ("tokens per episode", lambda k: thousands(R[k]["avg_tokens_per_ep"])),
        ("wall time per episode [s]", lambda k: thousands(R[k]["avg_wall_sec"])),
    ]
    lines = [" & ".join([lab] + [f(k) for k in conds]) + r" \\" for lab, f in spec]
    write(TAB / "english.tex", "\n".join(lines) + "\n")
    p = {x["a"] + "|" + x["b"]: x["mcnemar_exact_p"] for x in d["paired_all"]}
    write(TAB / "english_facts.json", json.dumps(p, indent=1) + "\n")


def export_budget() -> None:
    d = load("m5c_markovian_test.json")
    conds = ("chat", "markovian", "chat_28k")
    R, T, C = d["rows"], d["tokens"], d["call_budget"]
    spec = [
        ("completion cap [tokens]", lambda k: thousands(C[k]["max_tokens"])),
        ("verified solved (of 12)", lambda k: m(R[k]["verified_solvable"].split("/")[0])),
        ("UNSOLVABLE claims, correct/made", lambda k: m(f"{R[k]['unsolvable_claims_correct']}/{R[k]['unsolvable_claims']}")),
        ("false-unsolvable rate [\\%]", lambda k: num(R[k]["false_unsolvable_rate_pct"], 1)),
        ("LLM calls per episode", lambda k: num(R[k]["avg_llm_calls_per_ep"], 2)),
        ("prompt tokens per call", lambda k: thousands(T[k]["prompt_tokens_per_call"])),
        ("completion tokens per call", lambda k: thousands(T[k]["completion_tokens_per_call"])),
        ("calls stopped at the cap", lambda k: m(f"{C[k]['length_calls_at_max_tokens']}/{C[k]['calls_logged']}")),
        ("episodes with a capped call", lambda k: m(f"{T[k]['length_stop_episodes']}/16")),
        ("largest prompt + completion", lambda k: thousands(C[k]["total_max"])),
        ("smallest headroom to $32{,}768$", lambda k: thousands(C[k]["min_headroom"])),
        ("calls that filled the context", lambda k: m(str(C[k]["calls_at_context_window"]))),
        ("tokens per episode", lambda k: thousands(R[k]["avg_tokens_per_ep"])),
        ("wall time per episode [s]", lambda k: thousands(R[k]["avg_wall_sec"])),
    ]
    lines = [" & ".join([lab] + [f(k) for k in conds]) + r" \\" for lab, f in spec]
    write(TAB / "budget.tex", "\n".join(lines) + "\n")

    runs = {"chat16k": ("m4_llm_showdown.json", None),
            "markov16k": ("m5c_markovian_35b.json", None),
            "chat28k": ("m5c_maxtok28k_35b.json", None)}
    for tag, (fname, _) in runs.items():
        dd = load(fname)
        comp = []
        for ep in dd["episodes"]:
            if ep["suite"] != "test_d3":
                continue
            if "ShieldedMenu" not in ep["solver"] or "35b" not in ep["solver"]:
                continue
            for call in ep.get("llm_log") or []:
                u = call.get("usage") or {}
                if "completion_tokens" in u:
                    comp.append(u["completion_tokens"])
        comp.sort()
        n = len(comp)
        with open(FIG / f"Completion-{tag}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["fraction", "completion_tokens"])
            for i, c in enumerate(comp):
                w.writerow([f"{(i + 1) / n:.4f}", c])
        print(f"wrote paper/Figures/Completion-{tag}.csv ({n} calls)")


# ---------------------------------------------------------------------------
# Section 7: verified macros (M3B part 3)
# ---------------------------------------------------------------------------
def export_macros() -> None:
    ev = load("m3b_lockin_macros.json")["part3_verified_macros"]["evaluations"]
    lines = []
    for suite, lab in (("test_d3", "TEST $d=3$"), ("test_d4", "TEST $d=4$"), ("alien", "ALIEN")):
        for solver, slab in (("EpistemicGBFS(h_add)", "GBFS ($h_{\\mathrm{add}}$)"),
                             ("MinFeat_L6(Rollout)", "MinFeat\\_L6 rollout")):
            cells = [lab, slab]
            for cond in ("without_macros_n5000", "with_macros_n5000"):
                r = next(x for x in ev[suite][cond]["rows"]
                         if x["category"] == "ALL" and x["solver"] == solver)
                cells += [m(f"{r['passed']}/{r['total']}"), num(r["avg_search_steps"]),
                          thousands(r["avg_time_ms"])]
            lines.append(" & ".join(cells) + r" \\")
    write(TAB / "macros.tex", "\n".join(lines) + "\n")


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    export_ood()
    export_scaled()
    export_llm()
    export_english()
    export_budget()
    export_macros()


if __name__ == "__main__":
    main()
