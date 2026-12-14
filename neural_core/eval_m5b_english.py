"""Milestones 5B/5C: obfuscated vs. English ALIEN ablation for one LLM row.

Pairs the M4 episodes of an LLM row on the obfuscated ALIEN slice (suite `alien`) with
the episodes of the same row on the same 16 instances with English names (suite
`alien_en`, `generate_alien_suite(obfuscate=False)`), and renders a side-by-side table
plus a per-instance paired comparison with an exact McNemar test on solved/not-solved.

Since M5C the English names are neutral: the four action names that ended in `_trap`
(`fast_cutover`, `hot_energize`, `install_exp`, `install_legacy`) no longer say so.
`--spoiler-english` adds the archived M5B run, made while those suffixes were still in
the names, as a third column.

Usage:
    python -m neural_core.eval_m5b_english \\
        --obfuscated results/m4_llm_showdown.json --english results/m5c_alien_neutral_27b.json \\
        --spoiler-english results/m5b_alien_en_27b.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

from neural_core.eval_m4_llm import _f, summarize

DEFAULT_SOLVER = "LLM-FreeAction [qwen3.8:27b, reasoning=default]"
OBF, ENG, SPOILER = "obfuscated", "english", "spoiler_english"
SUITE_OF = {OBF: "alien", ENG: "alien_en", SPOILER: "alien_en"}
LABELS = {
    OBF: "Obfuscated (M4, `T*/P*/O*/A*/Q*`)",
    ENG: "Neutral English (`obfuscate=False`, M5C)",
    SPOILER: "Spoiler English (archived M5B, `*_trap` names)",
}
SHORT = {OBF: "obfuscated", ENG: "neutral English", SPOILER: "spoiler English"}


def _load(path: str, suite: str, solver: str) -> list[dict[str, Any]]:
    eps = json.loads(Path(path).read_text(encoding="utf-8"))["episodes"]
    return sorted((e for e in eps if e["suite"] == suite and e["solver"] == solver), key=lambda e: e["index"])


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def _cell(e: dict[str, Any]) -> dict[str, Any]:
    return {"status": e["status"], "passed": e["passed"], "tokens": e["tokens"]["total_tokens"],
            "wall_sec": e["wall_sec"], "oracle_steps": e["oracle_steps"]}


def _paired(pairs: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    solv = [p for p in pairs if p["category"] != "Tier2-Unsolvable"]
    only_a = sum(1 for p in solv if p[a]["passed"] and not p[b]["passed"])
    only_b = sum(1 for p in solv if p[b]["passed"] and not p[a]["passed"])
    return {
        "a": a, "b": b, "n": len(solv),
        "both": sum(1 for p in solv if p[a]["passed"] and p[b]["passed"]),
        f"only_{a}": only_a, f"only_{b}": only_b,
        "neither": sum(1 for p in solv if not p[a]["passed"] and not p[b]["passed"]),
        "mcnemar_exact_p": round(mcnemar_exact(only_a, only_b), 4),
    }


def compare(
    obf: list[dict[str, Any]], eng: list[dict[str, Any]], solver: str,
    spoiler: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    conds = {OBF: obf, ENG: eng}
    if spoiler is not None:
        conds[SPOILER] = spoiler
    ref = [e["index"] for e in obf]
    for name, eps in conds.items():
        if [e["index"] for e in eps] != ref:
            raise ValueError(f"the {name} run does not cover the same instance indices")
        for a, b in zip(obf, eps):
            if (a["category"], a["family"], a["solvable"], a["min_oracles"]) != (
                b["category"], b["family"], b["solvable"], b["min_oracles"]
            ):
                raise ValueError(f"instance #{a['index']} differs between the runs")
    rows = {name: summarize(eps, [solver])[0] for name, eps in conds.items()}
    pairs = []
    for i, base in enumerate(obf):
        rec = {"index": base["index"], "family": base["family"], "category": base["category"]}
        rec.update({name: _cell(eps[i]) for name, eps in conds.items()})
        pairs.append(rec)
    names = list(conds)
    return {
        "milestone": "M5C" if spoiler is not None else "M5B",
        "solver": solver,
        "conditions": names,
        "rows": rows,
        "pairs": pairs,
        "paired_solvable": _paired(pairs, ENG, OBF),
        "paired_all": [_paired(pairs, b, a) for a, b in combinations(names, 2)],
    }


def render(result: dict[str, Any], settings: str) -> str:
    rows = result["rows"]
    names = result["conditions"]
    pct = "{:.1f}%"
    metrics = [
        ("Tier1 (x/4)", lambda r: r["tier1"]),
        ("Tier2-Solvable (x/8)", lambda r: r["tier2_solvable"]),
        ("Verified Solvable (x/12)", lambda r: r["verified_solvable"]),
        ("Certified Unsolvable (x/4, standalone search-free proof)", lambda r: r["certified_unsolvable"]),
        ("Unsolv Claims (correct/made)", lambda r: f"{r['unsolvable_claims_correct']}/{r['unsolvable_claims']}"),
        ("Unsolv Claim Precision / F1", lambda r: f"{_f(r['unsolv_claim_precision_pct'], pct)} / {_f(r['unsolv_claim_f1_pct'], pct)}"),
        ("False-Unsolvable Rate", lambda r: _f(r["false_unsolvable_rate_pct"], pct)),
        ("Excess Oracles (passed Tier2-Solvable)", lambda r: _f(r["excess_oracles"])),
        ("Avg Cost (passed solvable)", lambda r: _f(r["avg_cost"])),
        ("Legal Trace %", lambda r: f"{r['legal_trace_pct']:.1f}"),
        ("Blocked Illegal / Ep", lambda r: f"{r['blocked_illegal_per_ep']:.2f}"),
        ("UNKNOWN-Precond Violations / Ep", lambda r: f"{r['unknown_precond_per_ep']:.2f}"),
        ("Parse Errors / Ep", lambda r: f"{r['parse_errors_per_ep']:.2f}"),
        ("LLM Calls / Ep", lambda r: f"{r['avg_llm_calls_per_ep']:.2f}"),
        ("Tokens / Ep", lambda r: f"{r['avg_tokens_per_ep']:.0f}"),
        ("Wall (s) / Ep", lambda r: f"{r['avg_wall_sec']:.1f}"),
        ("Ctx-Warn Eps", lambda r: str(r["context_warning_eps"])),
        ("Statuses", lambda r: ", ".join(f"{k}={v}" for k, v in r["statuses"].items())),
    ]
    lines = [
        "## Milestones 5B/5C: Obfuscated vs. English ALIEN (same 16 instances)",
        "",
        f"- Row: `{result['solver']}`. {settings}",
        "- Same frozen seed=700 ALIEN slice (4 Tier-1, 8 Tier-2 solvable, 4 Tier-2 unsolvable); the English instances are",
        "  the pre-alpha-renaming originals, and alpha-renaming them reproduces the obfuscated instances exactly",
        "  (`tests/test_alien_obfuscate.py`). Only the symbol names in the prompt differ.",
        "- Neutral English (M5C): no symbol contains `trap` or `decoy`; the four former `*_trap` actions are now",
        "  `fast_cutover`, `hot_energize`, `install_exp`, `install_legacy` (the obfuscated suite stays bit-identical).",
    ]
    if SPOILER in names:
        lines.append(
            "- Spoiler English is the archived M5B run made while those four action names still ended in `_trap`."
        )
    lines += [
        "",
        "| Metric | " + " | ".join(LABELS[n] for n in names) + " |",
        "| --- | " + " | ".join("---:" for _ in names) + " |",
    ]
    for label, fn in metrics:
        lines.append(f"| {label} | " + " | ".join(fn(rows[n]) for n in names) + " |")
    lines.append("")
    for ps in result["paired_all"]:
        a, b = ps["a"], ps["b"]
        lines.append(
            f"- Paired over the {ps['n']} solvable instances, {SHORT[a]} vs. {SHORT[b]}: both solved {ps['both']}, "
            f"{SHORT[a]} only {ps[f'only_{a}']}, {SHORT[b]} only {ps[f'only_{b}']}, neither {ps['neither']}; "
            f"exact McNemar p = {ps['mcnemar_exact_p']:.4f}."
        )
    lines += [
        "",
        "### Per-instance outcomes",
        "",
        "| # | Family | Category | " + " | ".join(SHORT[n][0].upper() + SHORT[n][1:] for n in names)
        + " | Tokens (" + " / ".join(SHORT[n] for n in names) + ") | Wall s (" + " / ".join(SHORT[n] for n in names) + ") |",
        "| ---: | --- | --- | " + " | ".join("---" for _ in names) + " | ---: | ---: |",
    ]

    def cell(c: dict[str, Any]) -> str:
        return f"{c['status']}{' ✓' if c['passed'] else ''}"

    for p in result["pairs"]:
        lines.append(
            f"| {p['index']} | {p['family']} | {p['category']} | " + " | ".join(cell(p[n]) for n in names)
            + " | " + " / ".join(str(p[n]["tokens"]) for n in names)
            + " | " + " / ".join(f"{p[n]['wall_sec']:.0f}" for n in names) + " |"
        )
    lines += [
        "",
        "✓ = passed: a verifier-accepted SOLVED trace on a solvable instance, or an UNSOLVABLE claim on an unsolvable one",
        "(an LLM claim is a guess, never a proof). Excess Oracles and Avg Cost average over each condition's own passed",
        "episodes, so they compare different instance sets when the solve sets differ. Wall time depends on box load",
        "and throughput on the day of each run; compare tokens rather than seconds.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--obfuscated", default="results/m4_llm_showdown.json")
    p.add_argument("--english", default="results/m5c_alien_neutral_27b.json", help="Neutral-English run (suite alien_en).")
    p.add_argument("--spoiler-english", default=None, help="Optional archived M5B English run with `*_trap` names.")
    p.add_argument("--solver", default=DEFAULT_SOLVER)
    p.add_argument("--output-json", default="results/m5b_alien_english_ablation.json")
    args = p.parse_args(argv)
    try:  # Windows consoles default to cp1252
        sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    obf = _load(args.obfuscated, SUITE_OF[OBF], args.solver)
    eng = _load(args.english, SUITE_OF[ENG], args.solver)
    spoiler = _load(args.spoiler_english, SUITE_OF[SPOILER], args.solver) if args.spoiler_english else None
    result = compare(obf, eng, args.solver, spoiler)
    en_payload = json.loads(Path(args.english).read_text(encoding="utf-8"))
    cfg = en_payload["config"]
    ctx = ", ".join(f"{m}={c['tokens']} [{c['source']}]" for m, c in en_payload.get("context_windows", {}).items())
    settings = (
        f"English runs: max_steps={cfg['max_steps']}, retries/step={cfg['max_retries']}, max_time={cfg['max_time']:.0f}s, "
        f"temperature=0.0, max_tokens={cfg['max_tokens']}, reasoning_effort={cfg['reasoning_effort'] or 'model default'}, "
        f"context window {ctx or 'n/a'}; the obfuscated row is the M4 run with the same settings."
    )
    md = render(result, settings)
    result["markdown"] = md
    out = Path(args.output_json)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    out.with_suffix(".md").write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"\n[M5B/C] Exported -> {out} and {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
