"""Milestone 5B: obfuscated vs. English ALIEN ablation for one LLM row.

Pairs the M4 episodes of an LLM row on the obfuscated ALIEN slice (suite `alien`) with
the episodes of the same row on the same 16 instances with English names (suite
`alien_en`, `generate_alien_suite(obfuscate=False)`), and renders a side-by-side table
plus a per-instance paired comparison with an exact McNemar test on solved/not-solved.

Usage:
    python -m neural_core.eval_m5b_english \\
        --obfuscated results/m4_llm_showdown.json --english results/m5b_alien_en_27b.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from neural_core.eval_m4_llm import _f, summarize

DEFAULT_SOLVER = "LLM-FreeAction [qwen3.8:27b, reasoning=default]"
CONDITIONS = (("alien", "Obfuscated (M4, `T*/P*/O*/A*/Q*`)"), ("alien_en", "English (`obfuscate=False`)"))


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


def compare(obf: list[dict[str, Any]], eng: list[dict[str, Any]], solver: str) -> dict[str, Any]:
    if [e["index"] for e in obf] != [e["index"] for e in eng]:
        raise ValueError("the two runs do not cover the same instance indices")
    for a, b in zip(obf, eng):
        if (a["category"], a["family"], a["solvable"], a["min_oracles"]) != (
            b["category"], b["family"], b["solvable"], b["min_oracles"]
        ):
            raise ValueError(f"instance #{a['index']} differs between the runs")
    rows = {}
    for (suite, _), eps in zip(CONDITIONS, (obf, eng)):
        rows[suite] = summarize(eps, [solver])[0]
    pairs = []
    for a, b in zip(obf, eng):
        pairs.append(
            {
                "index": a["index"],
                "family": a["family"],
                "category": a["category"],
                "obfuscated": {"status": a["status"], "passed": a["passed"], "tokens": a["tokens"]["total_tokens"],
                               "wall_sec": a["wall_sec"], "oracle_steps": a["oracle_steps"]},
                "english": {"status": b["status"], "passed": b["passed"], "tokens": b["tokens"]["total_tokens"],
                            "wall_sec": b["wall_sec"], "oracle_steps": b["oracle_steps"]},
            }
        )
    solv = [p for p in pairs if p["category"] != "Tier2-Unsolvable"]
    only_en = sum(1 for p in solv if p["english"]["passed"] and not p["obfuscated"]["passed"])
    only_obf = sum(1 for p in solv if p["obfuscated"]["passed"] and not p["english"]["passed"])
    return {
        "milestone": "M5B",
        "solver": solver,
        "rows": rows,
        "pairs": pairs,
        "paired_solvable": {
            "n": len(solv),
            "both": sum(1 for p in solv if p["english"]["passed"] and p["obfuscated"]["passed"]),
            "only_english": only_en,
            "only_obfuscated": only_obf,
            "neither": sum(1 for p in solv if not p["english"]["passed"] and not p["obfuscated"]["passed"]),
            "mcnemar_exact_p": round(mcnemar_exact(only_en, only_obf), 4),
        },
    }


def render(result: dict[str, Any], settings: str) -> str:
    rows = result["rows"]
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
    head = [label for _, label in CONDITIONS]
    lines = [
        "## Milestone 5B: Obfuscated vs. English ALIEN (same 16 instances)",
        "",
        f"- Row: `{result['solver']}`. {settings}",
        "- Same frozen seed=700 ALIEN slice (4 Tier-1, 8 Tier-2 solvable, 4 Tier-2 unsolvable); the English instances are",
        "  the pre-alpha-renaming originals, and alpha-renaming them reproduces the obfuscated instances exactly",
        "  (`tests/test_alien_obfuscate.py`). Only the symbol names in the prompt differ.",
        "",
        "| Metric | " + " | ".join(head) + " |",
        "| --- | " + " | ".join("---:" for _ in head) + " |",
    ]
    for name, fn in metrics:
        lines.append(f"| {name} | " + " | ".join(fn(rows[s]) for s, _ in CONDITIONS) + " |")
    ps = result["paired_solvable"]
    lines += [
        "",
        f"Paired over the {ps['n']} solvable instances: both solved {ps['both']}, English only {ps['only_english']}, "
        f"obfuscated only {ps['only_obfuscated']}, neither {ps['neither']}; exact McNemar p = {ps['mcnemar_exact_p']:.4f}.",
        "",
        "### Per-instance outcomes",
        "",
        "| # | Family | Category | Obfuscated | English | Tokens (obf / en) | Wall s (obf / en) |",
        "| ---: | --- | --- | --- | --- | ---: | ---: |",
    ]

    def cell(c: dict[str, Any]) -> str:
        return f"{c['status']}{' ✓' if c['passed'] else ''}"

    for p in result["pairs"]:
        o, e = p["obfuscated"], p["english"]
        lines.append(
            f"| {p['index']} | {p['family']} | {p['category']} | {cell(o)} | {cell(e)} "
            f"| {o['tokens']} / {e['tokens']} | {o['wall_sec']:.0f} / {e['wall_sec']:.0f} |"
        )
    lines += [
        "",
        "✓ = passed: a verifier-accepted SOLVED trace on a solvable instance, or an UNSOLVABLE claim on an unsolvable one",
        "(an LLM claim is a guess, never a proof). Excess Oracles and Avg Cost average over each condition's own passed",
        "episodes, so they compare different instance sets when the solve sets differ.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--obfuscated", default="results/m4_llm_showdown.json")
    p.add_argument("--english", default="results/m5b_alien_en_27b.json")
    p.add_argument("--solver", default=DEFAULT_SOLVER)
    p.add_argument("--output-json", default="results/m5b_alien_english_ablation.json")
    args = p.parse_args(argv)
    try:  # Windows consoles default to cp1252
        sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    obf = _load(args.obfuscated, "alien", args.solver)
    eng = _load(args.english, "alien_en", args.solver)
    result = compare(obf, eng, args.solver)
    en_payload = json.loads(Path(args.english).read_text(encoding="utf-8"))
    cfg = en_payload["config"]
    ctx = ", ".join(f"{m}={c['tokens']} [{c['source']}]" for m, c in en_payload.get("context_windows", {}).items())
    settings = (
        f"English run: max_steps={cfg['max_steps']}, retries/step={cfg['max_retries']}, max_time={cfg['max_time']:.0f}s, "
        f"temperature=0.0, max_tokens={cfg['max_tokens']}, reasoning_effort={cfg['reasoning_effort'] or 'model default'}, "
        f"context window {ctx or 'n/a'}; the obfuscated row is the M4 run with the same settings."
    )
    md = render(result, settings)
    result["markdown"] = md
    out = Path(args.output_json)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    out.with_suffix(".md").write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"\n[M5B] Exported -> {out} and {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
