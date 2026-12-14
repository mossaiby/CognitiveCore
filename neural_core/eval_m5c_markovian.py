"""Milestone 5C: chat vs. markovian history on TEST d=3 for one LLM row.

Pairs the M4 episodes of `LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default]` on the 16
TEST d=3 instances (``--history-mode chat``, the M4 default) with the same row run with
``--history-mode markovian`` and renders a side-by-side table, per-instance outcomes, an
exact McNemar test on solved/not-solved, and the prompt/completion token split that
shows whether the context window or the completion budget is the binding limit.

Usage:
    python -m neural_core.eval_m5c_markovian \\
        --chat results/m4_llm_showdown.json --markovian results/m5c_markovian_35b.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from neural_core.eval_m4_llm import _f, llm_row_label, summarize
from neural_core.eval_m5b_english import mcnemar_exact
from neural_core.llm_baseline import HISTORY_CHAT, HISTORY_MARKOVIAN, PROTOCOL_MENU

DEFAULT_MODEL = "qwen4:35b-a3b"
SUITE = "test_d3"
MODES = (HISTORY_CHAT, HISTORY_MARKOVIAN)
LABELS = {HISTORY_CHAT: "Chat (M4 prompt)", HISTORY_MARKOVIAN: "Markovian (M5C)"}
LENGTH_WARN = "FINISH_REASON_LENGTH"


def _load(path: str, solver: str) -> list[dict[str, Any]]:
    eps = json.loads(Path(path).read_text(encoding="utf-8"))["episodes"]
    return sorted((e for e in eps if e["suite"] == SUITE and e["solver"] == solver), key=lambda e: e["index"])


def _token_split(eps: list[dict[str, Any]]) -> dict[str, Any]:
    calls = sum(e["llm_calls"] for e in eps)
    prompt = sum(e["tokens"]["prompt_tokens"] for e in eps)
    completion = sum(e["tokens"]["completion_tokens"] for e in eps)
    return {
        "llm_calls": calls,
        "prompt_tokens_per_call": prompt / calls if calls else None,
        "completion_tokens_per_call": completion / calls if calls else None,
        "length_stop_episodes": sum(1 for e in eps if any(w.startswith(LENGTH_WARN) for w in e.get("warnings", []))),
        "warned_calls": sum(e.get("context_warning_calls", 0) for e in eps),
    }


def compare(chat: list[dict[str, Any]], markov: list[dict[str, Any]], solvers: dict[str, str]) -> dict[str, Any]:
    if [e["index"] for e in chat] != [e["index"] for e in markov]:
        raise ValueError("the two runs do not cover the same instance indices")
    for a, b in zip(chat, markov):
        if (a["category"], a["family"], a["solvable"]) != (b["category"], b["family"], b["solvable"]):
            raise ValueError(f"instance #{a['index']} differs between the runs")
    conds = {HISTORY_CHAT: chat, HISTORY_MARKOVIAN: markov}
    rows = {m: summarize(eps, [solvers[m]])[0] for m, eps in conds.items()}
    pairs = [
        {
            "index": a["index"], "family": a["family"], "category": a["category"],
            **{m: {"status": e["status"], "passed": e["passed"], "llm_calls": e["llm_calls"],
                   "prompt_tokens": e["tokens"]["prompt_tokens"], "completion_tokens": e["tokens"]["completion_tokens"],
                   "length_stop": any(w.startswith(LENGTH_WARN) for w in e.get("warnings", [])),
                   "wall_sec": e["wall_sec"]}
               for m, e in ((HISTORY_CHAT, a), (HISTORY_MARKOVIAN, b))},
        }
        for a, b in zip(chat, markov)
    ]
    solv = [p for p in pairs if p["category"] != "Tier2-Unsolvable"]
    only_m = sum(1 for p in solv if p[HISTORY_MARKOVIAN]["passed"] and not p[HISTORY_CHAT]["passed"])
    only_c = sum(1 for p in solv if p[HISTORY_CHAT]["passed"] and not p[HISTORY_MARKOVIAN]["passed"])
    return {
        "milestone": "M5C",
        "suite": SUITE,
        "solvers": solvers,
        "rows": rows,
        "tokens": {m: _token_split(eps) for m, eps in conds.items()},
        "pairs": pairs,
        "paired_solvable": {
            "n": len(solv),
            "both": sum(1 for p in solv if p[HISTORY_CHAT]["passed"] and p[HISTORY_MARKOVIAN]["passed"]),
            "only_markovian": only_m,
            "only_chat": only_c,
            "neither": sum(1 for p in solv if not p[HISTORY_CHAT]["passed"] and not p[HISTORY_MARKOVIAN]["passed"]),
            "mcnemar_exact_p": round(mcnemar_exact(only_m, only_c), 4),
        },
    }


def render(result: dict[str, Any], settings: str) -> str:
    rows, tok = result["rows"], result["tokens"]
    pct = "{:.1f}%"
    metrics = [
        ("Tier1 (x/4)", lambda m: rows[m]["tier1"]),
        ("Tier2-Solvable (x/8)", lambda m: rows[m]["tier2_solvable"]),
        ("Verified Solvable (x/12)", lambda m: rows[m]["verified_solvable"]),
        ("Certified Unsolvable (x/4, standalone search-free proof)", lambda m: rows[m]["certified_unsolvable"]),
        ("Unsolv Claims (correct/made)", lambda m: f"{rows[m]['unsolvable_claims_correct']}/{rows[m]['unsolvable_claims']}"),
        ("Unsolv Claim Precision / F1", lambda m: f"{_f(rows[m]['unsolv_claim_precision_pct'], pct)} / {_f(rows[m]['unsolv_claim_f1_pct'], pct)}"),
        ("False-Unsolvable Rate", lambda m: _f(rows[m]["false_unsolvable_rate_pct"], pct)),
        ("Blocked Illegal / Ep", lambda m: f"{rows[m]['blocked_illegal_per_ep']:.2f}"),
        ("Parse Errors / Ep", lambda m: f"{rows[m]['parse_errors_per_ep']:.2f}"),
        ("LLM Calls / Ep", lambda m: f"{rows[m]['avg_llm_calls_per_ep']:.2f}"),
        ("Prompt tokens / call", lambda m: _f(tok[m]["prompt_tokens_per_call"], "{:.0f}")),
        ("Completion tokens / call", lambda m: _f(tok[m]["completion_tokens_per_call"], "{:.0f}")),
        ("Episodes with a max_tokens stop", lambda m: f"{tok[m]['length_stop_episodes']}/16"),
        ("Calls with a context/length warning", lambda m: str(tok[m]["warned_calls"])),
        ("Tokens / Ep", lambda m: f"{rows[m]['avg_tokens_per_ep']:.0f}"),
        ("Wall (s) / Ep", lambda m: f"{rows[m]['avg_wall_sec']:.1f}"),
        ("Statuses", lambda m: ", ".join(f"{k}={v}" for k, v in rows[m]["statuses"].items())),
    ]
    ps = result["paired_solvable"]
    lines = [
        "## Milestone 5C: chat vs. markovian history, TEST d=3 (same 16 instances)",
        "",
        f"- Row: `{result['solvers'][HISTORY_CHAT]}` (chat, M4) vs. `{result['solvers'][HISTORY_MARKOVIAN]}`. {settings}",
        "- Both modes send a fresh two-message request per decision (system: rules, output schema, domain, goal).",
        "  Chat: verbose history of the last 16 steps + state + unmet goal literals + menu + feedback.",
        "  Markovian: one compact line per executed step for the whole episode + state once + menu + current-step feedback.",
        "",
        "| Metric | " + " | ".join(LABELS[m] for m in MODES) + " |",
        "| --- | " + " | ".join("---:" for _ in MODES) + " |",
    ]
    for label, fn in metrics:
        lines.append(f"| {label} | " + " | ".join(fn(m) for m in MODES) + " |")
    c_tok, m_tok = tok[HISTORY_CHAT], tok[HISTORY_MARKOVIAN]
    lines += [
        "",
        "Reading: the prompt is about "
        f"{_f(c_tok['prompt_tokens_per_call'], '{:.0f}')} (chat) vs. {_f(m_tok['prompt_tokens_per_call'], '{:.0f}')} "
        "(markovian) tokens per call, far below the 32k window, while "
        f"{c_tok['length_stop_episodes']}/16 vs. {m_tok['length_stop_episodes']}/16 episodes had a call end at the "
        "max_tokens completion cap with no answer. Prompt history was not the binding limit; the completion budget is.",
    ]
    lines += [
        "",
        f"Paired over the {ps['n']} solvable instances: both solved {ps['both']}, markovian only {ps['only_markovian']}, "
        f"chat only {ps['only_chat']}, neither {ps['neither']}; exact McNemar p = {ps['mcnemar_exact_p']:.4f}.",
        "",
        "### Per-instance outcomes",
        "",
        "| # | Category | Chat | Markovian | Calls (chat / markov) | Prompt tok (chat / markov) | "
        "Completion tok (chat / markov) | max_tokens stop (chat / markov) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]

    def cell(c: dict[str, Any]) -> str:
        return f"{c['status']}{' ✓' if c['passed'] else ''}"

    for p in result["pairs"]:
        c, m = p[HISTORY_CHAT], p[HISTORY_MARKOVIAN]
        lines.append(
            f"| {p['index']} | {p['category']} | {cell(c)} | {cell(m)} | {c['llm_calls']} / {m['llm_calls']} | "
            f"{c['prompt_tokens']} / {m['prompt_tokens']} | {c['completion_tokens']} / {m['completion_tokens']} | "
            f"{'yes' if c['length_stop'] else 'no'} / {'yes' if m['length_stop'] else 'no'} |"
        )
    lines += [
        "",
        "✓ = passed: a verifier-accepted SOLVED trace on a solvable instance, or an UNSOLVABLE claim on an unsolvable one",
        "(an LLM claim is a guess, never a proof). A max_tokens stop means at least one call ended with",
        "finish_reason=length: the hidden reasoning used the whole completion budget before any JSON was emitted.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chat", default="results/m4_llm_showdown.json")
    p.add_argument("--markovian", default="results/m5c_markovian_35b.json")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--output-json", default="results/m5c_markovian_test.json")
    args = p.parse_args(argv)
    try:  # Windows consoles default to cp1252
        sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    solvers = {m: llm_row_label(PROTOCOL_MENU, args.model, None, m) for m in MODES}
    chat = _load(args.chat, solvers[HISTORY_CHAT])
    markov = _load(args.markovian, solvers[HISTORY_MARKOVIAN])
    result = compare(chat, markov, solvers)
    cfg = json.loads(Path(args.markovian).read_text(encoding="utf-8"))["config"]
    settings = (
        f"Settings (both runs): max_steps={cfg['max_steps']}, retries/step={cfg['max_retries']}, "
        f"max_time={cfg['max_time']:.0f}s, temperature=0.0, max_tokens={cfg['max_tokens']}, "
        f"reasoning_effort={cfg['reasoning_effort'] or 'model default'}, 32768-token context."
    )
    md = render(result, settings)
    result["markdown"] = md
    out = Path(args.output_json)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    out.with_suffix(".md").write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"\n[M5C] Exported -> {out} and {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
