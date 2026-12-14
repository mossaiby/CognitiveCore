"""Milestone 5C: chat vs. markovian history (and a larger completion budget) on TEST d=3.

Pairs the M4 episodes of `LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default]` on the 16
TEST d=3 instances (``--history-mode chat``, the M4 default, ``--max-tokens 16384``) with
the same row run with ``--history-mode markovian`` and, optionally, with chat history and
``--max-tokens 28000`` (``--chat-28k``). Renders a side-by-side table, per-instance
outcomes, exact McNemar tests against the M4 chat run, and the prompt/completion token
split that shows whether the context window or the completion budget is the binding limit.

Usage:
    python -m neural_core.eval_m5c_markovian \\
        --chat results/m4_llm_showdown.json --markovian results/m5c_markovian_35b.json \\
        --chat-28k results/m5c_maxtok28k_35b.json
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
CHAT_28K = "chat_28k"
MODES = (HISTORY_CHAT, HISTORY_MARKOVIAN)  # always present
LABELS = {
    HISTORY_CHAT: "Chat (M4 prompt)",
    HISTORY_MARKOVIAN: "Markovian (M5C)",
    CHAT_28K: "Chat, max_tokens 28000 (M5C)",
}
SHORT = {HISTORY_CHAT: "chat", HISTORY_MARKOVIAN: "markov", CHAT_28K: "chat 28k"}
LENGTH_WARN = "FINISH_REASON_LENGTH"
CONTEXT_WINDOW = 32768  # Ollama num_ctx on the box (read back from /api/ps in every run)
DETAIL_INDICES = (6, 7)  # per-call detail for the long Tier-2 episodes of the 28k run


def _load(path: str, solver: str) -> list[dict[str, Any]]:
    eps = json.loads(Path(path).read_text(encoding="utf-8"))["episodes"]
    return sorted((e for e in eps if e["suite"] == SUITE and e["solver"] == solver), key=lambda e: e["index"])


def _length_stop(e: dict[str, Any]) -> bool:
    return any(w.startswith(LENGTH_WARN) for w in e.get("warnings", []))


def _token_split(eps: list[dict[str, Any]]) -> dict[str, Any]:
    calls = sum(e["llm_calls"] for e in eps)
    prompt = sum(e["tokens"]["prompt_tokens"] for e in eps)
    completion = sum(e["tokens"]["completion_tokens"] for e in eps)
    return {
        "llm_calls": calls,
        "prompt_tokens_per_call": prompt / calls if calls else None,
        "completion_tokens_per_call": completion / calls if calls else None,
        "length_stop_episodes": sum(1 for e in eps if _length_stop(e)),
        "warned_calls": sum(e.get("context_warning_calls", 0) for e in eps),
        "timeout_episodes": sum(1 for e in eps if e["status"] == "TIMEOUT"),
    }


def _calls(eps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for e in eps:
        for x in e.get("llm_log", []):
            u = x.get("usage") or {}
            if "prompt_tokens" in u and "completion_tokens" in u:
                out.append({"index": e["index"], "step": x.get("step"), "attempt": x.get("attempt"),
                            "prompt": int(u["prompt_tokens"]), "completion": int(u["completion_tokens"]),
                            "finish": x.get("finish_reason"), "verdict": x.get("verdict")})
    return out


def call_budget(eps: list[dict[str, Any]], max_tokens: int | None, context_window: int = CONTEXT_WINDOW) -> dict[str, Any]:
    """Per-call check that a length stop is the completion cap, not context saturation.

    A call stopped by `max_tokens` has completion == max_tokens exactly; a call truncated by
    the context window would instead have prompt + completion == context_window.
    """
    calls = _calls(eps)
    if not calls:
        return {"calls_logged": 0}
    totals = [c["prompt"] + c["completion"] for c in calls]
    length = [c for c in calls if c["finish"] == "length"]
    return {
        "calls_logged": len(calls),
        "max_tokens": max_tokens,
        "context_window": context_window,
        "prompt_min": min(c["prompt"] for c in calls),
        "prompt_max": max(c["prompt"] for c in calls),
        "total_max": max(totals),
        "min_headroom": context_window - max(totals),
        "length_calls": len(length),
        "length_calls_at_max_tokens": sum(1 for c in length if max_tokens is not None and c["completion"] == max_tokens),
        "calls_at_context_window": sum(1 for t in totals if t >= context_window),
    }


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
    chat: list[dict[str, Any]], markov: list[dict[str, Any]], solvers: dict[str, str],
    chat_28k: list[dict[str, Any]] | None = None,
    max_tokens: dict[str, int | None] | None = None,
) -> dict[str, Any]:
    conds = {HISTORY_CHAT: chat, HISTORY_MARKOVIAN: markov}
    if chat_28k is not None:
        conds[CHAT_28K] = chat_28k
    ref = [e["index"] for e in chat]
    for name, eps in conds.items():
        if [e["index"] for e in eps] != ref:
            raise ValueError(f"the {name} run does not cover the same instance indices")
        for a, b in zip(chat, eps):
            if (a["category"], a["family"], a["solvable"]) != (b["category"], b["family"], b["solvable"]):
                raise ValueError(f"instance #{a['index']} differs between the runs")
    rows = {m: summarize(eps, [solvers[m]])[0] for m, eps in conds.items()}
    pairs = []
    for i, base in enumerate(chat):
        rec: dict[str, Any] = {"index": base["index"], "family": base["family"], "category": base["category"]}
        for m, eps in conds.items():
            e = eps[i]
            rec[m] = {"status": e["status"], "passed": e["passed"], "llm_calls": e["llm_calls"],
                      "prompt_tokens": e["tokens"]["prompt_tokens"],
                      "completion_tokens": e["tokens"]["completion_tokens"],
                      "length_stop": _length_stop(e), "wall_sec": e["wall_sec"]}
        pairs.append(rec)
    names = list(conds)
    return {
        "milestone": "M5C",
        "suite": SUITE,
        "conditions": names,
        "solvers": {m: solvers[m] for m in names},
        "rows": rows,
        "tokens": {m: _token_split(eps) for m, eps in conds.items()},
        "call_budget": {m: call_budget(eps, (max_tokens or {}).get(m)) for m, eps in conds.items()},
        "call_detail": {
            m: [c for c in _calls(conds[m]) if c["index"] in DETAIL_INDICES] for m in conds if m == CHAT_28K
        },
        "pairs": pairs,
        "paired_solvable": {
            k: v for k, v in _paired(pairs, HISTORY_MARKOVIAN, HISTORY_CHAT).items() if k not in ("a", "b")
        },
        "paired_vs_chat": [_paired(pairs, m, HISTORY_CHAT) for m in names if m != HISTORY_CHAT],
    }


def render(result: dict[str, Any], settings: dict[str, str]) -> str:
    rows, tok, names = result["rows"], result["tokens"], result["conditions"]
    pct = "{:.1f}%"
    metrics = [
        ("Settings", lambda m: settings.get(m, "")),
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
        ("Episodes ended by the per-episode clock", lambda m: f"{tok[m]['timeout_episodes']}/16"),
        ("Tokens / Ep", lambda m: f"{rows[m]['avg_tokens_per_ep']:.0f}"),
        ("Wall (s) / Ep", lambda m: f"{rows[m]['avg_wall_sec']:.1f}"),
        ("Statuses", lambda m: ", ".join(f"{k}={v}" for k, v in rows[m]["statuses"].items())),
    ]
    lines = [
        "## Milestone 5C: chat vs. markovian history"
        + (" vs. larger completion budget" if CHAT_28K in names else "")
        + ", TEST d=3 (same 16 instances)",
        "",
        f"- Row: `{result['solvers'][HISTORY_CHAT]}` (chat, M4) vs. `{result['solvers'][HISTORY_MARKOVIAN]}`"
        + (" vs. the chat row rerun with a 28,000-token completion budget" if CHAT_28K in names else "")
        + ". All runs: temperature=0.0, retries/step=3, max_steps=60, reasoning_effort=model default, 32768-token context.",
        "- Every mode sends a fresh two-message request per decision (system: rules, output schema, domain, goal).",
        "  Chat: verbose history of the last 16 steps + state + unmet goal literals + menu + feedback.",
        "  Markovian: one compact line per executed step for the whole episode + state once + menu + current-step feedback.",
        "",
        "| Metric | " + " | ".join(LABELS[m] for m in names) + " |",
        "| --- | " + " | ".join("---:" for _ in names) + " |",
    ]
    for label, fn in metrics:
        lines.append(f"| {label} | " + " | ".join(str(fn(m)) for m in names) + " |")
    c_tok, m_tok = tok[HISTORY_CHAT], tok[HISTORY_MARKOVIAN]
    lines += [
        "",
        "Reading: the prompt is about "
        f"{_f(c_tok['prompt_tokens_per_call'], '{:.0f}')} (chat) vs. {_f(m_tok['prompt_tokens_per_call'], '{:.0f}')} "
        "(markovian) tokens per call, far below the 32k window, while "
        f"{c_tok['length_stop_episodes']}/16 vs. {m_tok['length_stop_episodes']}/16 episodes had a call end at the "
        "max_tokens completion cap with no answer. Prompt history was not the binding limit; the completion budget is.",
    ]
    if CHAT_28K in names:
        t28 = tok[CHAT_28K]
        lines += [
            f"With a 28,000-token completion budget, {t28['length_stop_episodes']}/16 episodes still hit the cap and "
            f"{rows[CHAT_28K]['verified_solvable']} solvable instances are verified-solved "
            f"(vs. {rows[HISTORY_CHAT]['verified_solvable']} at 16,384).",
        ]
    cb = result.get("call_budget", {})
    if any(cb.get(m, {}).get("calls_logged") for m in names):
        lines += [
            "",
            f"### Context headroom per call ({CONTEXT_WINDOW:,}-token window)",
            "",
            "Each decision is a fresh two-message request, so the prompt never accumulates earlier completions; a retry only",
            "appends that step's referee feedback (a few dozen tokens). A call stopped by `max_tokens` ends with",
            "completion == max_tokens exactly; a call truncated by the context window would end with prompt + completion",
            "== the window instead.",
            "",
            "| Run | Calls logged | Prompt tokens (min-max) | Max prompt+completion | Min headroom | "
            "Length stops (at max_tokens exactly) | Calls reaching the window |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m in names:
            b = cb.get(m, {})
            if not b.get("calls_logged"):
                continue
            lines.append(
                f"| {LABELS[m]} (max_tokens={b['max_tokens']}) | {b['calls_logged']} | {b['prompt_min']:,}-{b['prompt_max']:,} | "
                f"{b['total_max']:,} | {b['min_headroom']:,} | {b['length_calls']} ({b['length_calls_at_max_tokens']}) | "
                f"{b['calls_at_context_window']} |"
            )
    for m, detail in result.get("call_detail", {}).items():
        if not detail:
            continue
        lines += [
            "",
            f"#### Per-call tokens, {LABELS[m]}, instances " + ", ".join(f"#{i:02d}" for i in DETAIL_INDICES),
            "",
            "| # | Step | Attempt | Prompt | Completion | Prompt+completion | Headroom | Finish | Verdict |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
        for c in detail:
            tot = c["prompt"] + c["completion"]
            lines.append(
                f"| {c['index']} | {c['step']} | {c['attempt']} | {c['prompt']:,} | {c['completion']:,} | {tot:,} | "
                f"{CONTEXT_WINDOW - tot:,} | {c['finish']} | {c['verdict']} |"
            )
    lines.append("")
    for ps in result["paired_vs_chat"]:
        a = ps["a"]
        lines.append(
            f"- Paired over the {ps['n']} solvable instances, {SHORT[a]} vs. chat: both solved {ps['both']}, "
            f"{SHORT[a]} only {ps[f'only_{a}']}, chat only {ps['only_chat']}, neither {ps['neither']}; "
            f"exact McNemar p = {ps['mcnemar_exact_p']:.4f}."
        )
    sl = " / ".join(SHORT[m] for m in names)
    lines += [
        "",
        "### Per-instance outcomes",
        "",
        "| # | Category | " + " | ".join(LABELS[m].split(" (")[0] for m in names)
        + f" | Calls ({sl}) | Prompt tok ({sl}) | Completion tok ({sl}) | max_tokens stop ({sl}) |",
        "| ---: | --- | " + " | ".join("---" for _ in names) + " | ---: | ---: | ---: | --- |",
    ]

    def cell(c: dict[str, Any]) -> str:
        return f"{c['status']}{' ✓' if c['passed'] else ''}"

    for p in result["pairs"]:
        lines.append(
            f"| {p['index']} | {p['category']} | " + " | ".join(cell(p[m]) for m in names)
            + " | " + " / ".join(str(p[m]["llm_calls"]) for m in names)
            + " | " + " / ".join(str(p[m]["prompt_tokens"]) for m in names)
            + " | " + " / ".join(str(p[m]["completion_tokens"]) for m in names)
            + " | " + " / ".join("yes" if p[m]["length_stop"] else "no" for m in names) + " |"
        )
    lines += [
        "",
        "✓ = passed: a verifier-accepted SOLVED trace on a solvable instance, or an UNSOLVABLE claim on an unsolvable one",
        "(an LLM claim is a guess, never a proof). A max_tokens stop means at least one call ended with",
        "finish_reason=length: the hidden reasoning used the whole completion budget before any JSON was emitted.",
    ]
    return "\n".join(lines)


def _max_tokens(path: str | None) -> int | None:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8")).get("config", {}).get("max_tokens")


def _settings(path: str) -> str:
    cfg = json.loads(Path(path).read_text(encoding="utf-8")).get("config", {})
    if "max_tokens" not in cfg:
        return ""
    return f"max_tokens={cfg['max_tokens']}, max_time={cfg['max_time']:.0f}s"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chat", default="results/m4_llm_showdown.json")
    p.add_argument("--markovian", default="results/m5c_markovian_35b.json")
    p.add_argument("--chat-28k", default=None, help="Optional chat-history run with --max-tokens 28000.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--output-json", default="results/m5c_markovian_test.json")
    args = p.parse_args(argv)
    try:  # Windows consoles default to cp1252
        sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    solvers = {m: llm_row_label(PROTOCOL_MENU, args.model, None, m) for m in MODES}
    solvers[CHAT_28K] = solvers[HISTORY_CHAT]
    chat = _load(args.chat, solvers[HISTORY_CHAT])
    markov = _load(args.markovian, solvers[HISTORY_MARKOVIAN])
    big = _load(args.chat_28k, solvers[CHAT_28K]) if args.chat_28k else None
    paths = {HISTORY_CHAT: args.chat, HISTORY_MARKOVIAN: args.markovian, CHAT_28K: args.chat_28k}
    result = compare(chat, markov, solvers, big, {m: _max_tokens(pth) for m, pth in paths.items()})
    settings = {m: _settings(paths[m]) for m in result["conditions"]}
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
