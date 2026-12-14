"""M5C: chat vs. markovian TEST d=3 comparison report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_core.eval_m5c_markovian import compare, main
from neural_core.eval_m4_llm import llm_row_label
from neural_core.llm_baseline import PROTOCOL_MENU

MODEL = "m"
SOLVERS = {h: llm_row_label(PROTOCOL_MENU, MODEL, None, h) for h in ("chat", "markovian")}


def _ep(hist: str, idx: int, solvable: bool, status: str, length_stop: bool) -> dict:
    cat = "Tier2-Solvable" if solvable else "Tier2-Unsolvable"
    passed = (status == "SOLVED") if solvable else (status == "UNSOLVABLE")
    return {
        "suite": "test_d3", "index": idx, "category": cat, "family": "F", "solvable": solvable, "min_oracles": 1,
        "solver": SOLVERS[hist], "solver_kind": "llm", "status": status, "passed": passed,
        "unsolvable_claim": status == "UNSOLVABLE", "claim_correct": status == "UNSOLVABLE" and not solvable,
        "self_certified": False, "standalone_certified": False,
        "verify": {"valid": passed, "prefix_ok": True, "sound": True, "errors": []},
        "total_cost": 3.0, "oracle_steps": 1, "blocked_illegal": 0, "llm_calls": 2, "wall_sec": 10.0,
        "warnings": ["FINISH_REASON_LENGTH: completion stopped by token limit"] if length_stop else [],
        "context_warning_calls": int(length_stop),
        "errors": {"parse_errors": 0, "unknown_symbol_errors": 0, "unknown_precond_violations": 0,
                   "violated_precond_errors": 0},
        "tokens": {"prompt_tokens": 4000, "completion_tokens": 20000, "total_tokens": 24000, "reasoning_tokens": 0},
    }


def test_markovian_comparison_end_to_end(tmp_path: Path) -> None:
    chat = [_ep("chat", 0, True, "RETRIES_EXHAUSTED", True), _ep("chat", 1, False, "UNSOLVABLE", False)]
    mk = [_ep("markovian", 0, True, "SOLVED", False), _ep("markovian", 1, False, "UNSOLVABLE", False)]
    res = compare(chat, mk, SOLVERS)
    assert res["paired_solvable"]["only_markovian"] == 1 and res["paired_solvable"]["only_chat"] == 0
    assert res["tokens"]["chat"]["length_stop_episodes"] == 1
    assert res["tokens"]["markovian"]["prompt_tokens_per_call"] == 2000

    cfg = {"max_steps": 60, "max_retries": 3, "max_time": 1800.0, "max_tokens": 16384, "reasoning_effort": None}
    (tmp_path / "c.json").write_text(json.dumps({"episodes": chat}), encoding="utf-8")
    (tmp_path / "m.json").write_text(json.dumps({"episodes": mk, "config": cfg}), encoding="utf-8")
    out = tmp_path / "cmp.json"
    assert main(["--chat", str(tmp_path / "c.json"), "--markovian", str(tmp_path / "m.json"), "--model", MODEL,
                 "--output-json", str(out)]) == 0
    md = out.with_suffix(".md").read_text(encoding="utf-8")
    assert "Markovian (M5C)" in md and "max_tokens stop" in md and "McNemar" in md


def test_markovian_comparison_rejects_mismatch() -> None:
    with pytest.raises(ValueError):
        compare([_ep("chat", 0, True, "SOLVED", False)], [_ep("markovian", 1, True, "SOLVED", False)], SOLVERS)
