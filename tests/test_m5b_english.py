"""M5B: obfuscated vs. English ALIEN comparison report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_core.eval_m5b_english import compare, main, mcnemar_exact

SOLVER = "LLM-FreeAction [m, reasoning=default]"


def _ep(suite: str, idx: int, solvable: bool, status: str, tokens: int) -> dict:
    cat = "Tier2-Solvable" if solvable else "Tier2-Unsolvable"
    passed = (status == "SOLVED") if solvable else (status == "UNSOLVABLE")
    return {
        "suite": suite, "index": idx, "category": cat, "family": "F", "solvable": solvable, "min_oracles": 1,
        "solver": SOLVER, "solver_kind": "llm", "status": status, "passed": passed,
        "unsolvable_claim": status == "UNSOLVABLE", "claim_correct": status == "UNSOLVABLE" and not solvable,
        "self_certified": False, "standalone_certified": False,
        "verify": {"valid": passed, "prefix_ok": True, "sound": True, "errors": []},
        "total_cost": 3.0, "oracle_steps": 2, "blocked_illegal": 0, "llm_calls": 2, "warnings": [], "wall_sec": 10.0,
        "errors": {"parse_errors": 0, "unknown_symbol_errors": 0, "unknown_precond_violations": 0,
                   "violated_precond_errors": 0},
        "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": tokens, "reasoning_tokens": 0},
    }


def test_mcnemar_exact() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert mcnemar_exact(3, 3) == 1.0


def test_compare_pairs_instances_and_renders(tmp_path: Path) -> None:
    obf = [_ep("alien", 0, True, "UNSOLVABLE", 100), _ep("alien", 1, True, "SOLVED", 100), _ep("alien", 2, False, "UNSOLVABLE", 100)]
    eng = [_ep("alien_en", 0, True, "SOLVED", 50), _ep("alien_en", 1, True, "SOLVED", 50), _ep("alien_en", 2, False, "SOLVED", 50)]
    res = compare(obf, eng, SOLVER)
    assert res["paired_solvable"] == {
        "a": "english", "b": "obfuscated", "n": 2, "both": 1, "only_english": 1, "only_obfuscated": 0,
        "neither": 0, "mcnemar_exact_p": 1.0,
    }
    assert res["rows"]["obfuscated"]["false_unsolvable_rate_pct"] == 50.0
    assert res["rows"]["english"]["false_unsolvable_rate_pct"] == 0.0

    cfg = {"max_steps": 60, "max_retries": 3, "max_time": 1800.0, "max_tokens": 16384, "reasoning_effort": None}
    (tmp_path / "o.json").write_text(json.dumps({"episodes": obf}), encoding="utf-8")
    (tmp_path / "e.json").write_text(json.dumps({"episodes": eng, "config": cfg, "context_windows": {}}), encoding="utf-8")
    out = tmp_path / "cmp.json"
    argv = ["--obfuscated", str(tmp_path / "o.json"), "--english", str(tmp_path / "e.json"), "--solver", SOLVER,
            "--output-json", str(out)]
    assert main(argv) == 0
    md = out.with_suffix(".md").read_text(encoding="utf-8")
    assert "Obfuscated (M4" in md and "Neutral English (`obfuscate=False`" in md and "McNemar" in md
    assert "Spoiler English" not in md

    spoiler = [_ep("alien_en", 0, True, "SOLVED", 70), _ep("alien_en", 1, True, "UNSOLVABLE", 70),
               _ep("alien_en", 2, False, "UNSOLVABLE", 70)]
    (tmp_path / "s.json").write_text(json.dumps({"episodes": spoiler}), encoding="utf-8")
    assert main([*argv, "--spoiler-english", str(tmp_path / "s.json")]) == 0
    res3 = json.loads(out.read_text(encoding="utf-8"))
    assert res3["conditions"] == ["obfuscated", "english", "spoiler_english"]
    assert len(res3["paired_all"]) == 3
    assert "Spoiler English (archived M5B" in out.with_suffix(".md").read_text(encoding="utf-8")


def test_compare_rejects_mismatched_instances() -> None:
    obf = [_ep("alien", 0, True, "SOLVED", 1)]
    eng = [_ep("alien_en", 0, False, "SOLVED", 1)]
    with pytest.raises(ValueError):
        compare(obf, eng, SOLVER)
