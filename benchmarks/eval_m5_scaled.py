"""Milestone 5A: scaled 184-instance non-LLM evaluation with standalone unsolvability certificates.

Benchmark (fixed and deterministic):

* TEST d=3 (60): 20 Tier-1, 28 Tier-2 solvable (14 per TEST archetype), 12 Tier-2 unsolvable;
  ``BenchmarkGenerator.generate_dataset(seed=42, split=TEST, difficulty=3)``.
* TEST d=4 (60): same counts, ``difficulty=4``.
* ALIEN (64): 16 per domain (4 Tier-1, 8 Tier-2 solvable, 4 Tier-2 unsolvable). The first
  32 are exactly ``generate_alien_suite(seed=700)``; the second 32 continue each domain's
  builder with the next variant indices and seeds of the same 700-based block
  (Tier-1 ``base+2..3``, Tier-2 solvable ``base+24..27``, Tier-2 unsolvable ``base+52..53``,
  ``base = 700 + 100 * domain_index``). ``alien_domains.py`` is not modified.

Solvers, all run inside the same ``ContingentClosedLoopRunner`` and checked by
``verify_closed_loop_trace`` against the hidden world:

* ``FD-K0 (LAMA-first)`` and ``FD-K0 (GBFS-FF)``: compiled Fast Downward on the K0
  compilation (benchmarks/fd_k0_baseline.py), 2 s wall-clock per episode.
* ``EpistemicAStar(h_max)`` and ``EpistemicGBFS(h_add)`` (Python).
* ``MinFeat_L6`` ``Rollout+Fallback`` and ``AdaptiveSearch(cert_only)``, checkpoints for
  seeds 42, 101 and 202.

Python and neural solvers run under two budgets, as in M3b: ``t2s`` (2 s, 500k nodes) and
``n5000`` (5,000 nodes, 10 s). Every UNSOLVABLE outcome gets a standalone certificate
(formal_core/certificates.py) extracted at the final state, outside the solver's budget,
and checked independently with ``verify_certificate``.

Results: ``results/m5a_scaled_eval.json`` and ``results/m5a_scaled_eval.md``. Episodes are
appended to ``results/m5a_scaled_eval.partial.jsonl`` as they finish so that a run can be
resumed with ``--resume``; ``--rerender`` rebuilds the Markdown from the JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from formal_core.alien_domains import ALIEN_DOMAIN_NAMES, _BUILDERS, generate_alien_suite
from formal_core.certificates import (
    CertificateBudget,
    certificate_covers_instance,
    problem_fingerprint,
    verify_certificate,
)
from formal_core.generator import BenchmarkGenerator, Split
from formal_core.kernel import ground_problem
from formal_core.solvers import (
    BasePlanner,
    ContingentClosedLoopRunner,
    EpistemicAStar,
    EpistemicGBFS,
    SolverBudget,
    SolverStatus,
)
from formal_core.verifier import verify_closed_loop_trace

SUITES = ("test_d3", "test_d4", "alien")
SUITE_LABELS = {"test_d3": "TEST d=3", "test_d4": "TEST d=4", "alien": "ALIEN"}
SUITE_SEEDS = {"test_d3": 42, "test_d4": 42, "alien": 700}
BUDGETS = {
    "t2s": SolverBudget(max_nodes=500_000, max_time_sec=2.0),
    "n5000": SolverBudget(max_nodes=5_000, max_time_sec=10.0),
}
FD_BUDGET_KEY = "t2s"
NEURAL_SEEDS = {
    42: "checkpoints/m3a_ablation_min_feat.pt",
    101: "checkpoints/m3b_min_feat_seed101.pt",
    202: "checkpoints/m3b_min_feat_seed202.pt",
}
CATEGORIES = ("Tier1-Observable", "Tier2-Solvable", "Tier2-Unsolvable")
CERT_BUDGET = CertificateBudget(max_states=200_000, max_time_sec=30.0)

FD_NAMES = ("FD-K0 (LAMA-first)", "FD-K0 (GBFS-FF)")
SYM_NAMES = ("EpistemicAStar(h_max)", "EpistemicGBFS(h_add)")
NEURAL_NAMES = ("MinFeat_L6 Rollout+Fallback", "MinFeat_L6 AdaptiveSearch(cert_only)")


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def alien_suite_64(seed: int = 700) -> list[Any]:
    """The frozen 32 `generate_alien_suite(seed)` instances followed by 32 new ones."""
    original = list(generate_alien_suite(seed=seed))
    extra = []
    for d_idx, dom_name in enumerate(ALIEN_DOMAIN_NAMES):
        builder = _BUILDERS[dom_name]
        base = seed + d_idx * 100
        for i in range(2, 4):
            extra.append(builder(base + i, 1, True, i))
        for i in range(4, 8):
            extra.append(builder(base + 20 + i, 2, True, i))
        for i in range(2, 4):
            extra.append(builder(base + 50 + i, 2, False, i))
    return original + extra


def build_benchmark() -> dict[str, list[Any]]:
    gen = BenchmarkGenerator()
    suites: dict[str, list[Any]] = {}
    for key, diff in (("test_d3", 3), ("test_d4", 4)):
        suites[key] = list(
            gen.generate_dataset(
                seed=42, split=Split.TEST, num_tier1=20, num_tier2_solvable=28,
                num_tier2_unsolvable=12, difficulty=diff,
            )
        )
    suites["alien"] = alien_suite_64(700)
    return suites


def category_of(inst: Any) -> str:
    if inst.tier == 1:
        return "Tier1-Observable"
    return "Tier2-Solvable" if inst.solvable else "Tier2-Unsolvable"


def describe_benchmark(suites: dict[str, list[Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, insts in suites.items():
        counts = defaultdict(int)
        arche = defaultdict(int)
        for inst in insts:
            counts[category_of(inst)] += 1
            if category_of(inst) == "Tier2-Solvable":
                arche[getattr(inst, "archetype", None) or getattr(inst, "domain_family", "?")] += 1
        fps = {problem_fingerprint(i.problem) for i in insts}
        out[key] = {
            "n": len(insts),
            "categories": dict(counts),
            "tier2_solvable_by_family": dict(arche),
            "distinct_problems": len(fps),
        }
    return out


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------
@dataclass
class SolverSpec:
    name: str
    group: str  # fd | symbolic | neural
    seed: int | None
    budget_key: str
    factory: Any


def _neural_specs(device_str: str) -> tuple[list[SolverSpec], dict[str, Any]]:
    import torch  # noqa: F401  (neural group only)

    from neural_core.search import AdaptiveNeuralPolicySearch, NeuralPolicyRollout
    from neural_core.train import load_checkpoint, resolve_device

    device = resolve_device(device_str)
    meta_out: dict[str, Any] = {"device": str(device), "device_name": _device_name(device), "checkpoints": {}}
    specs: list[SolverSpec] = []
    for seed, path in NEURAL_SEEDS.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing checkpoint {path}")
        model, meta = load_checkpoint(path, device=device)
        model.eval()
        meta_out["checkpoints"][str(seed)] = {"path": path, "param_count": meta.get("param_count")}
        _warmup(model, device)

        def _rollout(m=model):
            return NeuralPolicyRollout(model=m, device=device, name="Rollout+Fallback")

        def _adaptive(m=model):
            return AdaptiveNeuralPolicySearch(
                model=m, device=device, tau_unsolv=0.50, probe_max_nodes=400,
                probe_max_time_sec=0.15, probe_heuristic="max", certify_unsolvable_only=True,
                name="AdaptiveSearch(cert_only)",
            )

        for bkey in BUDGETS:
            specs.append(SolverSpec(NEURAL_NAMES[0], "neural", seed, bkey, _rollout))
            specs.append(SolverSpec(NEURAL_NAMES[1], "neural", seed, bkey, _adaptive))
    return specs, meta_out


def _warmup(model: Any, device: Any) -> None:
    import torch

    from neural_core.graph import ProblemGraphTemplate

    inst = generate_alien_suite(seed=700)[0]
    gp0 = ground_problem(inst.problem)
    tmpl = ProblemGraphTemplate(gp0, feature_mode=getattr(model, "feature_mode", "full"))
    with torch.inference_mode():
        model(tmpl.encode_states_batch([gp0.initial_state], device=device))


def _device_name(device: Any) -> str:
    try:
        import torch

        if device.type == "cuda":
            return torch.cuda.get_device_name(device)
    except Exception:  # pragma: no cover - informational only
        pass
    return f"CPU ({platform.processor() or platform.machine()})"


def build_specs(groups: set[str], device: str, fd_translator: str) -> tuple[list[SolverSpec], dict[str, Any]]:
    specs: list[SolverSpec] = []
    meta: dict[str, Any] = {}
    if "fd" in groups:
        from benchmarks.fd_k0_baseline import FastDownwardK0Planner, find_fast_downward

        install = find_fast_downward()
        if install is None:
            raise RuntimeError("Fast Downward not found (pip install up-fast-downward).")
        meta["fast_downward"] = {
            "version": install.version,
            "search_binary": install.search_binary.name,
            "translator": fd_translator,
            "configs": {"FD-K0 (LAMA-first)": "--alias lama-first (expanded)",
                        "FD-K0 (GBFS-FF)": "eager_greedy([ff()])"},
        }
        for name, cfg in zip(FD_NAMES, ("lama-first", "gbfs-ff")):
            specs.append(SolverSpec(
                name, "fd", None, FD_BUDGET_KEY,
                lambda cfg=cfg: FastDownwardK0Planner(cfg, install=install, translator=fd_translator),
            ))
    if "symbolic" in groups:
        for bkey in BUDGETS:
            specs.append(SolverSpec(SYM_NAMES[0], "symbolic", None, bkey, lambda: EpistemicAStar("max")))
            specs.append(SolverSpec(SYM_NAMES[1], "symbolic", None, bkey, lambda: EpistemicGBFS("add")))
    if "neural" in groups:
        n_specs, n_meta = _neural_specs(device)
        specs.extend(n_specs)
        meta["neural"] = n_meta
    return specs, meta


# ---------------------------------------------------------------------------
# Episodes
# ---------------------------------------------------------------------------
def episode_key(suite: str, idx: int, spec_name: str, seed: int | None, budget_key: str) -> str:
    return f"{suite}|{idx}|{spec_name}|{seed}|{budget_key}"


def run_episode(suite: str, idx: int, inst: Any, spec: SolverSpec, planner: BasePlanner) -> dict[str, Any]:
    budget = BUDGETS[spec.budget_key]
    gp = ground_problem(inst.problem)
    call_log = getattr(planner, "call_log", None)
    n_calls_before = len(call_log) if call_log is not None else 0
    res = ContingentClosedLoopRunner().run(
        inst.problem, inst.hidden_world, planner, budget=budget,
        seed=SUITE_SEEDS[suite] + idx, certify_unsolvable=True, certificate_budget=CERT_BUDGET,
    )
    expected = SolverStatus.SOLVED if inst.solvable else SolverStatus.UNSOLVABLE
    rec: dict[str, Any] = {
        "key": episode_key(suite, idx, spec.name, spec.seed, spec.budget_key),
        "suite": suite, "index": idx, "category": category_of(inst), "tier": inst.tier,
        "solvable": inst.solvable, "solver": spec.name, "group": spec.group, "seed": spec.seed,
        "budget": spec.budget_key, "status": res.status.value,
        "status_correct": res.status is expected,
        "wall_ms": round(res.elapsed_sec * 1000.0, 3), "cost": res.total_cost,
        "steps": len(res.trace.steps), "oracle_steps": res.oracle_steps,
        "action_steps": res.action_steps, "replans": res.replans,
        "nodes_expanded": res.nodes_expanded,
        "min_oracles": getattr(inst, "min_oracles", None),
    }
    verified = False
    verifier_errors: list[str] = []
    if res.status in (SolverStatus.SOLVED, SolverStatus.UNSOLVABLE):
        vr = verify_closed_loop_trace(
            inst.problem, res.trace, hidden_world=inst.hidden_world, certificate=res.certificate
        )
        verified = vr.valid
        verifier_errors = list(vr.errors[:2])
    rec["verified"] = verified
    rec["passed"] = bool(verified and res.status is expected)
    rec["verifier_errors"] = verifier_errors
    rec["excess_oracles"] = (
        res.oracle_steps - rec["min_oracles"]
        if (rec["passed"] and inst.tier == 2 and inst.solvable and rec["min_oracles"] is not None)
        else None
    )
    cert = res.certificate
    rec["unsolvable_claim"] = res.status is SolverStatus.UNSOLVABLE
    rec["certificate"] = None
    if rec["unsolvable_claim"]:
        info: dict[str, Any] = {"emitted": cert is not None, "emit_ms": round(res.certificate_emit_ms or 0.0, 3)}
        if cert is not None:
            chk = verify_certificate(cert, gp, root_state=res.trace.final_state)
            info.update({
                "kind": chk.kind, "size": chk.size, "valid": chk.valid,
                "verify_ms": round(chk.elapsed_ms, 3),
                "json_bytes": len(json.dumps(cert.to_dict(), separators=(",", ":"))),
                "covers_instance": chk.valid and certificate_covers_instance(res.trace, chk.kind),
            })
        rec["certificate"] = info
    if call_log is not None:
        calls = call_log[n_calls_before:]
        rec["fd"] = {
            "calls": len(calls),
            "translate_ms": round(sum(c.translate_sec for c in calls) * 1000.0, 3),
            "search_ms": round(sum(c.search_sec for c in calls) * 1000.0, 3),
            "exit_codes": [c.exit_code for c in calls],
        }
    return rec


def run_all(
    suites: dict[str, list[Any]],
    specs: list[SolverSpec],
    partial_path: Path,
    resume: bool,
    limit: int | None,
) -> list[dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if resume and partial_path.exists():
        for line in partial_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["key"]] = rec
        print(f"[resume] {len(done)} episodes already done", flush=True)
    elif partial_path.exists():
        partial_path.unlink()
    records: list[dict[str, Any]] = []
    total = sum(len(v[:limit] if limit else v) for v in suites.values()) * len(specs)
    t_start = time.perf_counter()
    n_new = 0
    with partial_path.open("a", encoding="utf-8") as fh:
        for spec in specs:
            planner = spec.factory()
            try:
                for suite, insts in suites.items():
                    for idx, inst in enumerate(insts[:limit] if limit else insts):
                        key = episode_key(suite, idx, spec.name, spec.seed, spec.budget_key)
                        if key in done:
                            records.append(done[key])
                            continue
                        rec = run_episode(suite, idx, inst, spec, planner)
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                        records.append(rec)
                        n_new += 1
                        if n_new % 25 == 0:
                            el = time.perf_counter() - t_start
                            print(f"[{len(records)}/{total}] {el:.0f}s  last={key} {rec['status']}", flush=True)
            finally:
                close = getattr(planner, "close", None)
                if close is not None:
                    close()
    return records


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (100.0 * max(0.0, centre - half), 100.0 * min(1.0, centre + half))


def _mean(xs: list[float]) -> float | None:
    return statistics.mean(xs) if xs else None


def _row_label(solver: str, budget: str) -> str:
    if solver in FD_NAMES:
        return f"{solver} [2 s]"
    return f"{solver} [{'2 s' if budget == 't2s' else '5k nodes'}]"


def summarize(records: list[dict[str, Any]], suites_order: tuple[str, ...]) -> dict[str, Any]:
    """Aggregate per (suite, solver, budget); neural rows pool seeds and add mean ± std."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(r["suite"], r["solver"], r["budget"])].append(r)
        groups[("overall", r["solver"], r["budget"])].append(r)
    rows = []
    for (suite, solver, budget), recs in groups.items():
        seeds = sorted({r["seed"] for r in recs if r["seed"] is not None})
        n_seeds = max(1, len(seeds))
        row: dict[str, Any] = {
            "suite": suite, "solver": solver, "budget": budget, "label": _row_label(solver, budget),
            "seeds": seeds, "episodes": len(recs),
        }
        for cat in CATEGORIES:
            cr = [r for r in recs if r["category"] == cat]
            row[cat] = {"passed": sum(r["passed"] for r in cr), "total": len(cr)}
        k = sum(r["passed"] for r in recs)
        row["all"] = {"passed": k, "total": len(recs), "pct": 100.0 * k / len(recs), "wilson95": wilson(k, len(recs))}
        if seeds:
            per_seed = []
            for s in seeds:
                sr = [r for r in recs if r["seed"] == s]
                per_seed.append(100.0 * sum(r["passed"] for r in sr) / len(sr))
            row["all"]["seed_pcts"] = per_seed
            row["all"]["seed_mean"] = statistics.mean(per_seed)
            row["all"]["seed_std"] = statistics.stdev(per_seed) if len(per_seed) > 1 else 0.0
        ex = [r["excess_oracles"] for r in recs if r["excess_oracles"] is not None]
        row["excess_oracles"] = _mean(ex)
        row["excess_oracles_n"] = len(ex)
        row["wall_ms_mean"] = _mean([r["wall_ms"] for r in recs])
        row["wall_ms_median"] = statistics.median([r["wall_ms"] for r in recs]) if recs else None
        row["timeouts"] = sum(r["status"] in ("TIMEOUT", "BUDGET_EXCEEDED") for r in recs)
        claims = [r for r in recs if r["unsolvable_claim"]]
        true_claims = [r for r in claims if not r["solvable"]]
        certs = [r["certificate"] for r in claims if r["certificate"] and r["certificate"].get("valid")]
        row["unsolv_claims"] = len(claims)
        row["unsolv_claims_on_solvable"] = len(claims) - len(true_claims)
        row["certified_claims"] = len(certs)
        row["cert_kinds"] = {kd: sum(c["kind"] == kd for c in certs) for kd in sorted({c["kind"] for c in certs})}
        row["cert_size_mean"] = _mean([c["size"] for c in certs])
        row["cert_verify_ms_mean"] = _mean([c["verify_ms"] for c in certs])
        row["cert_verify_ms_max"] = max([c["verify_ms"] for c in certs], default=None)
        row["cert_covers_instance"] = sum(bool(c.get("covers_instance")) for c in certs)
        fd = [r["fd"] for r in recs if "fd" in r]
        if fd:
            row["fd_translate_ms_mean"] = _mean([f["translate_ms"] for f in fd])
            row["fd_search_ms_mean"] = _mean([f["search_ms"] for f in fd])
            row["fd_calls_mean"] = _mean([f["calls"] for f in fd])
        row["n_seeds"] = n_seeds
        rows.append(row)
    return {"rows": rows, "certificates": certificate_stats(records)}


def certificate_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    claims = [r for r in records if r["unsolvable_claim"]]
    certs = [r["certificate"] for r in claims if r["certificate"] and r["certificate"].get("emitted")]
    valid = [c for c in certs if c.get("valid")]
    by_kind: dict[str, Any] = {}
    for kd in sorted({c["kind"] for c in valid}):
        cs = [c for c in valid if c["kind"] == kd]
        by_kind[kd] = {
            "count": len(cs),
            "size_mean": _mean([c["size"] for c in cs]),
            "size_max": max(c["size"] for c in cs),
            "verify_ms_mean": _mean([c["verify_ms"] for c in cs]),
            "verify_ms_median": statistics.median([c["verify_ms"] for c in cs]),
            "verify_ms_max": max(c["verify_ms"] for c in cs),
            "emit_ms_mean": _mean([c["emit_ms"] for c in cs]),
            "json_bytes_mean": _mean([c["json_bytes"] for c in cs]),
        }
    correct_claims = [r for r in claims if not r["solvable"]]
    return {
        "unsolvable_claims": len(claims),
        "claims_on_unsolvable_instances": len(correct_claims),
        "certificates_emitted": len(certs),
        "certificates_valid": len(valid),
        "certified_pct": 100.0 * len(valid) / len(claims) if claims else None,
        "certified_pct_on_unsolvable_instances": (
            100.0 * sum(1 for r in correct_claims if r["certificate"] and r["certificate"].get("valid"))
            / len(correct_claims) if correct_claims else None
        ),
        "covers_instance": sum(bool(c.get("covers_instance")) for c in valid),
        "size_mean": _mean([c["size"] for c in valid]),
        "verify_ms_mean": _mean([c["verify_ms"] for c in valid]),
        "verify_ms_median": statistics.median([c["verify_ms"] for c in valid]) if valid else None,
        "by_kind": by_kind,
    }


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def _fmt(x: float | None, nd: int = 2) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _num(x: float) -> str:
    """Seed-averaged counts: integers stay integers, everything else gets one decimal."""
    return f"{x:.0f}" if abs(x - round(x)) < 1e-9 else f"{x:.1f}"


def _frac(d: dict[str, int], n_seeds: int) -> str:
    if not d["total"]:
        return "—"
    if n_seeds > 1:
        return f"{d['passed'] / n_seeds:.1f}/{d['total'] // n_seeds}"
    return f"{d['passed']}/{d['total']}"


ROW_ORDER = [
    ("FD-K0 (LAMA-first)", "t2s"), ("FD-K0 (GBFS-FF)", "t2s"),
    ("EpistemicAStar(h_max)", "t2s"), ("EpistemicGBFS(h_add)", "t2s"),
    ("MinFeat_L6 Rollout+Fallback", "t2s"), ("MinFeat_L6 AdaptiveSearch(cert_only)", "t2s"),
    ("EpistemicAStar(h_max)", "n5000"), ("EpistemicGBFS(h_add)", "n5000"),
    ("MinFeat_L6 Rollout+Fallback", "n5000"), ("MinFeat_L6 AdaptiveSearch(cert_only)", "n5000"),
]


def render_markdown(payload: dict[str, Any]) -> str:
    rows = payload["summary"]["rows"]
    by = {(r["suite"], r["solver"], r["budget"]): r for r in rows}
    bench = payload["benchmark"]
    meta = payload["meta"]
    lines = ["# Milestone 5A — Scaled 184-Instance Evaluation with Standalone Certificates", ""]
    lines.append(
        f"- Benchmark: TEST d=3 ({bench['test_d3']['n']}), TEST d=4 ({bench['test_d4']['n']}), "
        f"ALIEN ({bench['alien']['n']}); total {sum(b['n'] for b in bench.values())} instances."
    )
    fd = meta.get("fast_downward")
    if fd:
        lines.append(
            f"- Fast Downward {fd['version']} (`{fd['search_binary']}`, native C++ search; translator "
            f"run {fd['translator']}). FD rows: 2 s wall-clock per episode including all translator "
            "and search calls across replans."
        )
    nm = meta.get("neural")
    if nm:
        lines.append(
            f"- MinFeat_L6: device `{nm['device']}` = **{nm['device_name']}**; seeds "
            f"{', '.join(nm['checkpoints'])}. Cells for MinFeat show the mean over seeds; "
            "ALL % shows mean ± std over seeds and a pooled Wilson 95% CI."
        )
    lines.append(f"- Host CPU: {meta.get('cpu', '?')}; Python {meta.get('python', '?')}.")
    lines.append(
        "- Budgets: `2 s` = 2 s wall-clock, 500k nodes; `5k nodes` = 5,000 expanded nodes, 10 s. "
        "Pass = the outcome matches ground truth AND `verify_closed_loop_trace` accepts it against "
        "the hidden world (SOLVED: goal reached by a legal trace; UNSOLVABLE: the instance is "
        "unsolvable in that world)."
    )
    lines.append(
        "- Excess Oracles: oracle queries beyond the instance's minimum, averaged over passed "
        "Tier-2 solvable episodes. Wall: mean closed-loop wall-clock per episode (certificate "
        "extraction excluded). Certified: UNSOLVABLE claims with a standalone certificate that "
        "passes `verify_certificate` (rooted at the final state)."
    )
    lines.append("")
    for suite in ("test_d3", "test_d4", "alien", "overall"):
        title = "Overall (184)" if suite == "overall" else f"{SUITE_LABELS[suite]} ({bench[suite]['n']})"
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| Solver [budget] | Tier-1 | Tier-2 Solv | Tier-2 Unsolv | ALL % (95% CI) | Excess Oracles "
            "| Wall ms (mean / median) | Timeouts | Unsolv claims (on solvable) | Certified claims | "
            "Avg cert size | Avg cert verify ms |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for solver, budget in ROW_ORDER:
            r = by.get((suite, solver, budget))
            if r is None:
                continue
            ns = len(r["seeds"]) or 1
            allp = r["all"]
            ci = allp["wilson95"]
            ci_s = f"[{ci[0]:.1f}, {ci[1]:.1f}]" if ci else ""
            if ns > 1:
                all_s = f"{allp['seed_mean']:.1f} ± {allp['seed_std']:.1f} {ci_s}"
            else:
                all_s = f"{allp['pct']:.1f} {ci_s}"
            kinds = ", ".join(f"{k}:{_num(v / ns)}" for k, v in r["cert_kinds"].items())
            lines.append(
                f"| {r['label']} | {_frac(r['Tier1-Observable'], ns)} | {_frac(r['Tier2-Solvable'], ns)} | "
                f"{_frac(r['Tier2-Unsolvable'], ns)} | {all_s} | {_fmt(r['excess_oracles'])} | "
                f"{_fmt(r['wall_ms_mean'], 0)} / {_fmt(r['wall_ms_median'], 0)} | {_num(r['timeouts'] / ns)} | "
                f"{_num(r['unsolv_claims'] / ns)} ({_num(r['unsolv_claims_on_solvable'] / ns)}) | "
                f"{_num(r['certified_claims'] / ns)}{(' — ' + kinds) if kinds else ''} | "
                f"{_fmt(r['cert_size_mean'], 0)} | {_fmt(r['cert_verify_ms_mean'])} |"
            )
        lines.append("")
    # FD timing split
    fd_rows = [r for r in rows if r["solver"] in FD_NAMES and r["suite"] == "overall"]
    if fd_rows:
        lines.append("## Fast Downward time split (overall, per episode)")
        lines.append("")
        lines.append("| Solver | FD calls / episode | Translator ms | C++ search ms | Wall ms |")
        lines.append("|---|---|---|---|---|")
        for r in fd_rows:
            lines.append(
                f"| {r['solver']} | {_fmt(r['fd_calls_mean'])} | {_fmt(r['fd_translate_ms_mean'], 1)} | "
                f"{_fmt(r['fd_search_ms_mean'], 1)} | {_fmt(r['wall_ms_mean'], 1)} |"
            )
        tb = meta.get("fd_translator_benchmark")
        if tb:
            lines.append("")
            lines.append(
                f"Translator benchmark on {tb['tasks']} K0 tasks: in-process {tb['inprocess_ms_mean']:.1f} ms "
                f"vs. `python -m fast_downward.translate` subprocess {tb['subprocess_ms_mean']:.1f} ms per call "
                f"(identical SAS output: {tb['identical_output']})."
            )
        lines.append("")
    cs = payload["summary"]["certificates"]
    lines.append("## Standalone unsolvability certificates (all solvers, all budgets)")
    lines.append("")
    lines.append(
        f"- UNSOLVABLE claims: {cs['unsolvable_claims']} ({cs['claims_on_unsolvable_instances']} on truly "
        f"unsolvable instances). Valid standalone certificates: {cs['certificates_valid']} "
        f"({_fmt(cs['certified_pct'], 1)}% of claims; {_fmt(cs['certified_pct_on_unsolvable_instances'], 1)}% "
        "of claims on unsolvable instances)."
    )
    lines.append(
        f"- Mean size {_fmt(cs['size_mean'], 1)}; independent verification mean "
        f"{_fmt(cs['verify_ms_mean'])} ms, median {_fmt(cs['verify_ms_median'])} ms. "
        f"Certificates that also prove the whole instance unsolvable (sensing-only prefix, weak kind): "
        f"{cs['covers_instance']}."
    )
    lines.append("")
    lines.append("| Kind | Count | Size mean (max) | Verify ms mean / median / max | Emit ms mean | JSON bytes mean |")
    lines.append("|---|---|---|---|---|---|")
    for kd, st in cs["by_kind"].items():
        unit = "literals" if kd == "FactClosure" else "states"
        lines.append(
            f"| {kd} | {st['count']} | {st['size_mean']:.1f} ({st['size_max']}) {unit} | "
            f"{st['verify_ms_mean']:.2f} / {st['verify_ms_median']:.2f} / {st['verify_ms_max']:.2f} | "
            f"{st['emit_ms_mean']:.1f} | {st['json_bytes_mean']:.0f} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Translator micro-benchmark
# ---------------------------------------------------------------------------
def translator_benchmark(suites: dict[str, list[Any]], n_tasks: int = 6) -> dict[str, Any]:
    import tempfile

    from benchmarks.fd_k0_baseline import compile_k0, find_fast_downward, run_fast_downward

    install = find_fast_downward()
    picks = [suites[s][i] for s in SUITES for i in (0, len(suites[s]) // 2)][:n_tasks]
    t_in: list[float] = []
    t_sub: list[float] = []
    identical = True
    for inst in picks:
        gp = ground_problem(inst.problem)
        comp = compile_k0(inst.problem, gp.initial_state, gp)
        outs = []
        for mode, acc in (("inprocess", t_in), ("subprocess", t_sub)):
            with tempfile.TemporaryDirectory() as tmp:
                stats, _plan = run_fast_downward(comp, "gbfs-ff", install, 60.0, Path(tmp), translator=mode)
                acc.append(stats.translate_sec * 1000.0)
                outs.append((Path(tmp) / "output.sas").read_text(encoding="utf-8"))
        identical &= outs[0] == outs[1]
    return {
        "tasks": len(picks), "inprocess_ms_mean": statistics.mean(t_in),
        "subprocess_ms_mean": statistics.mean(t_sub), "identical_output": identical,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--groups", default="fd,symbolic,neural", help="comma list of fd,symbolic,neural")
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--limit", type=int, default=None, help="first N instances per suite (smoke runs)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fd-translator", default="inprocess", choices=("inprocess", "subprocess"))
    ap.add_argument("--out", default="results/m5a_scaled_eval")
    ap.add_argument("--partial", default=None, help="episode log (default: <out>.partial.jsonl)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--merge", nargs="*", default=None, help="extra partial jsonl files to merge")
    ap.add_argument("--rerender", default=None, help="rebuild <out>.md from this JSON and exit")
    args = ap.parse_args(argv)

    out = Path(args.out)
    if args.rerender:
        payload = json.loads(Path(args.rerender).read_text(encoding="utf-8"))
        out.with_suffix(".md").write_text(render_markdown(payload), encoding="utf-8")
        return 0

    suites_all = build_benchmark()
    keep = [s for s in args.suites.split(",") if s]
    suites = {k: suites_all[k] for k in keep}
    groups = {g for g in args.groups.split(",") if g}
    specs, meta = build_specs(groups, args.device, args.fd_translator)
    meta.update({
        "cpu": platform.processor() or platform.machine(), "python": platform.python_version(),
        "platform": platform.platform(terse=True), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "argv": sys.argv[1:] if argv is None else argv,
    })
    partial = Path(args.partial) if args.partial else out.with_suffix(".partial.jsonl")
    partial.parent.mkdir(parents=True, exist_ok=True)
    records = run_all(suites, specs, partial, args.resume, args.limit)
    for extra in args.merge or ():
        for line in Path(extra).read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    uniq: dict[str, dict[str, Any]] = {r["key"]: r for r in records}
    records = list(uniq.values())
    if "fd" in groups:
        meta["fd_translator_benchmark"] = translator_benchmark(suites_all)
    payload = {
        "meta": meta,
        "benchmark": describe_benchmark(suites_all),
        "budgets": {k: {"max_nodes": b.max_nodes, "max_time_sec": b.max_time_sec} for k, b in BUDGETS.items()},
        "certificate_budget": {"max_states": CERT_BUDGET.max_states, "max_time_sec": CERT_BUDGET.max_time_sec},
        "summary": summarize(records, tuple(keep)),
        "episodes": records,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    out.with_suffix(".md").write_text(render_markdown(payload), encoding="utf-8")
    print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.md')}", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    raise SystemExit(main())
