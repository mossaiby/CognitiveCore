"""Milestone 3A: Anti-Shortcut Audit (Alien Domains), VAL Probe Calibration & Ablations.

Reuses cached TRAIN/VAL datasets (`data/m2_train.pt`, `data/m2_val.pt`), NEVER touches
`Split.TEST` or `ALIEN` during training, checkpoint selection, or threshold calibration,
and evaluates frozen M2, 3-seed Full models, minimal-feature ablation, and depth-1 ablation.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from formal_core.alien_domains import ALIEN_DOMAIN_NAMES, AlienInstance, generate_alien_suite
from formal_core.generator import BenchmarkGenerator, Split
from formal_core.kernel import ground_problem
from formal_core.solvers import (
    BasePlanner,
    BlindBFS,
    ClosedLoopResult,
    ContingentClosedLoopRunner,
    EpistemicAStar,
    EpistemicGBFS,
    SolverBudget,
    SolverStatus,
)
from formal_core.verifier import verify_closed_loop_trace
from neural_core.eval_m2 import evaluate_protocol, format_eval_markdown
from neural_core.graph import ProblemGraphTemplate
from neural_core.search import (
    AdaptiveNeuralPolicySearch,
    NeuralGuidedGBFS,
    NeuralPolicyRollout,
)
from neural_core.train import load_checkpoint, resolve_device, train_epistemic_core


def _warmup_model_on(
    model: Any,
    sample_problem: Any,
    device: torch.device,
) -> None:
    gp0 = ground_problem(sample_problem)
    f_mode = getattr(model, "feature_mode", "full")
    tmpl0 = ProblemGraphTemplate(gp0, feature_mode=f_mode)
    with torch.inference_mode():
        _ = model(tmpl0.encode_states_batch([gp0.initial_state], device=device))


def calibrate_tau_unsolv_on_val(
    *,
    checkpoint_path: str | Path = "checkpoints/epistemic_core_m2.pt",
    device: str = "auto",
    seed: int = 3100,
    taus: tuple[float, ...] = (0.15, 0.25, 0.35, 0.50),
    probe_heuristics: tuple[str, ...] = ("max", "add"),
) -> dict[str, Any]:
    """Calibrate `tau_unsolv` & probe heuristic strictly on `Split.VAL` (never TEST or ALIEN)."""
    dev = resolve_device(device)
    model, _ = load_checkpoint(checkpoint_path, device=dev)
    gen = BenchmarkGenerator()

    val_instances: list[Any] = []
    for d_idx, diff in enumerate((2, 3)):
        val_instances.extend(
            gen.generate_dataset(
                seed=seed + d_idx * 100,
                split=Split.VAL,
                num_tier1=4,
                num_tier2_solvable=6,
                num_tier2_unsolvable=4,
                difficulty=diff,
            )
        )

    _warmup_model_on(model, val_instances[0].problem, dev)
    budget = SolverBudget(max_nodes=5_000, max_time_sec=5.0)
    runner = ContingentClosedLoopRunner()

    candidates: list[dict[str, Any]] = []
    # Include unprobed rollout baseline for reference
    base_planner = NeuralPolicyRollout(model=model, device=dev)
    eval_list: list[tuple[float | None, str, BasePlanner]] = [(None, "none", base_planner)]
    for h_mode in probe_heuristics:
        for tau in taus:
            eval_list.append(
                (
                    tau,
                    h_mode,
                    AdaptiveNeuralPolicySearch(
                        model=model,
                        device=dev,
                        tau_unsolv=tau,
                        probe_max_nodes=400,
                        probe_max_time_sec=0.15,
                        probe_heuristic=h_mode,
                    ),
                )
            )

    for tau_val, h_mode, planner in eval_list:
        t1_ok = t2s_ok = t2u_ok = 0
        t1_n = t2s_n = t2u_n = 0
        t2s_time = 0.0
        t2u_time = 0.0
        all_time = 0.0
        nodes_sum = 0
        ex_sum = 0
        ex_n = 0

        for idx, inst in enumerate(val_instances):
            res: ClosedLoopResult = runner.run(
                inst.problem, inst.hidden_world, planner, budget=budget, seed=seed + idx
            )
            expected = SolverStatus.SOLVED if inst.solvable else SolverStatus.UNSOLVABLE
            ok = res.status is expected
            if ok:
                vr = verify_closed_loop_trace(
                    inst.problem, res.trace, hidden_world=inst.hidden_world
                )
                assert vr.valid, f"VAL calibration soundness failed: {vr.errors}"
            ms = res.elapsed_sec * 1000.0
            all_time += ms
            nodes_sum += res.nodes_expanded
            if inst.tier == 1:
                t1_n += 1
                t1_ok += int(ok)
            elif inst.solvable:
                t2s_n += 1
                t2s_ok += int(ok)
                t2s_time += ms
                if ok and inst.min_oracles is not None:
                    ex_sum += res.oracle_steps - inst.min_oracles
                    ex_n += 1
            else:
                t2u_n += 1
                t2u_ok += int(ok)
                t2u_time += ms

        total = len(val_instances)
        passed = t1_ok + t2s_ok + t2u_ok
        solve_rate = passed / total
        avg_ms = all_time / total
        # Prioritize overall solve/proof accuracy, breaking ties cleanly by lower wall-clock latency
        calib_score = solve_rate * 100.0 - 0.002 * avg_ms
        candidates.append(
            {
                "tau_unsolv": tau_val,
                "probe_heuristic": h_mode,
                "passed": passed,
                "total": total,
                "solve_rate": round(solve_rate, 4),
                "tier1_passed": f"{t1_ok}/{t1_n}",
                "tier2_solv_passed": f"{t2s_ok}/{t2s_n}",
                "tier2_unsolv_passed": f"{t2u_ok}/{t2u_n}",
                "avg_ms_all": round(avg_ms, 2),
                "avg_ms_t2_solv": round(t2s_time / max(1, t2s_n), 2),
                "avg_ms_t2_unsolv": round(t2u_time / max(1, t2u_n), 2),
                "avg_nodes": round(nodes_sum / total, 2),
                "excess_oracles": round(ex_sum / ex_n, 2) if ex_n > 0 else 0.0,
                "calib_score": round(calib_score, 4),
            }
        )

    probed_only = [c for c in candidates if c["tau_unsolv"] is not None]
    best = max(probed_only, key=lambda c: c["calib_score"])
    return {
        "split": Split.VAL.value,
        "val_instances": len(val_instances),
        "best_tau_unsolv": best["tau_unsolv"],
        "best_probe_heuristic": best["probe_heuristic"],
        "candidates": candidates,
    }


def evaluate_alien_aggregate_and_per_domain(
    *,
    instances: tuple[AlienInstance, ...],
    solvers: list[BasePlanner],
    budget: SolverBudget,
    seed: int,
    label: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute BOTH aggregate and per-domain ALIEN tables in a SINGLE solver pass."""
    runner = ContingentClosedLoopRunner()
    agg_cat: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "success": 0,
            "verified": 0,
            "budget_or_timeout": 0,
            "cost_sum": 0,
            "steps_sum": 0,
            "oracles_sum": 0,
            "excess_oracles_sum": 0,
            "excess_oracles_count": 0,
            "nodes_sum": 0,
            "time_ms_sum": 0.0,
            "success_denom": 0,
        }
    )
    agg_dom: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "t1_ok": 0,
            "t1_n": 0,
            "t2s_ok": 0,
            "t2s_n": 0,
            "t2u_ok": 0,
            "t2u_n": 0,
            "verified": 0,
            "total": 0,
            "nodes_sum": 0,
            "time_ms_sum": 0.0,
            "ex_orc_sum": 0,
            "ex_orc_n": 0,
        }
    )

    for idx, inst in enumerate(instances):
        cat = "Tier1-Observable" if inst.tier == 1 else ("Tier2-Solvable" if inst.solvable else "Tier2-Unsolvable")
        min_orc = inst.min_oracles if (inst.tier == 2 and inst.solvable) else None
        for solver in solvers:
            res: ClosedLoopResult = runner.run(
                inst.problem, inst.hidden_world, solver, budget=budget, seed=seed + idx
            )
            expected = SolverStatus.SOLVED if inst.solvable else SolverStatus.UNSOLVABLE
            ok = res.status is expected
            v_ok = False
            if res.status in (SolverStatus.SOLVED, SolverStatus.UNSOLVABLE):
                vr = verify_closed_loop_trace(
                    inst.problem, res.trace, hidden_world=inst.hidden_world
                )
                v_ok = vr.valid and ok

            ex_orc = (res.oracle_steps - min_orc) if (min_orc is not None and ok) else None
            ms = res.elapsed_sec * 1000.0
            for bkey in ((cat, res.solver_name), ("ALL", res.solver_name)):
                bc = agg_cat[bkey]
                bc["total"] += 1
                bc["nodes_sum"] += res.nodes_expanded
                bc["time_ms_sum"] += ms
                if ok:
                    bc["success"] += 1
                    bc["success_denom"] += 1
                    bc["cost_sum"] += res.total_cost
                    bc["steps_sum"] += len(res.trace.steps)
                    bc["oracles_sum"] += res.oracle_steps
                if res.status in (SolverStatus.BUDGET_EXCEEDED, SolverStatus.TIMEOUT):
                    bc["budget_or_timeout"] += 1
                if v_ok:
                    bc["verified"] += 1
                if ex_orc is not None:
                    bc["excess_oracles_sum"] += ex_orc
                    bc["excess_oracles_count"] += 1

            bd = agg_dom[(inst.domain_family, res.solver_name)]
            bd["total"] += 1
            bd["nodes_sum"] += res.nodes_expanded
            bd["time_ms_sum"] += ms
            if v_ok:
                bd["verified"] += 1
            if inst.tier == 1:
                bd["t1_n"] += 1
                bd["t1_ok"] += int(ok)
            elif inst.solvable:
                bd["t2s_n"] += 1
                bd["t2s_ok"] += int(ok)
                if ex_orc is not None:
                    bd["ex_orc_sum"] += ex_orc
                    bd["ex_orc_n"] += 1
            else:
                bd["t2u_n"] += 1
                bd["t2u_ok"] += int(ok)

    cat_order = {"Tier1-Observable": 0, "Tier2-Solvable": 1, "Tier2-Unsolvable": 2, "ALL": 3}
    solver_order = {s.name: idx for idx, s in enumerate(solvers)}
    cat_rows: list[dict[str, Any]] = []
    for (cat, sname), st in sorted(
        agg_cat.items(), key=lambda kv: (cat_order.get(kv[0][0], 99), solver_order.get(kv[0][1], 99))
    ):
        total = st["total"]
        denom = st["success_denom"]
        ex_n = st["excess_oracles_count"]
        cat_rows.append(
            {
                "category": cat,
                "solver": sname,
                "total": total,
                "passed": st["success"],
                "verified": st["verified"],
                "budget_or_timeout": st["budget_or_timeout"],
                "avg_cost": round(st["cost_sum"] / denom, 2) if denom > 0 else None,
                "avg_steps": round(st["steps_sum"] / denom, 2) if denom > 0 else None,
                "avg_oracles": round(st["oracles_sum"] / denom, 2) if denom > 0 else None,
                "avg_excess_oracles": round(st["excess_oracles_sum"] / ex_n, 2) if ex_n > 0 else None,
                "avg_nodes": round(st["nodes_sum"] / total, 2) if total > 0 else 0.0,
                "avg_time_ms": round(st["time_ms_sum"] / total, 2) if total > 0 else 0.0,
            }
        )

    dom_rows: list[dict[str, Any]] = []
    for dom_name in ALIEN_DOMAIN_NAMES:
        for solver in solvers:
            b = agg_dom[(dom_name, solver.name)]
            passed = b["t1_ok"] + b["t2s_ok"] + b["t2u_ok"]
            ex_n = b["ex_orc_n"]
            dom_rows.append(
                {
                    "domain": dom_name,
                    "solver": solver.name,
                    "passed": passed,
                    "total": b["total"],
                    "verified": b["verified"],
                    "tier1": f"{b['t1_ok']}/{b['t1_n']}",
                    "tier2_solv": f"{b['t2s_ok']}/{b['t2s_n']}",
                    "tier2_unsolv": f"{b['t2u_ok']}/{b['t2u_n']}",
                    "avg_excess_oracles": round(b["ex_orc_sum"] / ex_n, 2) if ex_n > 0 else None,
                    "avg_nodes": round(b["nodes_sum"] / max(1, b["total"]), 2),
                    "avg_time_ms": round(b["time_ms_sum"] / max(1, b["total"]), 2),
                }
            )
    return (
        {
            "protocol": label,
            "budget": {"max_nodes": budget.max_nodes, "max_time_sec": budget.max_time_sec},
            "rows": cat_rows,
        },
        dom_rows,
    )


def format_alien_domain_markdown(rows: list[dict[str, Any]]) -> str:
    """Render per-domain alien audit table as compact Markdown."""
    lines = [
        "| Domain | Solver | Passed | Tier1 | Tier2-Solv | Tier2-Unsolv | Excess Oracles | Avg Nodes | Avg Time (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        e_str = f"{r['avg_excess_oracles']:.2f}" if r["avg_excess_oracles"] is not None else "-"
        lines.append(
            f"| {r['domain']} | {r['solver']} | {r['passed']}/{r['total']} | "
            f"{r['tier1']} | {r['tier2_solv']} | {r['tier2_unsolv']} | "
            f"{e_str} | {r['avg_nodes']:.1f} | {r['avg_time_ms']:.1f} |"
        )
    return "\n".join(lines)


def train_m3a_models(
    *,
    device: str = "auto",
    epochs: int = 20,
    skip_existing: bool = True,
) -> dict[str, Any]:
    """Train the 4 new M3A checkpoints strictly on cached TRAIN/VAL datasets."""
    specs = [
        {
            "key": "ablation_min_feat",
            "checkpoint": "checkpoints/m3a_ablation_min_feat.pt",
            "summary": "results/m3a_train_ablation_min_feat.json",
            "seed": 42,
            "num_layers": 6,
            "feature_mode": "minimal",
        },
        {
            "key": "ablation_depth1",
            "checkpoint": "checkpoints/m3a_ablation_depth1.pt",
            "summary": "results/m3a_train_ablation_depth1.json",
            "seed": 42,
            "num_layers": 1,
            "feature_mode": "full",
        },
        {
            "key": "full_seed101",
            "checkpoint": "checkpoints/m3a_full_seed101.pt",
            "summary": "results/m3a_train_full_seed101.json",
            "seed": 101,
            "num_layers": 6,
            "feature_mode": "full",
        },
        {
            "key": "full_seed202",
            "checkpoint": "checkpoints/m3a_full_seed202.pt",
            "summary": "results/m3a_train_full_seed202.json",
            "seed": 202,
            "num_layers": 6,
            "feature_mode": "full",
        },
    ]

    train_logs: dict[str, Any] = {}
    for sp in specs:
        ckpt_p = Path(sp["checkpoint"])
        sum_p = Path(sp["summary"])
        if skip_existing and ckpt_p.exists() and sum_p.exists():
            print(f"[Train] Skipping existing {sp['key']} -> {ckpt_p}")
            train_logs[sp["key"]] = json.loads(sum_p.read_text(encoding="utf-8"))
            continue

        print(
            f"\n[Train] Starting {sp['key']}: seed={sp['seed']} layers={sp['num_layers']} "
            f"features={sp['feature_mode']} epochs={epochs}"
        )
        summary = train_epistemic_core(
            train_data_path="data/m2_train.pt",
            val_data_path="data/m2_val.pt",
            checkpoint_path=ckpt_p,
            seed=sp["seed"],
            epochs=epochs,
            batch_size=64,
            lr=1e-3,
            hidden_dim=128,
            num_layers=sp["num_layers"],
            rel_dim=8,
            device=device,
            rebuild_data=False,
            val_search_every=4,
            train_scale="full",
            feature_mode=sp["feature_mode"],  # type: ignore[arg-type]
        )
        sum_p.parent.mkdir(parents=True, exist_ok=True)
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        train_logs[sp["key"]] = summary
    return train_logs


def _extract_row_metrics(rows: list[dict[str, Any]], solver_name: str, cat: str) -> dict[str, Any] | None:
    for r in rows:
        if r["solver"] == solver_name and r["category"] == cat:
            return r
    return None


def _summarize_model_on_suite(
    *,
    label: str,
    model_path: str | Path,
    instances: tuple[Any, ...],
    seed: int,
    tau_unsolv: float,
    probe_heuristic: str,
    device: torch.device,
) -> dict[str, Any]:
    model, ckpt_meta = load_checkpoint(model_path, device=device)
    _warmup_model_on(model, instances[0].problem, device)
    solvers: list[BasePlanner] = [
        NeuralPolicyRollout(model=model, device=device, name="Rollout+Fallback"),
        AdaptiveNeuralPolicySearch(
            model=model,
            device=device,
            tau_unsolv=tau_unsolv,
            probe_max_nodes=400,
            probe_max_time_sec=0.15,
            probe_heuristic=probe_heuristic,
            name="AdaptiveSearch",
        ),
    ]
    p_nodes = evaluate_protocol(
        instances=instances,
        solvers=solvers,
        budget=SolverBudget(max_nodes=5_000, max_time_sec=10.0),
        seed=seed,
        label=f"{label}_n5000",
    )
    p_t20 = evaluate_protocol(
        instances=instances,
        solvers=solvers,
        budget=SolverBudget(max_nodes=500_000, max_time_sec=2.0),
        seed=seed,
        label=f"{label}_t2s",
    )
    return {
        "checkpoint": str(model_path),
        "param_count": ckpt_meta.get("param_count", model.count_parameters()),
        "n5000": p_nodes,
        "t2s": p_t20,
    }


def _agg_mean_std(vals: list[float]) -> str:
    if not vals:
        return "-"
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.2f} ± {sd:.2f}"


def run_full_m3a_audit(
    *,
    device: str = "auto",
    tau_override: float | None = None,
    probe_heuristic_override: str | None = None,
    epochs: int = 20,
    skip_train: bool = False,
    reuse_step2_path: str | Path | None = None,
    output_json: str | Path = "results/m3a_audit.json",
) -> dict[str, Any]:
    dev = resolve_device(device)
    t0_all = time.perf_counter()

    # 1. Calibrate tau_unsolv strictly on Split.VAL (reuse cached calibration if explicitly overridden)
    calib_cache_p = Path("results/m3a_val_calib.json")
    if tau_override is not None and probe_heuristic_override is not None and calib_cache_p.exists():
        calib = json.loads(calib_cache_p.read_text(encoding="utf-8"))
        tau = float(tau_override)
        p_heur = str(probe_heuristic_override)
        print(f"\n=== Step 1: Using calibrated VAL config (tau={tau}, probe={p_heur}) from {calib_cache_p} ===")
    else:
        print("\n=== Step 1: Calibrating AdaptiveNeuralPolicySearch on Split.VAL ===")
        calib = calibrate_tau_unsolv_on_val(device=str(dev))
        calib_cache_p.parent.mkdir(parents=True, exist_ok=True)
        calib_cache_p.write_text(json.dumps(calib, indent=2), encoding="utf-8")
        tau = tau_override if tau_override is not None else float(calib["best_tau_unsolv"])
        p_heur = probe_heuristic_override if probe_heuristic_override is not None else str(calib["best_probe_heuristic"])
        print(f"[Calib] Best VAL config: tau_unsolv={tau}, probe_heuristic={p_heur}")
        for c in calib["candidates"]:
            print("  ", c)

    gen = BenchmarkGenerator()
    alien_suite = generate_alien_suite(seed=700)
    test_suites = {
        3: gen.generate_dataset(
            seed=42, split=Split.TEST, num_tier1=10, num_tier2_solvable=10, num_tier2_unsolvable=6, difficulty=3
        ),
        4: gen.generate_dataset(
            seed=42, split=Split.TEST, num_tier1=10, num_tier2_solvable=10, num_tier2_unsolvable=6, difficulty=4
        ),
    }

    if reuse_step2_path is not None and Path(reuse_step2_path).exists():
        prev = json.loads(Path(reuse_step2_path).read_text(encoding="utf-8"))
        frozen_test_eval = prev["frozen_m2_test"]
        frozen_alien_payload = prev["frozen_m2_alien"]
        print(f"\n=== Step 2: Reusing Frozen M2 Audit from {reuse_step2_path} ===")
    else:
        print(f"\n=== Step 2: Frozen M2 Zero-Shot Audit (tau={tau}, probe={p_heur}) ===")
        m2_model, _ = load_checkpoint("checkpoints/epistemic_core_m2.pt", device=dev)
        _warmup_model_on(m2_model, alien_suite[0].problem, dev)

        audit_solvers: list[BasePlanner] = [
            BlindBFS(),
            EpistemicAStar(heuristic_mode="max"),
            EpistemicGBFS(heuristic_mode="add"),
            NeuralGuidedGBFS(model=m2_model, device=dev),
            NeuralPolicyRollout(model=m2_model, device=dev),
            AdaptiveNeuralPolicySearch(
                model=m2_model,
                device=dev,
                tau_unsolv=tau,
                probe_max_nodes=400,
                probe_max_time_sec=0.15,
                probe_heuristic=p_heur,
            ),
        ]

        frozen_test_eval = {}
        for diff, insts in test_suites.items():
            n5k = evaluate_protocol(
                instances=insts,
                solvers=audit_solvers,
                budget=SolverBudget(max_nodes=5_000, max_time_sec=10.0),
                seed=42,
                label=f"frozen_m2_test_d{diff}_n5000",
            )
            t2s = evaluate_protocol(
                instances=insts,
                solvers=audit_solvers,
                budget=SolverBudget(max_nodes=500_000, max_time_sec=2.0),
                seed=42,
                label=f"frozen_m2_test_d{diff}_t2s",
            )
            frozen_test_eval[f"difficulty_{diff}"] = {"equal_node_5000": n5k, "wall_clock_2_0s": t2s}
            print(f"\n--- Frozen M2 Split.TEST diff={diff} (max_nodes=5000) ---")
            print(format_eval_markdown(n5k))
            print(f"\n--- Frozen M2 Split.TEST diff={diff} (max_time=2.0s) ---")
            print(format_eval_markdown(t2s))

        alien_n5k, alien_dom_n5k = evaluate_alien_aggregate_and_per_domain(
            instances=alien_suite,
            solvers=audit_solvers,
            budget=SolverBudget(max_nodes=5_000, max_time_sec=10.0),
            seed=700,
            label="frozen_m2_alien_n5000",
        )
        alien_t2s, alien_dom_t2s = evaluate_alien_aggregate_and_per_domain(
            instances=alien_suite,
            solvers=audit_solvers,
            budget=SolverBudget(max_nodes=500_000, max_time_sec=2.0),
            seed=700,
            label="frozen_m2_alien_t2s",
        )
        frozen_alien_payload = {
            "equal_node_5000": alien_n5k,
            "wall_clock_2_0s": alien_t2s,
            "per_domain_5000": alien_dom_n5k,
            "per_domain_2_0s": alien_dom_t2s,
        }
        print("\n--- Frozen M2 ALIEN Aggregate (max_nodes=5000) ---")
        print(format_eval_markdown(alien_n5k))
        print("\n--- Frozen M2 ALIEN Per-Domain (max_nodes=5000) ---")
        print(format_alien_domain_markdown(alien_dom_n5k))
        print("\n--- Frozen M2 ALIEN Aggregate (max_time=2.0s) ---")
        print(format_eval_markdown(alien_t2s))

    # 3. Train M3A ablations + multi-seed models (unless skip_train)
    print("\n=== Step 3: Multi-Seed & Ablation Training (TRAIN/VAL only) ===")
    train_logs = train_m3a_models(device=str(dev), epochs=epochs, skip_existing=True)
    if skip_train:
        # Already skipped any existing checkpoints above; ensure missing checkpoints aren't trained
        pass

    # 4. Evaluate ALL 5 models cleanly across TEST diff=3,4 and ALIEN
    print("\n=== Step 4: Multi-Seed & Ablation Evaluation ===")
    model_paths = {
        "full_seed42": "checkpoints/epistemic_core_m2.pt",
        "full_seed101": "checkpoints/m3a_full_seed101.pt",
        "full_seed202": "checkpoints/m3a_full_seed202.pt",
        "ablation_min_feat": "checkpoints/m3a_ablation_min_feat.pt",
        "ablation_depth1": "checkpoints/m3a_ablation_depth1.pt",
    }
    ablation_eval: dict[str, Any] = {}
    for m_name, ckpt in model_paths.items():
        if not Path(ckpt).exists():
            print(f"[Warn] Missing checkpoint {ckpt}, skipping {m_name}")
            continue
        print(f"[Eval] Running {m_name} ({ckpt}) across TEST d=3,4 and ALIEN...", flush=True)
        ablation_eval[m_name] = {
            "test_d3": _summarize_model_on_suite(
                label=f"{m_name}_d3",
                model_path=ckpt,
                instances=test_suites[3],
                seed=42,
                tau_unsolv=tau,
                probe_heuristic=p_heur,
                device=dev,
            ),
            "test_d4": _summarize_model_on_suite(
                label=f"{m_name}_d4",
                model_path=ckpt,
                instances=test_suites[4],
                seed=42,
                tau_unsolv=tau,
                probe_heuristic=p_heur,
                device=dev,
            ),
            "alien": _summarize_model_on_suite(
                label=f"{m_name}_alien",
                model_path=ckpt,
                instances=alien_suite,
                seed=700,
                tau_unsolv=tau,
                probe_heuristic=p_heur,
                device=dev,
            ),
        }

    # Summarize Full (3 seeds) mean ± std vs ablations
    summary_rows: list[dict[str, Any]] = []
    full_keys = [k for k in ("full_seed42", "full_seed101", "full_seed202") if k in ablation_eval]
    for suite_key in ("test_d3", "test_d4", "alien"):
        for budget_key in ("n5000", "t2s"):
            for solver_key in ("Rollout+Fallback", "AdaptiveSearch"):
                if full_keys:
                    t2s_rates = []
                    all_rates = []
                    ex_orcs = []
                    nodes = []
                    times = []
                    for fk in full_keys:
                        rows = ablation_eval[fk][suite_key][budget_key]["rows"]
                        r_t2s = _extract_row_metrics(rows, solver_key, "Tier2-Solvable")
                        r_all = _extract_row_metrics(rows, solver_key, "ALL")
                        if r_t2s:
                            t2s_rates.append(100.0 * r_t2s["passed"] / r_t2s["total"])
                            if r_t2s["avg_excess_oracles"] is not None:
                                ex_orcs.append(float(r_t2s["avg_excess_oracles"]))
                        if r_all:
                            all_rates.append(100.0 * r_all["passed"] / r_all["total"])
                            nodes.append(float(r_all["avg_nodes"]))
                            times.append(float(r_all["avg_time_ms"]))
                    summary_rows.append(
                        {
                            "suite": suite_key,
                            "budget": budget_key,
                            "solver": solver_key,
                            "variant": f"Full_L6 ({len(full_keys)} seeds)",
                            "tier2_solv_pct": _agg_mean_std(t2s_rates),
                            "all_pct": _agg_mean_std(all_rates),
                            "excess_oracles": _agg_mean_std(ex_orcs),
                            "avg_nodes": _agg_mean_std(nodes),
                            "avg_time_ms": _agg_mean_std(times),
                        }
                    )
                for abl_key, abl_lbl in (
                    ("ablation_min_feat", "MinFeat_L6 (seed42)"),
                    ("ablation_depth1", "Shallow_L1 (seed42)"),
                ):
                    if abl_key not in ablation_eval:
                        continue
                    rows = ablation_eval[abl_key][suite_key][budget_key]["rows"]
                    r_t2s = _extract_row_metrics(rows, solver_key, "Tier2-Solvable")
                    r_all = _extract_row_metrics(rows, solver_key, "ALL")
                    summary_rows.append(
                        {
                            "suite": suite_key,
                            "budget": budget_key,
                            "solver": solver_key,
                            "variant": abl_lbl,
                            "tier2_solv_pct": f"{100.0 * r_t2s['passed'] / r_t2s['total']:.2f}" if r_t2s else "-",
                            "all_pct": f"{100.0 * r_all['passed'] / r_all['total']:.2f}" if r_all else "-",
                            "excess_oracles": (
                                f"{r_t2s['avg_excess_oracles']:.2f}"
                                if (r_t2s and r_t2s["avg_excess_oracles"] is not None)
                                else "-"
                            ),
                            "avg_nodes": f"{r_all['avg_nodes']:.2f}" if r_all else "-",
                            "avg_time_ms": f"{r_all['avg_time_ms']:.2f}" if r_all else "-",
                        }
                    )

    out_payload = {
        "device": str(dev),
        "wall_sec": round(time.perf_counter() - t0_all, 2),
        "val_calibration": calib,
        "chosen_tau_unsolv": tau,
        "chosen_probe_heuristic": p_heur,
        "frozen_m2_test": frozen_test_eval,
        "frozen_m2_alien": frozen_alien_payload,
        "train_summaries": {
            k: {
                "param_count": v.get("param_count"),
                "train_wall_sec": v.get("train_wall_sec"),
                "best_val_metrics": v.get("best_val_metrics"),
                "alpha_renaming_max_diff": v.get("alpha_renaming_max_diff"),
            }
            for k, v in train_logs.items()
        },
        "ablation_and_multiseed_eval": ablation_eval,
        "summary_comparison": summary_rows,
    }

    print("\n--- Summary Comparison (3-Seed Full vs. Ablations) ---")
    print("| Suite | Budget | Solver | Variant | Tier2-Solv % | ALL % | Excess Oracles | Avg Nodes | Avg Time (ms) |")
    print("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for sr in summary_rows:
        print(
            f"| {sr['suite']} | {sr['budget']} | {sr['solver']} | {sr['variant']} | "
            f"{sr['tier2_solv_pct']} | {sr['all_pct']} | {sr['excess_oracles']} | "
            f"{sr['avg_nodes']} | {sr['avg_time_ms']} |"
        )

    out_p = Path(output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\n[M3A] Full audit exported -> {out_p} (elapsed={out_payload['wall_sec']}s)")
    return out_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neural_core.ablate_m3a")
    parser.add_argument("--stage", choices=["calibrate", "train", "eval", "all"], default="all")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--probe-heuristic", choices=["max", "add"], default=None)
    parser.add_argument("--reuse-step2", default=None)
    parser.add_argument("--output-json", default="results/m3a_audit.json")
    args = parser.parse_args(argv)

    if args.stage == "calibrate":
        res = calibrate_tau_unsolv_on_val(device=args.device)
        print(json.dumps(res, indent=2))
        return 0
    if args.stage == "train":
        logs = train_m3a_models(device=args.device, epochs=args.epochs, skip_existing=True)
        print(
            json.dumps(
                {k: {"best": v.get("best_val_metrics"), "wall": v.get("train_wall_sec")} for k, v in logs.items()},
                indent=2,
            )
        )
        return 0
    run_full_m3a_audit(
        device=args.device,
        tau_override=args.tau,
        probe_heuristic_override=args.probe_heuristic,
        epochs=args.epochs,
        skip_train=(args.stage == "eval"),
        reuse_step2_path=args.reuse_step2,
        output_json=args.output_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
