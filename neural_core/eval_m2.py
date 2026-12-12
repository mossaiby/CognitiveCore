"""Zero-shot `Split.TEST` evaluation CLI comparing neural_core solvers vs classical baselines."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from formal_core.generator import BenchmarkGenerator, GeneratedInstance, Split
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
from neural_core.search import HybridNeuralGBFS, NeuralGuidedGBFS, NeuralPolicyRollout
from neural_core.train import load_checkpoint, resolve_device


def _category_label(inst: GeneratedInstance) -> str:
    if inst.tier == 1:
        return "Tier1-Observable" if inst.solvable else "Tier1-Unsolvable"
    return "Tier2-Solvable" if inst.solvable else "Tier2-Unsolvable"


def evaluate_protocol(
    *,
    instances: tuple[GeneratedInstance, ...] | list[GeneratedInstance],
    solvers: list[BasePlanner],
    budget: SolverBudget,
    seed: int,
    label: str,
) -> dict[str, Any]:
    """Run closed-loop solvers + independent verifier over `instances` under fixed `budget`."""
    runner = ContingentClosedLoopRunner()
    agg: dict[tuple[str, str], dict[str, Any]] = defaultdict(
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

    for inst_idx, inst in enumerate(instances):
        cat = _category_label(inst)
        min_orc = getattr(inst, "min_oracles", None) if (inst.tier == 2 and inst.solvable) else None
        for solver in solvers:
            cl_res: ClosedLoopResult = runner.run(
                inst.problem,
                inst.hidden_world,
                solver,
                budget=budget,
                seed=seed + inst_idx,
            )
            expected = SolverStatus.SOLVED if inst.solvable else SolverStatus.UNSOLVABLE
            ok = cl_res.status is expected

            verified_ok = False
            if cl_res.status in (SolverStatus.SOLVED, SolverStatus.UNSOLVABLE):
                vres = verify_closed_loop_trace(
                    inst.problem, cl_res.trace, hidden_world=inst.hidden_world
                )
                verified_ok = vres.valid and ok

            ex_orc: int | None = None
            if min_orc is not None and ok and inst.tier == 2 and inst.solvable:
                ex_orc = cl_res.oracle_steps - min_orc

            elapsed_ms = cl_res.elapsed_sec * 1000.0
            for bucket_key in ((cat, cl_res.solver_name), ("ALL", cl_res.solver_name)):
                b = agg[bucket_key]
                b["total"] += 1
                b["nodes_sum"] += cl_res.nodes_expanded
                b["time_ms_sum"] += elapsed_ms
                if ok:
                    b["success"] += 1
                    b["success_denom"] += 1
                    b["cost_sum"] += cl_res.total_cost
                    b["steps_sum"] += len(cl_res.trace.steps)
                    b["oracles_sum"] += cl_res.oracle_steps
                if cl_res.status in (SolverStatus.BUDGET_EXCEEDED, SolverStatus.TIMEOUT):
                    b["budget_or_timeout"] += 1
                if verified_ok:
                    b["verified"] += 1
                if ex_orc is not None:
                    b["excess_oracles_sum"] += ex_orc
                    b["excess_oracles_count"] += 1

    rows: list[dict[str, Any]] = []
    # Sort categories with ALL last
    cat_order = {"Tier1-Observable": 0, "Tier2-Solvable": 1, "Tier2-Unsolvable": 2, "ALL": 3}
    solver_order = {s.name: idx for idx, s in enumerate(solvers)}
    for (cat, sname), st in sorted(
        agg.items(), key=lambda kv: (cat_order.get(kv[0][0], 99), solver_order.get(kv[0][1], 99))
    ):
        total = st["total"]
        denom = st["success_denom"]
        ex_n = st["excess_oracles_count"]
        rows.append(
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
                "avg_excess_oracles": (
                    round(st["excess_oracles_sum"] / ex_n, 2) if ex_n > 0 else None
                ),
                "avg_nodes": round(st["nodes_sum"] / total, 2) if total > 0 else 0.0,
                "avg_time_ms": round(st["time_ms_sum"] / total, 2) if total > 0 else 0.0,
            }
        )

    return {
        "protocol": label,
        "budget": {
            "max_nodes": budget.max_nodes,
            "max_time_sec": budget.max_time_sec,
        },
        "rows": rows,
    }


def format_eval_markdown(result: dict[str, Any]) -> str:
    """Format an evaluation protocol table into clean Markdown."""
    lines = [
        "| Category | Solver | Passed / Total | Verified | Budget/Timeout | Avg Cost | Avg Oracles | Excess Oracles | Avg Nodes | Avg Time (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in result["rows"]:
        c_str = f"{r['avg_cost']:.2f}" if r["avg_cost"] is not None else "-"
        o_str = f"{r['avg_oracles']:.2f}" if r["avg_oracles"] is not None else "-"
        e_str = f"{r['avg_excess_oracles']:.2f}" if r["avg_excess_oracles"] is not None else "-"
        lines.append(
            f"| {r['category']} | {r['solver']} | {r['passed']}/{r['total']} | "
            f"{r['verified']}/{r['total']} | {r['budget_or_timeout']} | "
            f"{c_str} | {o_str} | {e_str} | {r['avg_nodes']:.2f} | {r['avg_time_ms']:.2f} |"
        )
    return "\n".join(lines)


def run_zeroshot_eval(
    *,
    checkpoint_path: str | Path = "checkpoints/epistemic_core_m2.pt",
    seed: int = 42,
    difficulties: tuple[int, ...] = (2, 3, 4),
    num_tier1: int = 10,
    num_tier2_solvable: int = 10,
    num_tier2_unsolvable: int = 6,
    device: str = "auto",
    output_json: str | Path = "results/m2_zeroshot_eval.json",
) -> dict[str, Any]:
    """Run zero-shot `Split.TEST` evaluation across equal-node and equal-time protocols."""
    dev = resolve_device(device)
    model, ckpt_meta = load_checkpoint(checkpoint_path, device=dev)
    gen = BenchmarkGenerator()

    solvers: list[BasePlanner] = [
        BlindBFS(),
        EpistemicAStar(heuristic_mode="max"),
        EpistemicGBFS(heuristic_mode="add"),
        NeuralGuidedGBFS(model=model, device=dev),
        HybridNeuralGBFS(model=model, device=dev),
        NeuralPolicyRollout(model=model, device=dev),
    ]

    all_results: dict[str, Any] = {
        "device": str(dev),
        "param_count": ckpt_meta.get("param_count", model.count_parameters()),
        "checkpoint": str(checkpoint_path),
        "split": Split.TEST.value,
        "seed": seed,
        "difficulties": list(difficulties),
        "evaluations": {},
    }

    for diff in difficulties:
        instances = gen.generate_dataset(
            seed=seed,
            split=Split.TEST,
            num_tier1=num_tier1,
            num_tier2_solvable=num_tier2_solvable,
            num_tier2_unsolvable=num_tier2_unsolvable,
            difficulty=diff,
        )
        # Warm up first template/kernel JIT cleanly before timed benchmark
        gp0 = ground_problem(instances[0].problem)
        from neural_core.graph import ProblemGraphTemplate

        tmpl0 = ProblemGraphTemplate(gp0)
        import torch

        with torch.inference_mode():
            _ = model(tmpl0.encode_states_batch([gp0.initial_state], device=dev))

        proto_nodes = evaluate_protocol(
            instances=instances,
            solvers=solvers,
            budget=SolverBudget(max_nodes=5_000, max_time_sec=10.0),
            seed=seed,
            label=f"node_budget_5000_diff{diff}",
        )
        proto_t05 = evaluate_protocol(
            instances=instances,
            solvers=solvers,
            budget=SolverBudget(max_nodes=500_000, max_time_sec=0.5),
            seed=seed,
            label=f"wall_clock_0.5s_diff{diff}",
        )
        proto_t20 = evaluate_protocol(
            instances=instances,
            solvers=solvers,
            budget=SolverBudget(max_nodes=500_000, max_time_sec=2.0),
            seed=seed,
            label=f"wall_clock_2.0s_diff{diff}",
        )

        diff_key = f"difficulty_{diff}"
        all_results["evaluations"][diff_key] = {
            "equal_node_5000": proto_nodes,
            "wall_clock_0_5s": proto_t05,
            "wall_clock_2_0s": proto_t20,
        }

        print(f"\n=== Split.TEST Zero-Shot | difficulty={diff} | Equal Node Budget (max_nodes=5000, max_time=10.0s) ===")
        print(format_eval_markdown(proto_nodes))
        print(f"\n=== Split.TEST Zero-Shot | difficulty={diff} | Equal Wall-Clock (max_time=0.5s) ===")
        print(format_eval_markdown(proto_t05))
        print(f"\n=== Split.TEST Zero-Shot | difficulty={diff} | Equal Wall-Clock (max_time=2.0s) ===")
        print(format_eval_markdown(proto_t20))

    out_p = Path(output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n[Eval] Saved JSON results -> {out_p}")
    return all_results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neural_core.eval_m2")
    parser.add_argument("--checkpoint", default="checkpoints/epistemic_core_m2.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--difficulties", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--num-tier1", type=int, default=10)
    parser.add_argument("--num-tier2-solvable", type=int, default=10)
    parser.add_argument("--num-tier2-unsolvable", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-json", default="results/m2_zeroshot_eval.json")
    args = parser.parse_args(argv)

    run_zeroshot_eval(
        checkpoint_path=args.checkpoint,
        seed=args.seed,
        difficulties=tuple(args.difficulties),
        num_tier1=args.num_tier1,
        num_tier2_solvable=args.num_tier2_solvable,
        num_tier2_unsolvable=args.num_tier2_unsolvable,
        device=args.device,
        output_json=args.output_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
