"""CLI benchmark runner exporting deterministic JSON logs, dataset traces, and Markdown summaries."""

from __future__ import annotations

import argparse
import json
import sys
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
    ContingentPolicySolver,
    EpistemicAStar,
    EpistemicGBFS,
    SolverBudget,
    SolverStatus,
)
from formal_core.verifier import verify_closed_loop_trace


def build_solver(name: str) -> BasePlanner | ContingentPolicySolver:
    """Instantiate a solver by canonical name."""
    normalized = name.strip()
    if normalized == "BlindBFS":
        return BlindBFS()
    if normalized in ("EpistemicGBFS", "EpistemicGBFS(h_add)"):
        return EpistemicGBFS(heuristic_mode="add")
    if normalized == "EpistemicGBFS(h_max)":
        return EpistemicGBFS(heuristic_mode="max")
    if normalized in ("EpistemicAStar", "EpistemicAStar(h_max)"):
        return EpistemicAStar(heuristic_mode="max")
    if normalized == "EpistemicAStar(h_add)":
        return EpistemicAStar(heuristic_mode="add")
    if normalized == "ContingentPolicySolver":
        return ContingentPolicySolver()
    raise ValueError(f"Unknown solver name: {name!r}")


def _category_label(inst: GeneratedInstance) -> str:
    if inst.tier == 1:
        return "Tier1-Observable" if inst.solvable else "Tier1-Unsolvable"
    return "Tier2-Solvable" if inst.solvable else "Tier2-Unsolvable"


def run_benchmark(
    *,
    seed: int = 42,
    splits: tuple[Split, ...] = (Split.TEST,),
    tiers: tuple[int, ...] = (1, 2),
    num_tier1: int = 4,
    num_tier2_solvable: int = 4,
    num_tier2_unsolvable: int = 3,
    difficulty: int = 0,
    budget: SolverBudget | None = None,
    solver_names: tuple[str, ...] = ("BlindBFS", "EpistemicGBFS", "EpistemicAStar"),
    verify: bool = True,
    include_timing: bool = False,
) -> dict[str, Any]:
    """Run deterministic symbolic baselines over procedural anonymized benchmarks."""
    b = budget or SolverBudget(max_nodes=25_000, max_time_sec=5.0)
    gen = BenchmarkGenerator()
    runner = ContingentClosedLoopRunner()
    solvers = [build_solver(name) for name in solver_names]

    instances: list[GeneratedInstance] = []
    for sp_idx, sp in enumerate(splits):
        raw_ds = gen.generate_dataset(
            seed=seed + sp_idx * 10,
            split=sp,
            num_tier1=num_tier1 if 1 in tiers else 0,
            num_tier2_solvable=num_tier2_solvable if 2 in tiers else 0,
            num_tier2_unsolvable=num_tier2_unsolvable if 2 in tiers else 0,
            difficulty=difficulty,
        )
        instances.extend(inst for inst in raw_ds if inst.tier in tiers)

    agg: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "success": 0,
            "budget_exceeded": 0,
            "timeout_count": 0,
            "verified": 0,
            "cost_sum": 0,
            "steps_sum": 0,
            "oracles_sum": 0,
            "nodes_sum": 0,
            "atoms_sum": 0,
            "actions_sum": 0,
            "oracles_ground_sum": 0,
            "time_ms_sum": 0.0,
            "excess_oracles_sum": 0,
            "excess_oracles_count": 0,
            "success_count_for_avg": 0,
        }
    )

    ref_policy_solver = ContingentPolicySolver()
    ref_budget = SolverBudget(max_nodes=min(b.max_nodes, 15_000), max_time_sec=max(b.max_time_sec, 5.0))

    instance_records: list[dict[str, Any]] = []
    trace_dataset: list[dict[str, Any]] = []

    for inst_idx, inst in enumerate(instances):
        gp = ground_problem(inst.problem)
        cat = _category_label(inst)
        solver_outputs: dict[str, dict[str, Any]] = {}

        min_oracles_ref: int | None = None
        if inst.tier == 2 and inst.solvable:
            if inst.problem.domain.oracles and len(gp.initial_state.unknown_atom_ids()) <= 2:
                ref_res = runner.run(
                    inst.problem,
                    inst.hidden_world,
                    ref_policy_solver,
                    budget=ref_budget,
                    seed=seed + inst_idx,
                )
                if ref_res.status is SolverStatus.SOLVED:
                    min_oracles_ref = ref_res.oracle_steps
            if min_oracles_ref is None:
                min_oracles_ref = getattr(inst, "min_oracles", None)

        for solver in solvers:
            cl_res: ClosedLoopResult = runner.run(
                inst.problem,
                inst.hidden_world,
                solver,
                budget=b,
                seed=seed + inst_idx,
            )

            expected_status = SolverStatus.SOLVED if inst.solvable else SolverStatus.UNSOLVABLE
            is_correct_terminal = cl_res.status is expected_status

            verified_ok = False
            verify_errors: tuple[str, ...] = ()
            verify_checks: tuple[str, ...] = ()
            verify_cert: str | None = None

            if verify and cl_res.status in (SolverStatus.SOLVED, SolverStatus.UNSOLVABLE):
                vres = verify_closed_loop_trace(
                    inst.problem,
                    cl_res.trace,
                    hidden_world=inst.hidden_world,
                )
                verified_ok = vres.valid and is_correct_terminal
                verify_errors = vres.errors
                verify_checks = vres.checks_passed
                verify_cert = vres.certificate

            excess_oracles: int | None = None
            if (
                min_oracles_ref is not None
                and is_correct_terminal
                and inst.tier == 2
                and inst.solvable
            ):
                excess_oracles = cl_res.oracle_steps - min_oracles_ref

            elapsed_ms = cl_res.elapsed_sec * 1000.0
            bucket = agg[(cat, cl_res.solver_name)]
            bucket["total"] += 1
            bucket["atoms_sum"] += gp.num_atoms
            bucket["actions_sum"] += len(gp.actions)
            bucket["oracles_ground_sum"] += len(gp.oracles)
            bucket["time_ms_sum"] += elapsed_ms
            if is_correct_terminal:
                bucket["success"] += 1
                bucket["cost_sum"] += cl_res.total_cost
                bucket["steps_sum"] += len(cl_res.trace.steps)
                bucket["oracles_sum"] += cl_res.oracle_steps
                bucket["success_count_for_avg"] += 1
            if cl_res.status is SolverStatus.BUDGET_EXCEEDED:
                bucket["budget_exceeded"] += 1
            elif cl_res.status is SolverStatus.TIMEOUT:
                bucket["timeout_count"] += 1
            if verified_ok:
                bucket["verified"] += 1
            if excess_oracles is not None:
                bucket["excess_oracles_sum"] += excess_oracles
                bucket["excess_oracles_count"] += 1
            bucket["nodes_sum"] += cl_res.nodes_expanded

            out_entry = cl_res.to_dict(gp.atoms, include_timing=include_timing)
            if include_timing:
                out_entry["elapsed_ms"] = round(elapsed_ms, 3)
            out_entry["expected_status"] = expected_status.value
            out_entry["correct"] = is_correct_terminal
            out_entry["verified"] = verified_ok
            out_entry["verification_checks"] = list(verify_checks)
            out_entry["verification_certificate"] = verify_cert
            out_entry["verification_errors"] = list(verify_errors)
            out_entry["min_oracles_ref"] = min_oracles_ref
            out_entry["excess_oracles"] = excess_oracles
            solver_outputs[cl_res.solver_name] = out_entry

            if verified_ok and cl_res.solver_name.startswith("EpistemicAStar"):
                trace_dataset.append(
                    {
                        "instance_id": f"{inst.split.value}_{inst.family_id}_{inst.seed}",
                        "tier": inst.tier,
                        "split": inst.split.value,
                        "family_id": inst.family_id,
                        "solvable": inst.solvable,
                        "unsolvable_mode": inst.unsolvable_mode.value
                        if inst.unsolvable_mode
                        else None,
                        "teacher_solver": cl_res.solver_name,
                        "domain": inst.domain.to_dict(),
                        "problem": inst.problem.to_dict(),
                        "trace": cl_res.trace.to_dict(gp.atoms),
                        "verified": True,
                        "certificate": verify_cert,
                    }
                )

        inst_rec = inst.to_dict(include_hidden_world=True)
        inst_rec["category"] = cat
        inst_rec["num_ground_atoms"] = gp.num_atoms
        inst_rec["num_ground_actions"] = len(gp.actions)
        inst_rec["num_ground_oracles"] = len(gp.oracles)
        inst_rec["solver_results"] = solver_outputs
        instance_records.append(inst_rec)

    summary_rows: list[dict[str, Any]] = []
    for (cat, s_name), stats in sorted(agg.items()):
        denom = stats["success_count_for_avg"]
        total = stats["total"]
        ex_denom = stats["excess_oracles_count"]
        budget_or_timeout = stats["budget_exceeded"] + stats["timeout_count"]
        summary_rows.append(
            {
                "category": cat,
                "solver": s_name,
                "total": total,
                "solved_or_proved": stats["success"],
                "verified": stats["verified"],
                "budget_exceeded": stats["budget_exceeded"],
                "timeout_count": stats["timeout_count"],
                "budget_or_timeout_count": budget_or_timeout,
                "avg_cost": round(stats["cost_sum"] / denom, 2) if denom > 0 else None,
                "avg_steps": round(stats["steps_sum"] / denom, 2) if denom > 0 else None,
                "avg_oracles": round(stats["oracles_sum"] / denom, 2) if denom > 0 else None,
                "avg_excess_oracles": (
                    round(stats["excess_oracles_sum"] / ex_denom, 2) if ex_denom > 0 else None
                ),
                "avg_nodes_expanded": round(stats["nodes_sum"] / total, 2) if total > 0 else 0.0,
                "avg_ground_atoms": round(stats["atoms_sum"] / total, 2) if total > 0 else 0.0,
                "avg_ground_actions": round(stats["actions_sum"] / total, 2) if total > 0 else 0.0,
                "avg_ground_oracles": (
                    round(stats["oracles_ground_sum"] / total, 2) if total > 0 else 0.0
                ),
                "avg_time_ms": (
                    round(stats["time_ms_sum"] / total, 3)
                    if (include_timing and total > 0)
                    else None
                ),
            }
        )

    grounding_totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"count": 0, "atoms": 0, "actions": 0, "oracles": 0}
    )
    for rec in instance_records:
        g_b = grounding_totals[rec["category"]]
        g_b["count"] += 1
        g_b["atoms"] += rec["num_ground_atoms"]
        g_b["actions"] += rec["num_ground_actions"]
        g_b["oracles"] += rec["num_ground_oracles"]
        g_all = grounding_totals["ALL"]
        g_all["count"] += 1
        g_all["atoms"] += rec["num_ground_atoms"]
        g_all["actions"] += rec["num_ground_actions"]
        g_all["oracles"] += rec["num_ground_oracles"]

    grounding_summary = {
        k: {
            "count": v["count"],
            "avg_ground_atoms": round(v["atoms"] / v["count"], 2) if v["count"] else 0.0,
            "avg_ground_actions": round(v["actions"] / v["count"], 2) if v["count"] else 0.0,
            "avg_ground_oracles": round(v["oracles"] / v["count"], 2) if v["count"] else 0.0,
            "avg_ground_operators": (
                round((v["actions"] + v["oracles"]) / v["count"], 2) if v["count"] else 0.0
            ),
        }
        for k, v in sorted(grounding_totals.items())
    }

    return {
        "benchmark_config": {
            "seed": seed,
            "splits": [s.value for s in splits],
            "tiers": list(tiers),
            "num_tier1": num_tier1,
            "num_tier2_solvable": num_tier2_solvable,
            "num_tier2_unsolvable": num_tier2_unsolvable,
            "difficulty": difficulty,
            "budget": {
                "max_nodes": b.max_nodes,
                "max_time_sec": b.max_time_sec,
                "max_depth": b.max_depth,
            },
            "solvers": list(solver_names),
            "verify": verify,
        },
        "grounding_summary": grounding_summary,
        "summary": summary_rows,
        "instances": instance_records,
        "dataset_traces": trace_dataset,
    }


def format_markdown_summary(report: dict[str, Any]) -> str:
    """Format benchmark summary rows as a clean Markdown table."""
    lines = [
        "| Category | Solver | Passed / Total | Verified | Budget/Timeout | Avg Cost | Avg Steps | Avg Oracles | Excess Oracles | Avg Nodes | Avg Time (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["summary"]:
        avg_cost = f"{row['avg_cost']:.2f}" if row["avg_cost"] is not None else "-"
        avg_steps = f"{row['avg_steps']:.2f}" if row["avg_steps"] is not None else "-"
        avg_oracles = f"{row['avg_oracles']:.2f}" if row["avg_oracles"] is not None else "-"
        ex_oracles = (
            f"{row['avg_excess_oracles']:.2f}"
            if row.get("avg_excess_oracles") is not None
            else "-"
        )
        avg_time = (
            f"{row['avg_time_ms']:.2f}" if row.get("avg_time_ms") is not None else "-"
        )
        lines.append(
            f"| {row['category']} | {row['solver']} | "
            f"{row['solved_or_proved']}/{row['total']} | "
            f"{row['verified']}/{row['total']} | "
            f"{row.get('budget_or_timeout_count', row.get('budget_exceeded', 0))} | "
            f"{avg_cost} | {avg_steps} | {avg_oracles} | {ex_oracles} | "
            f"{row['avg_nodes_expanded']:.2f} | {avg_time} |"
        )
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="formal_core.benchmark",
        description="Run anonymized three-valued epistemic planning benchmarks.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--split",
        choices=["train", "val", "test", "all"],
        default="test",
        help="Dataset split(s) to evaluate.",
    )
    parser.add_argument(
        "--tier",
        choices=["1", "2", "all"],
        default="all",
        help="Planning tier(s) to benchmark.",
    )
    parser.add_argument("--num-tier1", type=int, default=4, help="Tier 1 instances per split.")
    parser.add_argument(
        "--num-tier2-solvable",
        type=int,
        default=4,
        help="Tier 2 solvable instances per split.",
    )
    parser.add_argument(
        "--num-tier2-unsolvable",
        type=int,
        default=3,
        help="Tier 2 provably unsolvable instances per split.",
    )
    parser.add_argument("--difficulty", type=int, default=0, help="Extra distractor complexity.")
    parser.add_argument("--max-nodes", type=int, default=25_000, help="Node expansion budget.")
    parser.add_argument("--max-time", type=float, default=5.0, help="Wall-clock budget (sec).")
    parser.add_argument(
        "--solvers",
        type=str,
        default="BlindBFS,EpistemicGBFS,EpistemicAStar",
        help="Comma-separated solver names.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional output path for full structured JSON benchmark report.",
    )
    parser.add_argument(
        "--traces-out",
        type=str,
        default=None,
        help="Optional output path for verified teacher JSONL/JSON dataset traces.",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Omit wall-clock timings from JSON/table for bit-identical outputs across runs.",
    )
    parser.add_argument(
        "--include-timing",
        action="store_true",
        help="(Deprecated no-op; timing is included by default unless --deterministic is set.)",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Disable independent trace verification.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    splits = (Split.TRAIN, Split.VAL, Split.TEST) if args.split == "all" else (Split(args.split),)
    tiers = (1, 2) if args.tier == "all" else (int(args.tier),)
    solver_names = tuple(s.strip() for s in args.solvers.split(",") if s.strip())
    budget = SolverBudget(max_nodes=args.max_nodes, max_time_sec=args.max_time)

    include_timing = True if args.include_timing else not args.deterministic

    report = run_benchmark(
        seed=args.seed,
        splits=splits,
        tiers=tiers,
        num_tier1=args.num_tier1,
        num_tier2_solvable=args.num_tier2_solvable,
        num_tier2_unsolvable=args.num_tier2_unsolvable,
        difficulty=args.difficulty,
        budget=budget,
        solver_names=solver_names,
        verify=not args.no_verify,
        include_timing=include_timing,
    )

    print(format_markdown_summary(report))

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    if args.traces_out:
        traces_path = Path(args.traces_out)
        traces_path.parent.mkdir(parents=True, exist_ok=True)
        traces_path.write_text(
            json.dumps(report["dataset_traces"], sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
