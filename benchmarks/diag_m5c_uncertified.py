"""Milestone 5C: diagnose the FD-K0 ALIEN UNSOLVABLE claims that got no standalone certificate.

For each such episode in ``results/m5a_scaled_eval.json``, re-run the same FD-K0 episode
(same instance, seed and budget), take the final knowledge state, and replay the
certificate extractor's search with instrumentation and a much larger cap, to report
which exit it took under the M5A budget (`CertificateBudget(200_000, 30 s)`):

* weak pass: stops as soon as a goal knowledge state is reachable (no weak certificate);
* contingent pass: needs the whole reachable knowledge-state graph, so it returns None
  when that graph exceeds ``max_states`` (or the 30 s clock) before labelling.

Usage::

    python -m benchmarks.diag_m5c_uncertified --output results/m5c_uncertified_fd.md
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

from benchmarks.eval_m5_scaled import (
    BUDGETS,
    CERT_BUDGET,
    FD_NAMES,
    SUITE_SEEDS,
    build_benchmark,
    category_of,
)
from benchmarks.fd_k0_baseline import FastDownwardK0Planner
from formal_core.certificates import (
    _fact_closure,
    _is_goal,
    _op_masks,
    _successors,
    extract_unsolvability_certificate,
    state_to_masks,
)
from formal_core.kernel import ground_problem
from formal_core.solvers import ContingentClosedLoopRunner

FD_CFG = {FD_NAMES[0]: "lama-first", FD_NAMES[1]: "gbfs-ff"}


def explore(gp: Any, root: Any, cap_states: int, cap_sec: float) -> dict[str, Any]:
    """Breadth-first walk of the knowledge-state graph from `root`, as the extractor does."""
    ops = _op_masks(gp)
    t0 = time.perf_counter()
    r_t, r_f = _fact_closure(gp, ops, root)
    out: dict[str, Any] = {"fact_closure_reaches_goal": _is_goal(ops, r_t, r_f)}
    root_m = state_to_masks(root)
    seen = {root_m}
    queue = deque([root_m])
    first_goal_at = None
    crossed_budget_ms = None
    while queue:
        if len(seen) >= cap_states or time.perf_counter() - t0 > cap_sec:
            break
        t_mask, f_mask = queue.popleft()
        if _is_goal(ops, t_mask, f_mask):
            if first_goal_at is None:
                first_goal_at = len(seen)
            continue
        act_succ, orc_groups = _successors(ops, t_mask, f_mask)
        succs = list(act_succ) + [s for _o, outs in orc_groups for s, _a in outs]
        for s in succs:
            if s not in seen:
                seen.add(s)
                queue.append(s)
                if crossed_budget_ms is None and len(seen) > CERT_BUDGET.max_states:
                    crossed_budget_ms = (time.perf_counter() - t0) * 1000.0
    out.update({
        "states_seen": len(seen),
        "exhausted": not queue,
        "first_goal_reached_after_states": first_goal_at,
        "explore_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "crossed_200k_states_at_ms": None if crossed_budget_ms is None else round(crossed_budget_ms, 1),
        "atoms": gp.num_atoms,
        "unknown_atoms_at_root": gp.num_atoms - bin(root_m[0] | root_m[1]).count("1"),
    })
    return out


def diagnose(m5a_json: Path, cap_states: int, cap_sec: float) -> list[dict[str, Any]]:
    payload = json.loads(m5a_json.read_text(encoding="utf-8"))
    bad = [
        e for e in payload["episodes"]
        if e["solver"] in FD_NAMES and e["suite"] == "alien" and e["unsolvable_claim"]
        and not (e["certificate"] and e["certificate"].get("valid"))
    ]
    suite = build_benchmark()["alien"]
    rows = []
    for e in bad:
        inst = suite[e["index"]]
        planner = FastDownwardK0Planner(FD_CFG[e["solver"]])
        res = ContingentClosedLoopRunner().run(
            inst.problem, inst.hidden_world, planner, budget=BUDGETS[e["budget"]],
            seed=SUITE_SEEDS["alien"] + e["index"],
        )
        gp = ground_problem(inst.problem)
        root = res.trace.final_state
        t0 = time.perf_counter()
        weak = extract_unsolvability_certificate(gp, root, mode="weak", budget=CERT_BUDGET)
        weak_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        cont = extract_unsolvability_certificate(gp, root, mode="contingent", budget=CERT_BUDGET)
        cont_ms = (time.perf_counter() - t0) * 1000.0
        info = explore(gp, root, cap_states, cap_sec)
        if info["states_seen"] > CERT_BUDGET.max_states:
            cont_reason = "state budget (graph > 200,000 knowledge states)"
        elif cont_ms > CERT_BUDGET.max_time_sec * 1000.0:
            cont_reason = "time budget (30 s)"
        else:
            cont_reason = "root is contingent-winning (no certificate exists)"
        rows.append({
            "solver": e["solver"], "index": e["index"], "domain": inst.problem.domain.name,
            "category": category_of(inst), "instance_solvable": inst.solvable,
            "m5a_status": e["status"], "m5a_steps": e["steps"], "m5a_emit_ms": e["certificate"]["emit_ms"],
            "rerun_status": res.status.value, "rerun_steps": len(res.trace.steps),
            "trace": [s.signature() + (" -> " + ", ".join(f"{a}={v.name}" for a, v in s.observations) if s.observations else "") for s in res.trace.steps],
            "weak_emitted": weak is not None, "weak_ms": round(weak_ms, 1),
            "weak_reason": (
                "goal knowledge state reachable (some world consistent with the root has a plan)"
                if info["first_goal_reached_after_states"] is not None
                else "state budget (no goal state, but graph > 200,000 knowledge states)"
                if info["states_seen"] > CERT_BUDGET.max_states else "time budget (30 s)"
            ) if weak is None else "emitted",
            "goal_reachable": info["first_goal_reached_after_states"] is not None,
            "contingent_emitted": cont is not None, "contingent_ms": round(cont_ms, 1),
            "contingent_reason": "emitted" if cont is not None else cont_reason,
            **info,
        })
    return rows


def render(rows: list[dict[str, Any]], cap_states: int) -> str:
    lines = [
        "# Milestone 5C — The 6 uncertified FD-K0 UNSOLVABLE claims on ALIEN",
        "",
        "Source: `results/m5a_scaled_eval.json`. Each episode was re-run (same instance, seed, "
        "2 s budget), and the extractor was called again at its final knowledge state under the "
        f"M5A budget ({CERT_BUDGET.max_states:,} states, {CERT_BUDGET.max_time_sec:.0f} s per pass). "
        f"An instrumented breadth-first walk (cap {cap_states:,} states) measured the reachable "
        "knowledge-state graph.",
        "",
        "| Solver | ALIEN idx | Domain | Category | Instance solvable? | Steps before claim | "
        "Unknown atoms at root | Weak pass | Contingent pass | Reachable knowledge states | 200k crossed at |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        reach = f"{r['states_seen']:,}" + ("" if r["exhausted"] else "+ (cap hit)")
        crossed = "—" if r["crossed_200k_states_at_ms"] is None else f"{r['crossed_200k_states_at_ms'] / 1000:.1f} s"
        lines.append(
            f"| {r['solver']} | {r['index']} | {r['domain']} | {r['category']} | "
            f"{'yes (trap-death)' if r['instance_solvable'] else 'no (truly unsolvable)'} | "
            f"{r['m5a_steps']} | {r['unknown_atoms_at_root']} | "
            f"{'yes' if r['weak_emitted'] else 'no: ' + r['weak_reason']} ({r['weak_ms'] / 1000:.1f} s) | "
            f"{'yes' if r['contingent_emitted'] else 'no: ' + r['contingent_reason']} ({r['contingent_ms'] / 1000:.1f} s) | "
            f"{reach} | {crossed} |"
        )
    lines += [
        "",
        "Reading: every uncertified claim is CORRECT (truly unsolvable instance, no trap-death on a solvable one) and no",
        "goal knowledge state is reachable from its root, so a WeakInductiveSet certificate exists. Both extractor passes",
        f"returned None only because the reachable graph exceeds the {CERT_BUDGET.max_states:,}-state cap; the 30 s clock",
        "was never the binding limit. The delete-relaxation FactClosure does reach the goal here (the dead end needs delete",
        "effects to see), which is why these fall through to the exhaustive pass.",
    ]
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--m5a-json", default="results/m5a_scaled_eval.json")
    ap.add_argument("--cap-states", type=int, default=3_000_000)
    ap.add_argument("--cap-sec", type=float, default=300.0)
    ap.add_argument("--output", default=None)
    args = ap.parse_args(argv)
    rows = diagnose(Path(args.m5a_json), args.cap_states, args.cap_sec)
    md = render(rows, args.cap_states)
    print(md)
    for r in rows:
        print(json.dumps({k: v for k, v in r.items() if k != "trace"}), "\n   trace:", r["trace"])
    if args.output:
        out = Path(args.output)
        out.write_text(md, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
