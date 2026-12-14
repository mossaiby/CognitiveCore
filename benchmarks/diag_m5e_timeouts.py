"""M5E: were MinFeat_L6 timeouts on solvable instances dead ends, and were the FD-K0 traps avoidable?

Part A. In the M5A scaled evaluation, MinFeat_L6 never declared a solvable instance UNSOLVABLE,
but it timed out on some. A timeout after a sensing-only prefix leaves the world unchanged, so the
instance stays solvable from there. Only timeouts after at least one executed action can hide a
dead end. This script reruns exactly those episodes (same instance, checkpoint, planner and 2 s
budget) on the local GPU, replays the trace with world updates, and classifies the final state with
`verify_unsolvability(start_state=final)`: dead_end / solvable / inconclusive.
Timing differs between runs, so a rerun may end differently from the stored episode; both are
reported.

Part B. FD-K0 and GBFS(h_add) entered dead ends on some solvable circuit instances. For each such
instance we list which planners (that do not see the hidden world) solved it in M5A, as evidence
that the dead end was avoidable online.

Writes results/m5e_timeouts.{json,md}.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmarks.eval_m5_scaled import (
    BUDGETS,
    NEURAL_NAMES,
    NEURAL_SEEDS,
    SUITE_SEEDS,
    build_benchmark,
)
from formal_core.kernel import StepKind, apply_world_action, ground_problem
from formal_core.solvers import ContingentClosedLoopRunner
from formal_core.verifier import verify_unsolvability

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DEADEND_MAX_STATES = 1_000_000
N_RERUNS = 3


def verdict(problem: Any, state: Any, world: Any) -> str:
    vr = verify_unsolvability(problem, hidden_world=world, max_states=DEADEND_MAX_STATES, start_state=state)
    if vr.valid:
        return "dead_end"
    err = " ".join(vr.errors)
    if "disproved" in err or "trivially solvable" in err:
        return "solvable"
    return "inconclusive"


def final_world(gp: Any, world: Any, trace: Any) -> Any:
    for st in trace.steps:
        if st.kind is StepKind.ACTION:
            world = apply_world_action(world, gp.get_action(st.schema_name, st.args))
    return world


def part_a(bench: dict[str, list[Any]], scaled: dict[str, Any]) -> list[dict[str, Any]]:
    import torch  # noqa: F401

    from neural_core.search import AdaptiveNeuralPolicySearch, NeuralPolicyRollout
    from neural_core.train import load_checkpoint, resolve_device

    targets = [e for e in scaled["episodes"]
               if e["solver"] in NEURAL_NAMES and e["solvable"] and not e["passed"]]
    print(f"MinFeat failures on solvable instances: {len(targets)}; "
          f"after >=1 action: {sum(e['action_steps'] > 0 for e in targets)}")
    device = resolve_device("auto")
    models: dict[int, Any] = {}
    out = []
    for e in targets:
        rec = {k: e[k] for k in ("key", "suite", "index", "solver", "seed", "budget", "status",
                                 "action_steps", "oracle_steps")}
        if e["action_steps"] == 0:
            rec["stored_final"] = "solvable (sensing-only prefix, world unchanged)"
            out.append(rec)
            continue
        if e["seed"] not in models:
            m, _ = load_checkpoint(NEURAL_SEEDS[e["seed"]], device=device)
            m.eval()
            models[e["seed"]] = m
        model = models[e["seed"]]
        inst = bench[e["suite"]][e["index"]]
        gp = ground_problem(inst.problem)
        reruns = []
        for _ in range(N_RERUNS):
            if e["solver"] == NEURAL_NAMES[0]:
                planner = NeuralPolicyRollout(model=model, device=device, name="Rollout+Fallback")
            else:
                planner = AdaptiveNeuralPolicySearch(
                    model=model, device=device, tau_unsolv=0.50, probe_max_nodes=400,
                    probe_max_time_sec=0.15, probe_heuristic="max", certify_unsolvable_only=True,
                    name="AdaptiveSearch(cert_only)")
            res = ContingentClosedLoopRunner().run(
                inst.problem, inst.hidden_world, planner, budget=BUDGETS[e["budget"]],
                seed=SUITE_SEEDS[e["suite"]] + e["index"], certify_unsolvable=False)
            w = final_world(gp, inst.hidden_world, res.trace)
            reruns.append({
                "status": res.status.value, "action_steps": res.action_steps,
                "oracle_steps": res.oracle_steps,
                "actions": [st.signature() for st in res.trace.steps if st.kind is StepKind.ACTION],
                "final_state": verdict(inst.problem, res.trace.final_state, w),
            })
        rec["reruns"] = reruns
        print(rec["key"], [(r["status"], r["action_steps"], r["final_state"]) for r in reruns], flush=True)
        out.append(rec)
    return out


def part_b(scaled: dict[str, Any]) -> list[dict[str, Any]]:
    by_inst: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for e in scaled["episodes"]:
        by_inst[(e["suite"], e["index"])].append(e)
    traps = sorted({(e["suite"], e["index"]) for e in scaled["episodes"]
                    if e["solvable"] and e["unsolvable_claim"]})
    out = []
    for key in traps:
        eps = by_inst[key]
        solved = defaultdict(lambda: [0, 0])
        for e in eps:
            lab = f"{e['solver']} [{e['budget']}]"
            solved[lab][1] += 1
            solved[lab][0] += bool(e["passed"])
        trapped = sorted({f"{e['solver']} [{e['budget']}]" for e in eps if e["unsolvable_claim"]})
        out.append({"suite": key[0], "index": key[1], "trapped": trapped,
                    "solved_by": {k: f"{v[0]}/{v[1]}" for k, v in sorted(solved.items())}})
    return out


def render(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> str:
    L = ["## M5E: MinFeat_L6 timeouts on solvable instances, and avoidability of FD-K0 traps", ""]
    n0 = sum(1 for r in a if r["action_steps"] == 0)
    L.append(f"Failures on solvable instances: {len(a)} episodes; {n0} after a sensing-only prefix "
             f"(world unchanged, instance still solvable); {len(a) - n0} after at least one action.")
    L += ["", "| episode | stored status | stored actions | rerun: status / actions / final state |",
          "| --- | --- | ---: | --- |"]
    for r in a:
        if "reruns" in r:
            rr = "; ".join(f"{x['status']} / {x['action_steps']} / {x['final_state']}" for x in r["reruns"])
            L.append(f"| {r['key']} | {r['status']} | {r['action_steps']} | {rr} |")
    L += ["", "### FD-K0 / GBFS trap instances: who solved them", ""]
    for r in b:
        L.append(f"- {r['suite']} #{r['index']}: trapped = {', '.join(r['trapped'])}")
        for k, v in r["solved_by"].items():
            L.append(f"  - {k}: {v}")
    return "\n".join(L) + "\n"


def main() -> int:
    scaled = json.loads((RES / "m5a_scaled_eval.json").read_text(encoding="utf-8"))
    bench = build_benchmark()
    b = part_b(scaled)
    a = part_a(bench, scaled)
    (RES / "m5e_timeouts.json").write_text(json.dumps({"milestone": "M5E", "part_a": a, "part_b": b}, indent=1),
                                           encoding="utf-8")
    (RES / "m5e_timeouts.md").write_text(render(a, b), encoding="utf-8")
    print(render(a, b))
    return 0


if __name__ == "__main__":
    sys.exit(main())
