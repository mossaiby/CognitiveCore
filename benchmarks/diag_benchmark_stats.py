"""Size statistics of the 184-instance scaled benchmark, per TEST archetype and ALIEN domain.

Grounded objects, atoms, actions and oracles; unknown atoms at the start of Tier-2 instances;
and executed actions / oracle calls of the FD-K0 (LAMA-first) runs that solved the Tier-2 solvable
instances in the M5A evaluation (results/m5a_scaled_eval.json). Writes
results/benchmark_stats.json and paper/tables/stats.tex.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from benchmarks.eval_m5_scaled import build_benchmark, category_of
from formal_core.kernel import ground_problem

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "ARCH_CONTINGENCY_GATE": "contingency gate", "ARCH_COUPLED_PAIR": "coupled assembly",
    "ALIEN_CIRCUIT_PATCH": "circuit patch", "ALIEN_AUTH_DEPLOY": "auth deploy",
    "ALIEN_DEP_RESOLVER": "dependency resolver", "ALIEN_LAB_ASSAY": "lab assay",
}
SUITE_LABELS = {"test_d3": r"TEST $d=3$", "test_d4": r"TEST $d=4$", "alien": "ALIEN"}


def rng(v: list[int]) -> str:
    v = [x for x in v if x is not None]
    if not v:
        return "--"
    a, b = min(v), max(v)
    return f"${a}$" if a == b else f"${a}$--${b}$"


def main() -> int:
    scaled = json.loads((ROOT / "results" / "m5a_scaled_eval.json").read_text(encoding="utf-8"))
    fd = {(e["suite"], e["index"]): (e["action_steps"], e["oracle_steps"]) for e in scaled["episodes"]
          if e["solver"] == "FD-K0 (LAMA-first)" and e["passed"] and e["category"] == "Tier2-Solvable"}
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for suite, insts in build_benchmark().items():
        for i, inst in enumerate(insts):
            fam = getattr(inst, "archetype", None) or inst.domain_family
            fam = getattr(fam, "name", fam)
            gp = ground_problem(inst.problem)
            groups[(suite, str(fam))].append({
                "category": category_of(inst), "objects": len(gp.objects), "atoms": gp.num_atoms,
                "actions": len(gp.actions), "oracles": len(gp.oracles),
                "unknown": gp.initial_state.unknown_count(), "fd_run": fd.get((suite, i))})
    lines, js = [], {}
    for (suite, fam), rows in groups.items():
        t2 = [r for r in rows if r["category"] != "Tier1-Observable"]
        runs = [r["fd_run"] for r in rows if r["fd_run"]]
        js[f"{suite}|{fam}"] = rows
        lines.append(" & ".join([
            SUITE_LABELS[suite], LABELS.get(fam, fam), f"${len(rows)}$",
            rng([r["objects"] for r in rows]), rng([r["atoms"] for r in rows]),
            rng([r["actions"] for r in rows]), rng([r["oracles"] for r in t2]),
            rng([r["unknown"] for r in t2]), rng([a for a, _ in runs]), rng([o for _, o in runs])]) + r" \\")
    (ROOT / "results" / "benchmark_stats.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
    (ROOT / "paper" / "tables" / "stats.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
