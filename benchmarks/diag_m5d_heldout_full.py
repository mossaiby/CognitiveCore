"""Milestone 5D: Full_L6 and Shallow_L1 on the 32 held-out ALIEN instances of M5A.

MinFeat_L6 was chosen after the M3A feature ablation scored it on the frozen
`generate_alien_suite(seed=700)` set (M5A ALIEN indices 0-31). The second 32 ALIEN instances of
M5A (indices 32-63) were generated afterwards and played no part in that choice. This script runs
the other two variants on them with the same rollout planner and node budget as the MinFeat_L6
rows of M5A (Rollout+Fallback, 5,000 nodes / 10 s), and reads the MinFeat_L6 episodes from
results/m5a_scaled_eval.json, so the three variants can be compared on held-out domains.

Checkpoints: Full_L6 seeds 42 (checkpoints/epistemic_core_m2.pt), 101, 202; Shallow_L1 seed 42.
Writes results/m5d_heldout_full.json and .md.   Run:  python -m benchmarks.diag_m5d_heldout_full
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmarks.eval_m5_scaled import SolverSpec, _warmup, alien_suite_64, category_of, run_episode

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
VARIANTS = {
    ("Full_L6", 42): "checkpoints/epistemic_core_m2.pt",
    ("Full_L6", 101): "checkpoints/m3a_full_seed101.pt",
    ("Full_L6", 202): "checkpoints/m3a_full_seed202.pt",
    ("Shallow_L1", 42): "checkpoints/m3a_ablation_depth1.pt",
}
HELD_OUT = range(32, 64)
DEV_SET = range(0, 32)


def main() -> int:
    from neural_core.search import NeuralPolicyRollout
    from neural_core.train import load_checkpoint, resolve_device

    t0 = time.time()
    device = resolve_device("auto")
    alien = alien_suite_64(700)
    recs: list[dict[str, Any]] = []
    for (variant, seed), path in VARIANTS.items():
        model, meta = load_checkpoint(path, device=device)
        model.eval()
        _warmup(model, device)
        name = f"{variant} Rollout+Fallback"
        spec = SolverSpec(name, "neural", seed, "n5000", None)
        for idx in list(DEV_SET) + list(HELD_OUT):
            planner = NeuralPolicyRollout(model=model, device=device, name="Rollout+Fallback")
            rec = run_episode("alien", idx, alien[idx], spec, planner)
            rec["split"] = "held_out" if idx in HELD_OUT else "dev"
            rec["family"] = alien[idx].domain_family
            recs.append(rec)
            print(f"{name} s{seed} alien#{idx:<2d} {rec['category']:16s} {rec['status']:12s} passed={rec['passed']}", flush=True)

    m5a = json.loads((RES / "m5a_scaled_eval.json").read_text(encoding="utf-8"))
    for e in m5a["episodes"]:
        if e["suite"] == "alien" and e["solver"] == "MinFeat_L6 Rollout+Fallback" and e["budget"] == "n5000":
            r = dict(e)
            r["solver"] = "MinFeat_L6 Rollout+Fallback"
            r["split"] = "held_out" if e["index"] in HELD_OUT else "dev"
            r["family"] = alien[e["index"]].domain_family
            recs.append(r)

    # per (variant, split): per-seed Tier-2 solvable %, all %, excess oracles, false claims
    agg: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for r in recs:
        key = (r["solver"].split()[0], r["split"])
        s = agg[key].setdefault(r["seed"], {"t2s": [0, 0], "all": [0, 0], "excess": [], "false": 0})
        s["all"][0] += r["passed"]
        s["all"][1] += 1
        if r["category"] == "Tier2-Solvable":
            s["t2s"][0] += r["passed"]
            s["t2s"][1] += 1
            s["false"] += r["status"] == "UNSOLVABLE"
            if r.get("excess_oracles") is not None:
                s["excess"].append(r["excess_oracles"])
    summary = []
    for (variant, split), seeds in sorted(agg.items()):
        t2s = [100.0 * v["t2s"][0] / v["t2s"][1] for v in seeds.values()]
        alls = [100.0 * v["all"][0] / v["all"][1] for v in seeds.values()]
        exc = [statistics.mean(v["excess"]) for v in seeds.values() if v["excess"]]
        summary.append({
            "variant": variant, "split": split, "seeds": sorted(seeds), "n_t2s": next(iter(seeds.values()))["t2s"][1],
            "t2s_mean": round(statistics.mean(t2s), 2), "t2s_std": round(statistics.stdev(t2s), 2) if len(t2s) > 1 else None,
            "t2s_per_seed": [round(x, 2) for x in t2s],
            "all_mean": round(statistics.mean(alls), 2), "all_std": round(statistics.stdev(alls), 2) if len(alls) > 1 else None,
            "excess_mean": round(statistics.mean(exc), 3) if exc else None,
            "false_unsolvable": sum(v["false"] for v in seeds.values()),
        })
    payload = {"milestone": "M5D held-out ALIEN", "wall_sec": round(time.time() - t0, 1), "device": str(device),
               "budget": "n5000 (5,000 nodes, 10 s)", "summary": summary,
               "episodes": [r for r in recs if not r["solver"].startswith("MinFeat")]}
    (RES / "m5d_heldout_full.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    lines = ["## M5D: feature variants on the dev (0-31) and held-out (32-63) ALIEN instances", "",
             "| variant | split | seeds | Tier-2 solvable % (mean ± std) | per seed | all % | excess oracles | false UNSOLVABLE |",
             "| --- | --- | --- | ---: | --- | ---: | ---: | ---: |"]
    for s in summary:
        sd = f" ± {s['t2s_std']}" if s["t2s_std"] is not None else ""
        lines.append(f"| {s['variant']} | {s['split']} | {s['seeds']} | {s['t2s_mean']}{sd} | {s['t2s_per_seed']} | "
                     f"{s['all_mean']} | {s['excess_mean']} | {s['false_unsolvable']} |")
    (RES / "m5d_heldout_full.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
