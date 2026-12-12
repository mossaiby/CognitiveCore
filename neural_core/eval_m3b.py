"""Milestone 3B: 3-Seed MinFeat_L6 Lock-In, Latent Geometry Diagnostic & Verified Macro Evaluation."""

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
import torch.nn as nn
import torch.nn.functional as F

from formal_core.alien_domains import ALIEN_DOMAIN_NAMES, _BUILDERS, generate_alien_suite
from formal_core.generator import BenchmarkGenerator, Split
from formal_core.heuristics import HMaxHeuristic
from formal_core.kernel import (
    EpistemicState,
    ExecutionTrace,
    GroundProblem,
    StepKind,
    ground_problem,
    is_applicable,
    transition,
)
from formal_core.macros import (
    MacroDefinition,
    augment_problem_with_macros,
    expand_macro_trace,
    extract_verified_macros,
    remap_macro_to_domain,
)
from formal_core.solvers import (
    BasePlanner,
    ContingentClosedLoopRunner,
    EpistemicAStar,
    EpistemicGBFS,
    SolverBudget,
    SolverStatus,
)
from formal_core.verifier import verify_closed_loop_trace
from neural_core.dataset import load_transition_dataset
from neural_core.eval_m2 import evaluate_protocol, format_eval_markdown
from neural_core.graph import ProblemGraphTemplate, collate_factor_graphs, to_minimal_sample
from neural_core.search import AdaptiveNeuralPolicySearch, NeuralPolicyRollout
from neural_core.train import load_checkpoint, resolve_device


def _warmup_model(model: Any, prob: Any, device: torch.device) -> None:
    gp0 = ground_problem(prob)
    f_mode = getattr(model, "feature_mode", "full")
    tmpl0 = ProblemGraphTemplate(gp0, feature_mode=f_mode)
    with torch.inference_mode():
        _ = model(tmpl0.encode_states_batch([gp0.initial_state], device=device))


def _mean_std_str(vals: list[float]) -> str:
    if not vals:
        return "-"
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.2f} ± {sd:.2f}"


# ============================================================================
# Part 1: 3-Seed MinFeat_L6 Lock-In Evaluation
# ============================================================================
def run_minfeat_3seed_eval(
    *,
    device: torch.device,
    tau_unsolv: float = 0.50,
    probe_heuristic: str = "max",
) -> dict[str, Any]:
    """Evaluate all 3 MinFeat_L6 seeds (42, 101, 202) on TEST d=3,4 and ALIEN."""
    ckpts = {
        "min_feat_seed42": "checkpoints/m3a_ablation_min_feat.pt",
        "min_feat_seed101": "checkpoints/m3b_min_feat_seed101.pt",
        "min_feat_seed202": "checkpoints/m3b_min_feat_seed202.pt",
    }
    gen = BenchmarkGenerator()
    test_d3 = gen.generate_dataset(
        seed=42, split=Split.TEST, num_tier1=10, num_tier2_solvable=10, num_tier2_unsolvable=6, difficulty=3
    )
    test_d4 = gen.generate_dataset(
        seed=42, split=Split.TEST, num_tier1=10, num_tier2_solvable=10, num_tier2_unsolvable=6, difficulty=4
    )
    alien = generate_alien_suite(seed=700)

    per_seed: dict[str, Any] = {}
    for s_key, path in ckpts.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing required checkpoint: {path}")
        print(f"[Part 1] Evaluating {s_key} ({path})...", flush=True)
        model, meta = load_checkpoint(path, device=device)
        _warmup_model(model, alien[0].problem, device)

        solvers: list[BasePlanner] = [
            NeuralPolicyRollout(model=model, device=device, name="Rollout+Fallback"),
            AdaptiveNeuralPolicySearch(
                model=model,
                device=device,
                tau_unsolv=tau_unsolv,
                probe_max_nodes=400,
                probe_max_time_sec=0.15,
                probe_heuristic=probe_heuristic,
                certify_unsolvable_only=True,
                name="AdaptiveSearch(cert_only)",
            ),
        ]

        res_seed: dict[str, Any] = {"checkpoint": path, "param_count": meta.get("param_count")}
        for suite_name, insts, s_seed in (
            ("test_d3", test_d3, 42),
            ("test_d4", test_d4, 42),
            ("alien", alien, 700),
        ):
            res_seed[suite_name] = {
                "n5000": evaluate_protocol(
                    instances=insts,
                    solvers=solvers,
                    budget=SolverBudget(max_nodes=5_000, max_time_sec=10.0),
                    seed=s_seed,
                    label=f"{s_key}_{suite_name}_n5000",
                ),
                "t2s": evaluate_protocol(
                    instances=insts,
                    solvers=solvers,
                    budget=SolverBudget(max_nodes=500_000, max_time_sec=2.0),
                    seed=s_seed,
                    label=f"{s_key}_{suite_name}_t2s",
                ),
            }
        per_seed[s_key] = res_seed

    summary_rows: list[dict[str, Any]] = []
    for suite_name in ("test_d3", "test_d4", "alien"):
        for b_key in ("n5000", "t2s"):
            for solver_name in ("Rollout+Fallback", "AdaptiveSearch(cert_only)"):
                t2s_pcts: list[float] = []
                t2u_pcts: list[float] = []
                all_pcts: list[float] = []
                ex_orcs: list[float] = []
                nodes: list[float] = []
                times: list[float] = []
                for s_key in ckpts:
                    rows = per_seed[s_key][suite_name][b_key]["rows"]
                    by_cat = {r["category"]: r for r in rows if r["solver"] == solver_name}
                    r_t2s = by_cat["Tier2-Solvable"]
                    r_t2u = by_cat["Tier2-Unsolvable"]
                    r_all = by_cat["ALL"]
                    t2s_pcts.append(100.0 * r_t2s["passed"] / r_t2s["total"])
                    t2u_pcts.append(100.0 * r_t2u["passed"] / r_t2u["total"])
                    all_pcts.append(100.0 * r_all["passed"] / r_all["total"])
                    if r_t2s["avg_excess_oracles"] is not None:
                        ex_orcs.append(float(r_t2s["avg_excess_oracles"]))
                    nodes.append(float(r_all["avg_nodes"]))
                    times.append(float(r_all["avg_time_ms"]))
                summary_rows.append(
                    {
                        "suite": suite_name,
                        "budget": b_key,
                        "solver": solver_name,
                        "tier2_solv_pct": _mean_std_str(t2s_pcts),
                        "tier2_unsolv_pct": _mean_std_str(t2u_pcts),
                        "all_pct": _mean_std_str(all_pcts),
                        "excess_oracles": _mean_std_str(ex_orcs),
                        "avg_nodes": _mean_std_str(nodes),
                        "avg_time_ms": _mean_std_str(times),
                    }
                )

    return {"per_seed": per_seed, "summary": summary_rows}


# ============================================================================
# Part 2: Zero-Training Latent Geometry Diagnostic
# ============================================================================
def _compute_auroc(y_true: list[int], y_score: list[float]) -> float:
    """Exact rank-based AUROC in pure Python."""
    pairs = sorted(zip(y_score, y_true), key=lambda t: t[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        pos_in_tie = sum(pairs[k][1] for k in range(i, j))
        rank_sum += pos_in_tie * avg_rank
        i = j

    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def _spearman_rho(xs: list[float], ys: list[float]) -> float:
    """Compute Spearman rank correlation in pure Python."""
    if len(xs) < 2:
        return 0.0

    def _ranks(vals: list[float]) -> list[float]:
        indexed = sorted(enumerate(vals), key=lambda t: t[1])
        out = [0.0] * len(vals)
        i = 0
        n = len(indexed)
        while i < n:
            j = i + 1
            while j < n and indexed[j][1] == indexed[i][1]:
                j += 1
            r_val = 0.5 * ((i + 1) + j)
            for k in range(i, j):
                out[indexed[k][0]] = r_val
            i = j
        return out

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = statistics.mean(rx)
    my = statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def _collect_geometry_probe_episodes(
    instances: tuple[Any, ...],
    seed_base: int,
) -> list[dict[str, Any]]:
    """Collect verified trajectories, 1-step dead-end transitions, and unsolvable roots once."""
    runner = ContingentClosedLoopRunner()
    gbfs = EpistemicGBFS(heuristic_mode="add")
    astar = EpistemicAStar(heuristic_mode="max")
    budget = SolverBudget(max_nodes=5_000, max_time_sec=5.0)
    collected: list[dict[str, Any]] = []

    for idx, inst in enumerate(instances):
        gp = ground_problem(inst.problem)
        if not inst.solvable:
            collected.append(
                {
                    "gp": gp,
                    "solvable": False,
                    "traj_states": [gp.initial_state],
                    "traj_rem_costs": [],
                    "valid_pairs": [],
                    "trap_pairs": [],
                }
            )
            continue

        res = runner.run(inst.problem, inst.hidden_world, gbfs, budget=budget, seed=seed_base + idx)
        if res.status is not SolverStatus.SOLVED:
            res = runner.run(inst.problem, inst.hidden_world, astar, budget=budget, seed=seed_base + idx)
        if res.status is not SolverStatus.SOLVED or not res.trace.steps:
            continue

        traj_states: list[EpistemicState] = [res.trace.initial_state]
        cum_costs: list[int] = [0]
        c_sum = 0
        for st in res.trace.steps:
            c_sum += st.cost
            traj_states.append(st.state_after)
            cum_costs.append(c_sum)
        total_c = c_sum
        traj_rem = [float(total_c - c) for c in cum_costs]
        valid_pairs = [(i, i + 1) for i in range(len(traj_states) - 1)]

        # Mine 1-step off-policy dead ends using exact HMax == inf
        hmax = HMaxHeuristic(gp, ref_state=gp.initial_state)
        trap_states: list[EpistemicState] = []
        trap_pairs: list[tuple[int, EpistemicState]] = []
        for s_idx, st_s in enumerate(traj_states[:-1]):
            found_for_step = 0
            for act in gp.actions:
                if not is_applicable(st_s, act):
                    continue
                ns = transition(st_s, act)
                if ns == traj_states[s_idx + 1]:
                    continue
                if math.isinf(hmax.evaluate(ns)):
                    trap_states.append(ns)
                    trap_pairs.append((s_idx, ns))
                    found_for_step += 1
                    if found_for_step >= 2:
                        break

        collected.append(
            {
                "gp": gp,
                "solvable": True,
                "traj_states": traj_states,
                "traj_rem_costs": traj_rem,
                "valid_pairs": valid_pairs,
                "trap_states": trap_states,
                "trap_pairs": trap_pairs,
            }
        )
    return collected


def _encode_samples_latents(
    model: Any,
    samples: list[Any],
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    f_mode = getattr(model, "feature_mode", "full")
    proc = [to_minimal_sample(s) for s in samples] if f_mode == "minimal" else samples
    outs: list[torch.Tensor] = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(proc), batch_size):
            batch = collate_factor_graphs(proc[i : i + batch_size]).to(device)
            outs.append(model.encode_state(batch).cpu())
    return torch.cat(outs, dim=0)


def _fit_logistic_probe(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    steps: int = 300,
) -> tuple[nn.Linear, torch.Tensor, torch.Tensor]:
    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, keepdim=True).clamp(min=1e-5)
    xn = (x_train - mean) / std
    probe = nn.Linear(xn.shape[1], 1)
    n_pos = float((y_train > 0.5).sum().item())
    n_neg = float((y_train <= 0.5).sum().item())
    pos_w = torch.tensor([n_neg / max(1.0, n_pos)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(probe.parameters(), lr=0.05, weight_decay=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        loss = criterion(probe(xn).squeeze(-1), y_train)
        loss.backward()
        opt.step()
    probe.eval()
    return probe, mean, std


def run_latent_geometry_diagnostic(device: torch.device) -> dict[str, Any]:
    """Run zero-training encode_state() geometry probe across MinFeat_L6 (3 seeds) & Full_L6."""
    train_records, _ = load_transition_dataset("data/m2_train.pt")
    train_samples = [r.sample for r in train_records]
    train_y = torch.tensor([r.solvable for r in train_records], dtype=torch.float32)

    gen = BenchmarkGenerator()
    test_insts = gen.generate_dataset(
        seed=42, split=Split.TEST, num_tier1=6, num_tier2_solvable=10, num_tier2_unsolvable=6, difficulty=3
    )
    alien_insts = generate_alien_suite(seed=700)

    print("[Part 2] Collecting probe trajectories & dead-end transitions on TEST and ALIEN...", flush=True)
    test_eps = _collect_geometry_probe_episodes(test_insts, seed_base=42)
    alien_eps = _collect_geometry_probe_episodes(alien_insts, seed_base=700)

    models_to_probe = {
        "full_seed42": "checkpoints/epistemic_core_m2.pt",
        "min_feat_seed42": "checkpoints/m3a_ablation_min_feat.pt",
        "min_feat_seed101": "checkpoints/m3b_min_feat_seed101.pt",
        "min_feat_seed202": "checkpoints/m3b_min_feat_seed202.pt",
    }

    results: dict[str, Any] = {}
    for m_name, ckpt_path in models_to_probe.items():
        model, _ = load_checkpoint(ckpt_path, device=device)
        f_mode = getattr(model, "feature_mode", "full")
        z_train = _encode_samples_latents(model, train_samples, device)
        probe, mu, sd = _fit_logistic_probe(z_train, train_y)

        suite_metrics: dict[str, Any] = {}
        for s_name, eps in (("test_d3", test_eps), ("alien", alien_eps)):
            y_true: list[int] = []
            z_list: list[torch.Tensor] = []
            valid_l2: list[float] = []
            valid_cos: list[float] = []
            trap_l2: list[float] = []
            trap_cos: list[float] = []
            goal_dists: list[float] = []
            rem_costs: list[float] = []

            for ep in eps:
                gp: GroundProblem = ep["gp"]
                tmpl = ProblemGraphTemplate(gp, feature_mode=f_mode)
                t_states: list[EpistemicState] = ep["traj_states"]
                with torch.inference_mode():
                    zt = model.encode_state(tmpl.encode_states_batch(t_states, device=device)).cpu()

                if not ep["solvable"]:
                    y_true.append(0)
                    z_list.append(zt[0:1])
                    continue

                # Exclude terminal goal from binary dead-end probe or keep all solvable trajectory states
                for idx_s in range(len(t_states)):
                    y_true.append(1)
                z_list.append(zt)

                z_goal = zt[-1]
                for idx_s, rc in enumerate(ep["traj_rem_costs"][:-1]):
                    goal_dists.append(float((zt[idx_s] - z_goal).norm(p=2).item()))
                    rem_costs.append(float(rc))

                for i0, i1 in ep["valid_pairs"]:
                    v0, v1 = zt[i0], zt[i1]
                    valid_l2.append(float((v1 - v0).norm(p=2).item()))
                    valid_cos.append(float(1.0 - F.cosine_similarity(v0.unsqueeze(0), v1.unsqueeze(0)).item()))

                if ep["trap_states"]:
                    with torch.inference_mode():
                        z_traps = model.encode_state(
                            tmpl.encode_states_batch(ep["trap_states"], device=device)
                        ).cpu()
                    for t_idx, (src_i, _) in enumerate(ep["trap_pairs"]):
                        y_true.append(0)
                        z_src = zt[src_i]
                        z_trp = z_traps[t_idx]
                        trap_l2.append(float((z_trp - z_src).norm(p=2).item()))
                        trap_cos.append(
                            float(1.0 - F.cosine_similarity(z_src.unsqueeze(0), z_trp.unsqueeze(0)).item())
                        )
                    z_list.append(z_traps)

            z_all = torch.cat(z_list, dim=0)
            with torch.inference_mode():
                logits = probe((z_all - mu) / sd).squeeze(-1).tolist()
            auroc = _compute_auroc(y_true, logits)
            m_val_l2 = statistics.mean(valid_l2) if valid_l2 else 0.0
            m_trp_l2 = statistics.mean(trap_l2) if trap_l2 else 0.0
            m_val_cos = statistics.mean(valid_cos) if valid_cos else 0.0
            m_trp_cos = statistics.mean(trap_cos) if trap_cos else 0.0
            rho = _spearman_rho(goal_dists, rem_costs)

            suite_metrics[s_name] = {
                "num_pos_states": sum(y_true),
                "num_neg_states": len(y_true) - sum(y_true),
                "zero_shot_auroc": round(auroc, 4),
                "valid_step_l2": round(m_val_l2, 4),
                "trap_step_l2": round(m_trp_l2, 4),
                "trap_jump_ratio_l2": round(m_trp_l2 / max(1e-6, m_val_l2), 3),
                "valid_step_cos": round(m_val_cos, 4),
                "trap_step_cos": round(m_trp_cos, 4),
                "trap_jump_ratio_cos": round(m_trp_cos / max(1e-6, m_val_cos), 3),
                "cost_to_go_spearman_rho": round(rho, 4),
                "num_traj_points": len(goal_dists),
            }
        results[m_name] = suite_metrics
    return results


# ============================================================================
# Part 3: Zero-Retraining Verified Lifted Macro-Rule Experiment
# ============================================================================
def _extract_domain_macros_via_warmup(
    *,
    warmup_instances: list[Any],
    solver: BasePlanner,
    seed_base: int,
    max_macros: int = 3,
) -> tuple[Any, tuple[MacroDefinition, ...]]:
    """Solve warmup episodes with frozen solver and extract top-K verified lifted macros."""
    runner = ContingentClosedLoopRunner()
    budget = SolverBudget(max_nodes=5_000, max_time_sec=5.0)
    solved_eps: list[tuple[Any, ExecutionTrace]] = []
    for idx, inst in enumerate(warmup_instances):
        res = runner.run(inst.problem, inst.hidden_world, solver, budget=budget, seed=seed_base + idx)
        if res.status is SolverStatus.SOLVED:
            vr = verify_closed_loop_trace(inst.problem, res.trace, hidden_world=inst.hidden_world)
            if vr.valid:
                solved_eps.append((inst.problem, res.trace))
    if not solved_eps:
        return warmup_instances[0].domain, ()
    ref_dom = solved_eps[0][0].domain
    macros = extract_verified_macros(
        solved_eps,
        max_macros=max_macros,
        max_arity=4,
        max_groundings=60,
        min_frequency=2,
        require_aliasing_safe=True,
    )
    return ref_dom, macros


def _eval_with_optional_macros(
    *,
    instances: tuple[Any, ...],
    family_macros: dict[str, tuple[Any, tuple[MacroDefinition, ...]]],
    solvers: list[BasePlanner],
    budget: SolverBudget,
    seed_base: int,
    use_macros: bool,
) -> dict[str, Any]:
    runner = ContingentClosedLoopRunner()
    agg: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "passed": 0,
            "verified": 0,
            "prim_cost_sum": 0,
            "search_steps_sum": 0,
            "macro_uses_sum": 0,
            "ex_orc_sum": 0,
            "ex_orc_n": 0,
            "nodes_sum": 0,
            "time_ms_sum": 0.0,
        }
    )

    for idx, inst in enumerate(instances):
        cat = "Tier1-Observable" if inst.tier == 1 else ("Tier2-Solvable" if inst.solvable else "Tier2-Unsolvable")
        fam_key = getattr(inst, "domain_family", None) or inst.family_id
        orig_prob = inst.problem

        work_prob = orig_prob
        macro_reg: dict[str, MacroDefinition] = {}
        if use_macros and fam_key in family_macros:
            ref_dom, macros = family_macros[fam_key]
            if macros:
                mapped = [
                    m
                    for m in (remap_macro_to_domain(mc, ref_dom, orig_prob.domain) for mc in macros)
                    if m is not None
                ]
                if mapped:
                    work_prob, macro_reg = augment_problem_with_macros(orig_prob, mapped)

        min_orc = getattr(inst, "min_oracles", None) if (inst.tier == 2 and inst.solvable) else None
        for solver in solvers:
            res = runner.run(work_prob, inst.hidden_world, solver, budget=budget, seed=seed_base + idx)
            expected = SolverStatus.SOLVED if inst.solvable else SolverStatus.UNSOLVABLE
            ok = res.status is expected

            prim_cost = res.total_cost
            macro_uses = 0
            search_steps = len(res.trace.steps)
            verified_ok = False

            if res.status is SolverStatus.SOLVED:
                if macro_reg:
                    macro_uses = sum(
                        1
                        for st in res.trace.steps
                        if st.kind is StepKind.ACTION and st.schema_name in macro_reg
                    )
                    expanded = expand_macro_trace(res.trace, macro_reg, orig_prob)
                    prim_cost = expanded.total_cost
                    vr = verify_closed_loop_trace(orig_prob, expanded, hidden_world=inst.hidden_world)
                else:
                    vr = verify_closed_loop_trace(orig_prob, res.trace, hidden_world=inst.hidden_world)
                verified_ok = vr.valid and ok
                assert vr.valid, f"Macro soundness failure on {fam_key}: {vr.errors}"
            elif res.status is SolverStatus.UNSOLVABLE:
                if macro_reg:
                    expanded = expand_macro_trace(res.trace, macro_reg, orig_prob)
                    prim_cost = expanded.total_cost
                    vr = verify_closed_loop_trace(orig_prob, expanded, hidden_world=inst.hidden_world)
                else:
                    vr = verify_closed_loop_trace(orig_prob, res.trace, hidden_world=inst.hidden_world)
                verified_ok = vr.valid and ok

            ex_orc = (res.oracle_steps - min_orc) if (min_orc is not None and ok) else None
            ms = res.elapsed_sec * 1000.0
            for bkey in ((cat, solver.name), ("ALL", solver.name)):
                b = agg[bkey]
                b["total"] += 1
                b["nodes_sum"] += res.nodes_expanded
                b["time_ms_sum"] += ms
                if ok:
                    b["passed"] += 1
                    b["prim_cost_sum"] += prim_cost
                    b["search_steps_sum"] += search_steps
                    b["macro_uses_sum"] += macro_uses
                if verified_ok:
                    b["verified"] += 1
                if ex_orc is not None:
                    b["ex_orc_sum"] += ex_orc
                    b["ex_orc_n"] += 1

    cat_order = {"Tier1-Observable": 0, "Tier2-Solvable": 1, "Tier2-Unsolvable": 2, "ALL": 3}
    solver_order = {s.name: i for i, s in enumerate(solvers)}
    rows: list[dict[str, Any]] = []
    for (cat, sname), st in sorted(
        agg.items(), key=lambda kv: (cat_order.get(kv[0][0], 99), solver_order.get(kv[0][1], 99))
    ):
        tot = st["total"]
        p = st["passed"]
        ex_n = st["ex_orc_n"]
        rows.append(
            {
                "category": cat,
                "solver": sname,
                "passed": p,
                "total": tot,
                "verified": st["verified"],
                "avg_prim_cost": round(st["prim_cost_sum"] / p, 2) if p > 0 else None,
                "avg_search_steps": round(st["search_steps_sum"] / p, 2) if p > 0 else None,
                "avg_macro_uses": round(st["macro_uses_sum"] / p, 2) if p > 0 else None,
                "avg_excess_oracles": round(st["ex_orc_sum"] / ex_n, 2) if ex_n > 0 else None,
                "avg_nodes": round(st["nodes_sum"] / max(1, tot), 2),
                "avg_time_ms": round(st["time_ms_sum"] / max(1, tot), 2),
            }
        )
    return {"use_macros": use_macros, "rows": rows}


def run_macro_experiment(
    *,
    device: torch.device,
    checkpoint_path: str = "checkpoints/m3a_ablation_min_feat.pt",
    tau_unsolv: float = 0.50,
    probe_heuristic: str = "max",
) -> dict[str, Any]:
    """Run disjoint warmup macro extraction + zero-retraining evaluation on TEST & ALIEN."""
    model, _ = load_checkpoint(checkpoint_path, device=device)
    gen = BenchmarkGenerator()
    test_d3 = gen.generate_dataset(
        seed=42, split=Split.TEST, num_tier1=10, num_tier2_solvable=10, num_tier2_unsolvable=6, difficulty=3
    )
    test_d4 = gen.generate_dataset(
        seed=42, split=Split.TEST, num_tier1=10, num_tier2_solvable=10, num_tier2_unsolvable=6, difficulty=4
    )
    alien = generate_alien_suite(seed=700)
    _warmup_model(model, alien[0].problem, device)

    warmup_solver = NeuralPolicyRollout(model=model, device=device)

    # 1. Disjoint warmup on Split.TEST (difficulty=2, seed=9000+)
    test_macros: dict[str, tuple[Any, tuple[MacroDefinition, ...]]] = {}
    for fam_idx in range(2):
        w_insts = [
            gen.generate_instance(
                seed=9000 + fam_idx * 100 + i,
                tier=2,
                split=Split.TEST,
                family_index=fam_idx,
                solvable=True,
                difficulty=2,
            )
            for i in range(8)
        ]
        fam_id = w_insts[0].family_id
        test_macros[fam_id] = _extract_domain_macros_via_warmup(
            warmup_instances=w_insts,
            solver=warmup_solver,
            seed_base=9000 + fam_idx * 100,
            max_macros=3,
        )

    # 2. Disjoint warmup on ALIEN (seed=9100+, strictly disjoint from seed=700)
    alien_macros: dict[str, tuple[Any, tuple[MacroDefinition, ...]]] = {}
    for d_idx, dom_name in enumerate(ALIEN_DOMAIN_NAMES):
        builder = _BUILDERS[dom_name]
        w_insts = [builder(9100 + d_idx * 100 + i, 2, True, i) for i in range(6)]
        alien_macros[dom_name] = _extract_domain_macros_via_warmup(
            warmup_instances=w_insts,
            solver=warmup_solver,
            seed_base=9100 + d_idx * 100,
            max_macros=3,
        )

    def _serialize_macros(m_dict: dict[str, tuple[Any, tuple[MacroDefinition, ...]]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for fk, (_, mlist) in m_dict.items():
            out[fk] = [
                {
                    "name": m.schema.name,
                    "arity": len(m.schema.params),
                    "cost": m.schema.cost,
                    "params": [(p.name, p.type_name) for p in m.schema.params],
                    "constituent_steps": list(m.constituent_steps),
                    "num_preconditions": len(m.schema.preconditions),
                    "num_effects": len(m.schema.effects),
                }
                for m in mlist
            ]
        return out

    solvers: list[BasePlanner] = [
        EpistemicGBFS(heuristic_mode="add"),
        NeuralPolicyRollout(model=model, device=device, name="MinFeat_L6(Rollout)"),
        AdaptiveNeuralPolicySearch(
            model=model,
            device=device,
            tau_unsolv=tau_unsolv,
            probe_max_nodes=400,
            probe_max_time_sec=0.15,
            probe_heuristic=probe_heuristic,
            certify_unsolvable_only=True,
            name="MinFeat_L6(Adaptive)",
        ),
    ]

    eval_out: dict[str, Any] = {}
    for suite_name, insts, f_macros, s_seed in (
        ("test_d3", test_d3, test_macros, 42),
        ("test_d4", test_d4, test_macros, 42),
        ("alien", alien, alien_macros, 700),
    ):
        print(f"[Part 3] Evaluating macros on {suite_name}...", flush=True)
        eval_out[suite_name] = {
            "without_macros_n5000": _eval_with_optional_macros(
                instances=insts,
                family_macros=f_macros,
                solvers=solvers,
                budget=SolverBudget(max_nodes=5_000, max_time_sec=10.0),
                seed_base=s_seed,
                use_macros=False,
            ),
            "with_macros_n5000": _eval_with_optional_macros(
                instances=insts,
                family_macros=f_macros,
                solvers=solvers,
                budget=SolverBudget(max_nodes=5_000, max_time_sec=10.0),
                seed_base=s_seed,
                use_macros=True,
            ),
            "without_macros_t2s": _eval_with_optional_macros(
                instances=insts,
                family_macros=f_macros,
                solvers=solvers,
                budget=SolverBudget(max_nodes=500_000, max_time_sec=2.0),
                seed_base=s_seed,
                use_macros=False,
            ),
            "with_macros_t2s": _eval_with_optional_macros(
                instances=insts,
                family_macros=f_macros,
                solvers=solvers,
                budget=SolverBudget(max_nodes=500_000, max_time_sec=2.0),
                seed_base=s_seed,
                use_macros=True,
            ),
        }

    return {
        "extracted_test_macros": _serialize_macros(test_macros),
        "extracted_alien_macros": _serialize_macros(alien_macros),
        "evaluations": eval_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neural_core.eval_m3b")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tau", type=float, default=0.50)
    parser.add_argument("--probe-heuristic", choices=["max", "add"], default="max")
    parser.add_argument("--output-json", default="results/m3b_lockin_macros.json")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    dev = resolve_device(args.device)

    p1 = run_minfeat_3seed_eval(
        device=dev,
        tau_unsolv=args.tau,
        probe_heuristic=args.probe_heuristic,
    )
    print("\n--- Part 1: 3-Seed MinFeat_L6 Lock-In Summary ---")
    for r in p1["summary"]:
        print(r)

    p2 = run_latent_geometry_diagnostic(device=dev)
    print("\n--- Part 2: Latent Geometry Diagnostic ---")
    print(json.dumps(p2, indent=2))

    p3 = run_macro_experiment(
        device=dev,
        tau_unsolv=args.tau,
        probe_heuristic=args.probe_heuristic,
    )
    print("\n--- Part 3: Extracted Macros ---")
    print(json.dumps({"test": p3["extracted_test_macros"], "alien": p3["extracted_alien_macros"]}, indent=2))

    payload = {
        "device": str(dev),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "tau_unsolv": args.tau,
        "probe_heuristic": args.probe_heuristic,
        "part1_minfeat_3seed": p1,
        "part2_latent_geometry": p2,
        "part3_verified_macros": p3,
    }
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[M3B] Exported full results -> {out_p} (elapsed={payload['wall_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
