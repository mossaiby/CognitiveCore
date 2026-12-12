"""Training script and checkpoint selection for `EpistemicCoreNet`.

Strictly trains on `Split.TRAIN` trajectories, selects checkpoints exclusively on
`Split.VAL` offline metrics + zero-shot VAL search performance, and verifies strict
alpha-renaming invariance on the resulting model.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from formal_core.generator import BenchmarkGenerator, Split, alpha_rename
from formal_core.kernel import EpistemicState, ground_problem
from formal_core.solvers import ContingentClosedLoopRunner, SolverBudget, SolverStatus
from neural_core.dataset import (
    TransitionRecord,
    build_clean_transition_dataset,
    load_transition_dataset,
    save_transition_dataset,
)
from neural_core.graph import (
    ATOM_FEAT_DIM,
    ATOM_MINIMAL_FEAT_DIM,
    OP_FEAT_DIM,
    OP_MINIMAL_FEAT_DIM,
    BatchedFactorGraph,
    FeatureMode,
    ProblemGraphTemplate,
    collate_factor_graphs,
    to_minimal_sample,
)
from neural_core.model import EpistemicCoreNet
from neural_core.search import NeuralGuidedGBFS


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve 'auto' to CUDA if available, otherwise CPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _collate_training_batch(
    records: list[TransitionRecord],
    device: torch.device,
) -> tuple[BatchedFactorGraph, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = collate_factor_graphs([r.sample for r in records]).to(device)
    target_ops = torch.tensor([r.target_op_idx for r in records], dtype=torch.long, device=device)
    val_targets = torch.tensor([r.value_target for r in records], dtype=torch.float32, device=device)
    solv_targets = torch.tensor([r.solvable for r in records], dtype=torch.float32, device=device)
    return batch, target_ops, val_targets, solv_targets


def _compute_multitask_loss(
    model: EpistemicCoreNet,
    batch: BatchedFactorGraph,
    target_ops: torch.Tensor,
    val_targets: torch.Tensor,
    solv_targets: torch.Tensor,
    pos_weight: torch.Tensor,
    w_pi: float = 1.0,
    w_val: float = 1.5,
    w_solv: float = 0.75,
) -> tuple[torch.Tensor, dict[str, float]]:
    out = model(batch)
    pos_mask = solv_targets > 0.5

    # 1. Masked Policy Cross-Entropy across solvable samples (single vectorized CE call)
    pos_list = pos_mask.detach().cpu().tolist()
    t_op_list = target_ops.detach().cpu().tolist()
    op_counts_list = batch.op_counts.detach().cpu().tolist()

    masked_slices: list[torch.Tensor] = []
    valid_targets: list[int] = []
    for b_idx in range(batch.batch_size):
        if not pos_list[b_idx]:
            continue
        t_op = int(t_op_list[b_idx])
        if t_op < 0:
            continue
        o_start = batch.op_offsets[b_idx]
        no = int(op_counts_list[b_idx])
        logits_b = out.pi_logits[o_start : o_start + no]
        app_b = batch.applicable_mask[o_start : o_start + no]
        masked_slices.append(logits_b.masked_fill(~app_b, -1e9))
        valid_targets.append(t_op)

    pi_count = len(valid_targets)
    if pi_count > 0:
        padded_logits = nn.utils.rnn.pad_sequence(
            masked_slices, batch_first=True, padding_value=-1e9
        )
        t_tensor = torch.tensor(valid_targets, dtype=torch.long, device=out.pi_logits.device)
        loss_pi = F.cross_entropy(padded_logits, t_tensor)
        pi_correct = int((padded_logits.argmax(dim=-1) == t_tensor).sum().item())
    else:
        loss_pi = torch.zeros((), dtype=torch.float32, device=out.pi_logits.device)
        pi_correct = 0

    # 2. Value Smooth L1 on solvable samples
    if torch.any(pos_mask):
        loss_val = F.smooth_l1_loss(out.value_pred[pos_mask], val_targets[pos_mask], beta=0.25)
        val_mae = float(torch.abs(out.value_pred[pos_mask] - val_targets[pos_mask]).mean().item())
    else:
        loss_val = torch.zeros((), dtype=torch.float32, device=out.value_pred.device)
        val_mae = 0.0

    # 3. Binary Cross-Entropy on Solvability
    loss_solv = F.binary_cross_entropy_with_logits(
        out.solvable_logit, solv_targets, pos_weight=pos_weight
    )
    solv_pred = (torch.sigmoid(out.solvable_logit) >= 0.5).to(torch.float32)
    solv_acc = float((solv_pred == solv_targets).to(torch.float32).mean().item())

    total_loss = w_pi * loss_pi + w_val * loss_val + w_solv * loss_solv
    metrics = {
        "loss": float(total_loss.item()),
        "loss_pi": float(loss_pi.item()),
        "loss_val": float(loss_val.item()),
        "loss_solv": float(loss_solv.item()),
        "pi_correct": float(pi_correct),
        "pi_count": float(pi_count),
        "val_mae": val_mae,
        "solv_acc": solv_acc,
    }
    return total_loss, metrics


@torch.inference_mode()
def evaluate_dataset_split(
    model: EpistemicCoreNet,
    records: list[TransitionRecord],
    device: torch.device,
    pos_weight: torch.Tensor,
    batch_size: int = 64,
) -> dict[str, float]:
    """Evaluate offline multi-task metrics over `records`."""
    model.eval()
    loss_sum = 0.0
    pi_loss_sum = 0.0
    val_loss_sum = 0.0
    solv_loss_sum = 0.0
    val_mae_sum = 0.0
    solv_acc_sum = 0.0
    pi_correct = 0.0
    pi_total = 0.0
    total_n = 0

    for start_i in range(0, len(records), batch_size):
        chunk = records[start_i : start_i + batch_size]
        batch, t_ops, v_tgts, s_tgts = _collate_training_batch(chunk, device)
        loss, m = _compute_multitask_loss(model, batch, t_ops, v_tgts, s_tgts, pos_weight)
        bsz = len(chunk)
        total_n += bsz
        loss_sum += float(loss.item()) * bsz
        pi_loss_sum += m["loss_pi"] * bsz
        val_loss_sum += m["loss_val"] * bsz
        solv_loss_sum += m["loss_solv"] * bsz
        val_mae_sum += m["val_mae"] * bsz
        solv_acc_sum += m["solv_acc"] * bsz
        pi_correct += m["pi_correct"]
        pi_total += m["pi_count"]

    denom = max(1, total_n)
    return {
        "loss": loss_sum / denom,
        "loss_pi": pi_loss_sum / denom,
        "loss_val": val_loss_sum / denom,
        "loss_solv": solv_loss_sum / denom,
        "pi_acc": pi_correct / max(1.0, pi_total),
        "val_mae": val_mae_sum / denom,
        "solv_acc": solv_acc_sum / denom,
    }


def evaluate_val_search(
    model: EpistemicCoreNet,
    device: torch.device,
    seed: int = 1234,
    *,
    small: bool = False,
) -> dict[str, float]:
    """Run zero-shot `NeuralGuidedGBFS` mini-evaluation strictly on held-out `Split.VAL`."""
    gen = BenchmarkGenerator()
    runner = ContingentClosedLoopRunner()
    planner = NeuralGuidedGBFS(model=model, device=device)
    budget = SolverBudget(max_nodes=80 if small else 1_200, max_time_sec=0.4 if small else 2.5)

    val_instances = []
    if small:
        val_instances.extend(
            gen.generate_dataset(
                seed=seed,
                split=Split.VAL,
                num_tier1=1,
                num_tier2_solvable=1,
                num_tier2_unsolvable=1,
                difficulty=1,
            )
        )
    else:
        for d_idx, diff in enumerate((2, 3)):
            val_instances.extend(
                gen.generate_dataset(
                    seed=seed + d_idx * 100,
                    split=Split.VAL,
                    num_tier1=2,
                    num_tier2_solvable=4,
                    num_tier2_unsolvable=2,
                    difficulty=diff,
                )
            )

    passed = 0
    nodes_sum = 0
    excess_sum = 0
    excess_n = 0
    for idx, inst in enumerate(val_instances):
        res = runner.run(inst.problem, inst.hidden_world, planner, budget=budget, seed=seed + idx)
        expected = SolverStatus.SOLVED if inst.solvable else SolverStatus.UNSOLVABLE
        if res.status is expected:
            passed += 1
            if inst.tier == 2 and inst.solvable and inst.min_oracles is not None:
                excess_sum += max(0, res.oracle_steps - inst.min_oracles)
                excess_n += 1
        nodes_sum += res.nodes_expanded

    total = len(val_instances)
    return {
        "val_search_solved": float(passed),
        "val_search_total": float(total),
        "val_search_rate": passed / max(1, total),
        "val_search_avg_nodes": nodes_sum / max(1, total),
        "val_search_excess_oracles": excess_sum / max(1, excess_n) if excess_n > 0 else 0.0,
    }


def verify_checkpoint_alpha_invariance(
    model: EpistemicCoreNet,
    device: torch.device,
    seed: int = 777,
) -> float:
    """Confirm model outputs remain alpha-renaming invariant within < 1e-5."""
    gen = BenchmarkGenerator()
    inst = gen.generate_instance(
        seed=seed, tier=2, split=Split.VAL, family_index=0, solvable=True, difficulty=3
    )
    gp1 = ground_problem(inst.problem)
    _, p2, _, rmap = alpha_rename(inst.domain, inst.problem, inst.hidden_world, seed=seed + 999)
    gp2 = ground_problem(p2)

    t1 = ProblemGraphTemplate(gp1, feature_mode=getattr(model, "feature_mode", "full"))  # type: ignore[arg-type]
    t2 = ProblemGraphTemplate(gp2, feature_mode=getattr(model, "feature_mode", "full"))  # type: ignore[arg-type]
    model.eval()
    with torch.inference_mode():
        o1 = model(t1.encode_states_batch([gp1.initial_state], device=device))
        o2 = model(t2.encode_states_batch([gp2.initial_state], device=device))

    max_diff = max(
        abs(float(o1.value_pred[0].item()) - float(o2.value_pred[0].item())),
        abs(float(o1.solvable_logit[0].item()) - float(o2.solvable_logit[0].item())),
    )
    for a1 in gp1.actions:
        id2 = gp2.action_to_id[
            (rmap.action_map[a1.schema_name], tuple(rmap.obj_map[x] for x in a1.args))
        ]
        max_diff = max(max_diff, abs(float(o1.pi_logits[a1.id].item()) - float(o2.pi_logits[id2].item())))
    for oc1 in gp1.oracles:
        id2 = len(gp2.actions) + gp2.oracle_to_id[
            (rmap.oracle_map[oc1.schema_name], tuple(rmap.obj_map[x] for x in oc1.args))
        ]
        max_diff = max(
            max_diff,
            abs(float(o1.pi_logits[len(gp1.actions) + oc1.id].item()) - float(o2.pi_logits[id2].item())),
        )
    return max_diff


def save_checkpoint(
    path: str | Path,
    model: EpistemicCoreNet,
    config: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": config,
            "metrics": metrics,
            "param_count": model.count_parameters(),
        },
        out,
    )


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[EpistemicCoreNet, dict[str, Any]]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = payload["model_config"]
    model = EpistemicCoreNet(
        hidden_dim=int(cfg["hidden_dim"]),
        num_layers=int(cfg["num_layers"]),
        rel_dim=int(cfg["rel_dim"]),
        dropout=float(cfg.get("dropout", 0.05)),
        atom_feat_dim=int(cfg.get("atom_feat_dim", ATOM_FEAT_DIM)),
        op_feat_dim=int(cfg.get("op_feat_dim", OP_FEAT_DIM)),
        feature_mode=str(cfg.get("feature_mode", "full")),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


def train_epistemic_core(
    *,
    train_data_path: str | Path = "data/m2_train.pt",
    val_data_path: str | Path = "data/m2_val.pt",
    checkpoint_path: str | Path = "checkpoints/epistemic_core_m2.pt",
    seed: int = 42,
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 1e-3,
    hidden_dim: int = 128,
    num_layers: int = 6,
    rel_dim: int = 8,
    device: str = "auto",
    rebuild_data: bool = False,
    val_search_every: int = 4,
    train_scale: str = "full",
    feature_mode: FeatureMode = "full",
) -> dict[str, Any]:
    """Generate/load TRAIN & VAL datasets, train `EpistemicCoreNet`, and save best VAL checkpoint."""
    t_start = time.perf_counter()
    torch.manual_seed(seed)
    random.seed(seed)
    dev = resolve_device(device)

    train_p = Path(train_data_path)
    val_p = Path(val_data_path)

    if rebuild_data or not train_p.exists() or not val_p.exists():
        if train_scale == "small":
            t_diffs = (1, 2)
            v_diffs = (2,)
            t1_n, t2s_n, t2u_n = 2, 3, 2
            v1_n, v2s_n, v2u_n = 2, 2, 1
        else:
            # ~240 TRAIN instances across difficulties 1,2,3 (~4.5k-9k transitions)
            # ~76 VAL instances across difficulties 2,3 (~1.5k-2.5k transitions)
            t_diffs = (1, 2, 3)
            v_diffs = (2, 3)
            t1_n, t2s_n, t2u_n = 24, 36, 18
            v1_n, v2s_n, v2u_n = 12, 16, 10

        print(f"[Dataset] Building clean TRAIN dataset on Split.TRAIN ({t1_n}/{t2s_n}/{t2u_n} per diff)...")
        train_records, train_stats = build_clean_transition_dataset(
            split=Split.TRAIN,
            seed=seed + 100,
            difficulties=t_diffs,
            tier1_per_diff=t1_n,
            tier2_solv_per_diff=t2s_n,
            tier2_unsolv_per_diff=t2u_n,
            include_contingent_policy=True,
        )
        save_transition_dataset(train_p, train_records, train_stats)
        print(f"[Dataset] Saved {len(train_records)} TRAIN transitions -> {train_p}")

        print(f"[Dataset] Building clean VAL dataset on Split.VAL ({v1_n}/{v2s_n}/{v2u_n} per diff)...")
        val_records, val_stats = build_clean_transition_dataset(
            split=Split.VAL,
            seed=seed + 9000,
            difficulties=v_diffs,
            tier1_per_diff=v1_n,
            tier2_solv_per_diff=v2s_n,
            tier2_unsolv_per_diff=v2u_n,
            include_contingent_policy=True,
        )
        save_transition_dataset(val_p, val_records, val_stats)
        print(f"[Dataset] Saved {len(val_records)} VAL transitions -> {val_p}")
    else:
        train_records, train_stats = load_transition_dataset(train_p)
        val_records, val_stats = load_transition_dataset(val_p)
        print(f"[Dataset] Loaded cached TRAIN ({len(train_records)}) and VAL ({len(val_records)}) transitions.")

    if feature_mode == "minimal":
        train_records = [
            TransitionRecord(
                sample=to_minimal_sample(r.sample),
                target_op_idx=r.target_op_idx,
                value_target=r.value_target,
                solvable=r.solvable,
                tier=r.tier,
                difficulty=r.difficulty,
                split=r.split,
            )
            for r in train_records
        ]
        val_records = [
            TransitionRecord(
                sample=to_minimal_sample(r.sample),
                target_op_idx=r.target_op_idx,
                value_target=r.value_target,
                solvable=r.solvable,
                tier=r.tier,
                difficulty=r.difficulty,
                split=r.split,
            )
            for r in val_records
        ]
        print("[Dataset] Sliced features to minimal mode (6 atom dims, 3 op dims).")

    atom_feat_dim = ATOM_MINIMAL_FEAT_DIM if feature_mode == "minimal" else ATOM_FEAT_DIM
    op_feat_dim = OP_MINIMAL_FEAT_DIM if feature_mode == "minimal" else OP_FEAT_DIM

    n_pos = sum(1 for r in train_records if r.solvable > 0.5)
    n_neg = len(train_records) - n_pos
    ratio = float(n_neg) / max(1.0, float(n_pos))
    pos_weight_val = max(0.5, min(4.0, ratio))
    pos_weight = torch.tensor(pos_weight_val, dtype=torch.float32, device=dev)

    model_cfg = {
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "rel_dim": rel_dim,
        "dropout": 0.05,
        "atom_feat_dim": atom_feat_dim,
        "op_feat_dim": op_feat_dim,
        "feature_mode": feature_mode,
    }
    model = EpistemicCoreNet(**model_cfg).to(dev)
    param_count = model.count_parameters()
    print(f"[Model] EpistemicCoreNet initialized on {dev} | params={param_count:,} | train_pos={n_pos}, train_neg={n_neg}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=5e-5)

    rng = random.Random(seed)
    best_score = -1e9
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    train_t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = list(train_records)
        rng.shuffle(shuffled)
        ep_loss = 0.0
        ep_pi = 0.0
        ep_pi_cnt = 0.0
        ep_n = 0

        for start_i in range(0, len(shuffled), batch_size):
            chunk = shuffled[start_i : start_i + batch_size]
            batch, t_ops, v_tgts, s_tgts = _collate_training_batch(chunk, dev)
            optimizer.zero_grad(set_to_none=True)
            loss, m = _compute_multitask_loss(model, batch, t_ops, v_tgts, s_tgts, pos_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bsz = len(chunk)
            ep_n += bsz
            ep_loss += float(loss.item()) * bsz
            ep_pi += m["pi_correct"]
            ep_pi_cnt += m["pi_count"]

        scheduler.step()
        val_m = evaluate_dataset_split(model, val_records, dev, pos_weight, batch_size=batch_size)

        run_search = (epoch % val_search_every == 0) or (epoch == epochs) or (epoch == 1)
        search_m: dict[str, float] = {}
        if run_search:
            search_m = evaluate_val_search(
                model, dev, seed=seed + 5000, small=(train_scale == "small")
            )
            composite = (
                search_m["val_search_rate"] * 100.0
                - 0.015 * search_m["val_search_avg_nodes"]
                - 2.0 * search_m["val_search_excess_oracles"]
                - 0.5 * val_m["loss"]
            )
        else:
            composite = -1e8  # Only select checkpoints evaluated with VAL search unless none yet

        row = {
            "epoch": epoch,
            "train_loss": round(ep_loss / max(1, ep_n), 4),
            "train_pi_acc": round(ep_pi / max(1.0, ep_pi_cnt), 4),
            "val_loss": round(val_m["loss"], 4),
            "val_pi_acc": round(val_m["pi_acc"], 4),
            "val_val_mae": round(val_m["val_mae"], 4),
            "val_solv_acc": round(val_m["solv_acc"], 4),
            **{k: round(v, 4) for k, v in search_m.items()},
        }
        history.append(row)

        improved = run_search and (composite > best_score)
        if improved:
            best_score = composite
            best_metrics = dict(row)
            save_checkpoint(
                checkpoint_path,
                model,
                model_cfg,
                {
                    "best_epoch": epoch,
                    "best_composite": composite,
                    "best_row": row,
                    "train_stats": train_stats,
                    "val_stats": val_stats,
                },
            )
        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] "
            f"tr_loss={row['train_loss']:.3f} tr_pi={row['train_pi_acc']:.3f} | "
            f"val_loss={row['val_loss']:.3f} val_pi={row['val_pi_acc']:.3f} "
            f"val_mae={row['val_val_mae']:.3f} val_solv={row['val_solv_acc']:.3f}"
            + (
                f" | VAL_SEARCH={int(search_m['val_search_solved'])}/{int(search_m['val_search_total'])} "
                f"nodes={search_m['val_search_avg_nodes']:.1f} ex_orc={search_m['val_search_excess_oracles']:.2f}"
                if run_search
                else ""
            )
            + (" *BEST*" if improved else "")
        )

    train_wall_sec = time.perf_counter() - train_t0
    best_model, _ = load_checkpoint(checkpoint_path, device=dev)
    alpha_diff = verify_checkpoint_alpha_invariance(best_model, dev, seed=seed + 77)
    print(f"[Verify] Alpha-renaming max output diff on best checkpoint: {alpha_diff:.2e}")

    summary = {
        "device": str(dev),
        "param_count": param_count,
        "train_stats": train_stats,
        "val_stats": val_stats,
        "train_wall_sec": round(train_wall_sec, 2),
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "best_val_metrics": best_metrics,
        "alpha_renaming_max_diff": alpha_diff,
        "history": history,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neural_core.train")
    parser.add_argument("--train-data", default="data/m2_train.pt")
    parser.add_argument("--val-data", default="data/m2_val.pt")
    parser.add_argument("--checkpoint", default="checkpoints/epistemic_core_m2.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--rel-dim", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--val-search-every", type=int, default=4)
    parser.add_argument("--train-scale", choices=["small", "full"], default="full")
    parser.add_argument("--feature-mode", choices=["full", "minimal"], default="full")
    parser.add_argument("--summary-out", default="results/m2_train_summary.json")
    args = parser.parse_args(argv)

    summary = train_epistemic_core(
        train_data_path=args.train_data,
        val_data_path=args.val_data,
        checkpoint_path=args.checkpoint,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        rel_dim=args.rel_dim,
        device=args.device,
        rebuild_data=args.rebuild_data,
        val_search_every=args.val_search_every,
        train_scale=args.train_scale,
        feature_mode=args.feature_mode,
    )
    out_p = Path(args.summary_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Train] Summary saved -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
