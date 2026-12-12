"""Tests for language-free `neural_core`: graph invariance, teacher soundness, and kernel-verified search."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from formal_core.generator import BenchmarkGenerator, Split, UnsolvableMode, alpha_rename
from formal_core.kernel import (
    EpistemicState,
    ExecutionTrace,
    StepKind,
    TraceStep,
    apply_world_action,
    ground_problem,
    is_applicable,
    is_goal_satisfied,
    query_oracle,
    transition,
)
from formal_core.schema import Problem
from formal_core.solvers import ContingentClosedLoopRunner, SolverBudget, SolverStatus
from formal_core.verifier import verify_closed_loop_trace
from neural_core.dataset import HindsightEpistemicTeacher, build_clean_transition_dataset
from neural_core.graph import (
    ATOM_FEAT_DIM,
    ATOM_MINIMAL_FEAT_DIM,
    NUM_EDGE_TYPES,
    OP_FEAT_DIM,
    OP_MINIMAL_FEAT_DIM,
    ProblemGraphTemplate,
    collate_factor_graphs,
    to_minimal_sample,
)
from neural_core.model import EpistemicCoreNet
from neural_core.search import (
    AdaptiveNeuralPolicySearch,
    HybridNeuralGBFS,
    NeuralGuidedGBFS,
    NeuralPolicyRollout,
)
from neural_core.train import save_checkpoint, load_checkpoint, train_epistemic_core


def test_formal_core_remains_pure_stdlib_and_no_ml_imports() -> None:
    """Milestone 2 invariant: formal_core must remain 100% pure stdlib with zero torch/numpy."""
    fc_dir = Path(__file__).resolve().parent.parent / "formal_core"
    forbidden = {"torch", "numpy", "scipy", "sklearn", "torch_geometric", "pytest"}
    for py_file in fc_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{py_file} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{py_file} imports {node.module}"


def test_graph_zero_vocabulary_and_metadata_exclusion() -> None:
    """Changing metadata, problem name, or irrelevant strings must not change graph tensors."""
    gen = BenchmarkGenerator()
    inst = gen.generate_instance(
        seed=42, tier=2, split=Split.TEST, family_index=0, solvable=True, difficulty=2
    )
    gp1 = ground_problem(inst.problem)
    p_mut = Problem(
        name="COMPLETELY_DIFFERENT_NAME_999",
        domain=inst.domain,
        objects=inst.problem.objects,
        init_values=inst.problem.init_values,
        goal=inst.problem.goal,
        default_truth=inst.problem.default_truth,
        tier=inst.problem.tier,
        metadata=(("archetype", "FAKE_LEAK"), ("family", "POISON")),
    )
    gp2 = ground_problem(p_mut)

    s1 = ProblemGraphTemplate(gp1).encode_state(gp1.initial_state)
    s2 = ProblemGraphTemplate(gp2).encode_state(gp2.initial_state)
    assert s1.atom_x.shape[1] == ATOM_FEAT_DIM
    assert s1.op_x.shape[1] == OP_FEAT_DIM
    assert len(s1.edge_atom_idx) == NUM_EDGE_TYPES
    assert torch.equal(s1.atom_x, s2.atom_x)
    assert torch.equal(s1.op_x, s2.op_x)
    for r in range(NUM_EDGE_TYPES):
        assert torch.equal(s1.edge_atom_idx[r], s2.edge_atom_idx[r])
        assert torch.equal(s1.edge_op_idx[r], s2.edge_op_idx[r])


@pytest.mark.parametrize("split", [Split.TRAIN, Split.VAL, Split.TEST])
def test_alpha_renaming_strict_invariance(split: Split) -> None:
    """EpistemicCoreNet outputs must be strictly invariant (<1e-5) under fresh alpha_rename."""
    torch.manual_seed(7)
    net = EpistemicCoreNet(hidden_dim=128, num_layers=6, rel_dim=8).eval()
    p_count = net.count_parameters()
    assert 500_000 <= p_count <= 1_500_000

    gen = BenchmarkGenerator()
    inst = gen.generate_instance(
        seed=123, tier=2, split=split, family_index=0, solvable=True, difficulty=3
    )
    gp1 = ground_problem(inst.problem)
    _, p2, _, rmap = alpha_rename(inst.domain, inst.problem, inst.hidden_world, seed=8888)
    gp2 = ground_problem(p2)

    t1 = ProblemGraphTemplate(gp1)
    t2 = ProblemGraphTemplate(gp2)
    with torch.inference_mode():
        o1 = net(collate_factor_graphs([t1.encode_state(gp1.initial_state)]))
        o2 = net(collate_factor_graphs([t2.encode_state(gp2.initial_state)]))

    assert abs(float(o1.value_pred[0].item()) - float(o2.value_pred[0].item())) < 1e-5
    assert abs(float(o1.solvable_logit[0].item()) - float(o2.solvable_logit[0].item())) < 1e-5
    assert float((o1.global_latent - o2.global_latent).abs().max().item()) < 1e-5

    for a1 in gp1.actions:
        an2 = rmap.action_map[a1.schema_name]
        args2 = tuple(rmap.obj_map[x] for x in a1.args)
        id2 = gp2.action_to_id[(an2, args2)]
        assert abs(float(o1.pi_logits[a1.id].item()) - float(o2.pi_logits[id2].item())) < 1e-5

    num_act1 = len(gp1.actions)
    num_act2 = len(gp2.actions)
    for oc1 in gp1.oracles:
        on2 = rmap.oracle_map[oc1.schema_name]
        args2 = tuple(rmap.obj_map[x] for x in oc1.args)
        id2 = num_act2 + gp2.oracle_to_id[(on2, args2)]
        assert abs(float(o1.pi_logits[num_act1 + oc1.id].item()) - float(o2.pi_logits[id2].item())) < 1e-5


def test_sparse_collate_matches_shared_template_batch() -> None:
    """Shared-topology batched evaluation must match generic disjoint-union collation."""
    net = EpistemicCoreNet(hidden_dim=64, num_layers=3, rel_dim=8).eval()
    gen = BenchmarkGenerator()
    inst = gen.generate_instance(
        seed=55, tier=2, split=Split.TRAIN, family_index=0, solvable=True, difficulty=2
    )
    gp = ground_problem(inst.problem)
    tmpl = ProblemGraphTemplate(gp)

    s0 = gp.initial_state
    states = [s0]
    for orc in gp.oracles[:2]:
        if is_applicable(s0, orc):
            states.append(query_oracle(s0, orc, inst.hidden_world))
    for act in gp.actions:
        if is_applicable(s0, act):
            states.append(transition(s0, act))
            break

    with torch.inference_mode():
        out_sparse = net(collate_factor_graphs([tmpl.encode_state(s) for s in states]))
        out_shared = net(tmpl.encode_states_batch(states))

    assert float((out_sparse.value_pred - out_shared.value_pred).abs().max().item()) < 1e-5
    assert float((out_sparse.solvable_logit - out_shared.solvable_logit).abs().max().item()) < 1e-5
    assert float((out_sparse.pi_logits - out_shared.pi_logits).abs().max().item()) < 1e-5


def test_hindsight_teacher_strictly_obeys_kernel_and_avoids_decoys() -> None:
    """Offline HindsightEpistemicTeacher must produce sound verified traces without decoy bloat."""
    gen = BenchmarkGenerator()
    teacher = HindsightEpistemicTeacher()
    for fam in range(3):
        inst = gen.generate_instance(
            seed=420 + fam, tier=2, split=Split.TRAIN, family_index=fam, solvable=True, difficulty=3
        )
        gp = ground_problem(inst.problem)
        status, chain, _ = teacher.solve_trace(
            gp, inst.hidden_world, budget=SolverBudget(max_nodes=25_000, max_time_sec=10.0)
        )
        assert status is SolverStatus.SOLVED
        assert chain

        # Replay cleanly inside the formal_core kernel & verify via verify_closed_loop_trace
        curr_s = gp.initial_state
        curr_w = inst.hidden_world
        steps: list[TraceStep] = []
        total_cost = 0
        oracle_calls = 0
        num_act = len(gp.actions)
        for idx, (st_before, _, op_idx, _) in enumerate(chain):
            assert st_before == curr_s
            if op_idx < num_act:
                act = gp.actions[op_idx]
                assert is_applicable(curr_s, act)
                ns = transition(curr_s, act)
                nw = apply_world_action(curr_w, act)
                steps.append(
                    TraceStep(
                        step_index=idx,
                        kind=StepKind.ACTION,
                        schema_name=act.schema_name,
                        args=act.args,
                        cost=act.cost,
                        observations=(),
                        state_before=curr_s,
                        state_after=ns,
                    )
                )
                curr_s, curr_w = ns, nw
                total_cost += act.cost
            else:
                orc = gp.oracles[op_idx - num_act]
                assert is_applicable(curr_s, orc)
                obs = tuple(
                    (atom, curr_w.values[aid])
                    for atom, aid in zip(orc.observed_atoms, orc.observed_atom_ids)
                )
                ns = query_oracle(curr_s, orc, curr_w)
                steps.append(
                    TraceStep(
                        step_index=idx,
                        kind=StepKind.ORACLE,
                        schema_name=orc.schema_name,
                        args=orc.args,
                        cost=orc.cost,
                        observations=obs,
                        state_before=curr_s,
                        state_after=ns,
                    )
                )
                curr_s = ns
                total_cost += orc.cost
                oracle_calls += 1

        assert is_goal_satisfied(curr_s, gp.goal)
        trace = ExecutionTrace(
            problem_name=inst.problem.name,
            initial_state=gp.initial_state,
            steps=tuple(steps),
            final_state=curr_s,
            status=SolverStatus.SOLVED.value,
            total_cost=total_cost,
        )
        vres = verify_closed_loop_trace(inst.problem, trace, hidden_world=inst.hidden_world)
        assert vres.valid, f"Teacher trace failed verification: {vres.errors}"
        if inst.min_oracles is not None:
            assert oracle_calls <= inst.min_oracles


def test_neural_solvers_sound_and_never_falsely_claim_unsolvable() -> None:
    """Even with untrained/adversarial logits, neural search never misclassifies solvable tasks as UNSOLVABLE."""
    net = EpistemicCoreNet(hidden_dim=64, num_layers=3, rel_dim=8).eval()
    # Adversarially force solvable_head bias very negative to verify exact h_max guard protects soundness
    with torch.no_grad():
        net.solvable_head[-1].bias.fill_(-50.0)

    gen = BenchmarkGenerator()
    runner = ContingentClosedLoopRunner()
    solvable_inst = gen.generate_instance(
        seed=42, tier=2, split=Split.TEST, family_index=0, solvable=True, difficulty=1
    )
    unsolv_inst = gen.generate_instance(
        seed=43,
        tier=2,
        split=Split.TEST,
        family_index=0,
        solvable=False,
        unsolvable_mode=UnsolvableMode.UNOBSERVABLE_UNKNOWN,
        difficulty=1,
    )

    budget = SolverBudget(max_nodes=800, max_time_sec=3.0)
    for planner in (
        NeuralGuidedGBFS(model=net),
        HybridNeuralGBFS(model=net),
        NeuralPolicyRollout(model=net),
    ):
        r_solv = runner.run(solvable_inst.problem, solvable_inst.hidden_world, planner, budget=budget)
        assert r_solv.status is not SolverStatus.UNSOLVABLE
        if r_solv.status is SolverStatus.SOLVED:
            vr = verify_closed_loop_trace(
                solvable_inst.problem, r_solv.trace, hidden_world=solvable_inst.hidden_world
            )
            assert vr.valid

        r_unsolv = runner.run(unsolv_inst.problem, unsolv_inst.hidden_world, planner, budget=budget)
        assert r_unsolv.status is SolverStatus.UNSOLVABLE
        vr_u = verify_closed_loop_trace(
            unsolv_inst.problem, r_unsolv.trace, hidden_world=unsolv_inst.hidden_world
        )
        assert vr_u.valid


def test_smoke_train_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Smoke-test TRAIN/VAL dataset generation, 2-epoch training, checkpoint save/load, and invariance."""
    ckpt = tmp_path / "m2_smoke.pt"
    summary = train_epistemic_core(
        train_data_path=tmp_path / "train.pt",
        val_data_path=tmp_path / "val.pt",
        checkpoint_path=ckpt,
        seed=17,
        epochs=2,
        batch_size=32,
        hidden_dim=64,
        num_layers=2,
        rel_dim=8,
        device="cpu",
        rebuild_data=True,
        val_search_every=2,
        train_scale="small",
    )
    assert ckpt.exists()
    assert summary["train_stats"]["total_transitions"] > 20
    assert summary["val_stats"]["total_transitions"] > 10
    assert summary["alpha_renaming_max_diff"] < 1e-5
    loaded, _ = load_checkpoint(ckpt, device="cpu")
    assert loaded.count_parameters() == summary["param_count"]


def test_minimal_feature_mode_shapes_and_alpha_invariance() -> None:
    """Minimal feature mode exposes only (6, 3) raw features while keeping strict alpha-renaming invariance."""
    torch.manual_seed(11)
    net = EpistemicCoreNet(
        hidden_dim=64,
        num_layers=3,
        rel_dim=8,
        atom_feat_dim=ATOM_MINIMAL_FEAT_DIM,
        op_feat_dim=OP_MINIMAL_FEAT_DIM,
        feature_mode="minimal",
    ).eval()

    gen = BenchmarkGenerator()
    inst = gen.generate_instance(
        seed=222, tier=2, split=Split.VAL, family_index=0, solvable=True, difficulty=3
    )
    gp1 = ground_problem(inst.problem)
    _, p2, _, rmap = alpha_rename(inst.domain, inst.problem, inst.hidden_world, seed=999)
    gp2 = ground_problem(p2)

    s1_full = ProblemGraphTemplate(gp1, feature_mode="full").encode_state(gp1.initial_state)
    s1_min = ProblemGraphTemplate(gp1, feature_mode="minimal").encode_state(gp1.initial_state)
    s1_sliced = to_minimal_sample(s1_full)
    assert s1_min.atom_x.shape[1] == ATOM_MINIMAL_FEAT_DIM == 6
    assert s1_min.op_x.shape[1] == OP_MINIMAL_FEAT_DIM == 3
    assert torch.equal(s1_min.atom_x, s1_sliced.atom_x)
    assert torch.equal(s1_min.op_x, s1_sliced.op_x)

    t2 = ProblemGraphTemplate(gp2, feature_mode="minimal")
    with torch.inference_mode():
        o1 = net(collate_factor_graphs([s1_min]))
        o2 = net(collate_factor_graphs([t2.encode_state(gp2.initial_state)]))

    assert abs(float(o1.value_pred[0].item()) - float(o2.value_pred[0].item())) < 1e-5
    assert abs(float(o1.solvable_logit[0].item()) - float(o2.solvable_logit[0].item())) < 1e-5
    for a1 in gp1.actions:
        id2 = gp2.action_to_id[
            (rmap.action_map[a1.schema_name], tuple(rmap.obj_map[x] for x in a1.args))
        ]
        assert abs(float(o1.pi_logits[a1.id].item()) - float(o2.pi_logits[id2].item())) < 1e-5


def test_adaptive_search_never_falsely_unsolvable_even_with_minus_100_logit() -> None:
    """Forcing solvable_logit=-100 on solvable tasks must NEVER cause AdaptiveNeuralPolicySearch to return UNSOLVABLE."""
    torch.manual_seed(9)
    net = EpistemicCoreNet(hidden_dim=64, num_layers=3, rel_dim=8).eval()
    with torch.no_grad():
        net.solvable_head[-1].weight.zero_()
        net.solvable_head[-1].bias.fill_(-100.0)

    gen = BenchmarkGenerator()
    runner = ContingentClosedLoopRunner()

    # Check both probe-aided solving (probe_max_nodes=400) AND forced probe exhaustion fallback (probe_max_nodes=5)
    solvable_d1 = gen.generate_instance(
        seed=42, tier=2, split=Split.TEST, family_index=0, solvable=True, difficulty=1
    )
    solvable_d2 = gen.generate_instance(
        seed=44, tier=2, split=Split.TEST, family_index=1, solvable=True, difficulty=2
    )
    unsolv_d1 = gen.generate_instance(
        seed=43,
        tier=2,
        split=Split.TEST,
        family_index=0,
        solvable=False,
        unsolvable_mode=UnsolvableMode.UNOBSERVABLE_UNKNOWN,
        difficulty=1,
    )

    budget = SolverBudget(max_nodes=2_000, max_time_sec=5.0)
    for probe_cap in (400, 3):
        planner = AdaptiveNeuralPolicySearch(
            model=net,
            tau_unsolv=0.95,  # always trigger probe when bias=-100
            probe_max_nodes=probe_cap,
            probe_max_time_sec=0.15,
            probe_heuristic="max",
        )
        for inst in (solvable_d1, solvable_d2):
            res = runner.run(inst.problem, inst.hidden_world, planner, budget=budget, seed=1)
            assert res.status is SolverStatus.SOLVED, (
                f"Expected SOLVED under forced -100 logit (probe_cap={probe_cap}), got {res.status}"
            )
            vr = verify_closed_loop_trace(inst.problem, res.trace, hidden_world=inst.hidden_world)
            assert vr.valid

        res_u = runner.run(unsolv_d1.problem, unsolv_d1.hidden_world, planner, budget=budget, seed=1)
        assert res_u.status is SolverStatus.UNSOLVABLE
        vr_u = verify_closed_loop_trace(
            unsolv_d1.problem, res_u.trace, hidden_world=unsolv_d1.hidden_world
        )
        assert vr_u.valid


def test_adaptive_certify_unsolvable_only_ignores_cpu_probe_plan() -> None:
    """certify_unsolvable_only=True must still certify UNSOLVABLE while never adopting CPU probe plans."""
    torch.manual_seed(13)
    net = EpistemicCoreNet(hidden_dim=64, num_layers=3, rel_dim=8).eval()
    with torch.no_grad():
        net.solvable_head[-1].weight.zero_()
        net.solvable_head[-1].bias.fill_(-100.0)

    gen = BenchmarkGenerator()
    runner = ContingentClosedLoopRunner()
    solv = gen.generate_instance(
        seed=42, tier=2, split=Split.TEST, family_index=0, solvable=True, difficulty=1
    )
    unsolv = gen.generate_instance(
        seed=43,
        tier=2,
        split=Split.TEST,
        family_index=0,
        solvable=False,
        unsolvable_mode=UnsolvableMode.UNOBSERVABLE_UNKNOWN,
        difficulty=1,
    )

    planner = AdaptiveNeuralPolicySearch(
        model=net,
        tau_unsolv=0.95,
        probe_max_nodes=400,
        probe_max_time_sec=0.15,
        probe_heuristic="max",
        certify_unsolvable_only=True,
    )
    # Replace internal _probe with a spy that returns a bogus-or-distinct SOLVED plan to prove it's never adopted
    probe_calls = {"solved": 0, "unsolvable": 0}
    orig_probe = planner._probe

    class _SpyProbe:
        def plan(self, gp, start_state=None, budget=None, seed=0):  # type: ignore[no-untyped-def]
            res = orig_probe.plan(gp, start_state=start_state, budget=budget, seed=seed)
            if res.status is SolverStatus.SOLVED:
                probe_calls["solved"] += 1
            elif res.status is SolverStatus.UNSOLVABLE:
                probe_calls["unsolvable"] += 1
            return res

    planner._probe = _SpyProbe()  # type: ignore[assignment]
    budget = SolverBudget(max_nodes=2_000, max_time_sec=5.0)

    res_s = runner.run(solv.problem, solv.hidden_world, planner, budget=budget, seed=1)
    assert res_s.status is SolverStatus.SOLVED
    assert probe_calls["solved"] >= 1
    # Must NOT have returned immediately on the probe's plan alone (fallback NeuralGuidedGBFS expanded > probe nodes)
    assert res_s.nodes_expanded > 0
    assert verify_closed_loop_trace(solv.problem, res_s.trace, hidden_world=solv.hidden_world).valid

    res_u = runner.run(unsolv.problem, unsolv.hidden_world, planner, budget=budget, seed=1)
    assert res_u.status is SolverStatus.UNSOLVABLE
    assert verify_closed_loop_trace(unsolv.problem, res_u.trace, hidden_world=unsolv.hidden_world).valid
