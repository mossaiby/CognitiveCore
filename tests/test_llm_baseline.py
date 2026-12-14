"""Milestone 4 tests: zero-leakage LLM serialization, robust parsing, kernel-refereed closed loop.

All tests are deterministic and offline: LLM behaviour is simulated by scripted responders and
by a local loopback OpenAI-compatible HTTP server (no live inference endpoint required).
"""

from __future__ import annotations

import ast
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest

from formal_core.alien_domains import generate_alien_suite
from formal_core.generator import BenchmarkGenerator, Split
from formal_core.kernel import (
    EpistemicState,
    StepKind,
    TraceStep,
    applicable_actions,
    ground_problem,
    query_oracle,
    transition,
)
from formal_core.solvers import EpistemicGBFS, SolverBudget, SolverStatus
from formal_core.types import Atom, TruthVal
from formal_core.verifier import verify_closed_loop_trace
from neural_core.llm_baseline import (
    ERR_PARSE,
    ERR_SYMBOL,
    ERR_UNKNOWN_PRE,
    ERR_VIOLATED_PRE,
    FREE_OUTPUT_SPEC,
    MENU_OUTPUT_SPEC,
    PROTOCOL_FREE,
    PROTOCOL_MENU,
    PROTOCOLS,
    RefereeError,
    ST_RETRIES,
    ST_SOLVED,
    ST_UNSOLVABLE,
    SYSTEM_RULES,
    CallableClient,
    ChatResponse,
    LLMConfig,
    LLMTransportError,
    OpenAICompatClient,
    ProblemSerializer,
    WARN_CONTEXT_FULL,
    WARN_LENGTH_STOP,
    WARN_PROMPT_NEAR_CAP,
    context_warnings,
    detect_context_window,
    build_menu,
    build_turn_messages,
    list_models,
    parse_llm_json,
    run_llm_episode,
    validate_free_decision,
)

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------
# Fixtures / helpers
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def test_suite() -> tuple[Any, ...]:
    return BenchmarkGenerator().generate_dataset(
        seed=42, split=Split.TEST, num_tier1=10, num_tier2_solvable=10, num_tier2_unsolvable=6, difficulty=3
    )


@pytest.fixture(scope="module")
def alien_suite() -> tuple[Any, ...]:
    return generate_alien_suite(seed=700)


def _first_t2s(insts: tuple[Any, ...]) -> Any:
    return next(i for i in insts if i.tier == 2 and i.solvable)


class _MockOpenAIServer:
    """Loopback OpenAI-compatible server: `/v1/models` + `/v1/chat/completions` via a responder."""

    def __init__(
        self,
        responder: Callable[[dict[str, Any]], str],
        models: tuple[str, ...] = ("mock-model",),
        usage: dict[str, Any] | None = None,
        finish_reason: str = "stop",
        ps_context: int | None = None,
    ) -> None:
        usage = usage or {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "completion_tokens_details": {"reasoning_tokens": 2},
        }
        self.requests: list[dict[str, Any]] = []
        self.auth_headers: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:  # silence
                pass

            def _send(self, obj: dict[str, Any], code: int = 200) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/v1/models":
                    self._send({"object": "list", "data": [{"id": m, "object": "model"} for m in models]})
                elif self.path.rstrip("/") == "/api/ps" and ps_context is not None:  # Ollama loaded models
                    self._send({"models": [{"name": m, "model": m, "context_length": ps_context} for m in models]})
                else:
                    self._send({"error": "not found"}, 404)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
                outer.requests.append(body)
                outer.auth_headers.append(self.headers.get("Authorization", ""))
                content = responder(body)
                self._send(
                    {
                        "id": f"cmpl-{len(outer.requests)}",
                        "object": "chat.completion",
                        "choices": [
                            {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}
                        ],
                        "usage": usage,
                    }
                )

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_MockOpenAIServer":
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


_ATOM_RE = re.compile(r"(P\d+)\(([^)]*)\)")


def _parse_state_from_prompt(user_msg: str, gp: Any) -> EpistemicState:
    """Reconstruct the EpistemicState purely from the serialized prompt (TRUE / UNKNOWN / rest FALSE)."""
    vals = [TruthVal.FALSE] * len(gp.atoms)
    for label, tv in (("TRUE", TruthVal.TRUE), ("UNKNOWN", TruthVal.UNKNOWN)):
        line = next(l for l in user_msg.splitlines() if l.startswith(f"{label} ("))
        for pred, args in _ATOM_RE.findall(line.split(":", 1)[1]):
            atom = Atom(pred, tuple(a for a in args.split(",") if a))
            vals[gp.atom_to_id[atom]] = tv
    return EpistemicState(tuple(vals))


# ----------------------------------------------------------------------------
# 1. Zero leakage
# ----------------------------------------------------------------------------
_TEMPLATE_WORDS = set(re.findall(r"[A-Za-z_]+", SYSTEM_RULES + FREE_OUTPUT_SPEC + MENU_OUTPUT_SPEC))
_SCAFFOLD_WORDS = set(
    """TYPES subtype of PREDICATES OBJECTS ACTION SCHEMAS ORACLE pre eff none observes GOAL all must be KNOWN to
    hold cost STEPS EXECUTED SO FAR earlier step s omitted CURRENT STATE over well typed ground atoms TRUE FALSE
    UNKNOWN All other are UNMET LITERALS now MENU currently legal options declare the goal unreachable REFEREE
    your previous answer were REJECTED and nothing was executed Choose next Reply with exactly one JSON object
    for this observed no effect BLOCKED Additionally violated actual Unknown Valid Field got takes argument
    execute Fields string list names required""".split()
)
_SYMBOL_RE = re.compile(r"^[TPOAQV]\d+$")


def _real_feedback(ser: ProblemSerializer, st: EpistemicState) -> list[str]:
    """Genuine referee messages (unknown symbol, arity, UNKNOWN / violated precondition)."""
    gp = ser.gp
    cands: list[dict[str, Any]] = [{"kind": "ACTION", "schema": "A999", "args": []}, {"kind": "ORACLE"}]
    a0 = gp.domain.actions[0]
    cands.append({"kind": "ACTION", "schema": a0.name, "args": []})
    for op in gp.actions:
        cands.append({"kind": "ACTION", "schema": op.schema_name, "args": list(op.args)})
    msgs: list[str] = []
    for c in cands:
        v = validate_free_decision(c, ser, st)
        if isinstance(v, RefereeError) and v.message not in msgs:
            msgs.append(v.message)
        if len(msgs) >= 6:
            break
    return msgs


def _render_prompts(inst: Any) -> list[str]:
    """Prompts for both protocols at s0, and after one executed step with history + referee feedback."""
    gp = ground_problem(inst.problem)
    ser = ProblemSerializer(gp)
    s0 = gp.initial_state
    out: list[str] = []
    steps: list[TraceStep] = []
    ops = list(applicable_actions(s0, gp))
    from formal_core.kernel import applicable_oracles

    orcs = list(applicable_oracles(s0, gp))
    if orcs:
        o = orcs[0]
        s1 = query_oracle(s0, o, inst.hidden_world)
        obs = tuple((a, inst.hidden_world.values[aid]) for a, aid in zip(o.observed_atoms, o.observed_atom_ids))
        steps = [TraceStep(0, StepKind.ORACLE, o.schema_name, o.args, o.cost, obs, s0, s1)]
    elif ops:
        s1 = transition(s0, ops[0])
        steps = [TraceStep(0, StepKind.ACTION, ops[0].schema_name, ops[0].args, ops[0].cost, (), s0, s1)]
    else:
        s1 = s0
    for proto in PROTOCOLS:
        for st, hist in ((s0, []), (s1, steps)):
            menu = build_menu(gp, st) if proto == PROTOCOL_MENU else None
            msgs = build_turn_messages(ser, proto, st, hist, _real_feedback(ser, st), menu, 16)
            out.extend(m["content"] for m in msgs)
    return out


def test_prompt_zero_leakage(test_suite: tuple[Any, ...], alien_suite: tuple[Any, ...]) -> None:
    forbidden_ci = ("arch_", "alien", "family", "seed", "split", "tier", "prob_", "d_alien", "metadata", "hidden")
    for inst in (*test_suite, *alien_suite):
        meta_vals = {v for _, v in inst.problem.metadata if len(v) >= 4 and v not in ("true", "false", "none")}
        secrets = {inst.problem.name, inst.domain.name, inst.problem.domain.name, *meta_vals}
        for text in _render_prompts(inst):
            low = text.lower()
            for bad in forbidden_ci:
                assert bad not in low, f"leak {bad!r} in prompt"
            for sec in secrets:
                assert sec not in text, f"leak secret {sec!r}"
            # Whitelist: every word is fixed generic instruction text or an opaque symbol.
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
                assert tok in _TEMPLATE_WORDS or tok in _SCAFFOLD_WORDS or _SYMBOL_RE.match(tok), (
                    f"non-anonymized token {tok!r} in prompt"
                )


def test_state_serialization_is_exact_three_valued(test_suite: tuple[Any, ...], alien_suite: tuple[Any, ...]) -> None:
    """TRUE / UNKNOWN listed explicitly, everything else FALSE: round-trip must be exact (UNKNOWN != FALSE)."""
    for inst in (test_suite[0], _first_t2s(test_suite), alien_suite[0], _first_t2s(alien_suite)):
        gp = ground_problem(inst.problem)
        ser = ProblemSerializer(gp)
        st = gp.initial_state
        msgs = build_turn_messages(ser, PROTOCOL_FREE, st, [], [], None, 16)
        assert _parse_state_from_prompt(msgs[1]["content"], gp) == st
        t, u, nf = ser.state_partition(st)
        assert len(u) == st.unknown_count()
        assert len(t) + len(u) + nf == len(gp.atoms)
        if inst.tier == 2:
            assert len(u) > 0


# ----------------------------------------------------------------------------
# 2. Parser
# ----------------------------------------------------------------------------
def test_response_parser_strips_think_and_fences() -> None:
    raw = (
        '<think>Maybe {"kind": "ORACLE", "schema": "Q9", "args": []} ... no wait.</think>\n'
        'Final answer:\n```json\n{"kind": "ACTION", "schema": "A3", "args": ["O1", "O2"]}\n```'
    )
    assert parse_llm_json(raw) == {"kind": "ACTION", "schema": "A3", "args": ["O1", "O2"]}
    # Close tag only (opening tag injected by the chat template).
    raw2 = 'deliberating {"kind":"UNSOLVABLE"} hmm</think>{"kind": "ORACLE", "schema": "Q0", "args": ["O4"]}'
    assert parse_llm_json(raw2) == {"kind": "ORACLE", "schema": "Q0", "args": ["O4"]}
    # Last valid decision object wins; nested braces and trailing prose are tolerated.
    raw3 = 'I considered {"choice": 1} but prefer {"choice": 4, "why": {"x": 1}} as final.'
    assert parse_llm_json(raw3) == {"choice": 4, "why": {"x": 1}}
    assert parse_llm_json('```\n{"choice": "UNSOLVABLE"}\n```') == {"choice": "UNSOLVABLE"}
    # Unterminated think block -> nothing usable.
    assert parse_llm_json('<think>{"kind": "UNSOLVABLE"} still thinking') is None
    assert parse_llm_json("no json at all") is None


# ----------------------------------------------------------------------------
# 3. Free-action referee accounting over a real HTTP loopback
# ----------------------------------------------------------------------------
def test_free_action_catches_unknown_precond_and_false_unsolvable(alien_suite: tuple[Any, ...]) -> None:
    inst = _first_t2s(alien_suite)
    gp = ground_problem(inst.problem)
    s0 = gp.initial_state

    unk_act = next(a for a in gp.actions if any(s0.values[l.atom_id] is TruthVal.UNKNOWN for l in a.preconditions))
    legal = applicable_actions(s0, gp)[0]
    s1 = transition(s0, legal)
    viol_act = next(
        a
        for a in gp.actions
        if all(s1.values[l.atom_id] is not TruthVal.UNKNOWN for l in a.preconditions)
        and any(s1.values[l.atom_id] is not l.value for l in a.preconditions)
    )

    def j(op: Any) -> str:
        return json.dumps({"kind": "ACTION", "schema": op.schema_name, "args": list(op.args)})

    script = [
        "Let me think about this carefully. I will act now.",  # parse error
        '{"kind": "ACTION", "schema": "A999", "args": []}',  # unknown symbol
        f'<think>maybe {{"kind":"UNSOLVABLE"}}</think>\n```json\n{j(unk_act)}\n```',  # UNKNOWN precondition
        j(legal),  # recovered on the 3rd retry -> executed
        j(viol_act),  # known-violated precondition
        '{"kind": "UNSOLVABLE"}',  # false unsolvable claim (task is solvable)
    ]
    it = iter(script)
    with _MockOpenAIServer(lambda body: next(it)) as srv:
        cfg = LLMConfig(base_url=srv.base_url, model="mock-model", api_key_env="M4_TEST_UNSET_KEY_VAR")
        ep = run_llm_episode(inst.problem, inst.hidden_world, OpenAICompatClient(cfg), PROTOCOL_FREE, cfg, solvable=True)

    assert ep.errors == {ERR_PARSE: 1, ERR_SYMBOL: 1, ERR_UNKNOWN_PRE: 1, ERR_VIOLATED_PRE: 1}
    assert ep.blocked_illegal == 3
    assert ep.retries == 4
    assert ep.status == ST_UNSOLVABLE and ep.unsolvable_claim
    assert ep.false_unsolvable_claims == 1 and ep.true_unsolvable_claims == 0
    assert len(ep.trace.steps) == 1 and ep.trace.steps[0].schema_name == legal.schema_name
    assert ep.llm_calls == 6
    assert ep.tokens == {"prompt_tokens": 60, "completion_tokens": 30, "total_tokens": 90, "reasoning_tokens": 12}
    # Referee feedback is replayed verbatim on the retry.
    assert "UNKNOWN in the current state" in srv.requests[3]["messages"][1]["content"]
    # Request hygiene: greedy decoding, no forced response_format, fallback bearer.
    assert all(r["temperature"] == 0.0 and "response_format" not in r for r in srv.requests)
    assert all("reasoning_effort" not in r for r in srv.requests)  # only sent when configured
    assert set(srv.auth_headers) == {"Bearer ollama"}

    vr = verify_closed_loop_trace(inst.problem, ep.trace, hidden_world=inst.hidden_world)
    assert not vr.valid  # the uncertified UNSOLVABLE claim is rejected by the verifier...
    assert "PRECONDITION_COMPLIANCE" in vr.checks_passed  # ...but every executed step was sound.

    # Retries exhaust -> episode aborted as failed.
    bad = CallableClient(lambda msgs: "nope")
    ep2 = run_llm_episode(inst.problem, inst.hidden_world, bad, PROTOCOL_FREE, LLMConfig(), solvable=True)
    assert ep2.status == ST_RETRIES and ep2.errors[ERR_PARSE] == 4 and not ep2.trace.steps


def test_true_unsolvable_claim_is_heuristic_only(alien_suite: tuple[Any, ...]) -> None:
    inst = next(i for i in alien_suite if i.tier == 2 and not i.solvable)
    ep = run_llm_episode(
        inst.problem, inst.hidden_world, CallableClient(lambda m: '{"choice": "UNSOLVABLE"}'), PROTOCOL_MENU, solvable=False
    )
    assert ep.status == ST_UNSOLVABLE and ep.true_unsolvable_claims == 1 and ep.false_unsolvable_claims == 0


# ----------------------------------------------------------------------------
# 4. Shielded menu solves a real Tier-2 instance, verified end-to-end
# ----------------------------------------------------------------------------
def _planning_menu_responder(gp: Any) -> Callable[[list[dict[str, str]]], ChatResponse]:
    """Mock LLM that reads ONLY the prompt text, replans with GBFS(h_add), and answers a menu index."""
    planner = EpistemicGBFS(heuristic_mode="add")
    menu_re = re.compile(r"^\[(\d+)\] (ACTION|ORACLE) (\w+)\(([^)]*)\)", re.M)

    def respond(messages: list[dict[str, str]]) -> ChatResponse:
        user = messages[1]["content"]
        state = _parse_state_from_prompt(user, gp)
        res = planner.plan(gp, start_state=state, budget=SolverBudget(max_nodes=20_000, max_time_sec=10.0))
        assert res.status is SolverStatus.SOLVED and res.plan
        step = res.plan[0]
        for idx, kind, schema, args in menu_re.findall(user):
            if kind == step.kind.value and schema == step.schema_name and tuple(a for a in args.split(",") if a) == step.args:
                return ChatResponse(
                    content=f'<think>plan head is {step.signature()}</think>\n```json\n{{"choice": {idx}}}\n```',
                    usage={"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107, "reasoning_tokens": 0},
                )
        raise AssertionError(f"plan step {step.signature()} not in menu")

    return respond


@pytest.mark.parametrize("which", ["alien", "test"])
def test_shielded_menu_solves_and_verifies_tier2(
    which: str, test_suite: tuple[Any, ...], alien_suite: tuple[Any, ...]
) -> None:
    inst = _first_t2s(alien_suite if which == "alien" else test_suite)
    gp = ground_problem(inst.problem)
    client = CallableClient(_planning_menu_responder(gp))
    ep = run_llm_episode(inst.problem, inst.hidden_world, client, PROTOCOL_MENU, LLMConfig(), solvable=True)
    assert ep.status == ST_SOLVED
    assert ep.blocked_illegal == 0 and ep.errors[ERR_PARSE] == 0
    assert ep.oracle_steps >= 1  # genuinely epistemic: had to sense before acting
    vr = verify_closed_loop_trace(inst.problem, ep.trace, hidden_world=inst.hidden_world)
    assert vr.valid, vr.errors
    assert {"PRECONDITION_COMPLIANCE", "ORACLE_QUERY_LEGALITY", "SOUNDNESS_VS_HIDDEN_WORLD", "GOAL_SATISFIED"} <= set(
        vr.checks_passed
    )
    assert ep.tokens["total_tokens"] == 107 * ep.llm_calls


# ----------------------------------------------------------------------------
# 5. End-to-end CLI against the loopback server + model discovery
# ----------------------------------------------------------------------------
def test_eval_cli_end_to_end_with_mock_server(tmp_path: Path) -> None:
    from neural_core import eval_m4_llm

    def responder(body: dict[str, Any]) -> str:
        user = body["messages"][-1]["content"]
        return '{"choice": "UNSOLVABLE"}' if "MENU of currently legal" in user else '{"kind": "UNSOLVABLE"}'

    out = tmp_path / "m4.json"
    with _MockOpenAIServer(responder, models=("nomic-embed-text", "mock-model:8b"), ps_context=32768) as srv:
        assert list_models(srv.base_url) == ["nomic-embed-text", "mock-model:8b"]
        rc = eval_m4_llm.main(
            [
                "--base-url", srv.base_url, "--suites", "alien", "--categories", "Tier1,Tier2-Unsolvable",
                "--skip-neural", "--skip-classical", "--output-json", str(out),
            ]
        )
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["llm"]["evaluated_models"] == ["mock-model:8b"]  # embedding model skipped
    assert payload["context_windows"] == {"mock-model:8b": {"tokens": 32768, "source": "ollama /api/ps"}}
    assert srv.requests[0]["max_tokens"] == 1 and len(srv.requests[0]["messages"]) == 1  # warm-up only
    rows = {r["solver"]: r for r in payload["tables"]["alien"]}
    assert set(rows) == {
        "LLM-FreeAction [mock-model:8b, reasoning=default]",
        "LLM-ShieldedMenu [mock-model:8b, reasoning=default]",
    }
    for r in rows.values():
        assert r["episodes"] == 8
        assert r["tier1"] == "0/4" and r["tier2_solvable"] == "0/0"
        assert r["tier2_unsolv_claim_correct"] == "4/4"
        assert r["tier2_unsolv_self_certified"] == "0/4"  # heuristic claims are never certificates
        assert r["false_unsolvable_rate_pct"] == 100.0
        assert r["avg_tokens_per_ep"] == 15.0
        # Soundness split: correct LLM guesses are never counted as certified proofs.
        assert r["verified_solvable"] == "0/4"
        assert r["certified_unsolvable"] == "0/4"
        assert (r["unsolvable_claims_correct"], r["unsolvable_claims"]) == (4, 8)
        assert r["unsolv_claim_precision_pct"] == 50.0 and r["unsolv_claim_recall_pct"] == 100.0
        assert r["unsolv_claim_f1_pct"] == 66.7
        assert r["legal_trace_pct"] == 100.0  # no step was executed, so nothing illegal
        assert r["context_warning_eps"] == 0
    md = out.with_suffix(".md").read_text(encoding="utf-8")
    assert "Certified Unsolvable" in md and "Verified Soundness" not in md
    eps = payload["episodes"]
    assert len(eps) == 16
    for e in eps:
        assert e["verify"]["prefix_ok"] and e["self_certified"] is False
        assert e["verifier_confirms_claim"] == (not e["solvable"])
    assert out.with_suffix(".md").exists()


def test_balanced_slices_match_spec() -> None:
    from neural_core.eval_m4_llm import build_alien_slice, build_test_slice

    t = build_test_slice()
    a = build_alien_slice()
    assert len(t) == 16 and len(a) == 16
    for sl in (t, a):
        cats = [("T1" if i.tier == 1 else ("T2S" if i.solvable else "T2U")) for i in sl]
        assert cats.count("T1") == 4 and cats.count("T2S") == 8 and cats.count("T2U") == 4
    t2s_fams = [i.family_id for i in t if i.tier == 2 and i.solvable]
    assert sum(f.endswith("ARCH_CONTINGENCY_GATE") for f in t2s_fams) == 4
    assert sum(f.endswith("ARCH_COUPLED_PAIR") for f in t2s_fams) == 4
    for dom in {i.domain_family for i in a}:
        d = [i for i in a if i.domain_family == dom]
        assert len(d) == 4 and sum(1 for i in d if i.tier == 2 and i.solvable) == 2
    assert len(build_test_slice(full=True)) == 26 and len(build_alien_slice(full=True)) == 32


# ----------------------------------------------------------------------------
# 6. Purity
# ----------------------------------------------------------------------------
def _top_imports(path: Path) -> set[str]:
    tops: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            tops.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            tops.add(node.module.split(".")[0])
    return tops


def test_formal_core_and_llm_client_stdlib_only() -> None:
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    for py in sorted((ROOT / "formal_core").glob("*.py")):
        extra = _top_imports(py) - stdlib - {"formal_core"}
        assert not extra, f"{py.name} imports non-stdlib {extra}"
    extra = _top_imports(ROOT / "neural_core" / "llm_baseline.py") - stdlib - {"formal_core"}
    assert not extra, f"llm_baseline.py imports non-stdlib {extra}"


def test_reasoning_effort_forwarded_when_configured() -> None:
    with _MockOpenAIServer(lambda b: '{"choice": "UNSOLVABLE"}') as srv:
        cfg = LLMConfig(base_url=srv.base_url, model="mock-model", reasoning_effort="none")
        OpenAICompatClient(cfg).complete([{"role": "user", "content": "hi"}])
    assert srv.requests[0]["reasoning_effort"] == "none"


def test_list_models_handles_empty_ollama_server() -> None:
    """Ollama with nothing pulled answers `{"data": null}`; discovery must return [] instead of crashing."""
    with _MockOpenAIServer(lambda b: "", models=()) as srv:
        assert list_models(srv.base_url) == []
    assert list_models("http://127.0.0.1:9/v1", timeout=0.5) == []  # nothing listening


def test_context_cap_warnings_logged_in_episode_telemetry(alien_suite: tuple[Any, ...]) -> None:
    """A prompt at Ollama's default 4096-token window (silent /v1 truncation) is flagged, not hidden."""
    inst = next(i for i in alien_suite if i.tier == 2 and not i.solvable)
    capped = {"prompt_tokens": 4096, "completion_tokens": 0, "total_tokens": 4096}
    with _MockOpenAIServer(lambda b: '{"kind": "UNSOLVABLE"}', usage=capped, finish_reason="length") as srv:
        cfg = LLMConfig(base_url=srv.base_url, model="mock-model", max_tokens=256)
        ep = run_llm_episode(inst.problem, inst.hidden_world, OpenAICompatClient(cfg), PROTOCOL_FREE, cfg, solvable=False)
    kinds = [w.split(":", 1)[0] for w in ep.warnings]
    assert kinds == [WARN_PROMPT_NEAR_CAP, WARN_CONTEXT_FULL, WARN_LENGTH_STOP]
    assert ep.context_warning_calls == 1 and ep.log[0]["warnings"] and ep.log[0]["finish_reason"] == "length"
    assert ep.summary_dict()["warnings"] == ep.warnings
    assert ep.status == ST_UNSOLVABLE  # telemetry only: the episode itself is unchanged

    # Same usage under a 32K window (user-raised num_ctx): only the length stop remains.
    big = LLMConfig(model="m", context_window=32768, max_tokens=256)
    resp = ChatResponse(content="", usage=capped, finish_reason="length")
    assert [w.split(":", 1)[0] for w in context_warnings(resp, big)] == [WARN_LENGTH_STOP]
    ok = ChatResponse(content="", usage={"prompt_tokens": 2000, "completion_tokens": 100}, finish_reason="stop")
    assert context_warnings(ok, LLMConfig(model="m")) == []
    off = context_warnings(resp, LLMConfig(model="m", context_window=None))  # window checks disabled
    assert [w.split(":", 1)[0] for w in off] == [WARN_LENGTH_STOP]


def test_max_tokens_configurable_for_reasoning_models() -> None:
    with _MockOpenAIServer(lambda b: "{}") as srv:
        for field_name in ("max_tokens", "max_completion_tokens"):
            cfg = LLMConfig(base_url=srv.base_url, model="m", max_tokens=8192, max_tokens_field=field_name)
            OpenAICompatClient(cfg).complete([{"role": "user", "content": "hi"}])
        OpenAICompatClient(LLMConfig(base_url=srv.base_url, model="m")).complete([{"role": "user", "content": "hi"}])
    a, b, c = srv.requests
    assert a["max_tokens"] == 8192 and "max_completion_tokens" not in a
    assert b["max_completion_tokens"] == 8192 and "max_tokens" not in b
    assert "max_tokens" not in c and "max_completion_tokens" not in c  # server default when unset
    for bad in ({"max_tokens": 0}, {"max_tokens_field": "num_predict"}, {"context_window": 0}, {"context_warn_frac": 1.5}):
        with pytest.raises(ValueError):
            LLMConfig(model="m", **bad)


def test_detect_context_window_from_ollama_ps() -> None:
    with _MockOpenAIServer(lambda b: "{}", models=("qwen3.5:4b",), ps_context=32768) as srv:
        assert detect_context_window(srv.base_url, "qwen3.5:4b") == 32768
        assert detect_context_window(srv.base_url, "not-loaded") is None
    with _MockOpenAIServer(lambda b: "{}") as srv:  # non-Ollama server: no /api/ps
        assert detect_context_window(srv.base_url, "mock-model") is None


def test_dropped_connection_is_a_transport_error() -> None:
    def boom(body: dict[str, Any]) -> str:
        raise RuntimeError("server crashed mid-request")

    with _MockOpenAIServer(boom) as srv:
        cfg = LLMConfig(base_url=srv.base_url, model="m", http_retries=0)
        with pytest.raises(LLMTransportError):
            OpenAICompatClient(cfg).complete([{"role": "user", "content": "hi"}])


def test_eval_aborts_on_transport_error_and_resumes(tmp_path: Path) -> None:
    """A dropped endpoint must stop the run (not be scored as model failures); --resume continues it."""
    from neural_core import eval_m4_llm

    calls = {"n": 0}

    def flaky(body: dict[str, Any]) -> str:
        calls["n"] += 1
        if 4 <= calls["n"] <= 6:  # 1 warm-up + 2 good episodes, then the "tunnel" is down for 3 attempts
            raise RuntimeError("connection lost")
        user = body["messages"][-1]["content"]
        return '{"choice": "UNSOLVABLE"}' if "MENU of currently legal" in user else '{"kind": "UNSOLVABLE"}'

    out = tmp_path / "m4.json"
    argv = [
        "--suites", "alien", "--categories", "Tier2-Unsolvable", "--limit", "2", "--skip-neural",
        "--skip-classical", "--output-json", str(out), "--model", "mock-model",
    ]
    with _MockOpenAIServer(flaky) as srv:
        cfg_args = ["--base-url", srv.base_url, *argv]
        assert eval_m4_llm.main(cfg_args) == eval_m4_llm.EXIT_TRANSPORT
        ckpt = out.with_suffix(".partial.jsonl")
        assert not out.exists() and len(ckpt.read_text(encoding="utf-8").splitlines()) == 2
        assert eval_m4_llm.main([*cfg_args, "--resume"]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert len(payload["episodes"]) == 2 * 2 * 1 and not ckpt.exists()
    assert all(e["status"] == "UNSOLVABLE" for e in payload["episodes"])
    assert calls["n"] == 1 + 2 + 3 + 1 + 2  # resumed run re-asks only the 2 unfinished episodes


def test_shard_spec_validation() -> None:
    import argparse

    from neural_core.eval_m4_llm import _shard_spec

    assert _shard_spec("0/2") == (0, 2) and _shard_spec("3/4") == (3, 4)
    for bad in ("2/2", "-1/2", "0/0", "1", "a/b"):
        with pytest.raises(argparse.ArgumentTypeError):
            _shard_spec(bad)


def test_shards_partition_the_slice_and_merge_by_resume(tmp_path: Path) -> None:
    """--shard K/N keeps unsharded indices, the shards partition the slice, and their episodes feed a
    final --resume run that re-asks the LLM nothing."""
    from neural_core import eval_m4_llm

    def responder(body: dict[str, Any]) -> str:
        user = body["messages"][-1]["content"]
        return '{"choice": "UNSOLVABLE"}' if "MENU of currently legal" in user else '{"kind": "UNSOLVABLE"}'

    base = [
        "--suites", "alien", "--categories", "Tier2-Unsolvable", "--limit", "4", "--skip-neural",
        "--skip-classical", "--model", "mock-model", "--protocols", "LLM-FreeAction", "--context-window", "off",
    ]
    shard_eps: list[dict[str, Any]] = []
    with _MockOpenAIServer(responder) as srv:
        for k in range(2):
            out = tmp_path / f"s{k}.json"
            argv = ["--base-url", srv.base_url, *base, "--shard", f"{k}/2", "--output-json", str(out)]
            assert eval_m4_llm.main(argv) == 0
            eps = json.loads(out.read_text(encoding="utf-8"))["episodes"]
            assert sorted(e["index"] for e in eps) == [k, k + 2]  # unsharded indices
            shard_eps += eps
        assert sorted(e["index"] for e in shard_eps) == [0, 1, 2, 3]
        merged = tmp_path / "merged.jsonl"
        merged.write_text("".join(json.dumps(e) + "\n" for e in shard_eps), encoding="utf-8")
        n_before = len(srv.requests)
        final = tmp_path / "final.json"
        argv = ["--base-url", srv.base_url, *base, "--checkpoint", str(merged), "--resume", "--output-json", str(final)]
        assert eval_m4_llm.main(argv) == 0
        assert len(srv.requests) == n_before  # every episode came from the shards
    payload = json.loads(final.read_text(encoding="utf-8"))
    assert len(payload["episodes"]) == 4
    assert payload["tables"]["alien"][0]["unsolvable_claims"] == 4


def _fake_ep(
    suite: str, idx: int, solver: str, kind: str, solvable: bool, status: str, certified: bool, cert_valid: bool = True
) -> dict[str, Any]:
    passed = (status == "SOLVED" and solvable) or (status == "UNSOLVABLE" and not solvable and (certified or kind == "llm"))
    cert = {}
    if kind != "llm" and status == "UNSOLVABLE":
        cert = {"certificate": {"kind": "FactClosure", "size": 3, "valid": cert_valid, "verify_ms": 1.0,
                                "emit_ms": 1.0, "covers_instance": False}}
    return {**cert,
        "suite": suite, "index": idx, "category": "Tier1" if solvable else "Tier2-Unsolvable", "family": "f",
        "solvable": solvable, "min_oracles": 0, "solver": solver, "solver_kind": kind, "model": "m",
        "status": status, "passed": passed, "unsolvable_claim": status == "UNSOLVABLE",
        "claim_correct": status == "UNSOLVABLE" and not solvable, "self_certified": certified,
        "verify": {"valid": True, "prefix_ok": True, "sound": True, "errors": []},
        "total_cost": 1.0, "oracle_steps": 0, "errors": {"parse_errors": 0, "unknown_symbol_errors": 0,
        "unknown_precond_violations": 0, "violated_precond_errors": 0}, "blocked_illegal": 0, "llm_calls": 0, "warnings": [], "wall_sec": 1.0,
        "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0},
    }


def test_report_separates_certified_proofs_from_llm_guesses(tmp_path: Path) -> None:
    """A planner's exact unsolvability proof counts as Certified Unsolvable; a correct LLM guess only
    as a claim (precision/F1). --rerender rebuilds the report and adds a pooled Overall table."""
    from neural_core import eval_m4_llm

    plan, llm, nocert = "Planner", "LLM-FreeAction [m, reasoning=default]", "Planner-NoCert"
    eps = []
    for suite in ("test_d3", "alien"):
        eps += [
            _fake_ep(suite, 1, nocert, "classical", False, "UNSOLVABLE", True, cert_valid=False),
            _fake_ep(suite, 0, plan, "classical", True, "SOLVED", False),
            _fake_ep(suite, 1, plan, "classical", False, "UNSOLVABLE", True),
            _fake_ep(suite, 0, llm, "llm", True, "UNSOLVABLE", False),  # false claim
            _fake_ep(suite, 1, llm, "llm", False, "UNSOLVABLE", False),  # right, but only a guess
        ]
    cfg = {"full": False, "planner_nodes": 1, "planner_time": 1.0, "max_steps": 1, "max_retries": 1, "max_time": 1.0,
           "json_mode": False, "reasoning_effort": None, "max_tokens": None, "max_tokens_field": "max_tokens"}
    payload = {
        "config": cfg, "context_windows": {}, "llm": {"base_url": "http://x"},
        "neural": {"device": "cuda", "device_name": "Test GPU", "checkpoint": "c.pt", "param_count": 7},
        "slices": {"test_d3": [{}, {}], "alien": [{}, {}]}, "tables": {}, "episodes": eps,
    }
    path = tmp_path / "r.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert eval_m4_llm.main(["--rerender", str(path)]) == 0
    out = json.loads(path.read_text(encoding="utf-8"))
    rows = {r["solver"]: r for r in out["tables"]["overall"]}
    assert rows[plan]["verified_solvable"] == "2/2" and rows[plan]["certified_unsolvable"] == "2/2"
    assert rows[plan]["unsolv_claim_precision_pct"] == 100.0 and rows[plan]["unsolv_claim_f1_pct"] == 100.0
    assert rows[llm]["verified_solvable"] == "0/2" and rows[llm]["certified_unsolvable"] == "0/2"
    assert (rows[llm]["unsolvable_claims_correct"], rows[llm]["unsolvable_claims"]) == (2, 4)
    assert rows[llm]["unsolv_claim_precision_pct"] == 50.0 and rows[llm]["unsolv_claim_f1_pct"] == 66.7
    assert rows[llm]["false_unsolvable_rate_pct"] == 100.0
    # search-verified but without a checkable standalone certificate: not a standalone proof
    assert rows[nocert]["search_certified_unsolvable"] == "2/2" and rows[nocert]["certified_unsolvable"] == "0/2"
    md = path.with_suffix(".md").read_text(encoding="utf-8")
    assert "Overall: TEST d=3 + ALIEN (4)" in md and "**Test GPU**" in md
    assert "Verified Solvable (x/2)" in md and "Certified Unsolvable (x/2, standalone search-free proof)" in md
    assert "Standalone unsolvability certificates" in md


def test_planner_unsolvable_claims_carry_standalone_certificates() -> None:
    """Live planner episodes attach a search-free certificate; trace replay reproduces it post hoc."""
    from neural_core import eval_m4_llm

    idx, inst = next((k, i) for k, i in enumerate(eval_m4_llm.build_alien_slice()) if not i.solvable)
    solver = EpistemicGBFS(heuristic_mode="add")
    rec = eval_m4_llm.run_planner_episode(
        "alien", idx, inst, solver, SolverBudget(max_nodes=5_000, max_time_sec=120.0), 700, "classical"
    )
    assert rec["status"] == "UNSOLVABLE" and rec["self_certified"]
    assert rec["certificate"]["valid"] and rec["standalone_certified"]
    replayed = eval_m4_llm.certify_planner_episode(inst, rec)
    assert replayed["valid"] and replayed["kind"] == rec["certificate"]["kind"]
    assert replayed["size"] == rec["certificate"]["size"]

    payload = {"config": {"full": False}, "episodes": [{k: v for k, v in rec.items() if k != "certificate"}]}
    assert eval_m4_llm.ensure_certificates(payload) == 1
    assert payload["episodes"][0]["certificate"]["valid"] and payload["episodes"][0]["standalone_certified"]
    assert eval_m4_llm.ensure_certificates(payload) == 0  # idempotent


def test_alien_english_suite_runs_same_instances(tmp_path: Path) -> None:
    """--suites alien_en evaluates the same ALIEN slice with English (non-obfuscated) symbols."""
    from neural_core import eval_m4_llm

    en, obf = eval_m4_llm.build_alien_english_slice(), eval_m4_llm.build_alien_slice()
    assert [(i.seed, i.tier, i.solvable, i.domain_family) for i in en] == [
        (i.seed, i.tier, i.solvable, i.domain_family) for i in obf
    ]
    prompts: list[str] = []

    def responder(body: dict[str, Any]) -> str:
        prompts.append(body["messages"][0]["content"])
        return '{"kind": "UNSOLVABLE"}'

    out = tmp_path / "en.json"
    argv = [
        "--suites", "alien_en", "--categories", "Tier2-Unsolvable", "--limit", "1", "--skip-neural",
        "--skip-classical", "--model", "mock-model", "--protocols", "LLM-FreeAction", "--context-window", "off",
        "--output-json", str(out),
    ]
    with _MockOpenAIServer(responder) as srv:
        assert eval_m4_llm.main(["--base-url", srv.base_url, *argv]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert [e["suite"] for e in payload["episodes"]] == ["alien_en"]
    sys_prompt = next(p for p in prompts if "symbolic world" in p)
    english = [a.name for a in en[[i for i, x in enumerate(en) if not x.solvable][0]].domain.actions]
    assert any(name in sys_prompt for name in english)
    assert "ALIEN English (obfuscate=False)" in payload["markdown"]
