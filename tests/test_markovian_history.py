"""M5C: `history_mode="markovian"` prompts stay bounded over 30 steps and leak nothing."""

from __future__ import annotations

import json
import random
import re
from typing import Any

import pytest

from formal_core.alien_domains import generate_alien_suite
from formal_core.generator import BenchmarkGenerator, Split
from formal_core.kernel import ground_problem
from neural_core.llm_baseline import (
    FREE_OUTPUT_SPEC,
    HISTORY_MARKOVIAN,
    MENU_OUTPUT_SPEC,
    PROTOCOL_MENU,
    SYSTEM_RULES,
    CallableClient,
    LLMConfig,
    ProblemSerializer,
    run_llm_episode,
)

N_STEPS = 30
MAX_HISTORY_LINE = 160  # chars; one compact line per executed step
_SYMBOL_RE = re.compile(r"^[TPOAQV]\d+$")
_WORDS = set(re.findall(r"[A-Za-z_]+", SYSTEM_RULES + FREE_OUTPUT_SPEC + MENU_OUTPUT_SPEC)) | set(
    """TYPES subtype of PREDICATES OBJECTS ACTION SCHEMAS ORACLE pre eff none observes GOAL all must be KNOWN to
    hold cost HISTORY executed step s t CURRENT STATE over well typed ground atoms TRUE FALSE UNKNOWN All other
    are MENU currently legal options declare the goal unreachable REFEREE your previous answer were REJECTED and
    nothing was Choose next Reply with exactly one JSON object for this observed no effect BLOCKED Additionally
    violated actual Unknown Valid Field got takes argument execute Fields string list names required index
    out range integer Menu indices valid""".split()
)


def _long_episode_instances() -> list[Any]:
    test = BenchmarkGenerator().generate_dataset(
        seed=42, split=Split.TEST, num_tier1=2, num_tier2_solvable=2, num_tier2_unsolvable=4, difficulty=3
    )
    alien = generate_alien_suite(seed=700)
    return [i for i in (*test, *alien) if i.tier == 2 and not i.solvable]


def _run(inst: Any) -> tuple[Any, list[tuple[int, int, list[dict[str, str]]]]]:
    """Random legal walk via the ShieldedMenu; the first answer of every step is rejected."""
    rng = random.Random(0)
    calls: list[tuple[int, int, list[dict[str, str]]]] = []
    state = {"step": -1, "attempt": 0}

    def respond(msgs: list[dict[str, str]]) -> str:
        user = msgs[-1]["content"]
        step = int(re.search(r"HISTORY \((\d+) executed", user).group(1))
        state["attempt"] = state["attempt"] + 1 if step == state["step"] else 0
        state["step"] = step
        calls.append((step, state["attempt"], msgs))
        n_menu = int(re.search(r"MENU of currently legal options \((\d+)\)", user).group(1))
        if state["attempt"] == 0:
            return json.dumps({"choice": 10_000})  # out of range -> referee feedback
        if n_menu == 0:
            return json.dumps({"choice": "UNSOLVABLE"})
        return json.dumps({"choice": rng.randrange(n_menu)})

    cfg = LLMConfig(history_mode=HISTORY_MARKOVIAN, max_steps=N_STEPS, max_time=600.0, context_window=None)
    ep = run_llm_episode(inst.problem, inst.hidden_world, CallableClient(respond), PROTOCOL_MENU, cfg, solvable=False)
    return ep, calls


@pytest.fixture(scope="module")
def episodes() -> list[tuple[Any, Any, list[tuple[int, int, list[dict[str, str]]]]]]:
    out = []
    for inst in _long_episode_instances():
        ep, calls = _run(inst)
        out.append((inst, ep, calls))
    assert any(len(ep.trace.steps) == N_STEPS for _, ep, _ in out), "no 30-step episode exercised"
    return out


def test_markovian_prompt_bounded_over_30_steps(episodes) -> None:
    for inst, ep, calls in episodes:
        ser = ProblemSerializer(ground_problem(inst.problem))
        system = calls[0][2][0]["content"]
        for step, attempt, msgs in calls:
            assert [m["role"] for m in msgs] == ["system", "user"]
            assert msgs[0]["content"] == system  # rules + schema + domain + goal, fixed
            user = msgs[1]["content"]
            assert user.count("CURRENT STATE") == 1 and user.count("\nTRUE (") == 1 and user.count("\nUNKNOWN (") == 1
            hist = [ln for ln in user.splitlines() if ln.startswith("t=")]
            assert len(hist) == step
            assert all(len(ln) <= MAX_HISTORY_LINE for ln in hist)
            # Feedback for the current step only: one line per rejected attempt of THIS step.
            assert len([ln for ln in user.splitlines() if ln.startswith("- ")]) == attempt
            # Everything except the history lines is the step-independent-size scaffold.
            state = ep.trace.steps[step].state_before if step < len(ep.trace.steps) else ep.trace.final_state
            fixed = len(user) - sum(len(ln) + 1 for ln in hist)
            assert fixed <= len(ser.state_text(state)) + 200 * (len(ser.gp.actions) + len(ser.gp.oracles)) + 600
        if len(ep.trace.steps) == N_STEPS:
            last_user = calls[-1][2][1]["content"]
            assert len(last_user) - len(calls[0][2][1]["content"]) <= N_STEPS * MAX_HISTORY_LINE + 4000


def test_markovian_prompt_zero_leakage(episodes) -> None:
    for inst, ep, calls in episodes:
        gp = ground_problem(inst.problem)
        meta_vals = {v for _, v in inst.problem.metadata if len(v) >= 4 and v not in ("true", "false", "none")}
        secrets = {inst.problem.name, inst.domain.name, inst.problem.domain.name, *meta_vals}
        for step, _attempt, msgs in calls:
            text = "\n".join(m["content"] for m in msgs)
            low = text.lower()
            for bad in ("arch_", "alien", "family", "seed", "split", "tier", "hidden", "metadata"):
                assert bad not in low, f"leak {bad!r}"
            for sec in secrets:
                assert sec not in text, f"leak secret {sec!r}"
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
                assert tok in _WORDS or _SYMBOL_RE.match(tok), f"non-anonymized token {tok!r}"
            # The history reveals only what oracles observed: no atom that is still UNKNOWN
            # in the state shown to the model appears with a truth value.
            state = ep.trace.steps[step].state_before if step < len(ep.trace.steps) else ep.trace.final_state
            hist = "\n".join(ln for ln in msgs[1]["content"].splitlines() if ln.startswith("t="))
            for atom, val in zip(gp.atoms, state.values):
                if val.to_str() == "UNKNOWN":
                    a = f"{atom.predicate}({','.join(atom.args)})"
                    assert f"{a}=TRUE" not in hist and f"{a}=FALSE" not in hist
