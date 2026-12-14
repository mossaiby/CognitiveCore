"""Milestone 4: zero-leakage closed-loop LLM baseline inside the formal epistemic kernel.

STDLIB ONLY (urllib / json / re / time / os): plugs any OpenAI-compatible
`/v1/chat/completions` endpoint into `formal_core.kernel` as a step-by-step agent.

Two protocols:
  * LLM-FreeAction   - the LLM names any action/oracle schema + args; the kernel referees
                       legality, blocks illegal steps and returns exact error feedback.
  * LLM-ShieldedMenu - the kernel enumerates the exact numbered menu of currently legal
                       ground actions/oracles; the LLM only picks an index (LLM-Modulo bound).

Zero leakage: prompts are built ONLY from anonymized types, predicates, objects,
action/oracle schemas, goal and the current three-valued EpistemicState. Problem/domain
names, metadata, family ids, tier, split, seeds and the HiddenWorld are never serialized.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from formal_core.kernel import (
    EpistemicState,
    ExecutionTrace,
    GroundAction,
    GroundOracle,
    GroundProblem,
    HiddenWorld,
    StepKind,
    TraceStep,
    apply_world_action,
    applicable_actions,
    applicable_oracles,
    ground_problem,
    is_goal_satisfied,
    query_oracle,
    transition,
)
from formal_core.schema import Problem, is_subtype
from formal_core.types import Atom, Literal, TruthVal

PROTOCOL_FREE = "LLM-FreeAction"
PROTOCOL_MENU = "LLM-ShieldedMenu"
PROTOCOLS = (PROTOCOL_FREE, PROTOCOL_MENU)

# How the per-decision user message carries the past (each call is a fresh 2-message chat in
# both modes; nothing accumulates server-side):
#   * chat      - the M4 prompt: verbose "#i ORACLE ... -> observed ..." lines for the last
#                 `history_window` steps, the state, the unmet goal literals, menu, feedback.
#   * markovian - one compact line per executed step for the WHOLE episode
#                 ("t=1: Q0(O1) -> P1(O1)=FALSE"), the state once (TRUE + UNKNOWN atoms),
#                 the menu (ShieldedMenu) and the current step's referee feedback only.
HISTORY_CHAT = "chat"
HISTORY_MARKOVIAN = "markovian"
HISTORY_MODES = (HISTORY_CHAT, HISTORY_MARKOVIAN)

DEFAULT_BASE_URL = "http://localhost:11434/v1"

# Episode terminal statuses (ExecutionTrace.status uses the same strings).
ST_SOLVED = "SOLVED"
ST_UNSOLVABLE = "UNSOLVABLE"  # LLM *claimed* unsolvable (heuristic, uncertified)
ST_STEP_LIMIT = "STEP_LIMIT"
ST_RETRIES = "RETRIES_EXHAUSTED"
ST_TIMEOUT = "TIMEOUT"
ST_TRANSPORT = "TRANSPORT_ERROR"

ERR_PARSE = "parse_errors"
ERR_SYMBOL = "unknown_symbol_errors"
ERR_UNKNOWN_PRE = "unknown_precond_violations"
ERR_VIOLATED_PRE = "violated_precond_errors"
ERROR_KINDS = (ERR_PARSE, ERR_SYMBOL, ERR_UNKNOWN_PRE, ERR_VIOLATED_PRE)


# ============================================================================
# Configuration & transport
# ============================================================================
MAX_TOKENS_FIELDS = ("max_tokens", "max_completion_tokens")


@dataclass
class LLMConfig:
    """LLM endpoint + closed-loop episode limits."""

    base_url: str = DEFAULT_BASE_URL
    model: str = ""
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    max_tokens: int | None = None  # completion budget; None = server default
    # Request field carrying `max_tokens`: OpenAI reasoning models (o-series / gpt-5) reject
    # "max_tokens" and expect "max_completion_tokens"; Ollama and most local servers take either.
    max_tokens_field: str = "max_tokens"
    # Server context window used ONLY for telemetry warnings (Ollama defaults num_ctx to 4096 and
    # silently truncates the prompt on /v1 when it overflows; /v1 cannot raise num_ctx itself).
    context_window: int | None = 4096
    context_warn_frac: float = 0.9
    json_mode: bool = False
    reasoning_effort: str | None = None  # e.g. "none" disables Qwen3/Ollama thinking
    request_timeout: float = 300.0
    http_retries: int = 2
    max_steps: int = 60
    max_retries_per_step: int = 3
    max_time: float = 60.0
    history_window: int = 16
    history_mode: str = HISTORY_CHAT
    log_chars: int = 1500

    def __post_init__(self) -> None:
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer (or None for the server default).")
        if self.max_tokens_field not in MAX_TOKENS_FIELDS:
            raise ValueError(f"max_tokens_field must be one of {MAX_TOKENS_FIELDS}, got {self.max_tokens_field!r}.")
        if self.context_window is not None and self.context_window <= 0:
            raise ValueError("context_window must be positive (or None to disable context warnings).")
        if not 0.0 < self.context_warn_frac <= 1.0:
            raise ValueError("context_warn_frac must be in (0, 1].")
        if self.history_mode not in HISTORY_MODES:
            raise ValueError(f"history_mode must be one of {HISTORY_MODES}, got {self.history_mode!r}.")

    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        return key or "ollama"


@dataclass
class ChatResponse:
    """One chat completion: final text + token telemetry."""

    content: str
    usage: dict[str, int] = field(default_factory=dict)
    latency_sec: float = 0.0
    finish_reason: str | None = None


class LLMTransportError(RuntimeError):
    """Network / HTTP / malformed-envelope failure (never counted as an LLM planning error)."""


class LLMTimeoutError(LLMTransportError):
    """The request exceeded the remaining per-episode time budget."""


class ChatClient(Protocol):
    def complete(self, messages: list[dict[str, str]], timeout: float | None = None) -> ChatResponse: ...


def extract_usage(usage: dict[str, Any] | None) -> dict[str, int]:
    """Normalize OpenAI-style `usage` into prompt/completion/total/reasoning token counts."""
    out = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0}
    if not isinstance(usage, dict):
        return out
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        v = usage.get(k)
        if isinstance(v, (int, float)):
            out[k] = int(v)
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), (int, float)):
        out["reasoning_tokens"] = int(details["reasoning_tokens"])
    if out["total_tokens"] == 0:
        out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return out


class OpenAICompatClient:
    """Minimal stdlib client for an OpenAI-compatible `/chat/completions` endpoint."""

    def __init__(self, cfg: LLMConfig) -> None:
        if not cfg.model:
            raise ValueError("LLMConfig.model must be set for OpenAICompatClient.")
        self.cfg = cfg
        self.url = cfg.base_url.rstrip("/") + "/chat/completions"

    def complete(self, messages: list[dict[str, str]], timeout: float | None = None) -> ChatResponse:
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "stream": False,
        }
        if self.cfg.max_tokens is not None:
            body[self.cfg.max_tokens_field] = self.cfg.max_tokens
        if self.cfg.reasoning_effort is not None:
            body["reasoning_effort"] = self.cfg.reasoning_effort
        if self.cfg.json_mode:
            body["response_format"] = {"type": "json_object"}
        data = json.dumps(body).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.api_key()}",
        }
        req_timeout = self.cfg.request_timeout if timeout is None else max(1.0, min(timeout, self.cfg.request_timeout))

        last_err: Exception | None = None
        for attempt in range(self.cfg.http_retries + 1):
            t0 = time.perf_counter()
            req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")[:500]
                last_err = LLMTransportError(f"HTTP {e.code}: {detail}")
                if e.code < 500 and e.code != 429:
                    raise last_err from e
            except TimeoutError as e:
                raise LLMTimeoutError(f"request timed out after {req_timeout:.1f}s") from e
            except urllib.error.URLError as e:
                if isinstance(e.reason, TimeoutError):
                    raise LLMTimeoutError(f"request timed out after {req_timeout:.1f}s") from e
                last_err = LLMTransportError(f"URL error: {e.reason}")
            except (http.client.HTTPException, ConnectionError, OSError) as e:  # e.g. RemoteDisconnected
                last_err = LLMTransportError(f"connection error: {type(e).__name__}: {e}")
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                last_err = LLMTransportError(f"malformed JSON envelope: {e}")
            else:
                latency = time.perf_counter() - t0
                try:
                    msg = payload["choices"][0]["message"]
                except (KeyError, IndexError, TypeError) as e:
                    raise LLMTransportError(f"unexpected response envelope: {str(payload)[:300]}") from e
                content = msg.get("content") or ""
                if not isinstance(content, str):
                    content = json.dumps(content)
                finish = payload["choices"][0].get("finish_reason")
                return ChatResponse(
                    content=content,
                    usage=extract_usage(payload.get("usage")),
                    latency_sec=latency,
                    finish_reason=finish if isinstance(finish, str) else None,
                )
            if attempt < self.cfg.http_retries:
                time.sleep(min(4.0, 0.5 * (2**attempt)))
        raise last_err or LLMTransportError("unknown transport failure")


class CallableClient:
    """Wrap a Python callable `fn(messages) -> str | ChatResponse` as a ChatClient (mocks/tests)."""

    def __init__(self, fn: Callable[[list[dict[str, str]]], str | ChatResponse]) -> None:
        self.fn = fn

    def complete(self, messages: list[dict[str, str]], timeout: float | None = None) -> ChatResponse:
        out = self.fn(messages)
        return out if isinstance(out, ChatResponse) else ChatResponse(content=str(out))


def list_models(base_url: str = DEFAULT_BASE_URL, timeout: float = 5.0, api_key: str = "ollama") -> list[str]:
    """Return model ids served at `base_url` (`/models`, falling back to Ollama's `/api/tags`)."""
    headers = {"Authorization": f"Bearer {api_key}"}
    root = base_url.rstrip("/")
    try:
        req = urllib.request.Request(root + "/models", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        ids = [str(m["id"]) for m in (payload.get("data") or []) if isinstance(m, dict) and "id" in m]
        if ids:
            return ids
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    tags_root = root[: -len("/v1")] if root.endswith("/v1") else root
    try:
        with urllib.request.urlopen(tags_root + "/api/tags", timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return [str(m.get("name") or m.get("model")) for m in (payload.get("models") or []) if isinstance(m, dict)]
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def detect_context_window(base_url: str, model: str, timeout: float = 5.0) -> int | None:
    """Live context window of a LOADED model via Ollama's `/api/ps` (`context_length`), else None.

    This is the effective `num_ctx` (server/app setting), not the model's architectural maximum.
    Non-Ollama servers, or a model not currently loaded, yield None."""
    root = base_url.rstrip("/")
    root = root[: -len("/v1")] if root.endswith("/v1") else root
    try:
        with urllib.request.urlopen(root + "/api/ps", timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for m in payload.get("models") or []:
            if isinstance(m, dict) and model in (m.get("name"), m.get("model")):
                ctx = m.get("context_length")
                return int(ctx) if isinstance(ctx, (int, float)) and ctx > 0 else None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


# ============================================================================
# Robust response parsing
# ============================================================================
_THINK_RE = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def strip_reasoning(text: str) -> str:
    """Remove `<think>...</think>` blocks (and a dangling close-tag prefix) from model output."""
    out = _THINK_RE.sub("", text or "")
    m = re.search(r"</(think|thinking|reasoning)>", out, re.IGNORECASE)
    if m:  # opening tag consumed by the chat template: drop everything before the close tag
        out = out[m.end():]
    out = re.sub(r"<(think|thinking|reasoning)>.*\Z", "", out, flags=re.DOTALL | re.IGNORECASE)
    return out.strip()


def _json_objects_in(text: str) -> list[dict[str, Any]]:
    dec = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    i = 0
    while True:
        i = text.find("{", i)
        if i < 0:
            break
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
        i = end
    return found


def parse_llm_json(text: str) -> dict[str, Any] | None:
    """Extract the last decision-like JSON object from raw model output.

    Strips reasoning blocks, prefers fenced ```json blocks, and among all decodable objects
    returns the last one carrying a `kind` or `choice` key (else the last object).
    """
    clean = strip_reasoning(text)
    candidates: list[dict[str, Any]] = []
    for block in _FENCE_RE.findall(clean):
        candidates.extend(_json_objects_in(block))
    if not candidates:
        candidates = _json_objects_in(clean)
    if not candidates:
        return None
    for obj in reversed(candidates):
        if "kind" in obj or "choice" in obj:
            return obj
    return candidates[-1]


# ============================================================================
# Zero-leakage serialization
# ============================================================================
def _fmt_atom(atom: Atom) -> str:
    return f"{atom.predicate}({','.join(atom.args)})"


def _fmt_lit(lit: Literal) -> str:
    return f"{_fmt_atom(lit.atom)}={lit.value.to_str()}"


def _gp_lit(gp: GroundProblem, atom_id: int, val: TruthVal) -> str:
    return f"{_fmt_atom(gp.atoms[atom_id])}={val.to_str()}"


SYSTEM_RULES = """You are the decision module of a step-by-step planning agent operating in an abstract symbolic world.
All symbols are opaque identifiers. Types: T*, predicates: P*, objects: O*, action schemas: A*, sensing (oracle) schemas: Q*, parameters: V*.

SEMANTICS (three-valued, strict):
- Every ground atom is TRUE, FALSE or UNKNOWN in the current knowledge state.
- An action or oracle may be executed only if EVERY precondition literal is KNOWN to hold in the current state.
  A precondition requiring X=TRUE is NOT satisfied when X is UNKNOWN; X=FALSE is NOT satisfied when X is UNKNOWN.
- Executing an action deterministically sets each effect atom to the stated value; other atoms are unchanged.
- Executing an oracle reveals the real values (TRUE or FALSE) of its observed atoms; it changes nothing else.
- Parameter types must match (a subtype may be used where its parent type is required).
- The task is complete when every goal literal is KNOWN to hold. Prefer cheap plans and avoid unnecessary oracle calls.
- If you are convinced the goal cannot be reached in ANY world consistent with the current knowledge, declare UNSOLVABLE.
"""

FREE_OUTPUT_SPEC = """OUTPUT: reply with exactly ONE JSON object and nothing else, one of:
{"kind": "ACTION", "schema": "A0", "args": ["O1", "O2"]}
{"kind": "ORACLE", "schema": "Q0", "args": ["O1"]}
{"kind": "UNSOLVABLE"}
Arguments are listed in the schema's parameter order."""

MENU_OUTPUT_SPEC = """OUTPUT: reply with exactly ONE JSON object and nothing else, one of:
{"choice": 3}            (pick the numbered legal option 3 from the MENU)
{"choice": "UNSOLVABLE"} (declare the goal unreachable)"""


class ProblemSerializer:
    """Compact, unambiguous, zero-leakage text rendering of a grounded problem and its states."""

    def __init__(self, gp: GroundProblem) -> None:
        self.gp = gp
        self.domain = gp.domain
        self.problem = gp.problem
        self.type_map = self.domain.type_map()
        self.action_schemas = {a.name: a for a in self.domain.actions}
        self.oracle_schemas = {o.name: o for o in self.domain.oracles}
        self.object_types = {o.name: o.type_name for o in gp.objects}
        self._domain_text = self._render_domain()

    # ---- static part -----------------------------------------------------
    def _render_domain(self) -> str:
        d = self.domain
        lines: list[str] = ["TYPES:"]
        for t in sorted(d.types, key=lambda t: t.name):
            lines.append(f"  {t.name}" + (f" (subtype of {t.parent})" if t.parent else ""))
        lines.append("PREDICATES:")
        for p in sorted(d.predicates, key=lambda p: p.name):
            lines.append(f"  {p.name}({','.join(p.param_types)})")
        lines.append("OBJECTS:")
        by_type: dict[str, list[str]] = {}
        for o in self.gp.objects:
            by_type.setdefault(o.type_name, []).append(o.name)
        for tname in sorted(by_type):
            lines.append(f"  {tname}: {' '.join(by_type[tname])}")
        lines.append("ACTION SCHEMAS:")
        for a in sorted(d.actions, key=lambda a: a.name):
            params = ", ".join(f"{p.name}:{p.type_name}" for p in a.params)
            lines.append(f"  {a.name}({params}) cost={a.cost}")
            lines.append(f"    pre: {'; '.join(_fmt_lit(l) for l in a.preconditions) or '(none)'}")
            lines.append(f"    eff: {'; '.join(_fmt_lit(l) for l in a.effects) or '(none)'}")
        lines.append("ORACLE SCHEMAS:" if d.oracles else "ORACLE SCHEMAS: (none)")
        for q in sorted(d.oracles, key=lambda q: q.name):
            params = ", ".join(f"{p.name}:{p.type_name}" for p in q.params)
            lines.append(f"  {q.name}({params}) cost={q.cost}")
            lines.append(f"    pre: {'; '.join(_fmt_lit(l) for l in q.preconditions) or '(none)'}")
            lines.append(f"    observes: {'; '.join(_fmt_atom(a) for a in q.observed)}")
        lines.append("GOAL (all must be KNOWN to hold):")
        lines.append("  " + "; ".join(_gp_lit(self.gp, g.atom_id, g.value) for g in self.gp.goal))
        return "\n".join(lines)

    def domain_text(self) -> str:
        return self._domain_text

    def system_prompt(self, protocol: str) -> str:
        spec = MENU_OUTPUT_SPEC if protocol == PROTOCOL_MENU else FREE_OUTPUT_SPEC
        return f"{SYSTEM_RULES}\n{self._domain_text}\n\n{spec}"

    # ---- dynamic part ----------------------------------------------------
    def state_partition(self, state: EpistemicState) -> tuple[list[str], list[str], int]:
        true_atoms: list[str] = []
        unknown_atoms: list[str] = []
        n_false = 0
        for atom, val in zip(self.gp.atoms, state.values):
            if val is TruthVal.TRUE:
                true_atoms.append(_fmt_atom(atom))
            elif val is TruthVal.UNKNOWN:
                unknown_atoms.append(_fmt_atom(atom))
            elif val is TruthVal.FALSE:
                n_false += 1
            else:  # pragma: no cover - EpistemicState only holds TruthVal
                raise ValueError(f"non-TruthVal state entry {val!r}")
        if len(true_atoms) + len(unknown_atoms) + n_false != len(self.gp.atoms):
            raise AssertionError("state partition does not cover the atom universe")
        return true_atoms, unknown_atoms, n_false

    def state_text(self, state: EpistemicState) -> str:
        t, u, nf = self.state_partition(state)
        return (
            f"CURRENT STATE over {len(self.gp.atoms)} well-typed ground atoms:\n"
            f"TRUE ({len(t)}): {' '.join(t) if t else '(none)'}\n"
            f"UNKNOWN ({len(u)}): {' '.join(u) if u else '(none)'}\n"
            f"All other {nf} well-typed ground atoms are KNOWN FALSE."
        )

    def goal_status_text(self, state: EpistemicState) -> str:
        unmet = [
            f"{_gp_lit(self.gp, g.atom_id, g.value)} (now {state.values[g.atom_id].to_str()})"
            for g in self.gp.goal
            if state.values[g.atom_id] is not g.value
        ]
        return "UNMET GOAL LITERALS: " + ("; ".join(unmet) if unmet else "(none)")


def build_menu(gp: GroundProblem, state: EpistemicState) -> list[GroundAction | GroundOracle]:
    """Exact list of currently legal ground operators (actions then oracles, canonical order)."""
    return [*applicable_actions(state, gp), *applicable_oracles(state, gp)]


def menu_text(gp: GroundProblem, state: EpistemicState, menu: list[GroundAction | GroundOracle]) -> str:
    lines = [f"MENU of currently legal options ({len(menu)}):"]
    for i, op in enumerate(menu):
        if isinstance(op, GroundAction):
            eff = "; ".join(_gp_lit(gp, e.atom_id, e.value) for e in op.effects) or "(no effect)"
            lines.append(f"[{i}] ACTION {op.schema_name}({','.join(op.args)}) cost={op.cost} -> {eff}")
        else:
            obs = "; ".join(
                f"{_fmt_atom(a)}[{state.values[aid].to_str()}]"
                for a, aid in zip(op.observed_atoms, op.observed_atom_ids)
            )
            lines.append(f"[{i}] ORACLE {op.schema_name}({','.join(op.args)}) cost={op.cost} observes {obs}")
    lines.append('[UNSOLVABLE] declare the goal unreachable')
    return "\n".join(lines)


# ============================================================================
# Referee: interpret + validate a parsed decision against the kernel
# ============================================================================
@dataclass(frozen=True)
class Decision:
    kind: str  # "ACTION" | "ORACLE" | "UNSOLVABLE"
    op: GroundAction | GroundOracle | None = None


@dataclass(frozen=True)
class RefereeError:
    category: str
    message: str


def _norm_args(raw: Any) -> list[str] | None:
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [a for a in re.split(r"[\s,]+", raw.strip("()[] ")) if a]
    if not isinstance(raw, (list, tuple)):
        return None
    return [str(a).strip() for a in raw]


def validate_free_decision(
    obj: dict[str, Any] | None,
    ser: ProblemSerializer,
    state: EpistemicState,
) -> Decision | RefereeError:
    """Kernel-referee a free-form decision; never executes anything."""
    gp = ser.gp
    if not isinstance(obj, dict):
        return RefereeError(ERR_PARSE, "No valid JSON object found. Reply with exactly one JSON object.")
    kind = str(obj.get("kind", obj.get("type", ""))).strip().upper()
    if kind == "UNSOLVABLE":
        return Decision("UNSOLVABLE")
    if kind not in ("ACTION", "ORACLE"):
        return RefereeError(ERR_PARSE, f'Field "kind" must be "ACTION", "ORACLE" or "UNSOLVABLE", got {kind or None!r}.')
    schema_name = str(obj.get("schema", obj.get("name", ""))).strip()
    args = _norm_args(obj.get("args"))
    if not schema_name or args is None:
        return RefereeError(ERR_PARSE, 'Fields "schema" (string) and "args" (list of object names) are required.')

    table = ser.action_schemas if kind == "ACTION" else ser.oracle_schemas
    schema = table.get(schema_name)
    if schema is None:
        other = ser.oracle_schemas if kind == "ACTION" else ser.action_schemas
        if schema_name in other:
            right = "ORACLE" if kind == "ACTION" else "ACTION"
            return RefereeError(ERR_SYMBOL, f"{schema_name} is an {right} schema, not an {kind} schema.")
        valid = " ".join(sorted(table)) or "(none)"
        return RefereeError(ERR_SYMBOL, f"Unknown {kind} schema {schema_name!r}. Valid {kind} schemas: {valid}.")
    if len(args) != len(schema.params):
        return RefereeError(
            ERR_SYMBOL,
            f"{schema_name} takes {len(schema.params)} argument(s) "
            f"({', '.join(f'{p.name}:{p.type_name}' for p in schema.params)}), got {len(args)}.",
        )
    for a, p in zip(args, schema.params):
        otype = ser.object_types.get(a)
        if otype is None:
            return RefereeError(ERR_SYMBOL, f"Unknown object {a!r}.")
        if not is_subtype(otype, p.type_name, ser.type_map):
            return RefereeError(
                ERR_SYMBOL, f"Type error: object {a} has type {otype}, but parameter {p.name} requires {p.type_name}."
            )
    key = (schema_name, tuple(args))
    sig = f"{schema_name}({','.join(args)})"
    lookup = gp.action_to_id if kind == "ACTION" else gp.oracle_to_id
    if key not in lookup:
        return RefereeError(ERR_VIOLATED_PRE, f"{sig} has self-contradictory ground preconditions and can never execute.")
    op = gp.actions[lookup[key]] if kind == "ACTION" else gp.oracles[lookup[key]]

    unknown = [_gp_lit(gp, l.atom_id, l.value) for l in op.preconditions if state.values[l.atom_id] is TruthVal.UNKNOWN]
    violated = [
        f"{_gp_lit(gp, l.atom_id, l.value)} (actual {state.values[l.atom_id].to_str()})"
        for l in op.preconditions
        if state.values[l.atom_id] is not TruthVal.UNKNOWN and state.values[l.atom_id] is not l.value
    ]
    if unknown:
        msg = (
            f"BLOCKED {kind} {sig}: precondition(s) {'; '.join(unknown)} are UNKNOWN in the current state. "
            "A step may only execute when every precondition is KNOWN to hold."
        )
        if violated:
            msg += f" Additionally violated: {'; '.join(violated)}."
        return RefereeError(ERR_UNKNOWN_PRE, msg)
    if violated:
        return RefereeError(ERR_VIOLATED_PRE, f"BLOCKED {kind} {sig}: precondition(s) violated: {'; '.join(violated)}.")
    return Decision(kind, op)


def validate_menu_decision(
    obj: dict[str, Any] | None,
    ser: ProblemSerializer,
    state: EpistemicState,
    menu: list[GroundAction | GroundOracle],
) -> Decision | RefereeError:
    """Interpret `{"choice": k}` / `{"choice": "UNSOLVABLE"}` (or a free-form decision) against the menu."""
    if not isinstance(obj, dict):
        return RefereeError(ERR_PARSE, 'No valid JSON object found. Reply with exactly one JSON object like {"choice": 0}.')
    if "choice" in obj:
        ch = obj["choice"]
        if isinstance(ch, str):
            s = ch.strip().strip("[]").strip()
            if s.upper() == "UNSOLVABLE":
                return Decision("UNSOLVABLE")
            if re.fullmatch(r"-?\d+", s):
                ch = int(s)
            else:
                return RefereeError(ERR_PARSE, f'"choice" must be an integer menu index or "UNSOLVABLE", got {ch!r}.')
        if isinstance(ch, bool) or not isinstance(ch, (int, float)) or int(ch) != ch:
            return RefereeError(ERR_PARSE, f'"choice" must be an integer menu index or "UNSOLVABLE", got {ch!r}.')
        idx = int(ch)
        if not 0 <= idx < len(menu):
            return RefereeError(ERR_SYMBOL, f"Menu index {idx} out of range: valid indices are 0..{len(menu) - 1}.")
        op = menu[idx]
        return Decision("ACTION" if isinstance(op, GroundAction) else "ORACLE", op)
    # Fall back to free-form decisions (still fully refereed).
    return validate_free_decision(obj, ser, state)


# ============================================================================
# Context-window telemetry
# ============================================================================
WARN_PROMPT_NEAR_CAP = "PROMPT_NEAR_CONTEXT_CAP"
WARN_CONTEXT_FULL = "CONTEXT_FULL"
WARN_LENGTH_STOP = "FINISH_REASON_LENGTH"


def context_warnings(resp: ChatResponse, cfg: LLMConfig) -> list[str]:
    """Flag responses that suggest silent truncation (warnings only: never alters the episode).

    Ollama's OpenAI-compatible endpoint truncates an over-long prompt to `num_ctx` (4096 by default)
    without an error, so a `prompt_tokens` value at/near the window means the model probably did not
    see the whole problem. A full window (prompt + completion) or `finish_reason == "length"` means
    the answer was cut off (typical for long hidden reasoning)."""
    out: list[str] = []
    pt = int(resp.usage.get("prompt_tokens", 0))
    used = pt + int(resp.usage.get("completion_tokens", 0))
    ctx = cfg.context_window
    if ctx:
        if pt >= cfg.context_warn_frac * ctx:
            out.append(f"{WARN_PROMPT_NEAR_CAP}: prompt_tokens={pt} >= {cfg.context_warn_frac:.0%} of context_window={ctx}")
        if used >= ctx:
            out.append(f"{WARN_CONTEXT_FULL}: prompt+completion={used} >= context_window={ctx}")
    if resp.finish_reason == "length":
        out.append(f"{WARN_LENGTH_STOP}: completion stopped by token limit (max_tokens={cfg.max_tokens})")
    return out


# ============================================================================
# Closed-loop episode
# ============================================================================
@dataclass
class LLMEpisodeResult:
    protocol: str
    model: str
    status: str
    trace: ExecutionTrace
    total_cost: int
    action_steps: int
    oracle_steps: int
    errors: dict[str, int]
    retries: int
    llm_calls: int
    tokens: dict[str, int]
    elapsed_sec: float
    unsolvable_claim: bool
    true_unsolvable_claims: int
    false_unsolvable_claims: int
    log: list[dict[str, Any]]
    transport_error: str | None = None
    warnings: list[str] = field(default_factory=list)  # distinct context/truncation warnings
    context_warning_calls: int = 0  # LLM calls that raised at least one warning

    @property
    def blocked_illegal(self) -> int:
        return sum(self.errors[k] for k in (ERR_SYMBOL, ERR_UNKNOWN_PRE, ERR_VIOLATED_PRE))

    def summary_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "model": self.model,
            "status": self.status,
            "total_cost": self.total_cost,
            "action_steps": self.action_steps,
            "oracle_steps": self.oracle_steps,
            "errors": dict(self.errors),
            "blocked_illegal": self.blocked_illegal,
            "retries": self.retries,
            "llm_calls": self.llm_calls,
            "tokens": dict(self.tokens),
            "elapsed_sec": round(self.elapsed_sec, 3),
            "unsolvable_claim": self.unsolvable_claim,
            "true_unsolvable_claims": self.true_unsolvable_claims,
            "false_unsolvable_claims": self.false_unsolvable_claims,
            "transport_error": self.transport_error,
            "warnings": list(self.warnings),
            "context_warning_calls": self.context_warning_calls,
        }


def _history_line(step: TraceStep) -> str:
    sig = f"{step.schema_name}({','.join(step.args)})"
    if step.kind is StepKind.ORACLE:
        obs = "; ".join(f"{_fmt_atom(a)}={v.to_str()}" for a, v in step.observations)
        return f"#{step.step_index} ORACLE {sig} -> observed {obs}"
    return f"#{step.step_index} ACTION {sig} -> executed"


def build_turn_messages(
    ser: ProblemSerializer,
    protocol: str,
    state: EpistemicState,
    trace_steps: list[TraceStep],
    feedback: list[str],
    menu: list[GroundAction | GroundOracle] | None,
    history_window: int,
) -> list[dict[str, str]]:
    """Build the bounded, stateless chat for one decision (system = rules+domain, user = state)."""
    parts: list[str] = []
    hist = trace_steps[-history_window:] if history_window > 0 else []
    omitted = len(trace_steps) - len(hist)
    parts.append(f"STEPS EXECUTED SO FAR: {len(trace_steps)}")
    if hist:
        if omitted:
            parts.append(f"({omitted} earlier step(s) omitted)")
        parts.extend(_history_line(s) for s in hist)
    parts.append("")
    parts.append(ser.state_text(state))
    parts.append(ser.goal_status_text(state))
    if menu is not None:
        parts.append("")
        parts.append(menu_text(ser.gp, state, menu))
    if feedback:
        parts.append("")
        parts.append("REFEREE: your previous answer(s) for this step were REJECTED and nothing was executed:")
        parts.extend(f"- {fb}" for fb in feedback)
    parts.append("")
    parts.append("Choose the next step. Reply with exactly one JSON object.")
    return [
        {"role": "system", "content": ser.system_prompt(protocol)},
        {"role": "user", "content": "\n".join(parts)},
    ]


def _markovian_history_line(step: TraceStep) -> str:
    line = f"t={step.step_index}: {step.schema_name}({','.join(step.args)})"
    if step.kind is StepKind.ORACLE:
        line += " -> " + ", ".join(f"{_fmt_atom(a)}={v.to_str()}" for a, v in step.observations)
    return line


def build_markovian_messages(
    ser: ProblemSerializer,
    protocol: str,
    state: EpistemicState,
    trace_steps: list[TraceStep],
    feedback: list[str],
    menu: list[GroundAction | GroundOracle] | None,
) -> list[dict[str, str]]:
    """Markovian prompt: system = rules + output schema + domain + goal; one user message with
    the compact executed history, the current state (once), the menu and this step's feedback."""
    parts: list[str] = [f"HISTORY ({len(trace_steps)} executed step(s)):"]
    parts.extend(_markovian_history_line(s) for s in trace_steps)
    if not trace_steps:
        parts.append("(none)")
    parts.append("")
    parts.append(ser.state_text(state))
    if menu is not None:
        parts.append("")
        parts.append(menu_text(ser.gp, state, menu))
    if feedback:
        parts.append("")
        parts.append("REFEREE: your previous answer(s) for this step were REJECTED and nothing was executed:")
        parts.extend(f"- {fb}" for fb in feedback)
    parts.append("")
    parts.append("Choose the next step. Reply with exactly one JSON object.")
    return [
        {"role": "system", "content": ser.system_prompt(protocol)},
        {"role": "user", "content": "\n".join(parts)},
    ]


def run_llm_episode(
    problem: Problem,
    hidden_world: HiddenWorld,
    client: ChatClient,
    protocol: str = PROTOCOL_FREE,
    cfg: LLMConfig | None = None,
    solvable: bool | None = None,
    model_name: str | None = None,
) -> LLMEpisodeResult:
    """Run one closed-loop LLM episode refereed by the exact three-valued kernel.

    `solvable` (ground truth) is used ONLY for post-hoc accounting of UNSOLVABLE claims,
    never shown to the model.
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}")
    cfg = cfg or LLMConfig()
    gp = ground_problem(problem)
    if not hidden_world.is_consistent_with(gp.initial_state):
        raise ValueError("HiddenWorld is inconsistent with Problem initial epistemic state.")
    ser = ProblemSerializer(gp)

    t0 = time.perf_counter()
    state = gp.initial_state
    world = hidden_world
    steps: list[TraceStep] = []
    errors = {k: 0 for k in ERROR_KINDS}
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0}
    log: list[dict[str, Any]] = []
    total_cost = action_steps = oracle_steps = retries = llm_calls = 0
    status: str | None = None
    claim = False
    transport_error: str | None = None
    warns: list[str] = []
    warn_calls = 0

    while status is None:
        if is_goal_satisfied(state, gp.goal):
            status = ST_SOLVED
            break
        if len(steps) >= cfg.max_steps:
            status = ST_STEP_LIMIT
            break
        menu = build_menu(gp, state) if protocol == PROTOCOL_MENU else None
        feedback: list[str] = []
        decision: Decision | None = None
        for attempt in range(cfg.max_retries_per_step + 1):
            remaining = cfg.max_time - (time.perf_counter() - t0)
            if remaining <= 0.0:
                status = ST_TIMEOUT
                break
            if cfg.history_mode == HISTORY_MARKOVIAN:
                msgs = build_markovian_messages(ser, protocol, state, steps, feedback, menu)
            else:
                msgs = build_turn_messages(ser, protocol, state, steps, feedback, menu, cfg.history_window)
            try:
                resp = client.complete(msgs, timeout=remaining)
            except LLMTimeoutError as e:
                status, transport_error = ST_TIMEOUT, str(e)
                break
            except LLMTransportError as e:
                status, transport_error = ST_TRANSPORT, str(e)
                break
            llm_calls += 1
            for k in tokens:
                tokens[k] += int(resp.usage.get(k, 0))
            call_warns = context_warnings(resp, cfg)
            if call_warns:
                warn_calls += 1
                seen = {w.split(":", 1)[0] for w in warns}
                warns.extend(w for w in call_warns if w.split(":", 1)[0] not in seen)  # first per kind
            obj = parse_llm_json(resp.content)
            verdict = (
                validate_menu_decision(obj, ser, state, menu)
                if menu is not None
                else validate_free_decision(obj, ser, state)
            )
            entry: dict[str, Any] = {
                "step": len(steps),
                "attempt": attempt,
                "raw": resp.content[: cfg.log_chars],
                "parsed": obj,
                "usage": dict(resp.usage),
                "latency_sec": round(resp.latency_sec, 3),
            }
            if resp.finish_reason is not None:
                entry["finish_reason"] = resp.finish_reason
            if call_warns:
                entry["warnings"] = call_warns
            if menu is not None:
                entry["menu_size"] = len(menu)
            if isinstance(verdict, RefereeError):
                errors[verdict.category] += 1
                entry["verdict"] = verdict.category
                entry["referee"] = verdict.message
                log.append(entry)
                feedback.append(verdict.message)
                if attempt < cfg.max_retries_per_step:
                    retries += 1
                continue
            entry["verdict"] = "ACCEPTED"
            entry["decision"] = verdict.kind if verdict.op is None else f"{verdict.kind} {verdict.op.signature()}"
            log.append(entry)
            decision = verdict
            break
        if status is not None:
            break
        if decision is None:
            status = ST_RETRIES
            break
        if decision.kind == "UNSOLVABLE":
            claim = True
            status = ST_UNSOLVABLE
            break

        idx = len(steps)
        op = decision.op
        if isinstance(op, GroundAction):
            nxt = transition(state, op)
            world = apply_world_action(world, op)
            steps.append(TraceStep(idx, StepKind.ACTION, op.schema_name, op.args, op.cost, (), state, nxt))
            action_steps += 1
        else:
            assert isinstance(op, GroundOracle)
            obs = tuple((a, world.values[aid]) for a, aid in zip(op.observed_atoms, op.observed_atom_ids))
            nxt = query_oracle(state, op, world)
            steps.append(TraceStep(idx, StepKind.ORACLE, op.schema_name, op.args, op.cost, obs, state, nxt))
            oracle_steps += 1
        total_cost += op.cost
        state = nxt

    trace = ExecutionTrace(
        problem_name=problem.name,
        initial_state=gp.initial_state,
        steps=tuple(steps),
        final_state=state,
        status=status,
        total_cost=total_cost,
    )
    true_claims = int(claim and solvable is False)
    false_claims = int(claim and solvable is True)
    return LLMEpisodeResult(
        protocol=protocol,
        model=model_name or getattr(getattr(client, "cfg", None), "model", "") or "mock",
        status=status,
        trace=trace,
        total_cost=total_cost,
        action_steps=action_steps,
        oracle_steps=oracle_steps,
        errors=errors,
        retries=retries,
        llm_calls=llm_calls,
        tokens=tokens,
        elapsed_sec=time.perf_counter() - t0,
        unsolvable_claim=claim,
        true_unsolvable_claims=true_claims,
        false_unsolvable_claims=false_claims,
        log=log,
        transport_error=transport_error,
        warnings=warns,
        context_warning_calls=warn_calls,
    )


def compact_trace(trace: ExecutionTrace) -> list[dict[str, Any]]:
    """Step list without full state snapshots (states are kernel-reconstructible)."""
    return [
        {
            "i": s.step_index,
            "kind": s.kind.value,
            "op": f"{s.schema_name}({','.join(s.args)})",
            "cost": s.cost,
            **({"obs": {_fmt_atom(a): v.to_str() for a, v in s.observations}} if s.observations else {}),
        }
        for s in trace.steps
    ]
