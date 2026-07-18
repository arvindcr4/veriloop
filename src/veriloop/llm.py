"""LLM client protocol, a deterministic fake for tests/CI, and a live
OpenRouter client for real-model eval runs.

The loop only ever sees this protocol. Any model — Anthropic, OpenAI, a local
server, or a scripted fake — plugs in by implementing ``decide``.
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, Field, ValidationError, model_validator

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from veriloop.tools import Tool
    from veriloop.trace import StepRecord


class ToolCall(BaseModel):
    """A request to invoke one registered tool with JSON-serializable args."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class Decision(BaseModel):
    """One think-step output: a thought plus exactly one of tool_call / answer."""

    thought: str
    tool_call: ToolCall | None = None
    answer: str | None = None

    @model_validator(mode="after")
    def _exactly_one_action(self) -> Decision:
        if (self.tool_call is None) == (self.answer is None):
            raise ValueError("decision must set exactly one of tool_call or answer")
        return self


@runtime_checkable
class LLMClient(Protocol):
    """Anything that can look at the task + step history and produce a Decision."""

    def decide(self, task: str, history: Sequence[StepRecord]) -> Decision: ...


class ScriptExhaustedError(RuntimeError):
    """Raised when a FakeLLM script runs out of decisions (on_exhausted='raise')."""


ExhaustedPolicy = Literal["raise", "repeat_last", "give_up"]


class FakeLLM:
    """Deterministic scripted client: replays a fixed decision sequence.

    Used by tests and the CI eval mode. ``on_exhausted`` controls behaviour past
    the end of the script: raise loudly (default), repeat the last decision
    (useful for budget-exhaustion tests), or emit a give-up answer.
    """

    def __init__(
        self,
        script: Sequence[Decision],
        on_exhausted: ExhaustedPolicy = "raise",
    ) -> None:
        if not script and on_exhausted == "repeat_last":
            raise ValueError("on_exhausted='repeat_last' requires a non-empty script")
        self._script = list(script)
        self._cursor = 0
        self._on_exhausted = on_exhausted

    def decide(self, task: str, history: Sequence[StepRecord]) -> Decision:
        del task, history  # deterministic: the script *is* the policy
        if self._cursor < len(self._script):
            decision = self._script[self._cursor]
            self._cursor += 1
            return decision
        match self._on_exhausted:
            case "repeat_last":
                return self._script[-1]
            case "give_up":
                return Decision(
                    thought="script exhausted; giving up",
                    answer="[gave up: script exhausted]",
                )
            case _:
                raise ScriptExhaustedError(f"script exhausted after {len(self._script)} decisions")


# --- live OpenRouter client ---------------------------------------------------

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

_SYSTEM_TEMPLATE = """\
You are a tool-using agent inside a ReAct loop with a hard step budget.

Available tools:
{tools}

At every step respond with ONLY one JSON object — no prose, no code fences — in \
exactly one of two shapes:
  {{"thought": "<brief reasoning>", "tool_call": {{"tool": "<name>", "args": {{...}}}}}}
  {{"thought": "<brief reasoning>", "answer": "<final answer to the task>"}}
Set exactly one of tool_call / answer, never both. Tool args must match the tool's \
JSON schema. Tool results arrive as user messages; a blocked or failed call reports \
its error so you can correct it on the next step. When the task is done, reply with \
the answer form."""


class LLMUsage(BaseModel):
    """Token and cost accounting accumulated across one client's API calls."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class CostCapExceededError(RuntimeError):
    """Raised before a call that would run past the client's accumulated cost cap."""


def render_system_prompt(tools: Iterable[Tool]) -> str:
    """Describe the registry's tools (name, description, args schema) for the model."""
    blocks = [
        f"- {tool.name}: {tool.description}\n"
        f"  args JSON schema: {json.dumps(tool.args_model.model_json_schema())}"
        for tool in tools
    ]
    return _SYSTEM_TEMPLATE.format(tools="\n".join(blocks))


class OpenRouterClient:
    """Live LLMClient over OpenRouter's OpenAI-compatible chat completions API.

    Guardrails: temperature 0 and capped ``max_tokens`` per call by default, plus
    an optional ``max_cost_usd`` hard stop — once accumulated cost (from the API's
    usage accounting) reaches the cap, the next ``decide`` raises instead of
    spending more. The API key is read from ``OPENROUTER_API_KEY`` and is never
    echoed into prompts, traces, or error messages.
    """

    def __init__(
        self,
        tools: Iterable[Tool] | None = None,
        *,
        system_prompt: str | None = None,
        model: str = "openai/gpt-4o-mini",
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        max_cost_usd: float | None = None,
        base_url: str = DEFAULT_OPENROUTER_BASE_URL,
        timeout_s: float = 60.0,
        http: httpx.Client | None = None,
    ) -> None:
        if system_prompt is None:
            if tools is None:
                raise ValueError("provide tools (a registry) or an explicit system_prompt")
            system_prompt = render_system_prompt(tools)
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("OPENROUTER_API_KEY is not set and no api_key was given")
        self._system_prompt = system_prompt
        self._model = model
        self._api_key = key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_cost_usd = max_cost_usd
        self._base_url = base_url.rstrip("/")
        self._http = http or httpx.Client(timeout=timeout_s)
        self.usage = LLMUsage()

    def decide(self, task: str, history: Sequence[StepRecord]) -> Decision:
        if self._max_cost_usd is not None and self.usage.cost_usd >= self._max_cost_usd:
            raise CostCapExceededError(
                f"accumulated cost ${self.usage.cost_usd:.4f} reached cap ${self._max_cost_usd:.2f}"
            )
        response = self._http.post(
            f"{self._base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={
                "model": self._model,
                "messages": self._messages(task, history),
                "temperature": self._temperature,
                "max_tokens": self._max_tokens,
                "response_format": {"type": "json_object"},
                "usage": {"include": True},
            },
        )
        response.raise_for_status()
        data = response.json()
        self._record_usage(data.get("usage") or {})
        content = data["choices"][0]["message"]["content"]
        return self._parse_decision(content)

    def _messages(self, task: str, history: Sequence[StepRecord]) -> list[dict[str, str]]:
        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": f"Task: {task}"},
        ]
        for record in history:
            messages.append(
                {"role": "assistant", "content": record.decision.model_dump_json(exclude_none=True)}
            )
            obs = record.observation
            feedback = (
                f"Observation (ok={obs.ok}): {obs.content}"
                if obs is not None
                else "No observation recorded."
            )
            failed = [j for j in record.judgments if not j.passed]
            if failed:
                reasons = "; ".join(f"{j.verifier}: {j.reason}" for j in failed)
                feedback += f"\nVerifier failures: {reasons}"
            messages.append({"role": "user", "content": feedback})
        return messages

    def _record_usage(self, usage: dict[str, Any]) -> None:
        self.usage.calls += 1
        self.usage.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.usage.completion_tokens += int(usage.get("completion_tokens") or 0)
        self.usage.cost_usd += float(usage.get("cost") or 0.0)

    def _parse_decision(self, content: str) -> Decision:
        text = content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else ""
            text = text.rsplit("```", 1)[0]
        try:
            return Decision.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValidationError) as exc:
            snippet = content[:200]
            raise ValueError(f"model returned an invalid decision: {exc}: {snippet!r}") from exc
