"""LLM client protocol and a deterministic fake for tests, CI, and eval replays.

The loop only ever sees this protocol. Any model — Anthropic, OpenAI, a local
server, or a scripted fake — plugs in by implementing ``decide``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, model_validator

if TYPE_CHECKING:
    from collections.abc import Sequence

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
