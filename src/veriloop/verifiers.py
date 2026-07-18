"""Verifier protocol and two built-in verifiers.

Every loop step is judged — pre-act verifiers can block a tool call before it
executes, post-act verifiers score what happened. Judgments are logged to the
trace alongside the step, so scores are first-class artifacts, not an
afterthought. This is reward-function discipline applied to agent steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, ValidationError

from veriloop.llm import Decision
from veriloop.tools import Observation, Tool

Phase = Literal["pre_act", "post_act"]


class Judgment(BaseModel):
    """A scored verdict from one verifier about one step."""

    verifier: str
    phase: Phase
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    reason: str


@dataclass(frozen=True)
class StepContext:
    """Everything a verifier may inspect about the current step."""

    task: str
    step_index: int
    max_steps: int
    decision: Decision
    tool: Tool | None
    observation: Observation | None = None


@runtime_checkable
class Verifier(Protocol):
    """The extension hook: implement this to add task-specific verifiers.

    ``phase`` decides when the verifier runs. A pre_act judgment with
    ``passed=False`` blocks tool execution for that step; post_act judgments
    are advisory scores recorded in the trace.
    """

    name: str
    phase: Phase

    def judge(self, ctx: StepContext) -> Judgment: ...


class SchemaVerifier:
    """Pre-act: block tool calls whose args do not validate against the tool schema."""

    name = "schema"
    phase: Phase = "pre_act"

    def judge(self, ctx: StepContext) -> Judgment:
        call = ctx.decision.tool_call
        if call is None:
            return self._judgment(1.0, True, "final answer step; no tool call to validate")
        if ctx.tool is None:
            return self._judgment(0.0, False, f"unknown tool: {call.tool!r}")
        try:
            ctx.tool.args_model.model_validate(call.args)
        except ValidationError as exc:
            first = exc.errors()[0]
            loc = ".".join(str(part) for part in first["loc"]) or "<root>"
            return self._judgment(
                0.0, False, f"invalid args for {call.tool}: {loc}: {first['msg']}"
            )
        return self._judgment(1.0, True, f"args match {call.tool} schema")

    def _judgment(self, score: float, passed: bool, reason: str) -> Judgment:
        return Judgment(
            verifier=self.name, phase=self.phase, score=score, passed=passed, reason=reason
        )


class BudgetVerifier:
    """Post-act: score remaining budget headroom (advisory, never blocks).

    A run that finishes early scores high; a run that burns its whole budget
    trends toward zero. Aggregated over a trace this is a step-efficiency signal.
    """

    name = "budget"
    phase: Phase = "post_act"

    def judge(self, ctx: StepContext) -> Judgment:
        score = max(0.0, 1.0 - ctx.step_index / ctx.max_steps)
        return Judgment(
            verifier=self.name,
            phase=self.phase,
            score=score,
            passed=True,
            reason=f"step {ctx.step_index + 1}/{ctx.max_steps}; headroom {score:.2f}",
        )
