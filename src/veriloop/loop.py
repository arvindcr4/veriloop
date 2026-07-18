"""The core runtime: a minimal ReAct loop — think, act, observe — with a hard
step budget, verifier-scored steps, a kill switch, and a full JSONL trace.

Retry/fallback policy: a rejected or failed step *consumes budget* (no free
retries — budgets stay honest) and its error observation is fed back into the
history so the model can self-correct on the next step. Too many consecutive
failures stops the run instead of burning the rest of the budget.
"""

from __future__ import annotations

import threading
import time
from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from veriloop.tools import Observation, Tool, ToolRegistry
from veriloop.trace import RunEnd, RunStart, StepRecord, TraceWriter
from veriloop.verifiers import BudgetVerifier, SchemaVerifier, StepContext, Verifier

if TYPE_CHECKING:
    from collections.abc import Sequence

    from veriloop.llm import Decision, LLMClient


class StopReason(StrEnum):
    COMPLETED = "completed"
    BUDGET_EXHAUSTED = "budget_exhausted"
    KILLED = "killed"
    FAILED = "failed"


class LoopConfig(BaseModel):
    max_steps: int = Field(default=8, ge=1)
    max_consecutive_failures: int = Field(default=2, ge=1)


class RunResult(BaseModel):
    status: StopReason
    answer: str | None
    steps_used: int
    mean_verifier_score: float | None
    error: str | None = None
    records: list[StepRecord] = Field(default_factory=list)


class AgentLoop:
    """Drives one task to a terminal state. Every step is judged and traced."""

    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        verifiers: Sequence[Verifier] | None = None,
        trace: TraceWriter | None = None,
        config: LoopConfig | None = None,
        kill_switch: threading.Event | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.verifiers: tuple[Verifier, ...] = (
            tuple(verifiers) if verifiers is not None else (SchemaVerifier(), BudgetVerifier())
        )
        self.trace = trace
        self.config = config or LoopConfig()
        self.kill_switch = kill_switch or threading.Event()

    def run(self, task: str) -> RunResult:
        cfg = self.config
        records: list[StepRecord] = []
        self._emit(RunStart(task=task, max_steps=cfg.max_steps, ts=time.time()))

        status = StopReason.BUDGET_EXHAUSTED  # default if the loop runs out of steps
        answer: str | None = None
        run_error: str | None = None
        failures = 0

        for step_index in range(cfg.max_steps):
            if self.kill_switch.is_set():
                status = StopReason.KILLED
                run_error = "kill switch set"
                break

            # --- think ---
            try:
                decision = self.llm.decide(task, records)
            except Exception as exc:
                status = StopReason.FAILED
                run_error = f"llm error: {type(exc).__name__}: {exc}"
                break

            tool = self.registry.get(decision.tool_call.tool) if decision.tool_call else None
            pre_ctx = StepContext(
                task=task,
                step_index=step_index,
                max_steps=cfg.max_steps,
                decision=decision,
                tool=tool,
            )
            judgments = [v.judge(pre_ctx) for v in self.verifiers if v.phase == "pre_act"]
            blocking = [j for j in judgments if not j.passed]

            # --- act ---
            observation: Observation | None = None
            if decision.answer is not None:
                status = StopReason.COMPLETED
                answer = decision.answer
            elif blocking:
                reasons = "; ".join(j.reason for j in blocking)
                observation = Observation(
                    ok=False, content=f"tool call blocked before execution: {reasons}"
                )
            else:
                observation = self._execute(tool, decision)

            # --- observe ---
            post_ctx = StepContext(
                task=task,
                step_index=step_index,
                max_steps=cfg.max_steps,
                decision=decision,
                tool=tool,
                observation=observation,
            )
            judgments += [v.judge(post_ctx) for v in self.verifiers if v.phase == "post_act"]

            record = StepRecord(
                step=step_index,
                decision=decision,
                judgments=judgments,
                observation=observation,
                ts=time.time(),
            )
            records.append(record)
            self._emit(record)

            if status is StopReason.COMPLETED:
                break
            failures = 0 if observation is not None and observation.ok else failures + 1
            if failures >= cfg.max_consecutive_failures:
                status = StopReason.FAILED
                run_error = f"{failures} consecutive failed steps"
                break

        scores = [j.score for record in records for j in record.judgments]
        mean_score = sum(scores) / len(scores) if scores else None
        self._emit(
            RunEnd(
                status=status.value,
                answer=answer,
                steps_used=len(records),
                mean_score=mean_score,
                error=run_error,
                ts=time.time(),
            )
        )
        return RunResult(
            status=status,
            answer=answer,
            steps_used=len(records),
            mean_verifier_score=mean_score,
            error=run_error,
            records=records,
        )

    def _execute(self, tool: Tool | None, decision: Decision) -> Observation:
        call = decision.tool_call
        if call is None:  # unreachable via run(); kept for type-safety
            return Observation(ok=False, content="no tool call to execute")
        if tool is None:
            return Observation(ok=False, content=f"unknown tool: {call.tool!r}")
        try:
            return Observation(ok=True, content=tool.run(call.args))
        except Exception as exc:
            return Observation(ok=False, content=f"{type(exc).__name__}: {exc}")

    def _emit(self, event: RunStart | StepRecord | RunEnd) -> None:
        if self.trace is not None:
            self.trace.write(event)
