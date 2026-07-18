"""JSONL trace writing and replay.

One JSON object per line, one line per event: run_start, then a step record per
loop iteration (decision + judgments + observation), then run_end. Traces are
append-only, replayable, diffable, and CI-checkable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter

from veriloop.llm import Decision
from veriloop.tools import Observation
from veriloop.verifiers import Judgment


class RunStart(BaseModel):
    type: Literal["run_start"] = "run_start"
    task: str
    max_steps: int
    ts: float


class StepRecord(BaseModel):
    """One loop iteration: what was decided, how it was judged, what happened."""

    type: Literal["step"] = "step"
    step: int
    decision: Decision
    judgments: list[Judgment] = Field(default_factory=list)
    observation: Observation | None = None
    ts: float


class RunEnd(BaseModel):
    type: Literal["run_end"] = "run_end"
    status: str
    answer: str | None
    steps_used: int
    mean_score: float | None
    error: str | None = None
    ts: float


TraceEvent = Annotated[RunStart | StepRecord | RunEnd, Field(discriminator="type")]

_event_adapter: TypeAdapter[RunStart | StepRecord | RunEnd] = TypeAdapter(TraceEvent)


class TraceWriter:
    """Append-only JSONL writer; flushes every event so a killed run still has
    a complete prefix of its trace."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def write(self, event: RunStart | StepRecord | RunEnd) -> None:
        self._fh.write(event.model_dump_json() + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def replay(path: str | Path) -> list[RunStart | StepRecord | RunEnd]:
    """Load a JSONL trace back into typed events (the round-trip of write())."""
    events: list[RunStart | StepRecord | RunEnd] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(_event_adapter.validate_json(line))
    return events
