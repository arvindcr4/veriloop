"""Trace round-trip: what the writer emits, replay() loads back byte-for-byte."""

from __future__ import annotations

import json

from veriloop.llm import Decision, FakeLLM, ToolCall
from veriloop.loop import AgentLoop
from veriloop.tools import default_registry
from veriloop.trace import RunEnd, RunStart, StepRecord, TraceWriter, replay


def test_trace_round_trips(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    script = [
        Decision(
            thought="calculate",
            tool_call=ToolCall(tool="calculator", args={"expression": "2 + 2"}),
        ),
        Decision(thought="done", answer="4"),
    ]
    with TraceWriter(trace_path) as trace:
        loop = AgentLoop(llm=FakeLLM(script), registry=default_registry(tmp_path), trace=trace)
        result = loop.run("what is 2 + 2?")

    events = replay(trace_path)
    assert isinstance(events[0], RunStart)
    assert isinstance(events[-1], RunEnd)
    steps = [e for e in events if isinstance(e, StepRecord)]
    assert len(steps) == result.steps_used == 2

    # byte-level round trip: replayed models re-serialize to the written lines
    written = [json.loads(line) for line in trace_path.read_text().splitlines()]
    assert written == [event.model_dump(mode="json") for event in events]

    # the replayed final event carries the run outcome
    end = events[-1]
    assert isinstance(end, RunEnd)
    assert end.status == result.status.value
    assert end.answer == result.answer
    assert end.steps_used == result.steps_used
