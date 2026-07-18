"""Loop behaviour: budgets, completion, rejection-recovery, failure stop, kill switch."""

from __future__ import annotations

import threading

from veriloop.llm import Decision, FakeLLM, ToolCall
from veriloop.loop import AgentLoop, LoopConfig, StopReason
from veriloop.tools import default_registry


def calc(expression: str = "1 + 1") -> Decision:
    return Decision(
        thought="use the calculator",
        tool_call=ToolCall(tool="calculator", args={"expression": expression}),
    )


def bad_calc() -> Decision:
    return Decision(
        thought="use the calculator (wrong arg name)",
        tool_call=ToolCall(tool="calculator", args={"expr": "6 * 7"}),
    )


def test_loop_terminates_at_step_budget(tmp_path):
    llm = FakeLLM([calc()], on_exhausted="repeat_last")
    loop = AgentLoop(llm=llm, registry=default_registry(tmp_path), config=LoopConfig(max_steps=3))
    result = loop.run("loop forever")
    assert result.status is StopReason.BUDGET_EXHAUSTED
    assert result.steps_used == 3
    assert len(result.records) == 3
    assert all(r.observation is not None and r.observation.ok for r in result.records)


def test_loop_completes_with_answer(tmp_path):
    llm = FakeLLM([calc("17 * 23"), Decision(thought="done", answer="17 * 23 = 391")])
    loop = AgentLoop(llm=llm, registry=default_registry(tmp_path))
    result = loop.run("what is 17 * 23?")
    assert result.status is StopReason.COMPLETED
    assert result.answer is not None and "391" in result.answer
    assert result.steps_used == 2
    assert result.records[0].observation is not None
    assert result.records[0].observation.content == "391"


def test_malformed_args_blocked_then_recovers(tmp_path):
    llm = FakeLLM([bad_calc(), calc("6 * 7"), Decision(thought="done", answer="42")])
    loop = AgentLoop(llm=llm, registry=default_registry(tmp_path))
    result = loop.run("what is 6 * 7?")
    assert result.status is StopReason.COMPLETED
    first = result.records[0]
    assert first.observation is not None and not first.observation.ok
    assert "blocked" in first.observation.content
    assert any(not j.passed for j in first.judgments)


def test_consecutive_failures_stop_the_run(tmp_path):
    llm = FakeLLM([bad_calc()], on_exhausted="repeat_last")
    loop = AgentLoop(llm=llm, registry=default_registry(tmp_path))
    result = loop.run("keep sending bad args")
    assert result.status is StopReason.FAILED
    assert result.steps_used == 2  # default max_consecutive_failures
    assert result.error is not None and "consecutive" in result.error


def test_kill_switch_stops_before_any_step(tmp_path):
    kill = threading.Event()
    kill.set()
    llm = FakeLLM([calc()], on_exhausted="repeat_last")
    loop = AgentLoop(llm=llm, registry=default_registry(tmp_path), kill_switch=kill)
    result = loop.run("should never start")
    assert result.status is StopReason.KILLED
    assert result.steps_used == 0
