"""Verifier contracts: schema validation blocks bad calls, budget scores headroom."""

from __future__ import annotations

import pytest

from veriloop.llm import Decision, ToolCall
from veriloop.tools import default_registry
from veriloop.verifiers import BudgetVerifier, SchemaVerifier, StepContext


@pytest.fixture
def registry(tmp_path):
    return default_registry(tmp_path)


def ctx_for(registry, decision: Decision, step_index: int = 0, max_steps: int = 8) -> StepContext:
    tool = registry.get(decision.tool_call.tool) if decision.tool_call else None
    return StepContext(
        task="t", step_index=step_index, max_steps=max_steps, decision=decision, tool=tool
    )


def test_schema_verifier_rejects_missing_arg(registry):
    decision = Decision(thought="x", tool_call=ToolCall(tool="calculator", args={}))
    judgment = SchemaVerifier().judge(ctx_for(registry, decision))
    assert not judgment.passed
    assert judgment.score == 0.0
    assert "expression" in judgment.reason


def test_schema_verifier_rejects_unknown_tool(registry):
    decision = Decision(thought="x", tool_call=ToolCall(tool="search", args={"q": "hi"}))
    judgment = SchemaVerifier().judge(ctx_for(registry, decision))
    assert not judgment.passed
    assert "unknown tool" in judgment.reason


def test_schema_verifier_accepts_valid_args(registry):
    decision = Decision(
        thought="x", tool_call=ToolCall(tool="calculator", args={"expression": "1 + 1"})
    )
    judgment = SchemaVerifier().judge(ctx_for(registry, decision))
    assert judgment.passed
    assert judgment.score == 1.0


def test_schema_verifier_passes_final_answer_step(registry):
    decision = Decision(thought="x", answer="done")
    judgment = SchemaVerifier().judge(ctx_for(registry, decision))
    assert judgment.passed


def test_budget_verifier_scores_headroom(registry):
    decision = Decision(thought="x", answer="done")
    early = BudgetVerifier().judge(ctx_for(registry, decision, step_index=0, max_steps=8))
    late = BudgetVerifier().judge(ctx_for(registry, decision, step_index=7, max_steps=8))
    assert early.score == 1.0
    assert late.score == 0.125
    assert early.passed and late.passed  # advisory: never blocks
