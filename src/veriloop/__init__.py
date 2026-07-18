"""veriloop: verifier-scored agent runtime.

A minimal ReAct loop with hard step budgets, per-step verifier scores, full
JSONL traces, and tools exposed over MCP. No framework — just the primitives.
"""

from veriloop.llm import Decision, FakeLLM, LLMClient, ScriptExhaustedError, ToolCall
from veriloop.loop import AgentLoop, LoopConfig, RunResult, StopReason
from veriloop.tools import Observation, Tool, ToolRegistry, default_registry
from veriloop.trace import RunEnd, RunStart, StepRecord, TraceWriter, replay
from veriloop.verifiers import BudgetVerifier, Judgment, SchemaVerifier, StepContext, Verifier

__all__ = [
    "AgentLoop",
    "BudgetVerifier",
    "Decision",
    "FakeLLM",
    "Judgment",
    "LLMClient",
    "LoopConfig",
    "Observation",
    "RunEnd",
    "RunResult",
    "RunStart",
    "SchemaVerifier",
    "ScriptExhaustedError",
    "StepContext",
    "StepRecord",
    "StopReason",
    "Tool",
    "ToolCall",
    "ToolRegistry",
    "TraceWriter",
    "Verifier",
    "default_registry",
    "replay",
]
