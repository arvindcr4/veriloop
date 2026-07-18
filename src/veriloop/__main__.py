"""Scripted demo: run one task end-to-end and print the resulting trace.

Usage:  python -m veriloop
"""

from __future__ import annotations

from pathlib import Path

from veriloop.llm import Decision, FakeLLM, ToolCall
from veriloop.loop import AgentLoop
from veriloop.tools import default_registry
from veriloop.trace import TraceWriter


def main() -> None:
    trace_path = Path("traces/demo.jsonl")
    trace_path.unlink(missing_ok=True)

    script = [
        Decision(
            thought="This is arithmetic; use the calculator.",
            tool_call=ToolCall(tool="calculator", args={"expression": "17 * 23"}),
        ),
        Decision(thought="The observation contains the product.", answer="17 * 23 = 391"),
    ]
    with TraceWriter(trace_path) as trace:
        loop = AgentLoop(llm=FakeLLM(script), registry=default_registry(), trace=trace)
        result = loop.run("What is 17 * 23?")

    print(f"status={result.status.value} answer={result.answer!r} steps={result.steps_used}")
    print(f"mean verifier score={result.mean_verifier_score:.3f}")
    print(f"trace: {trace_path}")
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        print(f"  {line}")


if __name__ == "__main__":
    main()
