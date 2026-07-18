"""OpenRouterClient tests against a mocked httpx transport — no network, no key."""

import json

import httpx
import pytest

from veriloop.llm import CostCapExceededError, Decision, OpenRouterClient, ToolCall
from veriloop.tools import Observation, default_registry
from veriloop.trace import StepRecord

FAKE_KEY = "test-key-not-a-real-secret"


def api_response(content: str, *, prompt_tokens: int = 100, completion_tokens: int = 20,
                 cost: float = 0.00025) -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost": cost,
        },
    }


def make_client(handler, **kwargs) -> OpenRouterClient:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    registry = default_registry("sandbox")
    return OpenRouterClient(registry, api_key=FAKE_KEY, http=http, **kwargs)


def test_decide_parses_tool_call_and_accumulates_usage():
    call = {"tool": "calculator", "args": {"expression": "17*23"}}
    content = json.dumps({"thought": "multiply", "tool_call": call})
    client = make_client(lambda req: httpx.Response(200, json=api_response(content)))
    decision = client.decide("What is 17 * 23?", [])
    assert decision.tool_call is not None
    assert decision.tool_call.tool == "calculator"
    assert decision.answer is None
    assert client.usage.calls == 1
    assert client.usage.prompt_tokens == 100
    assert client.usage.completion_tokens == 20
    assert client.usage.cost_usd == pytest.approx(0.00025)


def test_decide_parses_fenced_answer():
    content = '```json\n{"thought": "done", "answer": "391"}\n```'
    client = make_client(lambda req: httpx.Response(200, json=api_response(content)))
    decision = client.decide("What is 17 * 23?", [])
    assert decision.answer == "391"
    assert decision.tool_call is None


def test_request_payload_and_history_rendering():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["Authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=api_response('{"thought": "t", "answer": "2"}'))

    client = make_client(handler)
    history = [
        StepRecord(
            step=0,
            decision=Decision(
                thought="compute",
                tool_call=ToolCall(tool="calculator", args={"expression": "1+1"}),
            ),
            observation=Observation(ok=True, content="2"),
            ts=0.0,
        )
    ]
    client.decide("What is 1 + 1?", history)

    assert seen["auth"] == f"Bearer {FAKE_KEY}"
    body = seen["body"]
    assert body["model"] == "openai/gpt-4o-mini"
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == 512
    assert body["response_format"] == {"type": "json_object"}
    assert body["usage"] == {"include": True}
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert "calculator" in body["messages"][0]["content"]  # tool schemas in system prompt
    assert "Observation (ok=True): 2" in body["messages"][-1]["content"]


def test_cost_cap_stops_further_calls():
    content = '{"thought": "t", "answer": "x"}'
    client = make_client(
        lambda req: httpx.Response(200, json=api_response(content, cost=0.2)),
        max_cost_usd=0.1,
    )
    client.decide("task", [])  # first call spends past the cap
    with pytest.raises(CostCapExceededError):
        client.decide("task", [])


def test_malformed_model_output_raises():
    client = make_client(lambda req: httpx.Response(200, json=api_response("not json at all")))
    with pytest.raises(ValueError, match="invalid decision"):
        client.decide("task", [])


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouterClient(default_registry("sandbox"))
