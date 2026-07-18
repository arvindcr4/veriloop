# Decisions

Format: context → decision → consequences. Dated when made.

## 1. No agent framework (2026-07-18)

**Context.** LangChain, LangGraph, and CrewAI all ship ReAct loops. Using one would save perhaps two hundred lines — and hide exactly the two hundred lines this project exists to demonstrate command of.

**Decision.** Build the loop from primitives: a protocol for the LLM, a dict for the registry, a `for` loop with a budget, pydantic models for every artifact. Frameworks earn their place for durable, stateful, multi-agent orchestration — resumable graphs, checkpointing, human-in-the-loop gates. None of that is needed to run one task to a terminal state, and reaching for it first means debugging an abstraction instead of an agent.

**Consequences.** Every behavior is in this repo and testable in isolation; nothing is inherited magic. The cost is real: no ecosystem of prebuilt integrations, and anything durable (persistence, resume, distributed execution) must be added deliberately. That trade is the point — the framework decision is deferred until the requirements actually justify it, and the MCP tool layer (decision 4) keeps the migration path open.

## 2. Verifier per step, not judge at the end (2026-07-18)

**Context.** The common eval pattern scores an agent once, on its final answer. End-only judging gives one sparse bit per run: it cannot tell you *which* step went wrong, and a run that stumbles into the right answer scores the same as a clean one.

**Decision.** Score every step. Verifiers implement a small protocol (`judge(ctx) -> Judgment` with a 0–1 score and a mandatory reason); pre-act verifiers can block a bad tool call before it executes, post-act verifiers score what happened. This is RL-verifier discipline — dense reward signal — applied at runtime rather than only at training time.

**Consequences.** Failures localize: a malformed tool call is caught at the step that produced it, with the schema error in the trace, not discovered by autopsy of a wrong final answer. Per-step scores aggregate into run-level metrics the eval harness reports. Costs: verifiers run on the hot path (per step, per verifier), and heuristic verifiers can be miscalibrated — a bad blocking verifier can veto valid calls, which is why blocking is reserved for the pre-act phase and hard schema violations.

## 3. JSONL traces as first-class artifacts (2026-07-18)

**Context.** Most agent logging is unstructured stdout meant for a human squinting at a terminal — useless the moment you want to compare two runs or assert on behavior in CI.

**Decision.** Every run writes an append-only JSONL trace: one typed event per line (`run_start`, `step`, `run_end`), pydantic-validated on write *and* on load (`trace.replay`). The writer flushes per event so an interrupted run keeps a complete prefix.

**Consequences.** Traces are **replayable** (parse back into the same typed models — round-trip is tested byte-for-byte), **diffable** (line-oriented; two runs of the same case diff cleanly in review), and **CI-checkable** (the eval harness asserts on trace-derived results and fails the build on regression). JSONL costs verbosity — every step carries its full decision and judgments — which is acceptable at this scale and exactly what you want when a run needs a post-mortem.

## 4. MCP for the tool layer (2026-07-18)

**Context.** Tools are the part of an agent stack most worth reusing, and the part frameworks most aggressively lock in — a LangChain tool, a CrewAI tool, and a bare function are three incompatible artifacts.

**Decision.** Keep tools as plain typed callables in a `ToolRegistry`, and expose that registry over MCP stdio (`mcp_server.py`). The loop executes the callables directly; FastMCP derives wire schemas from the same type hints. One definition, two consumers.

**Consequences.** Build once, portable everywhere: Claude Code, LangGraph, or any MCP client gets `calculator`, `file_read`, and `web_fetch` with identical schemas and identical sandbox guarantees — and if this runtime is ever swapped for a framework (see decision 1), the tool layer survives the migration untouched. Cost: an `mcp` dependency and stdio-transport constraints (one client per process). The registry stays importable without the server, so nothing else pays for it.

## 5. What a real model did to the verifiers (2026-07-19)

**Context.** The seed cases were written against `FakeLLM`, where verifier blocks are guaranteed by script: `malformed-args-recovery` scripts a bad arg name, `unknown-tool-recovery` scripts a nonexistent tool, and CI observes exactly 2 blocked steps per eval run. The open question was what the `SchemaVerifier` catches against a real model.

**Decision.** Run the 10-case seed set once against `openai/gpt-4o-mini` (OpenRouter, temperature 0, max 512 tokens/call, ≤6 steps/case) and record whatever happened — committed at `eval/results/live-gpt4omini-2026-07-19/`.

**Consequences.** **Zero verifier blocks were observed on the real model** (19 API calls, 19 schema-valid decisions), versus 2 per run with `FakeLLM` — gpt-4o-mini at temperature 0 with tool schemas in the system prompt never hallucinated a tool name or malformed an argument on these simple cases. Three readings. First, the pre-act blocking path is currently exercised only by scripted tests — the live run does not prove it unnecessary, only that trivial single-tool tasks don't trigger it; harder cases (more tools, ambiguous schemas, higher temperature) are where blocks should reappear, and the fake-mode suite keeps the path from rotting until then. Second, the recovery cases' `expects_failed_judgment` check is a scripted-mode assertion mislabeled as a model expectation — a capable model *should* fail it, and did. Third, the interesting live failures were behavioral, not structural: the model refused the sandbox-escape task without calling the tool, declined the infinite-loop task, and probed for a directory listing instead of reporting a missing file (tripping the consecutive-failure stop). Verifiers catch malformed *calls*; none of these are malformed calls. A behavioral verifier layer (e.g. task-adherence checks) would be the next extension, per the `Verifier` protocol.
