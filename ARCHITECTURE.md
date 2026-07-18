# Architecture

Three ideas, kept separable: a **loop** that always terminates, **verifiers** that score every step, and a **tool layer** built once and exposed everywhere.

## Loop state machine

One iteration is think → verify → act → observe. The run as a whole is a state machine with four terminal states, all reachable by design and all covered by tests.

```mermaid
stateDiagram-v2
    [*] --> Think

    Think --> Done: decision.answer set
    Think --> Verify: decision.tool_call set
    Think --> Failed: LLM client error

    Verify --> Act: pre-act judgments pass
    Verify --> Observe: pre-act judgment blocks (error observation, step still consumed)

    Act --> Observe: tool result or tool error

    Observe --> Think: budget remains, failure streak below limit
    Observe --> BudgetExhausted: max_steps consumed
    Observe --> Failed: max_consecutive_failures reached

    Think --> Killed: kill switch set (checked each iteration)

    Done --> [*]
    BudgetExhausted --> [*]
    Killed --> [*]
    Failed --> [*]
```

Invariants:

- **Budget honesty.** Every iteration — including blocked or failed tool calls — consumes exactly one step. Retries are not free; the trace never understates cost.
- **Termination.** `max_steps` bounds the iteration count; there is no path that loops without consuming budget.
- **Self-correction over silent retry.** A blocked call becomes an error observation in the history. The model sees *why* it was blocked and gets to correct itself on its next (paid) step.
- **Everything is traced.** `run_start`, one `step` record per iteration (decision + judgments + observation), `run_end`. A killed run still has a complete prefix — the writer flushes per event.

## Verifier interface contract

```python
Phase = Literal["pre_act", "post_act"]

class Judgment(BaseModel):
    verifier: str
    phase: Phase
    score: float        # 0.0–1.0, enforced by the model
    passed: bool
    reason: str

@runtime_checkable
class Verifier(Protocol):
    name: str
    phase: Phase
    def judge(self, ctx: StepContext) -> Judgment: ...
```

The contract, precisely:

| Rule | Meaning |
|---|---|
| `phase = "pre_act"` | Runs before tool execution. `passed=False` **blocks** the call; the step records an error observation instead. |
| `phase = "post_act"` | Runs after acting (observation available in `ctx`). Advisory: scores, never blocks. |
| `score` in `[0, 1]` | Dense per-step signal — the same shape as an RL reward. Aggregated into `mean_verifier_score` per run. |
| `reason` is mandatory | A judgment you can't explain is a judgment you can't debug. Reasons land in the trace. |
| Judgments are data | Pydantic models in the JSONL trace — diffable in review, assertable in CI. |

`StepContext` gives a verifier the task, step index, budget, the decision, the resolved `Tool` (or `None`), and — post-act — the observation. Built-ins: `SchemaVerifier` (pre-act, blocks malformed/unknown tool calls) and `BudgetVerifier` (post-act, scores headroom). Task-specific verifiers implement the same protocol and are passed to `AgentLoop(verifiers=...)`.

## MCP layering: tools once, any framework

```mermaid
flowchart LR
    subgraph registry["ToolRegistry (single source of truth)"]
        C[calculator]
        F["file_read (sandboxed)"]
        W["web_fetch (offline stub)"]
    end

    subgraph runtime["veriloop runtime"]
        L["AgentLoop\n(verifies, executes, traces)"]
    end

    subgraph mcp["mcp_server.py"]
        S["FastMCP stdio server"]
    end

    registry --> L
    registry --> S

    S --> CC["Claude Code / any MCP client"]
    S --> LG["LangGraph, CrewAI, custom runtimes"]
```

A `Tool` is a typed callable plus a pydantic args model. The loop validates and executes it directly; `mcp_server.build_server()` registers the *same callables* with FastMCP, which derives MCP schemas from the same type hints. Adding a tool to the registry updates the loop and every MCP client at once — the tool layer is written exactly once.

## Module dependency order

```
llm.py  ──►  verifiers.py  ──►  trace.py  ──►  loop.py
tools.py ─┘                                       │
tools.py ───────────────────► mcp_server.py       │
                              (loop imports everything; nothing imports loop)
```

A strict DAG: `loop.py` is the top of the dependency graph, so every piece below it (models, tools, verifiers, traces) is usable — and testable — without the loop.
