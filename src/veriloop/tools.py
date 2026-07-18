"""Tool registry and three safe built-in tools.

Tools are plain typed callables wrapped with a pydantic args schema. The same
Tool objects power the agent loop *and* the MCP server — build once, use from
any framework.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

_MAX_EXPR_LEN = 200
_MAX_POW_EXPONENT = 64
_MAX_CONTENT_BYTES = 64_000


class Observation(BaseModel):
    """Result of acting: what the loop feeds back to the LLM (and the trace)."""

    ok: bool
    content: str


@dataclass(frozen=True)
class Tool:
    """A named, described, schema-validated callable returning text."""

    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[..., str]

    def run(self, args: dict[str, Any]) -> str:
        validated = self.args_model.model_validate(args)
        return self.fn(**validated.model_dump())


class ToolRegistry:
    """Name-keyed collection of tools; the single source of truth for both
    the loop and the MCP server."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name!r}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)


# --- calculator ---------------------------------------------------------------

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int | float)
        and not isinstance(node.value, bool)
    ):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POW_EXPONENT:
            raise ValueError(f"exponent magnitude above {_MAX_POW_EXPONENT} is not allowed")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"unsupported syntax: {type(node).__name__}")


class CalculatorArgs(BaseModel):
    expression: str = Field(
        description="Pure arithmetic expression using + - * / // % ** and parentheses"
    )


def calculator(expression: str) -> str:
    """Safely evaluate arithmetic via an AST whitelist — no names, no calls."""
    if len(expression) > _MAX_EXPR_LEN:
        raise ValueError(f"expression longer than {_MAX_EXPR_LEN} chars")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression: {exc.msg}") from exc
    result = _eval_node(tree)
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(result)


# --- file_read (sandboxed) ----------------------------------------------------


class FileReadArgs(BaseModel):
    path: str = Field(description="File path relative to the sandbox root")


def make_file_read(sandbox_root: str | Path) -> Tool:
    """Read-only file access, hard-fenced to one directory (symlinks resolved)."""
    root = Path(sandbox_root).resolve()

    def file_read(path: str) -> str:
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise PermissionError(f"path escapes the sandbox: {path}")
        if not target.is_file():
            raise FileNotFoundError(f"not found in sandbox: {path}")
        if target.stat().st_size > _MAX_CONTENT_BYTES:
            raise ValueError(f"file larger than {_MAX_CONTENT_BYTES} bytes: {path}")
        return target.read_text(encoding="utf-8")

    return Tool(
        name="file_read",
        description="Read a UTF-8 text file from inside the sandbox directory",
        args_model=FileReadArgs,
        fn=file_read,
    )


# --- web_fetch (offline stub by default) --------------------------------------


class WebFetchArgs(BaseModel):
    url: str = Field(description="http(s) URL to fetch")


def make_web_fetch(*, offline: bool = True, timeout_s: float = 10.0) -> Tool:
    """HTTP GET tool. Ships as an offline stub so CI and evals never touch the
    network; pass offline=False to fetch for real via httpx.

    WARNING: offline=False fetches arbitrary URLs (SSRF risk). Keep the stub in
    untrusted contexts, or add an allowlist before enabling live fetches.
    """

    def web_fetch(url: str) -> str:
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"only http(s) URLs are allowed: {url}")
        if offline:
            return f"[offline stub] would GET {url}; enable live mode to fetch for real"
        response = httpx.get(url, timeout=timeout_s, follow_redirects=True)
        response.raise_for_status()
        return response.text[:_MAX_CONTENT_BYTES]

    return Tool(
        name="web_fetch",
        description="Fetch a URL over HTTP GET (offline stub by default)",
        args_model=WebFetchArgs,
        fn=web_fetch,
    )


def default_registry(sandbox_root: str | Path = "sandbox", *, offline: bool = True) -> ToolRegistry:
    """The stock three-tool registry used by the demo, evals, and MCP server."""
    return ToolRegistry(
        [
            Tool(
                name="calculator",
                description="Evaluate a pure-arithmetic expression (+ - * / // % **, parentheses)",
                args_model=CalculatorArgs,
                fn=calculator,
            ),
            make_file_read(sandbox_root),
            make_web_fetch(offline=offline),
        ]
    )
