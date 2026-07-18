"""MCP stdio server exposing the veriloop tool registry.

The registry is the single source of truth: the exact Tool callables the agent
loop executes are exported here, so any MCP-capable client — Claude Code,
LangGraph, a custom runtime — gets the same tools with the same schemas.

Run directly:  python -m veriloop.mcp_server
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from veriloop.tools import ToolRegistry, default_registry


def build_server(registry: ToolRegistry | None = None) -> FastMCP:
    if registry is None:
        registry = default_registry()
    server = FastMCP("veriloop")
    for tool in registry:
        server.add_tool(tool.fn, name=tool.name, description=tool.description)
    return server


def main() -> None:
    build_server().run()  # stdio transport by default


if __name__ == "__main__":
    main()
