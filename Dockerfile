FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

# Dependency layer first for build caching
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . .
RUN uv sync --frozen --no-dev

# Runs the scripted demo; override the entrypoint for the MCP server:
#   docker run --rm -i veriloop uv run --no-dev python -m veriloop.mcp_server
ENTRYPOINT ["uv", "run", "--no-dev", "python", "-m", "veriloop"]
