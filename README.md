# Research Assistant MCP

A research assistant built on the [Model Context Protocol](https://modelcontextprotocol.io).
A chatbot connects to multiple MCP servers to search, store, and summarize academic papers.

> Status: early development. See the roadmap below.

## Tech Stack

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) for dependency and environment management
- [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python) for the LLM
- [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) (FastMCP) for servers and clients
- ruff and pytest, with GitHub Actions CI

## Getting Started

```bash
git clone <repository-url>
cd <repository-folder>
uv sync
cp .env.example .env   # then add your ANTHROPIC_API_KEY
uv run research-assistant
```

## MCP Server

The paper tools are also exposed as an MCP server over stdio:

```bash
uv run research-server
npx @modelcontextprotocol/inspector uv run research-server   # inspect it in the browser
```

## Chat Commands

Besides plain questions, the chatbot understands:

| Command | What it does |
|---|---|
| `@folders` | list the topics with stored papers (resource `papers://folders`) |
| `@<topic>` | show the stored papers of a topic (resource `papers://<topic>`) |
| `/prompts` | list the prompt templates of all servers |
| `/prompt <name> key=value ...` | send a prompt template to Claude, e.g. `/prompt generate_search_prompt topic="quantum computing" num_papers=3` |

## Connected MCP Servers

The chatbot connects to every server listed in `server_config.json` (the same
`mcpServers` format Claude Desktop uses). A server that fails to start is skipped
with a warning.

| Server | Provides | Needs |
|---|---|---|
| `research` | arXiv search and stored paper info | `uv` |
| `fetch` | fetching web pages | `uvx` |
| `filesystem` | reading and writing files in `papers/` only | Node.js with a working `npx` |

The filesystem server is limited to `papers/` so the model cannot read `.env` or
other project files. If you change `PAPER_DIR`, change the path in
`server_config.json` as well.

## Development

```bash
uv run pytest          # run tests
uv run ruff check .    # lint
uv run ruff format .   # format
```

## Project Layout

```
src/research_assistant/   application package
tests/                    test suite
```

## Roadmap

- [x] Project setup: packaging, configuration, linting, tests, CI
- [x] Tool-using chatbot for paper search
- [x] Research MCP server
- [x] MCP client
- [x] Multi-server client with reference servers (filesystem, fetch)
- [x] Resources and prompt templates
- [ ] Claude Desktop integration
- [ ] Remote deployment (Streamable HTTP, Docker)
