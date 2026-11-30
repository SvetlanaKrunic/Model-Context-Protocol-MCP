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

## Claude Desktop

The research server also works in Claude Desktop. Copy
`claude_desktop_config.example.json` into Claude Desktop's config file and replace
`<PATH_TO_PROJECT>` with the absolute path of this repository:

- Open Claude Desktop, then Settings -> Developer -> Edit Config.
- The file is `%APPDATA%\Claude\claude_desktop_config.json`; for the Microsoft Store
  version it is `%LOCALAPPDATA%\Packages\Claude_<id>\LocalCache\Roaming\Claude\claude_desktop_config.json`.
  On macOS it is `~/Library/Application Support/Claude/claude_desktop_config.json`.
- If Claude Desktop cannot find `uv` or `uvx`, use their full paths (`where uv` on Windows,
  `which uv` on macOS).
- Quit Claude Desktop completely (also from the system tray) and start it again.

Then check that the `research` and `fetch` tools are listed, that the `papers://folders`
resource can be attached to a chat, and that the `generate_search_prompt` prompt is offered.
Server logs are in the `logs` folder next to the config file.

## Remote Server (HTTP and Docker)

The research server can also serve MCP over Streamable HTTP at `/mcp`. It is
configured with environment variables (set them in the shell or the container,
not in `.env`, or the chatbot and Claude Desktop would start it in HTTP mode too):

| Variable | Default | Meaning |
|---|---|---|
| `MCP_TRANSPORT` | `stdio` | `stdio` or `http` |
| `HOST` | `127.0.0.1` | address to listen on |
| `PORT` | `8000` | port to listen on |
| `MCP_AUTH_TOKEN` | none | clients must send `Authorization: Bearer <token>`; required when `HOST` is not local |

Run it locally:

```bash
MCP_TRANSPORT=http uv run research-server
```

Build and run the Docker image (the token is passed at run time and never stored
in the image; mount a volume on `/data` to keep stored papers across restarts):

```bash
docker build -t research-server .
docker run -p 8000:8000 -e MCP_AUTH_TOKEN=<a long random string> -v research-data:/data research-server
```

To deploy it, use any host that runs a Dockerfile (for example Render or Fly.io):
point it at this repository, set `MCP_AUTH_TOKEN` as a secret, and let the host
provide `PORT` if it requires one. CI builds the image and checks the token on
every push.

To use a remote server from the chatbot, add a `url` entry to `server_config.json`.
`${NAME}` in header values is read from the environment or `.env`, so the token
never has to be written into the file:

```json
"research-remote": {
  "url": "https://your-host.example.com/mcp",
  "headers": {"Authorization": "Bearer ${RESEARCH_MCP_TOKEN}"}
}
```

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
- [x] Claude Desktop integration
- [x] Remote deployment (Streamable HTTP, Docker)
