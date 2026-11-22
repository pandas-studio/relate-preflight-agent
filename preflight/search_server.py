"""The ``search_tools`` MCP server (stdio, MCP SDK 1.x low-level ``Server``).

One tool, ``search_tools(query, translation?, k=5)``: the query's (and the
translation's) embedding and kiwi tokens go to the published search index
through the Relate reader's MCP ``read_cypher``
(``preflight.search_index.search``), and the result is ``{query, tokens,
results: [{key, score}]}``, best first, with ``translation`` and
``translation_tokens`` when one was given, plus ``diagnosis`` when nothing
came back. It reads the graph and nothing else.

Configuration comes only from an allowlisted environment, written by
``search_connection``: the OS keys in ``preflight.paths.OS_ENV_KEYS``, the
fixed ``preflight.paths.CHILD_ENV``, the embedding mode
(``preflight.embeddings.ProviderSpec.env``), the reader's URL
and password, and ``OPENAI_API_KEY`` in live mode only. The indexing step and
this server build their providers from the same spec, so their provider ids
match; if they do not, every search returns no row and says so.

A refused request (empty query, a translation that is not a non-empty string,
``k`` outside 1..20, an unknown argument) or a failed embedding or read returns
``isError`` with ``{"code", "detail"}``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys

import mcp.types as types
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from preflight.embeddings import KEY_ENV, EmbeddingError, ProviderSpec
from preflight.paths import DB_USER, REPO, os_env
from preflight.search_index import (
    MAX_K,
    OMITTED,
    SearchIndexError,
    SearchRequestError,
    search,
)
from preflight.tokens import Tokenizer

SERVER_NAME = "search"
TOOL_NAME = "search_tools"
READER_URL_ENV = "PREFLIGHT_READER_URL"
READER_PASSWORD_ENV = "PREFLIGHT_READER_PASSWORD"
DEFAULT_K = 5

DESCRIPTION = (
    "Find tools by what they do. Give the request in the user's words as query, and the "
    "same request in the other language as translation (English if the user wrote "
    "Korean, Korean if English): tool descriptions are written in either language. Both "
    "are matched against every tool's description by meaning (embeddings) and by words "
    "(Korean morphemes and English words), and the best tool keys come back with a fused "
    "score. A candidate is not a permission: ask eligible_tools before using one."
)
INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "what the tool should do"},
        "translation": {
            "type": "string",
            "description": "the same request in the other language (Korean or English)",
        },
        "k": {
            "type": "integer",
            "minimum": 1,
            "maximum": MAX_K,
            "default": DEFAULT_K,
            "description": "how many candidates to return",
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}


def search_connection(
    spec: ProviderSpec,
    *,
    reader_url: str,
    password: str,
    api_key: str | None = None,
    python: str = sys.executable,
) -> dict:
    """A langchain-mcp-adapters stdio connection for this server."""
    if (spec.mode == "live") != (api_key is not None):
        raise EmbeddingError("an OpenAI API key is passed in live mode and only then")
    env = os_env()
    env.update(spec.env())
    env[READER_URL_ENV] = reader_url
    env[READER_PASSWORD_ENV] = password
    if api_key is not None:
        env[KEY_ENV] = api_key
    return {
        "transport": "stdio",
        "command": python,
        "args": ["-I", "-m", "preflight.search_server"],
        "env": env,
        "cwd": str(REPO),
    }


def tool_definitions() -> list[types.Tool]:
    return [
        types.Tool(
            name=TOOL_NAME,
            description=DESCRIPTION,
            inputSchema=INPUT_SCHEMA,
            annotations=types.ToolAnnotations(
                readOnlyHint=True, destructiveHint=False, openWorldHint=False
            ),
        )
    ]


def _error(code: str, detail: str) -> types.CallToolResult:
    body = {"code": code, "detail": detail}
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(body))], isError=True
    )


def build_server(reader, tokenizer, provider) -> Server:
    server = Server(SERVER_NAME)

    @server.list_tools()
    async def _list_tools() -> list[types.Tool]:
        return tool_definitions()

    @server.call_tool(validate_input=False)
    async def _call_tool(name: str, arguments: dict) -> types.CallToolResult:
        if name != TOOL_NAME:
            return _error("UNKNOWN_TOOL", f"no tool named {name!r}")
        args = dict(arguments or {})
        extra = sorted(set(args) - {"query", "translation", "k"})
        if extra:
            return _error("BAD_REQUEST", f"unexpected arguments {extra}")
        try:
            body = await search(
                reader,
                tokenizer,
                provider,
                args.get("query"),
                args.get("k", DEFAULT_K),
                args.get("translation", OMITTED),
            )
        except SearchRequestError as exc:
            return _error("BAD_REQUEST", str(exc))
        except EmbeddingError as exc:
            return _error("EMBEDDING_FAILED", str(exc))
        except SearchIndexError as exc:
            return _error("SEARCH_FAILED", str(exc))
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(body, ensure_ascii=False))]
        )

    return server


async def _serve(env: dict[str, str]) -> None:
    spec = ProviderSpec.from_env(env)
    provider = spec.build(env.get(KEY_ENV) if spec.mode == "live" else None)
    tokenizer = Tokenizer()
    url, password = env.get(READER_URL_ENV), env.get(READER_PASSWORD_ENV)
    if not url or not password:
        raise SystemExit(f"{READER_URL_ENV} and {READER_PASSWORD_ENV} are required")
    basic = base64.b64encode(f"{DB_USER}:{password}".encode()).decode()
    headers = {"Authorization": f"Basic {basic}"}
    async with streamablehttp_client(url, headers=headers) as (r_read, r_write, _):
        async with ClientSession(r_read, r_write) as reader:
            await reader.initialize()
            server = build_server(reader, tokenizer, provider)
            async with stdio_server() as (read, write):
                await server.run(read, write, server.create_initialization_options())


def main() -> None:
    try:
        asyncio.run(_serve(dict(os.environ)))
    except EmbeddingError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
