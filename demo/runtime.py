"""Everything one demo or replay run owns, started fresh and stopped at the end.

A run never touches ``.relate/store``: it creates its own store under the
work directory, a new password and free ports, and starts its own Relate
writer/reader pair. The pipeline (``preflight/pipeline.py``) then builds the
graph and publishes the search index; the reader session waits until it shows
that publication (``wait_visible``, ``SearchIndexError`` after 10 s), and only
then do the agent's other sessions open. While the agent runs, the only
clients of that store are this run's gate (writer Bolt, read transactions),
the agent's read tools (reader MCP), ``search_tools`` (reader MCP) and
``toolgraph serve`` (reads). That is what closes the gap between the gate's
verdict and the execution (plan 5b): nothing else can change this graph.

Sessions:

- Relate reader MCP (streamable HTTP, basic auth): ``read_cypher``, ``get_schema``.
- ``search_tools`` (stdio, ``preflight/search_server.py``), with the same
  embedding provider spec the index was published with; its own reader
  session. In live mode it alone gets ``OPENAI_API_KEY``.
- ``toolgraph serve`` (stdio), one session: the agent's ``eligible_tools``,
  ``selection_explain``, ``check_access`` and the gate's tool-level check.
- the fixture server (stdio), one session, armed with a fresh approval key and
  an empty demo root: every guarded call and nothing else.
"""

from __future__ import annotations

import base64
import secrets
import socket
import sys
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path

import neo4j
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from demo.agent import READ_TOOLS
from fixtures.server import ROOT_ENV
from preflight import approval
from preflight.bindings import load_bindings
from preflight.embeddings import ProviderSpec
from preflight.gate import Gate, RelateGraphReader, ToolgraphToolLevel
from preflight.paths import DB_USER, REPO
from preflight.pipeline import GOVERNANCE_FILE, fixture_server_command, prepare_graph
from preflight.relate_server import relate_pair
from preflight.resources import ResourceTable, load_table
from preflight.search_index import Publication, wait_visible
from preflight.search_server import search_connection
from preflight.toolgraph_env import toolgraph_stdio_connection


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass
class Runtime:
    workdir: Path
    demo_root: Path
    table: ResourceTable
    gate: Gate
    fixture_session: ClientSession
    read_tools: list
    fixture_tools: list
    pipeline_summary: dict  # write_containment's summary
    publication: Publication
    instance_id: str  # toolgraph's GraphMeta.instance_id for this run's store


_INSTANCE = "MATCH (m:GraphMeta {id: 'singleton'}) RETURN m.instance_id AS i"


def _instance_id(driver) -> str:
    """The store's toolgraph instance id; toolgraph sets it once (coalesce) per store."""
    records, _, _ = driver.execute_query(_INSTANCE)
    values = [r["i"] for r in records]
    if len(values) != 1 or not isinstance(values[0], str) or not values[0]:
        raise RuntimeError(f"expected one GraphMeta instance_id, got {values!r}")
    return values[0]


@contextmanager
def _servers(workdir: Path):
    password = secrets.token_urlsafe(24)
    with relate_pair(
        workdir / "store", bolt_port=free_port(), mcp_port=free_port(), password=password
    ) as pair:
        yield pair


@asynccontextmanager
async def open_runtime(
    workdir: Path,
    provider: ProviderSpec,
    api_key: str | None = None,
    *,
    governance: Path = GOVERNANCE_FILE,
):
    """Fresh servers and graph under ``workdir`` (must be empty or absent), then the sessions.

    ``provider`` embeds for the index and for ``search_tools`` alike;
    ``api_key`` is the OpenAI key, for the live provider only.
    """
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    if any(workdir.iterdir()):
        raise SystemExit(
            f"{workdir} is not empty; a run starts from an empty directory "
            "(remove it, or pass another --workdir)"
        )
    table = load_table()
    demo_root = workdir / "demo-root"
    demo_root.mkdir()
    async with AsyncExitStack() as stack:
        pair = stack.enter_context(_servers(workdir))
        with neo4j.GraphDatabase.driver(pair.bolt_uri, auth=(DB_USER, pair.password)) as d:
            prepared = prepare_graph(
                workdir=workdir,
                bolt_port=pair.bolt_port,
                password=pair.password,
                driver=d,
                table=table,
                governance=governance,
                provider=provider,
                api_key=api_key,
            )
            instance_id = _instance_id(d)

        driver = neo4j.AsyncGraphDatabase.driver(pair.bolt_uri, auth=(DB_USER, pair.password))
        stack.push_async_callback(driver.close)

        basic = base64.b64encode(f"{DB_USER}:{pair.password}".encode()).decode()
        client = MultiServerMCPClient(
            {
                "relate": {
                    "transport": "streamable_http",
                    "url": pair.mcp_url,
                    "headers": {"Authorization": f"Basic {basic}"},
                },
                "toolgraph": toolgraph_stdio_connection(
                    bolt_port=pair.bolt_port, password=pair.password, cwd=workdir
                ),
                "search": search_connection(
                    provider, reader_url=pair.mcp_url, password=pair.password, api_key=api_key
                ),
            }
        )
        relate = await stack.enter_async_context(client.session("relate"))
        await wait_visible(relate, prepared.publication)
        toolgraph = await stack.enter_async_context(client.session("toolgraph"))
        search = await stack.enter_async_context(client.session("search"))
        offered = (
            await load_mcp_tools(relate)
            + await load_mcp_tools(toolgraph)
            + await load_mcp_tools(search)
        )
        read_tools = [t for t in offered if t.name in READ_TOOLS]

        key = approval.new_key()
        command = fixture_server_command(sys.executable)
        params = StdioServerParameters(
            command=command[0],
            args=command[1:],
            env={approval.KEY_ENV: key.hex(), ROOT_ENV: str(demo_root)},
            cwd=str(REPO),
        )
        read, write = await stack.enter_async_context(stdio_client(params))
        fixture = await stack.enter_async_context(ClientSession(read, write))
        await fixture.initialize()
        fixture_tools = await load_mcp_tools(fixture)

        gate = Gate(
            table=table,
            bindings=load_bindings(),
            tool_level=ToolgraphToolLevel(toolgraph),
            graph=RelateGraphReader(driver),
            key=key,
        )
        yield Runtime(
            workdir=workdir,
            demo_root=demo_root,
            table=table,
            gate=gate,
            fixture_session=fixture,
            read_tools=read_tools,
            fixture_tools=fixture_tools,
            pipeline_summary=prepared.containment,
            publication=prepared.publication,
            instance_id=instance_id,
        )
