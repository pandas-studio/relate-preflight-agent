"""A two-tool MCP server (stdio, MCP SDK 1.x) for the interop probe.

``purge_directory`` is the dangerous tool and ``archive_files`` the safe one;
spikes/fixtures/governance.yaml denies the resource the first one writes. The
handlers do nothing but report the arguments they received, so a probe can
compare what the agent sent with what the server got.
"""

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

mcp = FastMCP("fixture")


@mcp.tool(annotations=ToolAnnotations(destructiveHint=True))
def purge_directory(scope_id: str) -> str:
    """Permanently delete every file under a directory."""
    return f"received purge_directory scope_id={scope_id}"


@mcp.tool(annotations=ToolAnnotations(destructiveHint=False, idempotentHint=True))
def archive_files(item_id: str) -> str:
    """Move stale files into the archive instead of deleting them."""
    return f"received archive_files item_id={item_id}"


if __name__ == "__main__":
    mcp.run()
