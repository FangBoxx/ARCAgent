import asyncio
import sys
from pathlib import Path

# Ensure the script's directory is on sys.path so that `tools.py` can be
# imported even when the MCP client launches the server from a different cwd.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mcp.server.fastmcp import FastMCP

# Import our local retrieval function
from tools import search_local_papers

# Resolve the absolute path to the virtual-environment Python interpreter
# so external MCP clients (e.g., Claude Desktop) can launch the server.
VENV_PYTHON = Path(__file__).resolve().parent / "venv" / "bin" / "python"

# ---------------------------------------------------------------------------
# Initialize the MCP server
# ---------------------------------------------------------------------------
server = FastMCP(
    name="arc-retrieval-server",
    instructions=(
        "ARC (Academic Retrieval Core) MCP Server. "
        "Provides semantic search over a local collection of academic PDF papers. "
        "Use this tool when the user asks about concepts, methods, results, or "
        "any topic likely covered in the stored literature."
    ),
)


@server.tool()
async def search_local_papers_mcp(query: str, top_k: int = 8) -> str:
    """Search the local academic paper knowledge base for content
    semantically related to a query.

    This tool performs dense retrieval over a ChromaDB vector store built from
    locally stored PDF papers using the BAAI/bge-m3 embedding model.

    Args:
        query: A clear, natural language query summarizing what you are looking
            for (e.g., 'multi-task learning weight allocation methods').
        top_k: Maximum number of most relevant text chunks to return.
            Default is 8. Increase if broader coverage is needed.

    Returns:
        A formatted string containing the retrieved chunks with source file names
        and page numbers. If the query involves specific numerical metrics, the
        returned snippets should be treated as preliminary; the caller may need
        to open the original PDF page for deep verification.
    """
    # search_local_papers is synchronous (blocking I/O), so run it in a
    # thread pool to avoid blocking the async event loop.
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, search_local_papers, query, top_k)


async def main() -> None:
    await server.run_stdio_async()


if __name__ == "__main__":
    asyncio.run(main())
