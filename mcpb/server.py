"""Entry point of the ExCorr Workbench bundle for Claude Desktop. Claude Desktop runs

    uv run --directory <bundle> src/server.py --data=<file chosen in the extension's settings>

and this starts the MCP server (stdio) of the package that build.py copied next to this file (src/excorr_workbench).
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # the package next to this file, not an installed one

from excorr_workbench.mcp_server import main  # noqa: E402

main()
