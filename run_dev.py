"""Start the workbench from this checkout without installing it (also in a git worktree):

    .venv/Scripts/python run_dev.py --data <excorr_v2_0.parquet> [--port 8751] [--no-browser]
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))

from excorr_workbench.cli import main  # noqa: E402

sys.exit(main())
