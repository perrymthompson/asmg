"""Compatibility entry point for the native-resolution geospatial pipeline."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.subtask2_geo.sync_and_run import main


if __name__ == "__main__":
    main()
