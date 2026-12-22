"""Validate one flexref_v2 attempt from this checkout only."""
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(os.path.abspath(__file__)).parents[4] / "analysis"))
    from validation_attempt import run

    run("flexref_v2")
