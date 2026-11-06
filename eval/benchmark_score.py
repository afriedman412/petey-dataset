"""Entry point: `petey_dataset.benchmark.score` (the module moved into the package on 2026-11-05 so the petey package's
eval scripts can import it; the command line is unchanged)."""
import sys

from petey_dataset.benchmark.score import *  # noqa: F401,F403
from petey_dataset.benchmark.score import main

if __name__ == "__main__":
    sys.exit(main())
