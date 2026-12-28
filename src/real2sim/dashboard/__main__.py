"""python -m real2sim.dashboard: the same as `r2s dashboard`."""

import sys

from ..cli import main

sys.exit(main(["dashboard", *sys.argv[1:]]))
