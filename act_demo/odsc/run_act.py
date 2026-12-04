"""Keep the original SO-101 MuJoCo demo command working."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from act_demo.odsc.simulation.run_sim import main

    main()
else:
    from .simulation.run_sim import main
