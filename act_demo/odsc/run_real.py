"""Compatibility entry point. Implementation lives in hardware/run_real.py."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from act_demo.odsc.hardware.run_real import main

    main()
else:
    from .hardware.run_real import main
