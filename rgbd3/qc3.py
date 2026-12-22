"""Use the existing general-purpose recording audit with this run's streams."""

import sys
from pathlib import Path
import os
import check_mcap

if __name__ == "__main__":
    if "--root" not in sys.argv:
        sys.argv.extend(
            ["--root", os.environ.get("FVLA_INBOX", str(Path(__file__).resolve().parents[1] / "datasets"))]
        )
    sys.argv.extend(["--profile", "scan", "--config", str(Path(__file__).with_name("scan3.json"))])
    raise SystemExit(check_mcap.main())
