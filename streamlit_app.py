"""Root entrypoint for Streamlit Community Cloud deployment."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Enable zero-setup first-boot demo generation when deployed without prebuilt data CSVs.
os.environ.setdefault("ITS_AUTO_BOOTSTRAP_DEMO", "1")

from src.tv5_eval_dashboard.app import main  # noqa: E402

if __name__ == "__main__":
    main()
