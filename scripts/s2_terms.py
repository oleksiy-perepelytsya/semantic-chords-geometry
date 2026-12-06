#!/usr/bin/env python3
"""Run S2 term embeddings from the build root."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mm.s2_terms import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
