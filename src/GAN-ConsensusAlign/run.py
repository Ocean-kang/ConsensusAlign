from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_SRC = HERE.parent
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gan_consensusalign.cli import main


if __name__ == "__main__":
    main()
