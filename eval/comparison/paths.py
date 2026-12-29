"""Locations of the project and vendored baseline packages."""

import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent
BASELINES_DIR = PACKAGE_DIR / "baselines"
PRINS_PKG_DIR = BASELINES_DIR / "PRINS" / "PRINS"
LOGSYNTH_DIR = BASELINES_DIR / "LogSynthFSM-KDD-2026"
AALPY_DIR = BASELINES_DIR / "AALpy"

# Prefer the checked-out baseline versions. PRINS shares the project's src namespace.
for path in (PRINS_PKG_DIR, REPO_ROOT, LOGSYNTH_DIR, BASELINES_DIR, AALPY_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
