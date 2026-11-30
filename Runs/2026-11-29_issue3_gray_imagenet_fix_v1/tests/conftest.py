"""pytest setup: import path of this run's scripts and of the ORIGINAL image-probe-v2 scripts (imported by path, never edited)."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
ORIG = RUN.parent / "2026-11-28_image_probe_v2" / "scripts"
sys.path.insert(0, str(RUN / "scripts"))
sys.path.insert(0, str(ORIG))
