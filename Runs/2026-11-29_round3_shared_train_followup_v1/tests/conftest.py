"""pytest setup: import path of this run's scripts and of the frozen image-probe scripts (imported by path, read only)."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[1]
sys.path.insert(0, str(RUN / "scripts"))
sys.path.insert(0, str(REPO / "Runs/2026-11-28_image_probe_v2/scripts"))
sys.path.insert(0, str(REPO / "Runs/2026-11-28_tabular_fair_comparison_v1/scripts"))
