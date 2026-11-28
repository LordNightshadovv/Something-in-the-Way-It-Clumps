"""Test setup: scripts on the path, no bytecode, no pytest cache inside the repository."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "scripts"))
