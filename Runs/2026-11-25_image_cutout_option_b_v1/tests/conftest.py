import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))


def real_cache_dir():
    """Directory of the tile-validity cache for the tests that need the real maps (env OPTION_B_CACHE_DIR)."""
    d = os.environ.get("OPTION_B_CACHE_DIR")
    return Path(d) if d else None
