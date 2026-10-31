import os, sys
from pathlib import Path
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
ROOT = Path("/Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI")
SCRATCH = Path("/private/tmp/claude-501/-Users-vold-Documents-Learning-Learning-Center-Out-of-School-Academic-Research---Brainstormed-Topics-Astro-x-AI/61362c85-1599-4275-844b-e6de872355a5/scratchpad/verify")
OUT = SCRATCH / "out"
OUT.mkdir(parents=True, exist_ok=True)
MC = ROOT / "Maps & Catalog"
CATS = MC / "Catalogs"
P = MC / "Data Exploration and Visualization Scripts" / "Elia 2021 Molinari 2016 accepted parent clump table"
PARENT = P / "higal_parent_clumps_v1.csv"
FILT = P / "ellipse_footprint_filter"
FILT_OUT = FILT / "outputs" / "full"
XM = P / "crossmatch_outputs"
NN = MC / "Data Exploration and Visualization Scripts" / "Elia 2021 Molinari 2016 unmatched nearest-neighbor diagnostics" / "outputs"
MOL = CATS / "HI-GAL CSC (Molinari 2016)"
ELIA = CATS / "Hi-GAL 360º physical properties (Elia 2021)" / "higal-elia-2021.csv"
GLIMPSE_TBL = CATS / "glimpse_higal_bulk.tbl"
ALLWISE_TBL = CATS / "allwise_higal_bulk.tbl"
UKIDSS_PQ = P / "ukidss_gps_dr8_wsa_crossid" / "ukidss_gps_dr8_all_pairings.parquet"

import importlib.util
def load_filter_module():
    path = FILT / "filter_catalogs_by_ellipse.py"
    spec = importlib.util.spec_from_file_location("filter_catalogs_by_ellipse", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["filter_catalogs_by_ellipse"] = mod
    spec.loader.exec_module(mod)
    return mod
