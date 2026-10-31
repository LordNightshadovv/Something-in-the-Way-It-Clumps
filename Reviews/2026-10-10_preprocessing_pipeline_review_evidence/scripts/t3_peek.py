import sys; sys.dont_write_bytecode=True
from common import *
import pyarrow.parquet as pq, pandas as pd, os
pd.set_option("display.width",250); pd.set_option("display.max_columns",80); pd.set_option("display.max_colwidth",60)
for p in sorted(XM.rglob("*")):
    if p.is_file(): print(p.relative_to(XM), p.stat().st_size)
for n in ["provisional_multiwavelength_sources","unresolved_three_survey_groups","unmatched_detections","provisionally_accepted_associations","coverage_limited_cases","source_clump_associations","ambiguous_and_blended_candidates"]:
    f = pq.ParquetFile(XM/f"{n}.parquet"); print("\n==", n, f.metadata.num_rows); print([(a, str(b)) for a, b in zip(f.schema_arrow.names, f.schema_arrow.types)])
