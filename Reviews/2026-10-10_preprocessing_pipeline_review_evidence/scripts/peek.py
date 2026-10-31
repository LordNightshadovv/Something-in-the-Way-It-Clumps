import sys; sys.dont_write_bytecode=True
from common import *
import pyarrow.parquet as pq, pandas as pd
for name,p in [("ukidss_raw",UKIDSS_PQ),("glimpse_f",FILT_OUT/"glimpse_ellipse_filtered.parquet"),("allwise_f",FILT_OUT/"allwise_ellipse_filtered.parquet"),("ukidss_f",FILT_OUT/"ukidss_ellipse_filtered.parquet")]:
    f=pq.ParquetFile(p); print(name,f.metadata.num_rows, f.metadata.num_row_groups)
    print([ (n,str(t)) for n,t in zip(f.schema_arrow.names,f.schema_arrow.types)][:14], len(f.schema_arrow.names))
par=pd.read_csv(PARENT); print(par.dtypes.head(12)); print(par.clump_id.is_unique, par.clump_id.min(), par.clump_id.max())
print(par.match_method.value_counts())
print((par.pmw_ra.between(0,360)).all())
