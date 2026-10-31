import sys; sys.dont_write_bytecode=True
from common import *
import pandas as pd, numpy as np
pd.set_option("display.width",250); pd.set_option("display.max_columns",80)
el = pd.read_csv(ELIA, low_memory=False)
print(el.shape); print(el.evol_flag.value_counts(dropna=False)); print(el[["glon","glat","mass","l_bol","temp","dist","surf_dens","lratio","t_bol","f70","f24","f22"]].describe().T)
fp = el[(el.glon>=10)&(el.glon<=60)&(el.glat.abs()<=1)]
print("footprint", len(fp))
for f in ["unmatched_nearest_neighbor_diagnostics.csv","very_strong_provisional_candidates.csv","ambiguous_provisional_candidates.csv","distant_provisional_candidates.csv","exact_name_control_offsets.csv","position_unavailable.csv"]:
    d=pd.read_csv(NN/f, low_memory=False); print(f, d.shape)
d=pd.read_csv(NN/"unmatched_nearest_neighbor_diagnostics.csv"); print(d.provisional_category.value_counts()); print(d.provisional_category_reason.value_counts())
print(d[["elia_id","d1_arcsec","d2_arcsec","d2_minus_d1","collision_flag","mutual_nearest","r_FWHM_arcsec"]].head(10))
print(open(NN/"run_report.md").read()[:6000])
