import sys; sys.dont_write_bytecode=True
from common import *
import pandas as pd, numpy as np
pd.set_option("display.width",250); pd.set_option("display.max_columns",80)
el = pd.read_csv(ELIA, low_memory=False)
print(list(el.columns))
g = el.groupby("evol_flag")
print(g.agg(n=("id","size"), f70_finite=("f70", lambda s: s.notna().mean()), f24_finite=("f24", lambda s: s.notna().mean()), f22=("f22", lambda s: s.notna().mean()),
            med_mass=("mass","median"), med_lbol=("l_bol","median"), med_lratio=("lratio","median"), med_temp=("temp","median"), med_tbol=("t_bol","median")))
print("mass<=0:", (el.mass<=0).sum(), "l_bol<=0:", (el.l_bol<=0).sum(), "dist==0", (el.dist==0).sum(), "dist nan", el.dist.isna().sum(), "lratio<=0", (el.lratio<=0).sum(), (el.lratio.isna()).sum(), "f24<0", (el.f24<0).sum())
print(el[el.mass<=0][["mass","l_bol","evol_flag","fit_type"]].head()); print(el.fit_type.value_counts(dropna=False).head()); print(el.d_flag.value_counts(dropna=False).head(10))
