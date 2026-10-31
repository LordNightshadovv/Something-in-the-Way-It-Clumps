import sys, json; sys.dont_write_bytecode=True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
import numpy as np, pandas as pd, pyarrow.parquet as pq
from astropy.coordinates import SkyCoord
import astropy.units as u
pd.set_option("display.width", 250)
un = pq.read_table(XM/"unresolved_three_survey_groups.parquet").to_pandas()
g = pq.read_table(XM/"unique_survey_detections"/"glimpse.parquet", columns=["designation", "ra", "dec"]).to_pandas().set_index("designation")
a = pq.read_table(XM/"unique_survey_detections"/"allwise.parquet", columns=["designation", "ra", "dec", "ext_flg", "nb", "cc_flags"]).to_pandas().set_index("designation")
uk = pq.read_table(XM/"unique_survey_detections"/"ukidss.parquet", columns=["sourceID", "RA", "Dec"]).to_pandas(); uk["sourceID"] = uk.sourceID.astype(str); uk = uk.set_index("sourceID")
rows = []
for gid, mj in zip(un.provisional_group_id, un.members_json):
    m = {x["survey"]: str(x["source_id"]) for x in json.loads(mj)}
    rows.append((gid, m["GLIMPSE I"], m["UKIDSS GPS DR8"], m["AllWISE"]))
d = pd.DataFrame(rows, columns=["gid", "g", "u", "a"])
G = g.loc[d.g]; U = uk.loc[d.u]; A = a.loc[d.a]
cg = SkyCoord(G.ra.values*u.deg, G.dec.values*u.deg); cu = SkyCoord(U.RA.values*u.deg, U.Dec.values*u.deg); ca = SkyCoord(A.ra.values*u.deg, A.dec.values*u.deg)
d["sep_GU"] = cg.separation(cu).arcsec; d["sep_GA"] = cg.separation(ca).arcsec; d["sep_UA"] = cu.separation(ca).arcsec
d["wise_nb"] = A.nb.values; d["wise_ext_flg"] = A.ext_flg.values
print(d[["sep_GU", "sep_GA", "sep_UA"]].describe(percentiles=[.1, .25, .5, .75, .9, .99]).round(3))
print("fraction with U-A sep <= 1.2 arcsec:", (d.sep_UA <= 1.2).mean(), " >1.2:", (d.sep_UA > 1.2).mean(), " >2.0:", (d.sep_UA > 2.0).mean(), " (n=%d)" % len(d))
print("fraction with U-A sep <=1.2 and ...: count", int((d.sep_UA <= 1.2).sum()))
# which of those fail because of non-radius rules? Look at pairwise candidate file for UKIDSS-AllWISE: status of the U-A candidate
ua = pq.read_table(XM/"ambiguous_and_blended_candidates.parquet", columns=["pair", "left_source_id", "right_source_id", "separation_arcsec", "provisional_status", "possible_blend", "mutual_nearest", "left_candidate_count", "right_candidate_count"]).to_pandas()
ua = ua[ua.pair == "UKIDSS GPS DR8__AllWISE"]
key_d = set(zip(d.u, d.a))
sub = ua[[(l, r) in key_d for l, r in zip(ua.left_source_id.astype(str), ua.right_source_id.astype(str))]]
print("U-A candidate rows for these groups found in ambiguous file:", len(sub), "of", len(d), "groups")
print(sub.provisional_status.value_counts().to_dict())
rad = sub[sub.separation_arcsec <= 1.2]
print("within 1.2 arcsec but ambiguous: n=", len(rad), "possible_blend:", int(rad.possible_blend.sum()), "mutual_nearest False:", int((~rad.mutual_nearest).sum()), "left_candidate_count>1:", int((rad.left_candidate_count > 1).sum()), "right_candidate_count>1:", int((rad.right_candidate_count > 1).sum()))
d.to_csv(OUT/"t3b_missing_UA_groups.csv", index=False)
# G-U links in these groups : separations
print("these groups: median G-U sep %.3f, G-A sep %.3f, U-A sep %.3f" % (d.sep_GU.median(), d.sep_GA.median(), d.sep_UA.median()))
