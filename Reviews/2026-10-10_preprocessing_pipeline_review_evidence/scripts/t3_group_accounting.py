import sys, json; sys.dont_write_bytecode=True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
import numpy as np, pandas as pd, pyarrow.parquet as pq
from collections import Counter, defaultdict
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)

SURV = {"GLIMPSE I": "glimpse", "AllWISE": "allwise", "UKIDSS GPS DR8": "ukidss"}
uniq = {}
idcol = {"glimpse": "designation", "allwise": "designation", "ukidss": "sourceID"}
for name, slug in SURV.items():
    t = pq.read_table(XM/"unique_survey_detections"/f"{slug}.parquet", columns=[idcol[slug]]).to_pandas()
    uniq[name] = set(t[idcol[slug]].astype(str))
    print(name, "unique ids in unique_survey_detections:", len(uniq[name]))
expected = {"GLIMPSE I": 284309, "AllWISE": 45911, "UKIDSS GPS DR8": 2059419}
for k in uniq: assert len(uniq[k]) == expected[k], (k, len(uniq[k]))
# also compare with ids in the ellipse-filtered parquet files (independent of crossmatch outputs)
f_ids = {}
for name, slug in SURV.items():
    col = idcol[slug]
    f_ids[name] = set(pq.read_table(FILT_OUT/f"{slug}_ellipse_filtered.parquet", columns=[col]).to_pandas()[col].astype(str))
    print(name, "unique in ellipse-filtered parquet", len(f_ids[name]), "identical to unique_survey_detections:", f_ids[name] == uniq[name])

mw = pq.read_table(XM/"provisional_multiwavelength_sources.parquet", columns=["provisional_group_id", "survey_count", "member_count", "members_json", "group_status"]).to_pandas()
un = pq.read_table(XM/"unresolved_three_survey_groups.parquet").to_pandas()
um = pq.read_table(XM/"unmatched_detections.parquet").to_pandas()
cl = pq.read_table(XM/"coverage_limited_cases.parquet").to_pandas()
acc = pq.read_table(XM/"provisionally_accepted_associations.parquet", columns=["pair", "left_source_id", "right_source_id", "separation_arcsec", "provisional_status", "possible_blend", "mutual_nearest"]).to_pandas()
print("mw rows", len(mw), "status:", mw.group_status.value_counts().to_dict(), "survey_count:", mw.survey_count.value_counts().to_dict(), "member_count:", mw.member_count.value_counts().to_dict())
print("unresolved rows", len(un), un.group_status.value_counts().to_dict(), "survey_count:", un.survey_count.value_counts().to_dict(), "member_count:", un.member_count.value_counts().to_dict())
print("unmatched rows", len(um), um.groupby(["survey", "status"]).size().to_dict())
print("coverage_limited rows", len(cl))
print("accepted links", len(acc), acc.pair.value_counts().to_dict(), acc.provisional_status.value_counts().to_dict())

# ---- node -> bucket
node_bucket = defaultdict(list)     # (survey, id) -> list of bucket labels
def add_groups(df, kind):
    for gid, sc, status, mj in zip(df.provisional_group_id, df.survey_count, df.group_status, df.members_json):
        for m in json.loads(mj):
            node_bucket[(m["survey"], str(m["source_id"]))].append(f"{kind}|{status}|survey_count={sc}")
add_groups(mw, "multiwavelength"); add_groups(un, "unresolved")
for s, i, st in zip(um.survey, um.source_id, um.status): node_bucket[(s, str(i))].append(f"unmatched|{st}")
for s, i, st in zip(cl.survey, cl.source_id, cl.status): node_bucket[(s, str(i))].append(f"coverage_limited|{st}")

rows = []
for name in SURV:
    c = Counter(); overlaps = Counter(); none = 0; examples_none = []; examples_dbl = []
    for sid in uniq[name]:
        b = node_bucket.get((name, sid), [])
        if len(b) == 0: none += 1; examples_none.append(sid) if len(examples_none) < 3 else None
        elif len(b) > 1:
            overlaps[tuple(sorted(b))] += 1
            if len(examples_dbl) < 3: examples_dbl.append((sid, b))
        for x in b: c[x] += 1
    extra = [k for k in node_bucket if k[0] == name and k[1] not in uniq[name]]
    for k, v in sorted(c.items()): rows.append(dict(survey=name, bucket=k, n=v))
    print(f"\n{name}: unique={len(uniq[name]):,}; in no bucket={none}; in >1 bucket={sum(overlaps.values())}; bucket ids not in unique list={len(extra)}")
    if overlaps: print(" overlaps:", dict(overlaps)); print(" examples:", examples_dbl)
    if none: print(" examples none:", examples_none)
    tot_assigned = sum(c.values()); print(" sum of bucket memberships:", tot_assigned)
tb = pd.DataFrame(rows)
piv = tb.pivot(index="bucket", columns="survey", values="n").fillna(0).astype(int)
piv.loc["TOTAL (sum of buckets)"] = piv.sum()
print(piv.to_string())
piv.to_csv(OUT/"t3_bucket_counts.csv")

# fraction of ellipse-filtered GLIMPSE sources not in provisional_multiwavelength_sources
def in_mw(name):
    return {sid for sid in uniq[name] if any(b.startswith("multiwavelength") for b in node_bucket.get((name, sid), []))}
res = {}
for name in SURV:
    s = in_mw(name); res[name] = dict(unique=len(uniq[name]), in_mw=len(s), not_in_mw=len(uniq[name]) - len(s), frac_not_in_mw=1 - len(s)/len(uniq[name]))
print(pd.DataFrame(res).T.round(5).to_string()); pd.DataFrame(res).T.to_csv(OUT/"t3_not_in_mw.csv")
# does any singleton appear in provisional_multiwavelength_sources?
print("survey_count==1 rows in mw:", int((mw.survey_count == 1).sum()), " member_count==1 rows:", int((mw.member_count == 1).sum()))

# ---- link accounting: which accepted links sit in which group status; which edge is missing
group_of = {}
for df, kind in [(mw, "mw"), (un, "un")]:
    for gid, status, mj, sc in zip(df.provisional_group_id, df.group_status, df.members_json, df.survey_count):
        members = [(m["survey"], str(m["source_id"])) for m in json.loads(mj)]
        for mem in members: group_of[mem] = (gid, status, sc, members)
pairs_name = {"GLIMPSE I__UKIDSS GPS DR8": ("GLIMPSE I", "UKIDSS GPS DR8"), "GLIMPSE I__AllWISE": ("GLIMPSE I", "AllWISE"), "UKIDSS GPS DR8__AllWISE": ("UKIDSS GPS DR8", "AllWISE")}
linkset = defaultdict(set)
for p, l, r in zip(acc.pair, acc.left_source_id, acc.right_source_id):
    a, b = pairs_name[p]; linkset[p].add(frozenset(((a, str(l)), (b, str(r)))))
# per group: set of survey-pairs having accepted links
def short(s): return {"GLIMPSE I": "G", "AllWISE": "A", "UKIDSS GPS DR8": "U"}[s]
link_rows = []
missing_edge_type = Counter()
gstat = {}
for p, links in linkset.items():
    for lk in links:
        a, b = sorted(lk)
        ga, gb = group_of.get(a), group_of.get(b)
        assert ga is not None and ga[0] == gb[0], (a, b, ga, gb)
        gid, status, sc, members = ga
        if status == "missing_pairwise_support":
            # which of the 3 edges is missing?
            ids = {s: i for s, i in members}
            miss = []
            for x, y in [("GLIMPSE I", "UKIDSS GPS DR8"), ("GLIMPSE I", "AllWISE"), ("UKIDSS GPS DR8", "AllWISE")]:
                key = frozenset(((x, ids[x]), (y, ids[y])))
                if not any(key in linkset[pp] for pp in linkset): miss.append(short(x) + short(y))
            status = f"missing_pairwise_support (missing edge: {'+'.join(miss)})"
        elif status == "unresolved_conflict":
            status = f"unresolved_conflict (survey_count={sc}, members={len(members)})"
        link_rows.append(dict(pair=p, group_status=status))
lk = pd.DataFrame(link_rows)
lt = lk.groupby(["pair", "group_status"]).size().unstack(0).fillna(0).astype(int)
lt.loc["TOTAL accepted links"] = lt.sum()
print("\nAccepted links by pair and the status of the group they belong to:"); print(lt.to_string()); lt.to_csv(OUT/"t3_link_group_status.csv")

# the three-survey group structure
mc = Counter()
for df in (mw, un):
    for mj, st, sc, mcnt in zip(df.members_json, df.group_status, df.survey_count, df.member_count):
        mc[(st, int(sc), int(mcnt))] += 1
print("\ngroup (status, survey_count, member_count) -> n groups:"); [print("  ", k, v) for k, v in sorted(mc.items())]
# survey composition of provisional_unambiguous groups
comp = Counter()
for mj in mw.members_json:
    comp["+".join(sorted(short(m["survey"]) for m in json.loads(mj)))] += 1
print("composition of provisional_unambiguous groups:", dict(comp))
comp = Counter()
for mj, st in zip(un.members_json, un.group_status):
    comp[(st, "+".join(sorted(short(m["survey"]) for m in json.loads(mj))))] += 1
print("composition of unresolved groups:", dict(comp))
