#!/usr/bin/env python3
"""Run the classifier on a small, deduplicated sample from existing IPAC catalogs.

This is a plumbing/photometry inspection, not a truth-label validation or
population estimate. It never loads the complete catalog into memory.
"""
import argparse, hashlib, json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from yso_classifier import classify

ROOT=Path(__file__).resolve().parents[3]
CAT=ROOT/"Maps & Catalog"/"Catalogs"

def ipac_rows(path):
    with path.open() as f:
        header=None; bounds=None
        for line in f:
            if line.startswith("|"):
                if header is None:
                    bounds=[i for i,c in enumerate(line) if c=="|"]
                    header=[line[bounds[i]+1:bounds[i+1]].strip() for i in range(len(bounds)-1)]
                    continue
                cells=[line[bounds[i]+1:bounds[i+1]].strip() for i in range(len(bounds)-1)]
                if not cells or cells[0] in {"long","double","char","int","null"} or not cells[0]: continue
                continue
            if header is not None and line.strip() and not line.lstrip().startswith("\\"):
                # IPAC data are whitespace aligned to the column spans shown by the header.
                cells=[line[bounds[i]+1:bounds[i+1]].strip() for i in range(len(bounds)-1)]
                yield dict(zip(header,cells))

def val(v):
    if v in (None,"","null","NaN","nan"): return None
    try: return float(v)
    except (TypeError,ValueError): return v

def process_glimpse(path, max_rows, per_label):
    picks={}; seen=set(); rows=0; labels=Counter(); eligibility=Counter()
    for row in ipac_rows(path):
        sid=row.get("designation")
        if not sid or sid=="null" or sid in seen: continue
        seen.add(sid); rows+=1
        bands={"3.6":"mag3_6","4.5":"mag4_5","5.8":"mag5_8","8.0":"mag8_0"}
        g={"mag":{k:val(row.get(v)) for k,v in bands.items()},
           "error":{"3.6":val(row.get("d3_6m")),"4.5":val(row.get("d4_5m")),"5.8":val(row.get("d5_8m")),"8.0":val(row.get("d8_0m"))}}
        result=classify({"object_id":"GLIMPSE:"+sid,"native_survey":"GLIMPSE I","source_id":sid,"identity_status":"native_only","glimpse":g})
        label=result["branches"]["g09_phase1"].get("label") or "unclassified"
        labels[label]+=1
        eligibility[result["branches"]["g09_phase1"].get("eligibility","unknown")]+=1
        if len(picks.get(label,[]))<per_label: picks.setdefault(label,[]).append({"input":row,"classified":result})
        if rows>=max_rows: break
    return rows,labels,eligibility,picks

def process_wise(path,max_rows,per_label):
    picks={}; seen=set(); rows=0; labels=Counter(); eligibility=Counter()
    for row in ipac_rows(path):
        sid=row.get("designation")
        if not sid or sid=="null" or sid in seen: continue
        seen.add(sid); rows+=1
        bands={"w1":"w1","w2":"w2","w3":"w3","w4":"w4"}
        w={"mag":{b:val(row.get(b+"mpro")) for b in bands},"error":{b:val(row.get(b+"sigmpro")) for b in bands},
           "snr":{b:val(row.get(b+"snr")) for b in bands},"rchi2":{b:val(row.get(b+"rchi2")) for b in bands}}
        tm={"mag":{"j":val(row.get("j_m_2mass")),"h":val(row.get("h_m_2mass")),"ks":val(row.get("k_m_2mass"))},
            "error":{"j":val(row.get("j_msig_2mass")),"h":val(row.get("h_msig_2mass")),"ks":val(row.get("k_msig_2mass"))}}
        phqual=row.get("ph_qual",""); status={}
        for i,b in enumerate(("w1","w2","w3","w4")):
            code=phqual[i] if len(phqual)>i else "X"
            if code=="U": status[b]="upper_limit"
            elif code=="X": status[b]="invalid"
        w["status"]=status
        tmass_key=row.get("tmass_key")
        has_tm=bool(tmass_key and tmass_key!="null" and val(row.get("n_2mass"))==1)
        result=classify({"object_id":"AllWISE:"+sid,"native_survey":"AllWISE","source_id":sid,
                         "source_ids":{"AllWISE":sid,"2MASS":tmass_key} if has_tm else {"AllWISE":sid},
                         "identity_status":"accepted" if has_tm else "native_only","wise":w,"twomass":tm if has_tm else {}})
        label=result["branches"]["kl14"].get("label") or "unclassified"
        labels[label]+=1
        q=result["branches"]["kl14"].get("quality",{})
        eligibility["W1W2="+str(bool(q.get("w1") and q.get("w2")))+";W3="+str(bool(q.get("w3")))+";W4="+str(bool(q.get("w4")))]+=1
        if len(picks.get(label,[]))<per_label: picks.setdefault(label,[]).append({"input":row,"classified":result})
        if rows>=max_rows: break
    return rows,labels,eligibility,picks

def main():
    p=argparse.ArgumentParser(); p.add_argument("--max-rows",type=int,default=8000); p.add_argument("--per-label",type=int,default=2)
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[1]/"outputs"/"representative_source_validation.json")
    a=p.parse_args()
    g=process_glimpse(CAT/"glimpse_higal_bulk.tbl",a.max_rows,a.per_label)
    w=process_wise(CAT/"allwise_higal_bulk.tbl",a.max_rows,a.per_label)
    def digest(path):
        h=hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
        return h.hexdigest()
    inputs=[CAT/"glimpse_higal_bulk.tbl",CAT/"allwise_higal_bulk.tbl"]
    run=Path(__file__).resolve().parents[1]
    tracked=[Path(__file__).resolve().parent/"yso_classifier.py",Path(__file__).resolve(),Path(__file__).resolve().parents[1]/"input_schema.json",Path(__file__).resolve().parents[1]/"tests"/"test_yso_classifier.py",ROOT/"Policies"/"yso_classification_policy_v1.md"]
    evidence=[ROOT/"Runs"/"2026-10-25_yso_classification_v1"/"sources"/name for name in ("Gutermuth.txt","Koenig.txt","Maruccia.txt","G09-table-page-104.png","G09-table-page-106.png")]
    result={"purpose":"small actual-source execution sample; not truth validation or population estimate",
            "classifier":"yso_classifier.py; G09 arXiv:0906.0201v1 Appendix A + KL14 ApJ 791, 131",
            "input_sha256":{str(x.relative_to(ROOT)):digest(x) for x in inputs},
            "implementation_sha256":{str(x.relative_to(ROOT)):digest(x) for x in tracked},
            "source_evidence_sha256":{str(x.relative_to(ROOT)):digest(x) for x in evidence},
            "input_catalogs":["Maps & Catalog/Catalogs/glimpse_higal_bulk.tbl","Maps & Catalog/Catalogs/allwise_higal_bulk.tbl"],
            "sample_rule":"first distinct native survey IDs in catalog order, capped at --max-rows per catalog; retain up to --per-label examples per classifier output",
            "glimpse":{"unique_rows_scanned":g[0],"label_counts_in_scanned_rows":dict(g[1]),"eligibility_counts_in_scanned_rows":dict(g[2]),"examples":g[3]},
            "allwise":{"unique_rows_scanned":w[0],"label_counts_in_scanned_rows":dict(w[1]),"quality_state_counts_in_scanned_rows":dict(w[2]),"examples":w[3]},
            "limits":["No ground-truth labels; counts only describe scanned rows.","The bulk inputs are cone-download preselection (up to the saved 65 arcsec search); this script does not apply ellipse membership, so outside-ellipse sources remain in the sample.","GLIMPSE and AllWISE are classified as separate native detections; no cross-survey identity is inferred.","AllWISE-linked 2MASS measurements are supplied to fallback only when tmass_key is present and n_2mass=1; this trusts the AllWISE catalog association.","AllWISE ph_qual U is treated as an upper limit and X as unusable.","No MIPS crossmatch or phase-3 test in this actual sample."]}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"output":str(a.output),"glimpse_scanned":g[0],"wise_scanned":w[0],"glimpse_labels":dict(g[1]),"wise_labels":dict(w[1])},indent=2))
if __name__=="__main__": main()
