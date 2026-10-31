#!/usr/bin/env python3
"""Transparent, dependency-free YSO colour-rule classifier.

Input is one JSON object per physical/positional source candidate. Photometry is
nested under ``glimpse``, ``wise`` and ``twomass``; identity is described by
``identity_status`` (accepted, native_only, ambiguous, conflict). A single
record represents one unique survey detection or an explicitly reconciled
multi-survey identity, never a source-clump link.

The implementation retains independent rule-branch results and does not treat
an unclassified source as a field star. Magnitudes must be detections; upper
limits are not substituted into colours.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def number(x: Any) -> float | None:
    if x is None or isinstance(x, bool):
        return None
    try:
        y = float(x)
    except (TypeError, ValueError):
        return None
    return y if math.isfinite(y) else None


def mag(row: dict, band: str, survey: str) -> float | None:
    """A measured magnitude is usable only when explicitly a detection."""
    if row.get("upper_limits", {}).get(band) or row.get("status", {}).get(band) in {"upper_limit", "limit", "saturated", "invalid", "missing"}:
        return None
    return number(row.get("mag", {}).get(band))


def err(row: dict, band: str) -> float | None:
    return number(row.get("error", {}).get(band))


def color(row: dict, a: str, b: str, survey: str) -> float | None:
    x, y = mag(row, a, survey), mag(row, b, survey)
    return None if x is None or y is None else x - y


def good_error(row: dict, bands: Iterable[str], limit: float, require_error: bool = True) -> bool:
    for b in bands:
        m = mag(row, b, "")
        e = err(row, b)
        if m is None or (require_error and e is None) or (e is not None and not 0 <= e < limit):
            return False
        if require_error and e is None:
            return False
    return True


def g09_phase1(g: dict) -> dict:
    r = {"label": None, "eligibility": "eligible", "trace": []}
    bands = ["3.6", "4.5", "5.8", "8.0"]
    if not good_error(g, bands, .2):
        r["eligibility"] = "ineligible_missing_or_invalid_irac_or_error_ge_0.2"
        r["trace"].append("G09-P1 requires detections and sigma<0.2 in all four IRAC bands")
        return r
    c36_45=color(g,"3.6","4.5","IRAC"); c45_58=color(g,"4.5","5.8","IRAC")
    c58_80=color(g,"5.8","8.0","IRAC"); c36_58=color(g,"3.6","5.8","IRAC")
    c45_80=color(g,"4.5","8.0","IRAC")
    m45=mag(g,"4.5","IRAC")
    r["measurements"]={"c36_45":c36_45,"c45_58":c45_58,"c58_80":c58_80,"c36_58":c36_58,"c45_80":c45_80,
                       "s36_45":math.hypot(err(g,"3.6"),err(g,"4.5")),"s45_58":math.hypot(err(g,"4.5"),err(g,"5.8")),
                       "s36_58":math.hypot(err(g,"3.6"),err(g,"5.8")),"s45_80":math.hypot(err(g,"4.5"),err(g,"8.0"))}
    # PAH galaxies; two alternative colour-space cuts (G09 Appendix A.1).
    pah1 = c45_58 < (1.05/1.2)*(c58_80-1) and c45_58 < 1.05 and c58_80 > 1 and m45 > 11.5
    pah2 = c36_58 < (1.5/2)*(c45_80-1) and c36_58 < 1.5 and c45_80 > 1 and m45 > 11.5
    r["rules"]={"G1-SFG-A":pah1,"G1-SFG-B":pah2}
    if pah1 or pah2:
        r.update(label="SFG", trace=["G09-P1 PAH galaxy cut 1" if pah1 else "G09-P1 PAH galaxy cut 2"]); return r
    # Broad-line AGN cut: first three gates and at least one final gate.
    agn0 = c45_80 > .5 and m45 > 13.5+(c45_80-2.3)/.4 and m45 > 13.5
    agn1 = (m45 > 14+c45_80-.5) or (m45 > 14.5-(c45_80-1.2)/.3) or m45 > 14.5
    r["rules"]["G1-AGN"]=agn0 and agn1
    if agn0 and agn1:
        r.update(label="AGN", trace=["G09-P1 broad-line AGN colour-magnitude cut"]); return r
    s36=err(g,"3.6"); s45=err(g,"4.5"); s58=err(g,"5.8")
    shock = c36_45 > (1.2/.55)*(c45_58-.3)+.8 and c45_58 <= .85 and c36_45 > 1.05
    r["rules"]["G1-SHOCK"]=shock
    if shock:
        r.update(label="shock", trace=["G09-P1 unresolved shock-emission cut"]); return r
    # The paper defines sigma4/5 as propagated errors of the colours.
    sig45_58=math.hypot(s45,s58); sig36_45=math.hypot(s36,s45)
    pah_ap = (c36_45-sig36_45 <= 1.4*((c45_58+sig45_58)-.7)+.15 and c36_45-sig36_45 <= 1.65)
    r["rules"]["G1-PAH"]=pah_ap
    if pah_ap:
        r.update(label="PAH_aperture", trace=["G09-P1 PAH-contaminated aperture cut"]); return r
    r["rules"]["G1-I"]=c45_58 > .7 and c36_45 > .7
    if r["rules"]["G1-I"]:
        r.update(label="Class I", trace=["G09-P1 Class I: [4.5]-[5.8]>0.7 and [3.6]-[4.5]>0.7"]); return r
    sig45_80=math.hypot(s45,err(g,"8.0")); sig36_58=math.hypot(s36,s58)
    c4580lo=c45_80-sig45_80; c3658lo=c36_58-sig36_58
    class2=(c4580lo>.5 and c3658lo>.35 and c36_58+sig36_58 <= (.14/.04)*(c4580lo-.5)+.5 and
            c36_45-sig36_45 > .15)
    r["rules"]["G1-II"]=class2
    if class2:
        r.update(label="Class II", trace=["G09-P1 Class II colour-excess cuts"])
    else:
        r["trace"].append("G09-P1 eligible, no contaminant or YSO rule matched")
    return r


EXTINCTION_NORMALIZATIONS = {
    "I05_average": (1.55, 0.56),
    "I05_RCW49": (1.56, 0.53),
    "I05_l42": (1.54, 0.57),
}

def derive_phase2(tm, g, normalization="I05_average"):
    """G09/Flaherty colour ratios plus named I05 absolute normalization.

    This explicitly hybrid prescription varies only the absolute [3.6] cut;
    it is not a claim that both extinction prescriptions are identical.
    """
    if not good_error(tm,["h","ks"],.1) or not good_error(g,["3.6","4.5"],.2):
        return {}
    h=mag(tm,"h","")-mag(tm,"ks","")
    x=mag(g,"3.6","")-mag(g,"4.5","")
    C=1/1.17-1/1.49
    if good_error(tm,["j"],.1):
        j=mag(tm,"j","")-mag(tm,"h","")
        h0=(j-1.73*h-.52)/(.58-1.73)
        route="JHK_CTTS"
        if h0<=.14:
            h0=h-(j-.6)/1.73; route="JHK_dwarf"
    else:
        h0=(1.33*(x-C*h)+.133)/(1-1.33*C)
        route="HK_IRAC_CTTS"
        if (h0-.133)/1.33<=.06:
            h0=.2; route="HK_IRAC_dwarf"
    excess=max(0.,h-h0)
    ah, a36=EXTINCTION_NORMALIZATIONS[normalization]
    return {"system":"2MASS+IRAC", "provenance":"G09 loci; Flaherty ratios; "+normalization,
            "X":x-C*excess,"Y":mag(tm,"ks","")-mag(g,"3.6","")-excess/1.49,
            "a0":mag(g,"3.6","")-a36*excess/(ah-1),"E_HK":excess,
            "intrinsic_HK":h0,"dereddening_route":route,"normalization":normalization}


def g09_phase2(pre: dict, tm: dict, g: dict, identity_ok: bool=False) -> dict:
    """Apply only to supplied dereddened values with explicit provenance.

    This avoids silently implementing the paper's ambiguous printed inverse in
    the extinction ratio. Inputs are in the 2MASS/IRAC system.
    """
    r={"label":None,"eligibility":"ineligible","trace":[]}
    def irac_usable(b):
        e=err(g,b)
        return mag(g,b,"IRAC") is not None and e is not None and 0<=e<.2
    if irac_usable("5.8") and irac_usable("8.0"):
        r["eligibility"]="phase2_not_applicable_long_irac_usable"; return r
    if not identity_ok:
        r["eligibility"]="deferred_2mass_irac_identity"; r["trace"].append("G09-P2 requires accepted IRAC-2MASS source identity"); return r
    if not good_error(tm,["h","ks"],.1) or not good_error(g,["3.6","4.5"],.2):
        r["eligibility"]="missing_or_invalid_2mass_or_irac_quality"; r["trace"].append("G09-P2 requires H,Ks sigma<0.1 and [3.6],[4.5] sigma<0.2"); return r
    if pre.get("system")!="2MASS+IRAC" or not isinstance(pre.get("provenance"),str) or not pre["provenance"].strip():
        r["eligibility"]="precomputed_dereddening_provenance_required"; r["trace"].append("Raw phase-2 dereddening deferred; expected precomputed values and provenance"); return r
    c36_45=number(pre.get("X")); ck36=number(pre.get("Y")); m36=number(pre.get("a0"))
    e36,e45,eks=err(g,"3.6"),err(g,"4.5"),err(tm,"ks")
    s1=math.hypot(e36,e45) if e36 is not None and e45 is not None else None
    s2=math.hypot(eks,e36) if eks is not None and e36 is not None else None
    if None in (c36_45,ck36,m36,s1,s2):
        r["eligibility"]="invalid_precomputed_dereddened_values"; return r
    if not (c36_45-s1>.101 and ck36-s2>0 and ck36-s2>-2.85714*(c36_45-s1-.101)+.5):
        r["eligibility"]="eligible_no_yso_rule"; r["trace"].append("G09-P2 dereddened excess criteria not all met"); return r
    if m36<15 and ck36-s2>-2.85714*(c36_45-s1-.401)+1.7:
        r.update(label="Class I",eligibility="eligible",trace=["G09-P2 dereddened Class I criteria; provenance="+pre["provenance"]]); return r
    if m36<14.5:
        r.update(label="Class II",eligibility="eligible",trace=["G09-P2 dereddened Class II criteria; provenance="+pre["provenance"]]); return r
    r["eligibility"]="brightness_limit_failed"; return r


def wise_quality(w: dict) -> dict[str,bool]:
    s={}
    s["w1"] = mag(w,"w1","WISE") is not None and err(w,"w1") is not None and err(w,"w1")>=0 and number(w.get("snr",{}).get("w1")) is not None and number(w.get("rchi2",{}).get("w1")) is not None and number(w["rchi2"]["w1"])>=0 and number(w["rchi2"]["w1"]) < (number(w["snr"]["w1"])-3)/7
    s["w2"] = mag(w,"w2","WISE") is not None and err(w,"w2") is not None and err(w,"w2")>=0
    sn3,r3=number(w.get("snr",{}).get("w3")),number(w.get("rchi2",{}).get("w3"))
    s["w3"] = mag(w,"w3","WISE") is not None and sn3 is not None and sn3>=5 and r3 is not None and r3>=0 and (r3<(sn3-8)/8 or .45<r3<1.15)
    sn4,r4=number(w.get("snr",{}).get("w4")),number(w.get("rchi2",{}).get("w4"))
    s["w4"] = mag(w,"w4","WISE") is not None and err(w,"w4") is not None and err(w,"w4")>=0 and sn4 is not None and r4 is not None and r4>=0 and r4<(2*sn4-20)/10
    return s


def _kl14_rules(w: dict, tm: dict, identity_ok: bool=True) -> dict:
    out={"label":None,"eligibility":"eligible","trace":[],"quality":wise_quality(w)}
    q=out["quality"]; w1,w2,w3,w4=[mag(w,b,"WISE") for b in ("w1","w2","w3","w4")]
    c12=color(w,"w1","w2","WISE"); c23=color(w,"w2","w3","WISE"); c13=color(w,"w1","w3","WISE"); c24=color(w,"w2","w4","WISE"); c34=color(w,"w3","w4","WISE")
    out["measurements"]={"c12":c12,"c23":c23,"c13":c13,"c24":c24,"c34":c34}
    if not (q["w1"] and q["w2"]):
        out.update(eligibility="ineligible_W1_or_W2_quality"); out["trace"].append("KL14 §3.2 requires W1 and W2 quality for all branches"); return out
    if q["w3"]:
        sfg=c23>2.3 and c12<1 and c12<.46*c23-.78 and w1>13
        if sfg: out.update(label="SFG",trace=["KL14 SFG cut (eqs 5-8)"]); return out
        agn=((w1>1.8*c13+4.1 and w1>13) or w1>c13+11)
        # W4 recovery is evaluated before later colour classes for AGN survivors.
        if agn and q["w4"] and w4<5 and 4.5<c24<8 and c12>1 and c34>2:
            out.update(label="Class I",route="AGN_W4_recovery",subtype="Class I recovered",trace=["KL14 W4 recovery from AGN candidates (eqs 30-33)"]); return out
        if agn: out.update(label="AGN",trace=["KL14 AGN cut (eqs 9-11)"]); return out
        ci=c23>2 and c12>-.42*c23+2.2 and c12>.46*c23-.9 and c23<4.5
        if ci: out.update(label="Class I",trace=["KL14 WISE Class I (eqs 12-15)"]); return out
        cii=(c12>.25 and c12<.9*c23-.25 and c12>-1.5*c23+2.1 and c12>.46*c23-.9 and c23<4.5)
        if cii: out.update(label="Class II",trace=["KL14 WISE Class II (eqs 16-20)"]); return out
    # Raw 2MASS fallback, only with native 2MASS H/Ks and explicit positional identity acceptance.
    h,ks=mag(tm,"h","2MASS"),mag(tm,"ks","2MASS")
    if identity_ok and h is not None and ks is not None and err(tm,"h") is not None and err(tm,"ks") is not None and err(tm,"h")>=0 and err(tm,"ks")>=0 and q["w1"] and q["w2"] and not q["w3"]:
        hk=h-ks
        if hk>0 and hk>-1.76*c12+.9 and hk<(0.55/.16)*c12-.85 and w1<=13:
            lab="Class I" if hk>-1.76*c12+2.55 else "Class II"
            out.update(label=lab,route="2MASS_WISE_fallback",identity_sensitive=True,trace=["KL14 §4.2.1 raw 2MASS-WISE fallback; identity accepted"]); return out
    # TD only for sources still unclassified and with full WISE quality.
    if q["w3"] and q["w4"] and c34 is not None and .15<c12<.8 and c12>.46*c23-.9 and w1<=13 and c34>1.5:
        out.update(label="Class II TD",trace=["KL14 transition-disk box (eqs 26-29)"]); return out
    if not out.get("trace") or not out.get("label"):
        out["trace"].append("KL14 no YSO/contaminant rule matched; unclassified")
    return out


def kl14(w: dict, tm: dict, identity_ok: bool=True) -> dict:
    out=_kl14_rules(w,tm,identity_ok)
    if not out.get("label") in {"Class I","Class II","Class II TD"}:
        return out
    q=out["quality"]; w1=mag(w,"w1","WISE"); c12=color(w,"w1","w2","WISE"); c34=color(w,"w3","w4","WISE")
    # Final AGB/CBe veto applies to every KL14 YSO branch, including recovery and TD.
    agb=(w1<(-10/3)*c12+9 or w1<(6/7)*c12+5.5 or
         (q["w3"] and q["w4"] and c34 is not None and c34<1.9 and c12<c34-.45))
    if agb:
        rejected=out["label"]
        out.update(label="AGB_CBe",trace=out["trace"]+[f"KL14 final AGB/CBe veto rejected {rejected} (eqs 34-37)"])
    return out


def g09_phase3(g: dict, m: dict, prior: str | None, prior_eligible: bool=False) -> dict:
    """MIPS review; reports revised branch label without erasing phase-1 result."""
    q=good_error(m,["24"],.2)
    res={"label":prior,"eligible":q,"trace":[]}
    if not q: res["trace"].append("G09-P3 requires MIPS24 detection with sigma<0.2"); return res
    m24=mag(m,"24","MIPS")
    def irac_measurement(b):
        e=err(g,b)
        return mag(g,b,"IRAC") if e is not None and 0<=e<.2 else None
    m36,m45,m58,m80=[irac_measurement(b) for b in ("3.6","4.5","5.8","8.0")]
    longest=m80 if m80 is not None else m58 if m58 is not None else m45 if m45 is not None else m36
    # New transition-disk candidates only from previously non-YSO / photospheric.
    if prior=="SFG":
        res["trace"].append("G09-P3 skipped: G1-SFG is terminal"); return res
    if prior is None and prior_eligible and m36 is not None and m36<14 and ((m58 is not None and m58-m24>2.5) or (m45 is not None and m45-m24>2.5)):
        res.update(label="Class II TD",selection_label="Class II TD",trace=["G09-P3 photospheric 24um excess transition-disk rule"]); return res
    missing_irac=any(irac_measurement(b) is None for b in ("3.6","4.5","5.8","8.0"))
    if missing_irac and prior not in {"SFG","AGN","shock","PAH_aperture"} and m24<7 and longest is not None and longest-m24>4.5:
        res.update(label="Class I*",selection_label="Class I*",trace=["G09-P3 deeply embedded bright MIPS source"])
    elif prior in {"AGN","shock"} and m24<7 and m36 is not None and m58 is not None and m45 is not None and m80 is not None and m36-m58>.5 and m45-m24>4.5 and m80-m24>4:
        res.update(label="Class I*",selection_label="Class I*",trace=["G09-P3 bright, red IRAC/MIPS recovery of flagged source"])
    # The final SED check follows all phase-3 selections, including new I* candidates.
    if res["label"] in {"Class I","Class I*"}:
        if m58 is None and m45 is None:
            res.update(check_status="unchecked_no_IRAC_color",trace=res["trace"]+["G09-P3 protostar check unavailable: neither [5.8] nor [4.5] is usable"]); return res
        if not ((m58 is not None and m58-m24>4) or (m58 is None and m45 is not None and m45-m24>4)):
            res.update(label="Class II",final_check="reclassified_as_Class_II",trace=res["trace"]+["G09-P3 protostar MIPS SED check; reclassified as reddened Class II"]); return res
        res.update(final_check="retained_protostar",trace=res["trace"]+["G09-P3 protostar MIPS SED check; retained protostar"])
    return res


def classify(record: dict) -> dict:
    ident=record.get("identity_status","native_only")
    g=record.get("glimpse",{}); w=record.get("wise",{}); tm=record.get("twomass",{}); m=record.get("mips",{})
    native_g=g if g else {}
    g09p1=g09_phase1(native_g) if g else {"label":None,"eligibility":"not_supplied","trace":["No native GLIMPSE photometry"]}
    # Native IRAC colors can classify independently of ambiguous WISE associations.
    mixed_ok=ident=="accepted"
    kl=kl14(w,tm,identity_ok=mixed_ok) if w else {"label":None,"eligibility":"not_supplied","trace":["No WISE photometry"]}
    p2=g09_phase2(record.get("g09_phase2",{}),tm,g,identity_ok=ident=="accepted") if g and tm else {"label":None,"eligibility":"not_supplied","trace":["No G09 phase-2 input"]}
    # A phase-2 selection is a separate applicable branch for missing long IRAC bands.
    g09base=p2 if p2.get("label") else g09p1
    # MIPS and IRAC are different surveys: require accepted identity before combining.
    p3_prior_eligible=(g09p1.get("eligibility")=="eligible" and g09p1.get("label") is None) or p2.get("eligibility")=="eligible_no_yso_rule"
    p3=g09_phase3(g,m,g09base.get("label"),prior_eligible=p3_prior_eligible) if m and ident=="accepted" else {"label":g09base.get("label"),"eligible":False,"trace":["G09 phase 3 deferred: explicit IRAC-MIPS identity association required"]}
    # Conflicting photometry for same survey identity or unresolved/multiple counterpart groups quarantine merged identity claims.
    quarantine=ident not in {"accepted","native_only"}
    if quarantine:
        if kl.get("identity_sensitive"):
            kl={**kl,"label":None,"eligibility":"quarantined_identity","trace":kl.get("trace",[])+["2MASS-WISE mixed-band branch suppressed because positional identity is ambiguous/conflicted"]}
        if p3.get("label") != g09base.get("label"):
            p3={**p3,"label":g09base.get("label"),"trace":p3.get("trace",[])+["Phase-3 mixed-survey result quarantined by identity reconciliation"]}
    # Phase 3 is the G09 terminal result; retain earlier phase results as evidence.
    g09_final=p3.get("label") if p3.get("eligible") else g09base.get("label")
    labels=[x for x in [g09_final,kl.get("label")] if x]
    yso={"Class I","Class I*","Class II","Class II TD","Class I recovered"}
    contaminants={"SFG","AGN","shock","PAH_aperture","AGB_CBe"}
    labelset=set(labels)
    g_non=(g09_final is None and (g09p1.get("eligibility")=="eligible" or p2.get("eligibility")=="eligible_no_yso_rule"))
    discordant_selection=g_non and kl.get("label") in yso
    disagreement=len(labelset)>1 or discordant_selection
    if not labels: merged="unclassified"
    elif quarantine or (ident!="accepted" and bool(g) and bool(w)): merged="merged_label_withheld_identity"
    elif discordant_selection: merged="discordant_selection"
    elif any(x in yso for x in labelset) and any(x in contaminants for x in labelset): merged="classification_conflict_yso_vs_contaminant"
    elif labelset <= yso and len(labelset)>1: merged="classification_conflict_class"
    elif disagreement: merged="branch_disagreement"
    else: merged=labels[0]
    out={"object_id":record.get("object_id"),"source_ids":record.get("source_ids",{record.get("native_survey","unknown"):record.get("source_id")}),"identity_status":ident,"quarantined":quarantine,
         "merged_identity_eligible":ident=="accepted",
         "branches":{"g09_phase1":g09p1,"g09_phase2":p2,"g09_phase3":p3,"kl14":kl},
         "branch_labels":labels,"disagreement":disagreement,"discordant_selection":discordant_selection,
         "final_label":merged,
         "rule_version":"v2-provisional;G09-arXiv:0906.0201v1-Appendix-A; KL14-ApJ-791-131; local transparent port"}
    for k in ("clump_id","clump_ids","association_count","association_count_basis","duplicate_identity_count","input_occurrence_count","input_provenance","object_ids"):
        if k in record: out[k]=record[k]
    return out


def reconcile(records: Iterable[dict]) -> tuple[list[dict],list[dict]]:
    """Deduplicate exact IDs, preserve link multiplicity, and quarantine reuse."""
    rows=list(records); buckets=defaultdict(list)
    for i,r in enumerate(rows):
        survey=r.get("native_survey"); sid=r.get("source_id")
        source_ids=r.get("source_ids")
        if survey and sid is not None:
            key=(str(survey),str(sid))
        elif isinstance(source_ids,dict) and source_ids:
            key=("group",tuple(sorted((str(k),str(v)) for k,v in source_ids.items() if v is not None)))
        elif isinstance(source_ids,list) and source_ids:
            key=("group",tuple(sorted((str(x.get("survey")),str(x.get("source_id"))) for x in source_ids if x.get("survey") and x.get("source_id") is not None)))
        else:
            key=("record",str(i))
        buckets[key].append(r)
    clean=[]; conflicts=[]
    for key,group in buckets.items():
        if len(group)==1: clean.append(group[0]); continue
        def source_payload(x):
            top={k:x[k] for k in ("source_ids","native_survey","source_id","identity_status","g09_phase2","mag","error","status","upper_limits","quality","flags") if k in x}
            for name in ("glimpse","wise","twomass","mips"):
                if name in x:
                    top[name]={k:v for k,v in x[name].items() if k in {"mag","error","status","upper_limits","snr","rchi2","quality","flags"}}
            return top
        canonical=[json.dumps(source_payload(x),sort_keys=True,allow_nan=False) for x in group]
        if len(set(canonical))==1:
            row=dict(group[0]); row["duplicate_identity_count"]=len(group)
            links=[]
            for x in group:
                links.extend(x.get("clump_ids",[]))
                if x.get("clump_id") is not None: links.append(x["clump_id"])
            if links: row["clump_ids"]=list(dict.fromkeys(links))
            if links:
                row["association_count"]=len(set(links))
                row["association_count_basis"]="unique_clump_ids"
            else:
                reported=[int(x["association_count"]) for x in group if str(x.get("association_count","")).isdigit()]
                if reported:
                    row["association_count"]=max(reported)
                    row["association_count_basis"]="reported_count_without_link_ids"
            object_ids=[]; provenances=[]
            for x in group:
                object_ids.extend(x.get("object_ids",[]))
                if x.get("object_id") is not None: object_ids.append(x["object_id"])
                pv=x.get("input_provenance")
                if isinstance(pv,list): provenances.extend(pv)
                elif pv is not None: provenances.append(pv)
            if object_ids: row["object_ids"]=list(dict.fromkeys(object_ids))
            if provenances: row["input_provenance"]=list(dict.fromkeys(provenances))
            row["input_occurrence_count"]=len(group); clean.append(row)
        else:
            conflicts.append({"survey":key[0],"source_id":key[1],"status":"photometry_conflict_quarantined","rows":group})
    # A single WISE detection cannot be silently copied into independent records.
    def refs(row):
        result=[]
        sm=row.get("source_ids")
        if isinstance(sm,dict): result.extend((str(k),str(v)) for k,v in sm.items() if v is not None)
        elif isinstance(sm,list): result.extend((str(x.get("survey")),str(x.get("source_id"))) for x in sm if x.get("survey") and x.get("source_id") is not None)
        if row.get("native_survey") and row.get("source_id") is not None:
            result.append((str(row["native_survey"]),str(row["source_id"])))
        return set(result)
    shared=defaultdict(list)
    for i,row in enumerate(clean):
        for survey,sid in refs(row):
            shared[(survey,sid)].append(i)
    bad_indices=set()
    for (survey,sid),indices in shared.items():
        if len(indices)>1:
            bad_indices.update(indices)
            conflicts.append({"survey":survey,"source_id":sid,"status":"shared_source_identity_quarantined",
                              "rows":[clean[i] for i in indices]})
    clean=[row for i,row in enumerate(clean) if i not in bad_indices]
    return clean,conflicts


def read_records(path: Path):
    if path.suffix.lower()==".jsonl":
        with path.open() as f:
            for line in f:
                if line.strip(): yield json.loads(line)
    elif path.suffix.lower()==".csv":
        for row in csv.DictReader(path.open()):
            yield json.loads(row["record_json"])
    else: raise ValueError("Input must be JSONL or CSV with a record_json column")


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path); p.add_argument("output",type=Path)
    p.add_argument("--conflicts",type=Path,help="Conflict output path; defaults to OUTPUT.with_suffix('.conflicts.jsonl')")
    a=p.parse_args(argv)
    recs,conflicts=reconcile(read_records(a.input))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("w") as f:
        for x in recs: f.write(json.dumps(classify(x),allow_nan=False)+"\n")
    conflict_path=a.conflicts or a.output.with_name(a.output.stem+".conflicts.jsonl")
    conflict_path.parent.mkdir(parents=True,exist_ok=True)
    with conflict_path.open("w") as f:
        for x in conflicts: f.write(json.dumps(x,allow_nan=False)+"\n")
    print(json.dumps({"input_records":sum(1 for _ in read_records(a.input)),"unique_records":len(recs),"conflict_groups":len(conflicts),"output":str(a.output),"conflicts":str(conflict_path)},indent=2))

if __name__=="__main__": main()
