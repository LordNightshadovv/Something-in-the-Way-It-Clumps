import sys
import math
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from yso_classifier import classify, g09_phase1, g09_phase2, g09_phase3, kl14, reconcile


def irac(mags, error=.01):
    return {"mag":mags,"error":{k:error for k in mags}}


def wise(mags, snr=None, rchi2=None):
    snr=snr or {k:20 for k in mags}; rchi2=rchi2 or {k:1 for k in mags}
    return {"mag":mags,"error":{k:.03 for k in mags},"snr":snr,"rchi2":rchi2}


class ClassifierTests(unittest.TestCase):
    def test_g09_phase1_class_i_and_strict_boundary(self):
        good=irac({"3.6":15,"4.5":13.5,"5.8":12,"8.0":11})
        self.assertEqual(g09_phase1(good)["label"],"Class I")
        b=12.5
        at_boundary=irac({"3.6":math.nextafter(b+.7,-math.inf),"4.5":b,"5.8":11.5,"8.0":9.5})
        self.assertLess(g09_phase1(at_boundary)["measurements"]["c36_45"],.7)
        self.assertNotEqual(g09_phase1(at_boundary)["label"],"Class I")

    def test_g09_sfg_agn_shock_pah_and_class_ii_cut_fixtures(self):
        self.assertEqual(g09_phase1(irac({"3.6":13,"4.5":12.8,"5.8":12.5,"8.0":10.5}))["label"],"SFG")
        self.assertEqual(g09_phase1(irac({"3.6":16.6,"4.5":16,"5.8":15.6,"8.0":15}))["label"],"AGN")
        self.assertEqual(g09_phase1(irac({"3.6":13,"4.5":11.6,"5.8":11.3,"8.0":11}))["label"],"shock")
        self.assertEqual(g09_phase1(irac({"3.6":11.4,"4.5":11.2,"5.8":10.2,"8.0":9.7}))["label"],"PAH_aperture")
        # Parent's independently hand-calculated vector: a=12,b=11.6,c=11.2,d=10.5; sigma=.03.
        ii=irac({"3.6":12,"4.5":11.6,"5.8":11.2,"8.0":10.5},.03)
        self.assertEqual(g09_phase1(ii)["label"],"Class II")
        self.assertAlmostEqual(g09_phase1(ii)["measurements"]["c36_58"],.8)
        self.assertEqual(g09_phase1(irac({"3.6":14.3,"4.5":12.5,"5.8":11.5,"8.0":9.5}))["label"],"Class I")

    def test_g09_requires_complete_quality_and_detections(self):
        g=irac({"3.6":15,"4.5":13.5,"5.8":12,"8.0":11},.01)
        g["error"]["8.0"]=.2
        self.assertEqual(g09_phase1(g)["eligibility"],"ineligible_missing_or_invalid_irac_or_error_ge_0.2")
        g["error"]["8.0"]=.01; g["upper_limits"]={"8.0":True}
        self.assertIn("ineligible",g09_phase1(g)["eligibility"])

    def test_kl14_wise_class_i_and_quality_recovery(self):
        w=wise({"w1":11,"w2":9.8,"w3":6.8,"w4":4})
        self.assertEqual(kl14(w,{})["label"],"Class I")
        w["rchi2"]["w3"]=2
        result=kl14(w,{})
        self.assertIsNone(result["label"])
        self.assertFalse(result["quality"]["w3"])

    def test_kl14_w4_recovery_from_agn(self):
        w=wise({"w1":14,"w2":12,"w3":9.8,"w4":4.9})
        result=kl14(w,{})
        self.assertEqual(result["label"],"Class I")
        self.assertIn("W4 recovery",result["trace"][0])
        w["rchi2"]["w4"]=3
        self.assertEqual(kl14(w,{})["label"],"AGN")

    def test_2mass_fallback_needs_explicit_identity(self):
        w=wise({"w1":10,"w2":9.4,"w3":8,"w4":6},snr={"w1":20,"w2":20,"w3":3,"w4":20})
        tm={"mag":{"h":13,"ks":11.8},"error":{"h":.03,"ks":.03}}
        self.assertEqual(kl14(w,tm,identity_ok=True)["label"],"Class II")
        self.assertIsNone(kl14(w,tm,identity_ok=False)["label"])
        tm["error"]["h"]=-.01
        self.assertIsNone(kl14(w,tm,identity_ok=True)["label"])

    def test_w4_transition_disk_only_unclassified(self):
        w=wise({"w1":11.9,"w2":11.5,"w3":11.0,"w4":8.8})
        self.assertEqual(kl14(w,{})["label"],"Class II TD")

    def test_g09_phase3_transition_recovery_sfg_and_unchecked(self):
        m={"mag":{"24":8},"error":{"24":.05}}
        g=irac({"3.6":13.5,"4.5":12.5,"5.8":10.5,"8.0":10},.05)
        self.assertEqual(g09_phase3(g,m,None,prior_eligible=True)["label"],"Class II TD")
        self.assertEqual(g09_phase3(g,m,"SFG",prior_eligible=True)["label"],"SFG")
        missing=irac({"3.6":12,"4.5":None,"5.8":None,"8.0":None},.05)
        result=g09_phase3(missing,m,"Class I")
        self.assertEqual(result.get("check_status"),"unchecked_no_IRAC_color")
        self.assertEqual(result["label"],"Class I")

    def test_g09_phase3_final_protostar_check_follows_new_embedded_selection(self):
        # An embedded selection is provisional: the paper's final MIPS SED check
        # can move it to Class II when [5.8]-[24] is not red enough.
        g=irac({"3.6":None,"4.5":9,"5.8":8,"8.0":10},.01)
        result=g09_phase3(g,{"mag":{"24":5},"error":{"24":.01}},None)
        self.assertEqual(result["selection_label"],"Class I*")
        self.assertEqual(result["label"],"Class II")
        self.assertEqual(result["final_check"],"reclassified_as_Class_II")

    def test_g09_published_catalog_examples(self):
        # Gutermuth et al. (2009), Appendix tables; published outcomes are internal consistency checks.
        cases=[
            ([11.89,11.36,10.94,10.47],None,"Class II","Class II","S171 Table 4 index 18, p.104"),
            ([7.40,5.91,4.67,3.83],.96,"Class I","Class II","S171 Table 4 index 25, p.104"),
            ([9.54,8.67,7.86,6.74],2.33,"Class I","Class I","AFGL 490 Table 5 index 10, p.106"),
        ]
        for mags,m24,p1expected,finalexpected,ref in cases:
            g=irac(dict(zip(("3.6","4.5","5.8","8.0"),mags)),.01)
            p1=g09_phase1(g)
            self.assertEqual(p1["label"],p1expected,ref)
            final=p1["label"]
            if m24 is not None:
                p3=g09_phase3(g,{"mag":{"24":m24},"error":{"24":.01}},p1["label"])
                final=p3["label"]
            self.assertEqual(final,finalexpected,ref)

        # Known mismatch to preserve visibly: published I* vs literal v1 G09 cuts.
        g=irac({"3.6":13.53,"4.5":12.94,"5.8":12.82,"8.0":12.31})
        g["error"]={"3.6":.02,"4.5":.01,"5.8":.05,"8.0":.11}
        p1=g09_phase1(g)
        p3=g09_phase3(g,{"mag":{"24":5.66},"error":{"24":.03}},p1["label"],prior_eligible=True)
        self.assertIsNone(p1["label"])
        self.assertEqual(p3["label"],"Class II TD")

    def test_final_agb_veto(self):
        w=wise({"w1":6,"w2":5.4,"w3":2.4,"w4":0})
        self.assertEqual(kl14(w,{})["label"],"AGB_CBe")
        self.assertTrue(any("final AGB" in t for t in kl14(w,{})["trace"]))

    def test_phase2_requires_precomputed_provenance_and_enforces_limits(self):
        g=irac({"3.6":12,"4.5":11},.05)
        tm={"mag":{"h":12,"ks":11},"error":{"h":.05,"ks":.05}}
        p={"system":"2MASS+IRAC","provenance":"extinction map v2","X":.5,"Y":2.5,"a0":12}
        self.assertEqual(g09_phase2(p,tm,g,identity_ok=True)["label"],"Class I")
        p.pop("provenance")
        self.assertEqual(g09_phase2(p,tm,g,identity_ok=True)["eligibility"],"precomputed_dereddening_provenance_required")

    def test_phase2_identity_and_measured_error_gate(self):
        g=irac({"3.6":12,"4.5":11},.05)
        tm={"mag":{"h":12,"ks":11},"error":{"h":.05,"ks":.05}}
        p={"system":"2MASS+IRAC","provenance":"source extinction solution","X":.5,"Y":1.5,"a0":12}
        self.assertEqual(g09_phase2(p,tm,g)["eligibility"],"deferred_2mass_irac_identity")
        g["error"]["3.6"]=-.01
        self.assertEqual(g09_phase2(p,tm,g,identity_ok=True)["eligibility"],"missing_or_invalid_2mass_or_irac_quality")

    def test_ambiguous_identity_keeps_native_branches_blocks_mixed(self):
        g=irac({"3.6":15,"4.5":13.5,"5.8":12,"8.0":11})
        w=wise({"w1":10,"w2":9.4,"w3":8,"w4":6},snr={"w1":20,"w2":20,"w3":3,"w4":20})
        tm={"mag":{"h":13,"ks":11.8},"error":{"h":.03,"ks":.03}}
        out=classify({"object_id":"x","identity_status":"ambiguous","glimpse":g,"wise":w,"twomass":tm})
        self.assertEqual(out["branches"]["g09_phase1"]["label"],"Class I")
        self.assertIsNone(out["branches"]["kl14"]["label"])
        self.assertTrue(out["quarantined"])
        self.assertEqual(out["final_label"],"merged_label_withheld_identity")

    def test_cross_branch_classification_conflicts_are_explicit(self):
        g=irac({"3.6":15,"4.5":13.5,"5.8":12,"8.0":11})
        class_ii_td=wise({"w1":11.9,"w2":11.5,"w3":11,"w4":8.8})
        out=classify({"identity_status":"accepted","glimpse":g,"wise":class_ii_td})
        self.assertEqual(out["branches"]["g09_phase1"]["label"],"Class I")
        self.assertEqual(out["branches"]["kl14"]["label"],"Class II TD")
        self.assertEqual(out["final_label"],"classification_conflict_class")

        agb=wise({"w1":11,"w2":10.5,"w3":9.2,"w4":7.5})
        out=classify({"identity_status":"accepted","glimpse":g,"wise":agb})
        self.assertEqual(out["branches"]["kl14"]["label"],"AGB_CBe")
        self.assertEqual(out["final_label"],"classification_conflict_yso_vs_contaminant")

    def test_repeated_identity_deduplicates_or_quarantines_photometry_conflict(self):
        a={"native_survey":"GLIMPSE","source_id":"id1","clump_id":"c1","mag":3}
        b={"native_survey":"GLIMPSE","source_id":"id1","clump_id":"c2","mag":3}
        good,bad=reconcile([a,b])
        self.assertEqual(len(good),1); self.assertFalse(bad); self.assertEqual(good[0]["duplicate_identity_count"],2)
        b["mag"]=4
        good,bad=reconcile([a,b])
        self.assertFalse(good); self.assertEqual(bad[0]["status"],"photometry_conflict_quarantined")

    def test_duplicate_identity_ignores_row_id_and_unions_audit_metadata(self):
        a={"object_id":"row-1","native_survey":"GLIMPSE","source_id":"same","clump_id":"c1","association_count":1,"input_provenance":"bulk-A","mag":3}
        b={"object_id":"row-2","native_survey":"GLIMPSE","source_id":"same","clump_id":"c1","association_count":1,"input_provenance":"bulk-B","mag":3}
        good,bad=reconcile([a,b])
        self.assertFalse(bad); self.assertEqual(len(good),1)
        self.assertEqual(good[0]["object_ids"],["row-1","row-2"])
        self.assertEqual(good[0]["input_provenance"],["bulk-A","bulk-B"])
        self.assertEqual(good[0]["association_count"],1)
        self.assertEqual(good[0]["association_count_basis"],"unique_clump_ids")

    def test_duplicate_clump_links_preserved_and_shared_wise_quarantined(self):
        a={"native_survey":"GLIMPSE I","source_id":"g1","source_ids":{"GLIMPSE I":"g1","AllWISE":"w1"},"clump_id":"c1","flux":3}
        b={**a,"clump_id":"c2"}
        c={"native_survey":"GLIMPSE I","source_id":"g2","source_ids":{"GLIMPSE I":"g2","AllWISE":"w1"},"clump_id":"c3","flux":4}
        good,bad=reconcile([a,b,c])
        self.assertEqual(len(good),0)
        self.assertEqual(bad[0]["status"],"shared_source_identity_quarantined")
        good,bad=reconcile([a,b])
        self.assertEqual(good[0]["clump_ids"],["c1","c2"])
        self.assertFalse(bad)

    def test_missing_and_invalid_values_remain_unclassified(self):
        out=classify({"object_id":"missing","identity_status":"native_only","glimpse":{"mag":{"3.6":"NaN"},"error":{}},"wise":{"mag":{"w1":1},"error":{}}})
        self.assertEqual(out["final_label"],"unclassified")
        self.assertIsNone(out["branches"]["g09_phase1"]["label"])
        marked_missing=irac({"3.6":12,"4.5":11.6,"5.8":11.2,"8.0":10.5},.03)
        marked_missing["status"]={"8.0":"missing"}
        self.assertEqual(g09_phase1(marked_missing)["eligibility"],"ineligible_missing_or_invalid_irac_or_error_ge_0.2")


if __name__=="__main__": unittest.main()
