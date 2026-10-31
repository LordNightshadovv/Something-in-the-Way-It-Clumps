import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from yso_classifier import derive_phase2,g09_phase2,classify,reconcile
from test_yso_classifier import irac,wise

class V2Tests(unittest.TestCase):
    def test_raw_dereddening_recovers_reddened_loci(self):
        C=1/1.17-1/1.49
        for use_j in [True,False]:
            for e in [0.,1.,3.]:
                x0=.5;h0=1.33*x0+.133 if not use_j else .5
                a0=11.;y0=1.;a=a0+.56*e/.55;k=a+y0+e/1.49;h=k+h0+e
                mags={'h':h,'ks':k}
                if use_j:mags['j']=h+.58*h0+.52+1.73*e
                tm=irac(mags);g=irac({'3.6':a,'4.5':a-x0-C*e})
                d=derive_phase2(tm,g)
                self.assertAlmostEqual(d['E_HK'],e);self.assertAlmostEqual(d['X'],x0)
                self.assertAlmostEqual(d['Y'],y0);self.assertAlmostEqual(d['a0'],a0)
    def test_dwarf_floor_and_negative_extinction_clip(self):
        tm=irac({'h':10.2,'ks':10});g=irac({'3.6':10,'4.5':10})
        p=derive_phase2(tm,g);self.assertEqual(p['dereddening_route'],'HK_IRAC_dwarf');self.assertAlmostEqual(p['E_HK'],0)
        tm=irac({'j':10.1,'h':10.1,'ks':10});self.assertEqual(derive_phase2(tm,g)['E_HK'],0)
    def test_discordant_selection(self):
        r=classify({'identity_status':'accepted','glimpse':irac({'3.6':12,'4.5':12,'5.8':12,'8.0':12}),'wise':wise({'w1':12,'w2':10.5,'w3':8})})
        self.assertEqual(r['final_label'],'discordant_selection');self.assertTrue(r['disagreement'])
    def test_association_columns_do_not_conflict(self):
        a={'native_survey':'G','source_id':'1','clump_id':'a','dist_x':1,'glimpse':{**irac({'3.6':10}),'pang_x':1}}
        b={**a,'clump_id':'b','dist_x':2,'glimpse':{**a['glimpse'],'pang_x':2}}
        clean,conflicts=reconcile([a,b]);self.assertFalse(conflicts);self.assertEqual(set(clean[0]['clump_ids']),{'a','b'})
        b['glimpse']['mag']={'3.6':11};self.assertTrue(reconcile([a,b])[1])
    def test_poor_short_irac_never_enters_p2(self):
        g=irac({'3.6':10,'4.5':9},.25);tm=irac({'h':10,'ks':9})
        self.assertFalse(derive_phase2(tm,g));self.assertIsNone(g09_phase2({},tm,g,True)['label'])
