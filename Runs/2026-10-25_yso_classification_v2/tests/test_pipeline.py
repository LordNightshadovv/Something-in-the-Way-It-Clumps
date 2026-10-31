import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import pandas as pd
from run_pipeline import combine,clump_stats,glimpse_record,wise_record
class PipelineTests(unittest.TestCase):
    def test_reconciliation_scenarios(self):
        self.assertEqual(combine(['Class II','Class I']),'classification_conflict_class')
        self.assertEqual(combine(['Class II','Class I'],True),'Class II')
        self.assertEqual(combine(['eligible_non_excess','Class I']),'discordant_selection')
        self.assertEqual(combine(['unclassified','Class I']),'Class I')
        self.assertEqual(combine(['Class II','AGB_CBe']),'classification_conflict_yso_vs_contaminant')
    def test_aggregation_null_tie_overlap_and_eligibility(self):
        e=pd.DataFrame({'entity_id':['a','b','c'],'label':['Class I','Class II','Class I'],'count_eligible':[True,True,False]})
        links=pd.DataFrame({'entity_id':['a','b','c','a'],'clump_id':['x','x','x','y']})
        d=clump_stats(e,links,pd.Index(['x','y','z'],name='clump_id')).set_index('clump_id')
        self.assertEqual(d.loc['x','mean_class'],1.5);self.assertEqual(d.loc['x','binary_class'],0)
        self.assertEqual(d.loc['x','N_YSO'],2);self.assertEqual(d.loc['y','N_YSO'],1)
        self.assertTrue(pd.isna(d.loc['z','mean_class']));self.assertTrue(pd.isna(d.loc['z','binary_class']))
    def test_masks_and_identity(self):
        g,tm,ok=glimpse_record({'mag3_6':10,'d3_6m':.03,'sqf_3_6':262144,'tmass_cntr':1,'tmass_designation':'id'})
        self.assertEqual(g['status']['3.6'],'saturated');self.assertTrue(ok)
        w,tm,ok=wise_record({'ph_qual':'AAUX','w1sat':.1,'n_2mass':2,'tmass_key':1})
        self.assertEqual(w['status']['w1'],'saturated');self.assertEqual(w['status']['w3'],'upper_limit');self.assertFalse(ok)
