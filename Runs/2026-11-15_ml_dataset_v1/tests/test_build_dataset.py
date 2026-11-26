import sys
from pathlib import Path
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_dataset import validate_and_assemble, align_label_frame, build, TARGET_COLUMNS


def fixtures():
    elia=pd.DataFrame({
      'id':[1,2,3], 'designation':['a','b','c'], 'glon':[10.,11.,12.], 'glat':[0.,0.,0.], 'ra':[1.,2.,3.], 'dec':[0.,0.,0.],
      'dist':[None,2.0,None], 'vlsr':[1.,2.,3.], 'r_gal':[8.,8.,8.], 'm_lars':[None,3.,None], 'lam_0_tk':[None,1.,None],
      'mass':[-4.,-5.,0.], 'dmass':[1.,1.,1.], 'temp':[10.,11.,12.], 'dtemp':[1.,1.,1.], 'l_bol':[-20.,-10.,0.],
      't_bol':[20.,21.,22.], 'lratio':[5.,2.,0.], 'surf_dens':[.1,.2,.3], 'diam':[-.5,.6,0.], 'evol_flag':[0,1,2],
      **{c:[1.,0.,None] for c in ['f70','f70_tot','f70_add_tot','f160','f160_add','f250','f350','fsc350','f500','fsc500','f21','f21_tot','f22','f22_tot','f24','f24_tot','f870','f1100']},
      **{c:[.1,.2,None] for c in ['df70','df70_tot','df70_add_tot','df160','df160_add','df250','df350','dfsc350','df500','dfsc500','df21','df21_tot','df22','df22_tot','df24','df24_tot','df870','df1100','dmass','dtemp']},
      'ulim_70':[None,.2,None], 'ulim_160':[None,None,.3], 'fit_type':['tn','tn','th'], 'd_flag':[0,1,1]})
    parent=pd.DataFrame({'elia_id':[1,2,3],'clump_id':[1,2,3],'pmw_rowid':[11,12,13],'match_method':['exact_name','positional_strong','positional_strong']})
    labels={c:pd.DataFrame({'clump_id':[1,2,3],**{col:[None,None,None] for col in TARGET_COLUMNS}}) for c in 'ABCD'}
    return elia,parent,labels


def test_sentinels_and_ratio_convention():
    raw,X,phot,err,upper,qual,clean,morph=validate_and_assemble(*fixtures(),expected_rows=None)
    assert pd.isna(X.loc[0,'mass']) and pd.isna(X.loc[0,'l_bol'])
    assert X.loc[0,'l_bol_over_mass']==5.0  # both negative, no measured distance: same 1 kpc fiducial
    assert pd.isna(X.loc[1,'l_bol_over_mass'])  # negative inputs with measured distance
    assert pd.isna(X.loc[2,'mass']) and pd.isna(X.loc[2,'diam'])
    assert pd.isna(phot.loc[1,'f70'])  # zero flux treated as missing
    assert raw.loc[1,'f70']==0  # original source value remains in raw output


def test_duplicate_parent_join_rejected():
    elia,parent,labels=fixtures()
    parent.loc[2,'clump_id']=2
    with pytest.raises(ValueError,match='unique'):
        validate_and_assemble(elia,parent,labels,expected_rows=None)


def test_missing_elia_join_rejected():
    elia,parent,labels=fixtures()
    parent.loc[2,'elia_id']=9
    parent.loc[2,'clump_id']=9
    with pytest.raises(ValueError,match='missing from Elia'):
        validate_and_assemble(elia,parent,labels,expected_rows=None)


def test_target_leakage_excluded_from_predictors():
    _,X,phot,*_=validate_and_assemble(*fixtures(),expected_rows=None)
    X_eligible=pd.concat([X,phot],axis=1)
    assert not (set(X_eligible.columns)&set(TARGET_COLUMNS))
    assert 'has_detected_yso' not in X_eligible.columns
    assert 'clump_id' not in X_eligible.columns


def test_swapped_parent_key_order_rejected():
    elia,parent,labels=fixtures()
    parent.loc[[0,1],'clump_id']=parent.loc[[1,0],'clump_id'].to_numpy()
    with pytest.raises(ValueError,match='row order'):
        validate_and_assemble(elia,parent,labels,expected_rows=None)


def test_label_rows_align_by_id_after_shuffle():
    elia,parent,labels=fixtures()
    shuffled=labels['A'].iloc[[2,0,1]].reset_index(drop=True)
    aligned=align_label_frame(parent.clump_id.tolist(),shuffled)
    assert aligned.clump_id.tolist()==parent.clump_id.tolist()


def test_nonfinite_ratio_inputs_are_masked():
    elia,parent,labels=fixtures()
    elia.loc[0,'mass']=float('inf')
    elia.loc[0,'l_bol']=float('inf')
    _,X,*_=validate_and_assemble(elia,parent,labels,expected_rows=None)
    assert pd.isna(X.loc[0,'mass'])
    assert pd.isna(X.loc[0,'l_bol'])
    assert pd.isna(X.loc[0,'l_bol_over_mass'])


def test_repeat_build_outputs_are_hash_stable(tmp_path):
    a=build(tmp_path/'a')
    b=build(tmp_path/'b')
    assert a['outputs']==b['outputs']
