"""Select map-check cases before inspecting map orientations; no pipeline edits."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parents[1]
cat = ROOT / 'Maps & Catalog/Catalogs/HI-GAL CSC (Molinari 2016)/J_A+A_591_A149_higalpmw.fits'
f = fits.getdata(cat, 1)
cols = ['rowid','Name','GLON','GLAT','RAJ2000','DEJ2000','Image','Xpos','Ypos',
        'FWHMA','FWHMB','PA','e_PA','SNR','Ncomp','Constr','fitst','Fpeak']
d = pd.DataFrame({k: np.asarray(f[k]).astype(f[k].dtype.newbyteorder('=')) for k in cols})
a,b = np.radians(d.RAJ2000),np.radians(d.DEJ2000)
v = np.c_[np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)]
d['nearest_arcsec'] = 2*np.arcsin(cKDTree(v).query(v,k=2)[0][:,1]/2)*180/np.pi*3600
d['ratio'] = d[['FWHMA','FWHMB']].max(axis=1)/d[['FWHMA','FWHMB']].min(axis=1)
s = d[(d.FWHMA>0)&(d.FWHMB>0)&(d.ratio>=1.5)&(d.SNR>=20)&(d.fitst==1)&
      (d.Constr==0)&(d.Ncomp==1)&(d.nearest_arcsec>90)&d.GLON.between(10,60)&(d.GLAT.abs()<1)].copy()
s['axis_case'] = np.where(s.FWHMA<s.FWHMB,'A<B','A>=B')
s['longitude_bin'] = pd.cut(s.GLON,[10,25,40,60]).astype(str)
selected = s.sort_values(['SNR','rowid'],ascending=[False,True]).groupby(
    ['longitude_bin','axis_case'],observed=True).head(3).sort_values(
    ['longitude_bin','axis_case','SNR'],ascending=[True,True,False])
p = pd.read_csv(ROOT / 'Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv')
selected = selected.merge(p[['pmw_rowid','clump_id','match_method']],left_on='rowid',right_on='pmw_rowid',how='left')
selected.to_csv(BASE/'outputs/selected_sources.csv',index=False)
print(selected[['Name','axis_case','clump_id']].to_string(index=False))
