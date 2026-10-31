#!/usr/bin/env python3
"""Select a 4-bin blinded sample and render source/ellipse overlays on IR cutouts."""
from pathlib import Path
import json,hashlib,urllib.parse,time
import numpy as np,pandas as pd,requests
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
RUN=Path(__file__).resolve().parents[1]; ROOT=RUN.parents[1]; X=RUN/'crossmatch'; AR=RUN/'archive'; OUT=ROOT/'Reviews/2026-10-23_g3_matching_policy_validation_review'; IMG=OUT/'images'; OUT.mkdir(parents=True,exist_ok=True);IMG.mkdir(exist_ok=True)
# Reproduce the complete eligible G-W positional candidate population at the unchanged 2 arcsec radius.
gw=pd.read_parquet(X/'pairwise_match_candidates/glimpse__allwise.parquet');gw['_candidate_record_1based']=np.arange(1,len(gw)+1);gw=gw[gw.separation_arcsec<=2.0].copy();l=gw.left_source_id.astype(str);r=gw.right_source_id.astype(str);ld=l.value_counts();rd=r.value_counts();gw['position_gate_pass']=gw.mutual_nearest.fillna(False)&l.map(ld).eq(1)&r.map(rd).eq(1)&~gw.left_candidate_only_outside_ellipse.fillna(False)&~gw.right_candidate_only_outside_ellipse.fillna(False);gw=gw[gw.position_gate_pass].copy()
proxy=pd.read_parquet(AR/'proxy_assessments.parquet');gw=gw.merge(proxy,left_on=['left_source_id','right_source_id'],right_on=['glimpse_id','wise_id'],how='left',suffixes=('','_p'))
def category(z):
 if z.proxy_assessment_status!='assessed_both_bands':return 'blend_unassessed'
 if z.share36>=.8 and z.share45>=.8:return 'clean_ge_0p80_both'
 if z.share36<.5 or z.share45<.5:return 'fail_lt_0p50_either'
 return 'intermediate_0p50_to_0p80'
gw['sample_stratum']=gw.apply(category,axis=1)
# Sampling target: 24 independent nominated pairs per proxy stratum (96 total).
# At p=.5, Wilson/normal worst-case 95% half-width is about 20 percentage points per stratum.
SEED=20261023; N=24; rng=np.random.default_rng(SEED); chosen=[]
for cat,part in gw.groupby('sample_stratum',sort=True):
 if len(part)<N:raise RuntimeError(f'{cat} has only {len(part)} rows; cannot meet sample plan')
 ix=rng.choice(part.index.to_numpy(),size=N,replace=False);chosen.append(gw.loc[ix].copy())
sample=pd.concat(chosen,ignore_index=True).sample(frac=1,random_state=SEED).reset_index(drop=True);sample['case_id']=[f'R{i:03d}' for i in range(1,len(sample)+1)]
# Stable source catalogs and all source-clump links; pick the most central retained clump link for each G detection.
def load(name):return pd.read_parquet(X/f'unique_survey_detections/{name}.parquet').reset_index(drop=True)
G=load('glimpse').rename(columns={'designation':'glimpse_id'});W=load('allwise').rename(columns={'designation':'wise_id'});U=load('ukidss').rename(columns={'sourceID':'ukidss_id'})
for d,key in [(G,'glimpse_id'),(W,'wise_id'),(U,'ukidss_id')]:d[key]=d[key].astype(str);d['_record_1based']=np.arange(1,len(d)+1)
Gidx=G.set_index('glimpse_id');Widx=W.set_index('wise_id');Uidx=U.set_index('ukidss_id')
assoc=pd.read_parquet(X/'source_clump_associations.parquet');assoc=assoc[assoc.survey.eq('GLIMPSE I')].copy();assoc.designation=assoc.designation.astype(str);assoc.ellipse_q=pd.to_numeric(assoc.ellipse_q,errors='coerce');assoc=assoc.sort_values(['designation','ellipse_q','clump_id'],kind='stable').drop_duplicates('designation')
parent_path=ROOT/'Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv';parent=pd.read_csv(parent_path);parent['clump_id']=parent.clump_id.astype(str);parent=parent.set_index('clump_id',drop=False)
# Candidate/neighbor source lookup tables for exact nearby positions.
gcat=pd.read_parquet(X/'pairwise_match_candidates/glimpse__allwise.parquet')
ucand=pd.read_parquet(X/'pairwise_match_candidates/glimpse__ukidss.parquet')
allwise_links=pd.read_parquet(AR/'allwise_glimpse_archive_neighbors.parquet');allwise_links['wise_id']=allwise_links.wise_id.astype(str)
manifest=[];keyrows=[];base='https://alasky.cds.unistra.fr/hips-image-services/hips2fits'
surveys={'IRAC36':'https://irsa.ipac.caltech.edu/data/hips/CDS/SPITZER/IRAC1','IRAC45':'https://irsa.ipac.caltech.edu/data/hips/CDS/SPITZER/IRAC2','WISE_W1':'https://alasky.cds.unistra.fr/AllWISE/W1'}
# Fetch missing cutouts concurrently with a bounded worker pool; reuse all prior successful downloads.
from concurrent.futures import ThreadPoolExecutor,as_completed
def _fetch(job):
 cid,sname,url,ra,dec=job;path=IMG/f'{cid}_{sname}.fits';query={'hips':url,'ra':ra,'dec':dec,'fov':0.06,'width':360,'height':360,'projection':'TAN','coordsys':'icrs','format':'fits'};full=base+'?'+urllib.parse.urlencode(query)
 if path.exists():return (cid,sname,path,full,None)
 try:
  rr=requests.get(full,timeout=90);rr.raise_for_status();path.write_bytes(rr.content);return (cid,sname,path,full,None)
 except Exception as e:return (cid,sname,path,full,str(e))
_jobs=[]
for _,rr in sample.iterrows():
 gr0=Gidx.loc[str(rr.left_source_id)];wr0=Widx.loc[str(rr.right_source_id)];ra0=float((float(gr0.ra)+float(wr0.ra))/2);dec0=float((float(gr0.dec)+float(wr0.dec))/2)
 for sn,uu in surveys.items():_jobs.append((rr.case_id,sn,uu,ra0,dec0))
_fetch_result={};
with ThreadPoolExecutor(max_workers=8) as pool:
 futs=[pool.submit(_fetch,j) for j in _jobs]
 for fu in as_completed(futs):
  cid,sn,path,full,err=fu.result();_fetch_result[(cid,sn)]=(path,full,err)
print(f'HiPS cutouts fetched/reused: {sum(e is None for _,_,e in _fetch_result.values())}/{len(_fetch_result)}',flush=True)
def getrow(idx,sid):
 try:return idx.loc[str(sid)]
 except KeyError:return None
def data_valid(flux,err,flag):
 try:return np.isfinite(float(flux)) and float(flux)>0 and np.isfinite(float(err)) and float(err)>=0 and (not np.isfinite(float(flag)) or int(float(flag))&((1<<18)|(1<<19))==0)
 except:return False
for case,row in sample.iterrows():
 cid=row.case_id;gid=str(row.left_source_id);wid=str(row.right_source_id);gr=getrow(Gidx,gid);wr=getrow(Widx,wid)
 if gr is None or wr is None:raise RuntimeError('missing primary unique detection')
 assocrow=assoc[assoc.designation.eq(gid)].iloc[0] if gid in set(assoc.designation) else None
 if assocrow is None:raise RuntimeError(f'no source-clump link for {gid}')
 cl=str(assocrow.clump_id);p=parent.loc[cl]
 # Most central nearby U candidate within G-U 1 arcsec, retaining its actual ID and exact candidate row.
 q=ucand[ucand.left_source_id.astype(str).eq(gid)&(ucand.separation_arcsec<=1.0)].sort_values('separation_arcsec')
 urec=None
 if len(q):
  ur=Uidx.loc[str(q.iloc[0].right_source_id)]; urec={'ukidss_id':str(q.iloc[0].right_source_id),'ra':float(ur.RA),'dec':float(ur.Dec),'separation_arcsec':float(q.iloc[0].separation_arcsec),'unique_detection_record_1based':int(ur._record_1based),'candidate_edge_record_1based':int(q.index[0]+1),'candidate_columns':['left_source_id','right_source_id','separation_arcsec','left_candidate_count','right_candidate_count','left_rank','right_rank','mutual_nearest']}
 vra=float(gr.ra);vdec=float(gr.dec);wra=float(wr.ra);wdec=float(wr.dec)
 rows=[]
 for sname,url in surveys.items():
  path,full,fetch_error=_fetch_result[(cid,sname)]
  if fetch_error or not path.exists():manifest.append({'case_id':cid,'survey':sname,'path':str(path),'url':full,'status':'image_unavailable','error':fetch_error or 'missing after fetch'});continue
  try:
   with fits.open(path) as hd:
    arr=np.asarray(hd[0].data).squeeze();header=hd[0].header.copy();wcs=WCS(header).celestial
   if arr.ndim!=2 or not np.isfinite(arr).any():raise RuntimeError('not a finite 2D image')
   sha=hashlib.sha256(path.read_bytes()).hexdigest();manifest.append({'case_id':cid,'survey':sname,'path':str(path),'url':full,'sha256':sha,'shape':list(arr.shape),'finite_fraction':float(np.isfinite(arr).mean())})
   fig,ax=plt.subplots(figsize=(5.2,5.2));v=arr[np.isfinite(arr)];lo,hi=np.quantile(v,[.02,.995]);ax.imshow(arr,origin='lower',cmap='gray_r',vmin=lo,vmax=hi)
   ax.set_title(f'{cid} · {sname} · resampled HiPS cutout',fontsize=9);ax.set_xticks([]);ax.set_yticks([])
   # Draw the G3 parent ellipse using retained A/B order and PA; overlay exact sky coordinates.
   a=float(p.FWHMA)/2;b=float(p.FWHMB)/2;pa=np.deg2rad(float(p.PA));t=np.linspace(0,2*np.pi,181);east=a*np.cos(t)*np.cos(pa)-b*np.sin(t)*np.sin(pa);north=a*np.cos(t)*np.sin(pa)+b*np.sin(t)*np.cos(pa);era=float(p.pmw_ra)+east/(3600*np.cos(np.deg2rad(float(p.pmw_dec))));edec=float(p.pmw_dec)+north/3600;ex,ey=wcs.world_to_pixel_values(era,edec);ax.plot(ex,ey,color='lime',lw=1.2,label='G3 ellipse')
   def pt(ra,dec,color,marker,label,abbr,offset):
    x,y=wcs.world_to_pixel_values(ra,dec);ax.scatter([x],[y],s=45,c=color,marker=marker,edgecolor='black',linewidth=.4,label=label,zorder=4); ax.annotate(abbr,(x,y),xytext=offset,textcoords='offset points',fontsize=8,color=color,fontweight='bold',bbox={'facecolor':'black','alpha':.65,'edgecolor':'none','pad':1})
   # IRAC mosaics show independent image context; exact AllWISE/GLIMPSE/UKIDSS Catalog positions are overlaid.
   pt(vra,vdec,'magenta','o','GLIMPSE Catalog anchor','G',(-12,12));pt(wra,wdec,'cyan','x','AllWISE position','W',(8,12))
   if urec:pt(urec['ra'],urec['dec'],'yellow','+','nearest UKIDSS candidate','U',(0,-16))
   ax.legend(fontsize=6,loc='upper right');fig.tight_layout();fig.savefig(IMG/f'{cid}_{sname}.png',dpi=120);plt.close(fig)
  except Exception as e:
   manifest.append({'case_id':cid,'survey':sname,'path':str(path),'url':full,'status':'image_unavailable','error':str(e)[:400]})
 # Hidden proxy status assignment. Page records and visible case IDs never disclose it.
 keyrows.append({'case_id':cid,'glimpse_id':gid,'wise_id':wid,'proxy_bin':row.sample_stratum,'share36':row.get('share36',np.nan),'share45':row.get('share45',np.nan)})
 # Raw catalogue positions, row references, flux flags and proxy-blind review fields.
 gneigh=allwise_links[allwise_links.wise_id.eq(wid)].copy();gnear=gneigh[gneigh.dist_x<=5].drop_duplicates('designation')
 image_records=[]
 for z in manifest:
  if z['case_id']==cid and z.get('survey') in surveys:image_records.append(z)
 caseout={'case_id':cid,'source_clump_id':cl,'ellipse':{'parent_csv':str(parent_path),'parent_csv_data_row_1based':int(parent.index.get_loc(cl)+2),'clump_id':cl,'center_ra_deg':float(p.pmw_ra),'center_dec_deg':float(p.pmw_dec),'FWHMA_arcsec':float(p.FWHMA),'FWHMB_arcsec':float(p.FWHMB),'PA_deg':float(p.PA)},'sources':{'GLIMPSE':{'source_id':gid,'ra_deg':vra,'dec_deg':vdec,'filtered_unique_catalog_file':str(X/'unique_survey_detections/glimpse.parquet'),'filtered_unique_record_1based':int(gr._record_1based),'photometry':{k:gr.get(k) for k in ['f3_6','df3_6','sqf_3_6','mag3_6','f4_5','df4_5','sqf_4_5','mag4_5']}},'AllWISE':{'source_id':wid,'ra_deg':wra,'dec_deg':wdec,'filtered_unique_catalog_file':str(X/'unique_survey_detections/allwise.parquet'),'filtered_unique_record_1based':int(wr._record_1based),'photometry':{k:wr.get(k) for k in ['w1mpro','w1sigmpro','w2mpro','w2sigmpro','nb','cc_flags','ext_flg']}},'UKIDSS_nearest_G_candidate':urec},'source_clump_association_file':str(X/'source_clump_associations.parquet'),'source_clump_association_record_1based':int(assocrow.name+1),'G_W_candidate_file':str(X/'pairwise_match_candidates/glimpse__allwise.parquet'),'G_W_candidate_edge_record_1based':int(row._candidate_record_1based),'G_W_candidate_columns':['left_source_id','right_source_id','separation_arcsec','left_candidate_count','right_candidate_count','left_rank','right_rank','mutual_nearest','possible_blend','left_candidate_only_outside_ellipse','right_candidate_only_outside_ellipse'],'GLIMPSE_Archive_neighbors_within_5arcsec_of_WISE':gnear[['designation','ra','dec','dist_x']].to_dict(orient='records'),'images':[{'survey':z['survey'],'path':str(Path(z['path']).relative_to(OUT)),'sha256':z['sha256']} for z in image_records if z.get('finite_fraction') is not None],'human_review':{'same_object_support':'','WISE_neighborhood_confusion':'','catalogue_image_consistency':'','uncertainties_or_artifacts':''}}
 (OUT/f'{cid}.json').write_text(json.dumps(caseout,indent=2,default=str)+'\n')
with open(OUT/'sample_manifest.csv','w') as f:pd.DataFrame(sample.drop(columns=[c for c in sample.columns if c in {'sample_stratum','share36','share45','proxy_assessment_status','proxy_bin_80_50','conservative_min_band_share','anchor_archive_status','anchor_archive_id','catalog_archive_sep_arcsec','anchor_archive_candidates_le_0p5arcsec'} or c.startswith('share_error')],errors='ignore')).to_csv(f,index=False)
pd.DataFrame(keyrows).to_csv(OUT/'proxy_blinding_key.csv',index=False);(OUT/'image_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
# Images in cases are kept in random order; the top-level review page contains no proxy information.
cards=[]
for cid in sample.case_id:
 j=json.loads((OUT/f'{cid}.json').read_text()); imgs={x['survey']:x['path'] for x in j['images']}; src=j['sources']; ell=j['ellipse'];
 def im(s):return f'<figure><img src="{imgs[s]}" alt="{cid} {s}"><figcaption>{s} · G3 ellipse in lime, GLIMPSE anchor magenta, AllWISE position cyan'+(' · nearest UKIDSS candidate yellow' if src['UKIDSS_nearest_G_candidate'] else '')+'</figcaption></figure>' if s in imgs else f'<p>{s}: image unavailable; see image_manifest.json</p>'
 cards.append(f'<article id="{cid}"><h2>{cid} · {ell["clump_id"]}</h2><p>Review the images first. Then inspect the exact source IDs and coordinates below. Do not reveal the proxy key until all judgments are recorded.</p><div class="imgs">{im("IRAC36")}{im("IRAC45")}{im("WISE_W1")}</div><details><summary>Exact catalogue IDs, row references and photometry</summary><pre>{json.dumps(src,indent=2)}</pre><p>Parent ellipse: {ell["parent_csv"]}, data row {ell["parent_csv_data_row_1based"]}; columns pmw_ra, pmw_dec, FWHMA, FWHMB, PA; G3 semi-axes {ell["FWHMA_arcsec"]/2:.3f}″ × {ell["FWHMB_arcsec"]/2:.3f}″, PA {ell["PA_deg"]:.3f}°.</p></details><p>Notes (autosaved locally in this browser): <textarea id="notes_{cid}" rows="3" style="width:100%" placeholder="Record your judgment and uncertainty"></textarea></p></article>')
css='body{font:16px system-ui;max-width:1200px;margin:auto;padding:20px;background:#10141c;color:#e8eef7}article{padding:16px;border:1px solid #445;margin:24px 0;background:#171e29}figure{margin:4px;flex:1;min-width:250px}figure img{width:100%;background:#222}figcaption{font-size:12px}.imgs{display:flex;flex-wrap:wrap;gap:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere}textarea{background:#10141c;color:white}'
(OUT/'index.html').write_text('<!doctype html><html><meta charset="utf-8"><title>Blinded IR image review</title><style>'+css+'</style><h1>Blinded infrared matching image checks · G3 v2 validation run</h1><p>96 nominated G–WISE pairs, stratified 24 per hidden proxy category. At p=.5, each stratum has a worst-case approximate 95% margin of ±20 percentage points under an independent-binomial assumption; spatial clustering may make the effective uncertainty larger. This is a bounded visual diagnostic, not a representative error-rate estimate. Judge each image pair and record uncertainties before reading proxy_blinding_key.csv.</p><p>Image cutouts are resampled survey HiPS maps (Spitzer IRAC 3.6/4.5 and AllWISE W1), not the source-extraction pixels. Cutouts were generated through <a href="https://alasky.cds.unistra.fr/hips-image-services/hips2fits">CDS HiPS2FITS</a> from the <a href="https://irsa.ipac.caltech.edu/data/hips/CDS/SPITZER/IRAC1/">IRAC1</a>, <a href="https://irsa.ipac.caltech.edu/data/hips/CDS/SPITZER/IRAC2/">IRAC2</a>, and <a href="https://alasky.cds.unistra.fr/AllWISE/W1">AllWISE W1</a> HiPS products. The lime ellipse is the parent G3 ellipse; markers show table coordinates. Positions, photometric fields, native IDs and exact 1-based output records are in each case detail panel. Missing images do not imply non-detection.</p>'+''.join(cards)+'<p><button onclick="downloadReviewNotes()">Download my review notes</button></p><script>for(const a of document.querySelectorAll("textarea[id^=notes_]")){try{a.value=localStorage.getItem(a.id)||"";a.addEventListener("input",()=>localStorage.setItem(a.id,a.value))}catch(e){}}function downloadReviewNotes(){const o={};for(const a of document.querySelectorAll("textarea[id^=notes_]"))o[a.id]=a.value;const b=new Blob([JSON.stringify(o,null,2)],{type:"application/json"});const u=URL.createObjectURL(b);const a=document.createElement("a");a.href=u;a.download="g3_blinded_image_review_notes.json";a.click();URL.revokeObjectURL(u)}</script></html>')
print(json.dumps({'population_by_stratum':gw.sample_stratum.value_counts().to_dict(),'selected':len(sample),'images':len(manifest),'image_success':sum('finite_fraction'in z for z in manifest),'output':str(OUT/'index.html')},indent=2))
