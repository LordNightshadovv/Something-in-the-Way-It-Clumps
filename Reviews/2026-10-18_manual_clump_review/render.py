from pathlib import Path
import json,html,hashlib
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.ndimage import map_coordinates
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent
manifest=json.loads((O/'image_manifest.json').read_text())
cases=[json.loads(f.read_text()) for f in sorted((O/'cases').glob('*.json'))]
def esc(x):return html.escape('blank / not supplied' if x is None else str(x))
def letter(n):
 s=''
 while n:n,r=divmod(n-1,26);s=chr(65+r)+s
 return s
def background(case,band):
 f=O/'maps'/f"{case['case']}_{band}.fits";d,h=fits.getdata(f,header=True);w=WCS(h)
 p=case['parent'];c=SkyCoord(p['pmw_ra']*u.deg,p['pmw_dec']*u.deg).galactic
 x=np.linspace(-85,85,600);xx,yy=np.meshgrid(x,x)
 sky=c.spherical_offsets_by(-xx*u.arcsec,yy*u.arcsec)
 px,py=w.world_to_pixel(sky)
 z=map_coordinates(d.astype(float),[py,px],order=1,mode='constant',cval=np.nan)
 good=z[np.isfinite(z)];assert len(good)>100
 lo,hi=np.percentile(good,[5,99.5]);im=np.arcsinh(np.maximum((z-lo)/(hi-lo),0)*8)/np.arcsinh(8)
 plt.imsave(O/'cases'/f"{case['case']}_{band}.png",np.flipud(im),cmap='gray',vmin=0,vmax=1)
 return im
def ellipse(p,center,kind):
 a,b=p['FWHMA']/2,p['FWHMB']/2;t=np.linspace(0,2*np.pi,361);P=np.deg2rad(p['PA'])
 c=SkyCoord(p['pmw_ra']*u.deg,p['pmw_dec']*u.deg)
 if kind=='G3':
  west=a*np.cos(t)*np.cos(P)-b*np.sin(t)*np.sin(P);north=a*np.cos(t)*np.sin(P)+b*np.sin(t)*np.cos(P)
  points=c.galactic.spherical_offsets_by(-west*u.arcsec,north*u.arcsec)
 else:
  east=a*np.cos(t)*np.sin(P)+b*np.sin(t)*np.cos(P);north=a*np.cos(t)*np.cos(P)-b*np.sin(t)*np.sin(P)
  points=c.spherical_offsets_by(east*u.arcsec,north*u.arcsec).galactic
 e,n=center.galactic.spherical_offsets_to(points)
 return -e.arcsec,n.arcsec
def svg(case,band):
 p=case['parent'];c=SkyCoord(p['pmw_ra']*u.deg,p['pmw_dec']*u.deg)
 def xy(x,y):return (float(x)+85)/170*700,(85-float(y))/170*700
 def path(x,y):return ' '.join(f'{a:.3f},{b:.3f}' for a,b in [xy(i,j) for i,j in zip(x,y)])
 v=[f'<svg viewBox="0 0 700 700" role="img" aria-label="{band} image, catalog ellipses and clickable source positions"><image href="{case["case"]}_{band}.png" width="700" height="700"/>']
 for n in case['neighbors']:
  x,y=ellipse(n,c,'G3');v.append(f'<polyline class="neighbor" points="{path(x,y)}"/>')
 for k in ['E0','G3']:
  x,y=ellipse(p,c,k);v.append(f'<polyline class="ellipse {k}" points="{path(x,y)}"/>')
 for s in case['sources']:
  x,y=xy(s['west'],s['north']);size=4 if s['survey']!='ukidss' else 2.5
  v.append(f'<circle class="source {s["survey"]}" cx="{x:.3f}" cy="{y:.3f}" r="{size}" data-label="{s["label"]}" onclick="inspectSource(\'{s["label"]}\')"><title>{s["label"]}: {esc(s["source_id"])}</title></circle>')
  if s['label'] in case['focus']:v.append(f'<text class="focuslabel {s["survey"]}" x="{x+5:.2f}" y="{y-5:.2f}">{s["label"]}</text>')
 # Distinct center markers: PMW center, Elia band-merged center, encoded 350 query center.
 for ra,dec,color,label in [(p['pmw_ra'],p['pmw_dec'],'white','PMW'),(p['elia_ra'],p['elia_dec'],'#ef9bff','Elia'),(p['query_ra_j2000_deg'],p['query_dec_j2000_deg'],'#ffff66','350 query')]:
  if ra is None or dec is None:continue
  e,n=c.galactic.spherical_offsets_to(SkyCoord(ra*u.deg,dec*u.deg).galactic);x,y=xy(-e.arcsec,n.arcsec)
  v.append(f'<path d="M{x-5},{y}h10 M{x},{y-5}v10" stroke="{color}" stroke-width="2"><title>{label} center</title></path>')
 v.append('<path d="M45,70V25 M45,70H90" stroke="white" stroke-width="2"/><text x="35" y="20">N Galactic</text><text x="95" y="75">W</text><path d="M40,655h123.529" stroke="white" stroke-width="3"/><text x="40" y="645">30 arcsec</text></svg>')
 return ''.join(v)
questions=[
 'Find FWHMA, FWHMB and PA in the parent CSV and PMW FITS table. Which stored axis is longer? Draw the A direction before drawing the major axis. Compare the solid and dashed ellipses.',
 'Reduce the stored negative PA modulo 180°. Does adding 180° change an ellipse? Trace a labeled source whose membership differs between E0 and G3.',
 'Check the latitude and survey counts. If one catalog has few sources, what additional footprint or sensitivity evidence would you need before claiming a coverage gap?',
 'Hide all source layers and compare the 350 µm emission to the ellipse. Then reveal the detections. Does a source inside the ellipse automatically qualify as a YSO?',
 'Distinguish the three center marks. Which two positions define d1? Compare that separation with the offset of the Elia band-merged center; explain why they need not agree.',
 'Repeat the A/B and PA check without consulting case 1. Choose one boundary source, locate its RA/Dec in the raw data, and calculate its normalized ellipse distance.',
 'For each highlighted boundary source, decide inside/outside before revealing the calculation checks. Identify whether the PA change adds or removes it.',
 'Compare catalog coordinates with the W1 peaks. Separate a geometric membership decision from a cross-survey identity decision. Mark any conclusion the image cannot support.',
 'Hide UKIDSS first to reduce clutter. Inspect an AllWISE detection and nearby GLIMPSE detections. Count alternatives inside 2 arcsec and 5 arcsec; distinguish candidate radius from a blend warning radius.',
 'Hide UKIDSS, then turn it back on. Explain why a nearest neighbor may be unconvincing in this field. Do not assign the same WISE flux independently to several stars.',
 'Compare raw UKIDSS pairings with saved E0 retained rows. Is the absence caused by ellipse exclusion, or were no pairings returned? What evidence would distinguish survey coverage from a non-detection or query failure?',
 'Check that the two 350 µm names match exactly. Does an exact name establish that the image, physical properties and ellipse came from one identical processing release?',
 'Read d1, d2, their ratio and difference. Compare d1 with 5 arcsec and d2 with 5 arcsec. Is satisfying the rule the same as proving the identity? List what remains uncertain.',
 'Compare with case 15. Search for the same survey source ID in both source tables. Distinguish one detection associated with two clumps from two independent detections.',
 'Repeat case 14 from the second parent. Does the same source have the same coordinates but different q? Explain how the output should preserve that relationship.',
 'Check longitude and the product name in the GLIMPSE raw-file header. Does the selected GLIMPSE I product cover this position? Separate a product-selection question from evidence that there are no stars.'
]
css='''body{font:17px/1.55 system-ui,sans-serif;color:#18242c;background:#f7f6f2;margin:0}main{max-width:1450px;margin:auto;padding:30px}h1{font-size:32px;line-height:1.2}h2{margin-top:32px;font-size:23px}a{color:#065b83}nav{display:flex;gap:15px;flex-wrap:wrap}section,.box{background:white;padding:20px;border:1px solid #d8dddf;border-radius:8px;margin:18px 0}.images{display:grid;grid-template-columns:1fr 1fr;gap:15px}.images figure{margin:0}svg{width:100%;background:#222}svg text{fill:white;font:14px sans-serif;paint-order:stroke;stroke:#10151a;stroke-width:3px;stroke-linejoin:round}.ellipse{fill:none;stroke-width:2.5}.G3{stroke:#6bff92}.E0{stroke:#ff9b59;stroke-dasharray:9 5}.neighbor{fill:none;stroke:#cbd6de;stroke-dasharray:3 6;opacity:.7}.source{fill:none;stroke-width:1.3;cursor:pointer}.glimpse{stroke:#44e3ff}.allwise{stroke:#ffda4a}.ukidss{stroke:#ff80e9}.focuslabel{stroke:#10151a;fill:white;font-size:12px}.hide-glimpse .glimpse,.hide-allwise .allwise,.hide-ukidss .ukidss,.hide-E0 .E0,.hide-G3 .G3,.hide-neighbor .neighbor{display:none}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #d7dde0;padding:6px 9px;text-align:left;vertical-align:top}th{background:#edf2f3;position:sticky;top:0}td{overflow-wrap:anywhere}.scroll{max-height:510px;overflow:auto}.mono,code{font-family:ui-monospace,monospace;font-size:13px;overflow-wrap:anywhere}button,select,input{font:inherit;padding:7px}button{cursor:pointer}textarea{width:98%;min-height:140px;font:inherit;padding:10px}.muted{color:#52636d;font-size:14px}.tag{padding:4px 8px;background:#edf2f3;display:inline-block;margin:4px}.selected{background:#fff3b0}.controls label{display:inline-block;margin:8px}summary{cursor:pointer;font-weight:650}.answers{background:#f4f8fa}.numeric{font-variant-numeric:tabular-nums}.warn{border-left:5px solid #b66c18;padding:12px;background:#fff8e9}@media(max-width:850px){.images{grid-template-columns:1fr}main{padding:15px}}@media print{nav,.controls,button{display:none}.scroll{max-height:none}.images{break-inside:avoid}}'''
css += '\n.scroll table{min-width:1050px}.scroll td{white-space:nowrap}.scroll{overscroll-behavior:contain}\n'
(O/'style.css').write_text(css)
js=r'''const C=JSON.parse(document.getElementById('case-data').textContent);const byLabel=Object.fromEntries(C.sources.map((s,i)=>[s.label,{...s,gridrow:i+2}]));
const esc=x=>String(x??'missing').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function renderRows(){let query=document.getElementById('search').value.toLowerCase(),focus=document.getElementById('onlyfocus').checked;document.getElementById('rows').innerHTML=C.sources.map((s,i)=>{if(focus&&!C.focus.includes(s.label))return '';if(query&&!JSON.stringify([s.label,s.source_id,s.survey]).toLowerCase().includes(query))return '';let vals=[s.label,s.survey,s.source_id,s.ra,s.dec,s.west,s.north,s.saved_E0?'yes':'no'];return '<tr id="row-'+s.label+'" onclick="inspectSource(\''+s.label+'\')"><td>'+ (i+2)+'</td>'+vals.map((v,j)=>'<td title="'+String.fromCharCode(65+j)+(i+2)+'">'+esc(v)+'</td>').join('')+'</tr>'}).join('')}
function inspectSource(label){const s=byLabel[label];let raw=s.raw;document.getElementById('inspector').innerHTML='<h3>'+esc(s.label)+' · '+esc(s.source_id)+'</h3><p>Exercise grid: RA <b>D'+s.gridrow+'</b>, Dec <b>E'+s.gridrow+'</b>; Galactic west <b>F'+s.gridrow+'</b>, north <b>G'+s.gridrow+'</b>.</p><p class="mono">Original: '+esc(raw._file)+'<br>Data record '+raw._data_row_1based+(raw._physical_line?' · physical text line '+raw._physical_line:' (1-based; Parquet has no spreadsheet cells)')+'</p><p>'+ (s.saved_E0?'Saved E0 output: <span class="mono">'+esc(s.saved_E0.file)+'</span>, record '+s.saved_E0.row_1based+', column ellipse_q.':'Not present in the saved E0 retained table for this clump; the raw query pairing is preserved here.')+'</p><details><summary>Original raw fields: inspect a value</summary><table>'+Object.entries(raw).filter(([k])=>!k.startsWith('_')).map(([k,v])=>'<tr><th>'+esc(k)+'</th><td>'+esc(v)+'</td></tr>').join('')+'</table></details><details class="answers"><summary>Reveal calculation check for this source</summary><p>E0 q = '+s.q_E0.toPrecision(10)+'; G3 q = '+s.q_G3.toPrecision(10)+'. Boundary rule: q ≤ 1. Saved E0 q = '+(s.saved_E0?s.saved_E0.ellipse_q:'not retained')+'.</p></details>';document.getElementById('inspector').scrollIntoView({behavior:'smooth',block:'start'});document.querySelectorAll('.selected').forEach(e=>e.classList.remove('selected'));document.getElementById('row-'+label)?.classList.add('selected')}
document.querySelectorAll('[data-layer]').forEach(e=>e.onchange=()=>document.body.classList.toggle('hide-'+e.dataset.layer,!e.checked));document.getElementById('search').oninput=renderRows;document.getElementById('onlyfocus').onchange=renderRows;renderRows();
const note=document.getElementById('notes');try{note.value=localStorage.getItem('clump-review-v1-'+C.case)||''}catch{}note.oninput=()=>{try{localStorage.setItem('clump-review-v1-'+C.case,note.value)}catch{}};document.getElementById('export').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({case:C.case,clump_id:C.clump_id,notes:note.value},null,2)],{type:'application/json'}));a.download=C.case+'-my-review.json';a.click();URL.revokeObjectURL(a.href)};
'''
(O/'review.js').write_text(js)
index=[];checks=[]
for i,C in enumerate(cases):
 key=C['case'];p=C['parent'];c=SkyCoord(p['pmw_ra']*u.deg,p['pmw_dec']*u.deg)
 ims=[background(C,b) for b in ['350','W1']]
 fig,axs=plt.subplots(1,2,figsize=(13,6.5))
 for ax,im,band in zip(axs,ims,['350 µm','AllWISE W1']):
  ax.imshow(im,origin='lower',extent=(-85,85,-85,85),cmap='gray',vmin=0,vmax=1)
  for k,col,ls in [('G3','#6bff92','-'),('E0','#ff9b59','--')]:
   x,y=ellipse(p,c,k);ax.plot(x,y,color=col,ls=ls,lw=1.6,label=k)
  for survey,color,size in [('ukidss','#ff80e9',3),('glimpse','#44e3ff',12),('allwise','#ffda4a',25)]:
   ss=[s for s in C['sources'] if s['survey']==survey];ax.scatter([s['west'] for s in ss],[s['north'] for s in ss],s=size,facecolors='none',edgecolors=color,lw=.5,label=survey)
  for s in C['sources']:
   if s['label'] in C['focus']:ax.text(s['west']+1,s['north']+1,s['label'],fontsize=6,color='white',bbox=dict(facecolor='black',alpha=.5,pad=.3))
  ax.set(xlim=(-85,85),ylim=(-85,85),xlabel='Galactic west offset (arcsec)',ylabel='Galactic north offset (arcsec)',title=band)
 fig.suptitle(f"{key} · clump {C['clump_id']} · {C['topic']}",fontsize=12);axs[1].legend(loc='upper right',fontsize=7);fig.tight_layout();fig.savefig(O/'cases'/f'{key}_overview.png',dpi=160);plt.close(fig)
 fields=['clump_id','pmw_name','pmw_ra','pmw_dec','FWHMA','FWHMB','PA','designation_350','match_method','d1_arcsec','d2_arcsec','d2_over_d1','d2_minus_d1_arcsec','mutual_nearest','collision_flag','Constr','fitst']
 columns=list(p)[:37]
 parentrows=''.join(f'<tr><td>{f}</td><td>{esc(p[f])}</td><td>{letter(columns.index(f)+1)}{p["csv_row"]}</td></tr>' for f in fields)
 candidate_panel='<details><summary>Inspect the two nearest original PMW candidates</summary><p>Distances below are independently recalculated from the saved encoded-350 query coordinate against the full original Molinari PMW table. They agree with saved d1 and d2 to within 0.00001 arcsec. This checks the calculation, not the scientific adequacy of the acceptance threshold.</p><pre>'+esc(json.dumps(C.get('nearest_PMW_candidates',[]),indent=2))+'</pre></details>' if C.get('nearest_PMW_candidates') else '<p class="muted">No positional-recovery candidate pair is shown for this exact-name case. Blank positional-diagnostic fields mean not supplied, not zero. A missing encoded-query position has no yellow cross.</p>'
 tally={s:dict(raw=sum(v['survey']==s for v in C['sources']),saved_E0=sum(v['survey']==s and bool(v['saved_E0']) for v in C['sources']),G3=sum(v['survey']==s and v['q_G3']<=1 for v in C['sources']),changed=sum(v['survey']==s and ((v['q_E0']<=1)!=(v['q_G3']<=1)) for v in C['sources'])) for s in ['glimpse','allwise','ukidss']}
 checks.append(dict(case=key,clump_id=C['clump_id'],counts=tally,focus=C['focus'],blend_pairs=C['pairs']))
 counttable='<table><tr><th>Survey</th><th>Raw pairings</th><th>Saved E0 retained</th><th>G3 inside (exercise)</th><th>Changed membership</th></tr>'+''.join('<tr><td>'+s+'</td>'+''.join('<td>'+str(v)+'</td>' for v in t.values())+'</tr>' for s,t in tally.items())+'</table>'
 pairtext=''.join(f'<li>{q["left"]} → {q["right"]}: {q["separation_arcsec"]:.6f} arcsec</li>' for q in C['pairs']) or '<li>No two-GLIMPSE-within-5″ example was selected around an inside-G3 WISE detection in this case. This is not a general no-blending guarantee.</li>'
 urlrows=''.join(f'<li>{r["band"]}: <a href="{esc(r["url"])}">original image request</a> · finite pixels {r["finite_fraction"]:.1%} · <a href="../maps/{key}_{r["band"]}.fits">FITS</a></li>' for r in manifest if r['case']==key)
 nav=f'<nav><a href="../index.html">All 16 cases</a>'+ (f'<a href="C{i:02}.html">Previous</a>' if i else '')+(f'<a href="C{i+2:02}.html">Next</a>' if i<15 else '')+'</nav>'
 body=f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{key} — clump {C['clump_id']}</title><link rel="stylesheet" href="../style.css"></head><body><main>{nav}<h1>{key} · Clump {C['clump_id']}</h1><p>{esc(C['topic'])}</p><div class="box"><b>Your task</b><p>{questions[i]}</p><p>Work in this order: original geometry → 350 µm image → one source's raw coordinates → ellipse membership → cross-survey alternatives → a written decision.</p></div>
<div class="controls">Layers: {''.join(f'<label><input type="checkbox" checked data-layer="{s}">{s}</label>' for s in ['G3','E0','glimpse','allwise','ukidss','neighbor'])}</div>
<p class="muted">Green solid = G3 exercise geometry. Orange dashed = saved pipeline E0 convention. Cyan circles = GLIMPSE; yellow = AllWISE; pink = UKIDSS. Gray dotted = neighboring G3 clumps. Crosses: white PMW, purple Elia band-merged, yellow encoded-350 query center. All positions use catalog RA/Dec, not rounded names. Click a circle to inspect its original row.</p>
<div class="images"><figure>{svg(C,'350')}<figcaption>ESA/HSA SPIRE 350 µm HiPS</figcaption></figure><figure>{svg(C,'W1')}<figcaption>AllWISE W1 (3.4 µm) HiPS</figcaption></figure></div><p class="muted">Each image spans 170″. Grayscale is independently stretched. These are resampled visualization products, not a reproduction of the historical extraction images. Catalog points do not all need to be visible as distinct W1 peaks. The original 65″ query was centered on the PMW position.</p>
<section><h2>1. Find the original ellipse values</h2><p class="mono">{esc(C['parent_file'])}</p><p>CSV row {p['csv_row']} including its header as row 1. Cell addresses below assume opening this unchanged CSV in a spreadsheet with the header in row 1.</p><table><tr><th>Original column</th><th>Stored value</th><th>Parent CSV cell</th></tr>{parentrows}</table><p>FWHMA and FWHMB are full widths in arcsec. Divide each by 2 for ellipse semi-axes. PA is stored in degrees; keep A and B in their original order.</p><details><summary>Check against the original Molinari FITS and Elia CSV</summary><p class="mono">{esc(C['pmw']['file'])}</p><p>FITS HDU 1 (first table), record {C['pmw']['data_row_1based']} counting from 1; search Name = {esc(p['pmw_name'])}. Parent pmw_rowid is an identifier, not an assumed row offset.</p><pre>{esc(json.dumps(C['pmw']['fields'],indent=2))}</pre><p class="mono">{esc(C['elia']['file'])}</p><p>Elia CSV row {C['elia']['csv_row']} including header. Filter id = {C['clump_id']}; compare designation_350 with the parent table.</p></details></section>
<section><h2>2. Trace a plotted source to a cell</h2><p>Start with {', '.join(C['focus'])}. Grid row numbers stay fixed when filtering. A–H are columns of this exercise grid, not the original catalog. Original locators appear when you click a source.</p><input id="search" placeholder="Filter label, source ID or survey"><label><input type="checkbox" id="onlyfocus" checked> highlighted sources only</label><div class="scroll"><table><thead><tr><th>Row</th><th>A · label</th><th>B · survey</th><th>C · source ID</th><th>D · RA deg</th><th>E · Dec deg</th><th>F · west ″</th><th>G · north ″</th><th>H · saved E0 retained?</th></tr></thead><tbody id="rows"></tbody></table></div><div id="inspector" class="box">Click a source label/row or an image circle. All original raw fields will be available here.</div></section>
<section><h2>3. Do one membership calculation yourself</h2><p>Use F = Galactic west and G = Galactic north from that source's grid row. Let a = FWHMA/2, b = FWHMB/2, and P = the stored PA.</p><p class="mono">along_A = F × cos(P) + G × sin(P)<br>along_B = −F × sin(P) + G × cos(P)<br>q = (along_A/a)² + (along_B/b)²</p><p>Use degrees on a calculator; in Excel use COS(RADIANS(P)) and SIN(RADIANS(P)). q ≤ 1 means inside/on this fitted FWHM ellipse. It does not establish a physical association or YSO classification. The stored E0 ellipse_q uses a different frame/angle interpretation, so agreement with G3 is not expected for every source.</p><details class="answers"><summary>Reveal case calculation checks after trying</summary>{counttable}<p>Selected WISE–GLIMPSE neighbor separations:</p><ul>{pairtext}</ul><p>These local counts and pairs are review diagnostics, not a new accepted crossmatch. Duplicate query pairings are counted as rows here; source identity must be checked by survey + source ID.</p></details></section>
<section><h2>4. Record your judgment</h2><p>Write: source/field checked; your calculation; agree/disagree/uncertain; evidence; what further evidence is needed. Separate ellipse membership, identity across surveys, and physical association. It is valid to leave an ambiguous match unresolved.</p><textarea id="notes" placeholder="I checked… My calculation… My decision… What I still need…"></textarea><p><button id="export">Download my notes for this case</button> <span class="muted">Notes are also saved in this browser when local storage is available. Export a copy before switching browsers.</span></p></section>
<details><summary>Image provenance and reusable data</summary><ul>{urlrows}</ul><p><a href="{key}.json">Complete case data, raw fields and record locators (JSON)</a> · <a href="{key}_overview.png">Static annotated image</a></p></details>{nav}</main><script type="application/json" id="case-data">{json.dumps(C).replace('</','< /')}</script><script src="../review.js"></script></body></html>'''
 body=body.replace('<section><h2>2. Trace a plotted source to a cell</h2>',candidate_panel+'<section><h2>2. Trace a plotted source to a cell</h2>')
 body=body.replace('<div class="images">',f'<p><a href="{key}_overview.png">Open the full-size static annotated image</a> · Enlarge the browser panel for side-by-side viewing.</p><div class="images">')
 (O/'cases'/f'{key}.html').write_text(body)
 index.append(f'<tr><td><a href="cases/{key}.html">{key}</a></td><td>{C["clump_id"]}</td><td>{esc(C["topic"])}</td><td>{esc(questions[i])}</td></tr>')
 print('Rendered',key,flush=True)
(O/'calculation_checks.json').write_text(json.dumps(checks,indent=2))
intro='''<h1>Manual clump-association review</h1><p>16 real clumps · observed images · original row locators · your own decisions</p><section><h2>Start here</h2><p>Begin with C01, then C07, C09, C11 and C14–C15. These cover the axes, ellipse boundaries, crowding, missing detections and duplicate associations. The other cases let you repeat the checks independently. This is a deliberately selected exercise set, not a random sample or an estimate of the pipeline error rate.</p><ol><li>Open C01. Read A, B and PA in the original parent CSV cells listed on the page. Check the matching record in the Molinari FITS table using TOPCAT, Aladin or an Astropy table viewer.</li><li>Turn the catalog layers off. Look at the 350 µm structure and the two ellipses. Turn the layers back on one survey at a time.</li><li>Click a highlighted source. Locate its raw RA/Dec using the displayed filename, original record/line and field names. Compare those values with the exercise grid.</li><li>Calculate one q using the instructions. Write inside/outside/uncertain, then open the calculation check.</li><li>Look at nearby detections in the other surveys. Write whether an identity match is unique, competing or unresolved. Keep this separate from clump membership.</li><li>Export your notes. A defensible review records the reason for the decision, including unresolved questions.</li></ol></section><div class="warn">The solid green G3 ellipses are a review calculation using the convention supported by the earlier Molinari map check. Orange dashed E0 ellipses reproduce the existing filtering convention. No production catalog, association, matching threshold or configuration was changed for this exercise.</div><section><h2>What the figures can and cannot establish</h2><p>Image backgrounds are ESA/HSA SPIRE350 and CDS AllWISE W1 HiPS cutouts, resampled for display. They are not the exact original extraction pixels. Infrared points come from your saved GLIMPSE, AllWISE and UKIDSS query pairings. This set includes raw points outside the old ellipse so a boundary review is not restricted to sources already accepted.</p><p>A source inside a fitted 350 µm ellipse is geometrically projected on the clump. It is not automatically a YSO or a physical member. A W1 image cannot resolve every UKIDSS source; ambiguous objects may require higher-resolution infrared images and quality/coverage metadata.</p><p>All 16 selected parents have finite geometry. Missing-geometry handling therefore remains a policy question, not an empirically demonstrated case in this set: an unavailable ellipse must be flagged as unassessed, not silently replaced by a circle or interpreted as zero members.</p></section><h2>Your cases</h2>'''
(O/'index.html').write_text('<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>16-clump manual review</title><link rel="stylesheet" href="style.css"></head><body><main>'+intro+'<table><tr><th>Case</th><th>Clump</th><th>Purpose</th><th>Exercise</th></tr>'+''.join(index)+'</table><section><h2>Sources and reproducibility</h2><p>Original data remain in the project’s Maps &amp; Catalog folder. Every case links its saved input fields and original row locators. For IPAC tables, use the physical text line or filter clump_id_01 and designation. For Parquet, use the 1-based record or filter clump_id and sourceID; these files do not have Excel cell addresses.</p><p><a href="image_manifest.json">Image URLs, hashes and finite-pixel checks</a> · <a href="selection.json">Selection and parent metadata</a> · <a href="calculation_checks.json">Calculation reference (spoilers)</a></p><p><a href="https://alasky.cds.unistra.fr/MocServer/query?ID=CDS%2FP%2FallWISE%2FW1&amp;fmt=html&amp;get=record">CDS AllWISE W1 product metadata</a> · <a href="https://skies.esac.esa.int/Herschel/SPIRE350/properties">ESA SPIRE350 HiPS metadata</a></p><p>Builders: prepare.py extracts and checks originals; fetch_images.py retrieves cutouts; render.py creates figures and pages. Re-running reads the source catalogs and writes only this review folder.</p></section></main></body></html>')
print('RENDER COMPLETE',flush=True)
landing=O/'index.html'
landing.write_text(landing.read_text().replace('<h2>Start here</h2>','<h2>Start here</h2><p><a href="START_HERE.md">Detailed first-case walkthrough and original-record helper</a> · <a href="../2026-10-11_pa_convention_resolution/PA_convention_report.md">Earlier PA evidence report</a></p>'))
