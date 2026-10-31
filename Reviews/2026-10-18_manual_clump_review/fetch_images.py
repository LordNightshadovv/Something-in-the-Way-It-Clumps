from pathlib import Path
import json,subprocess,hashlib
from concurrent.futures import ThreadPoolExecutor
from astropy.io import fits
import numpy as np
O=Path(__file__).resolve().parent
def fetch(r):
 p=Path(r['path'])
 if not p.exists():
  z=subprocess.run(['curl','-f','-s','-S','-L','--max-time','55','--retry','1',r['url'],'-o',str(p)],capture_output=True)
  if z.returncode:r['error']=z.stderr.decode();p.unlink(missing_ok=True);return r
 try:
  d,h=fits.getdata(p,header=True);r.update(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),finite_fraction=float(np.isfinite(d).mean()),shape=list(d.shape),bunit=h.get('BUNIT'))
 except Exception as e:r['error']=str(e)
 print(r['case'],r['band'],r.get('finite_fraction',r.get('error')),flush=True)
 return r
with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(fetch,json.loads((O/'image_requests.json').read_text())))
(O/'image_manifest.json').write_text(json.dumps(records,indent=2))
assert all('error' not in r and r['finite_fraction']>0 for r in records), 'Some images unavailable; inspect manifest'
