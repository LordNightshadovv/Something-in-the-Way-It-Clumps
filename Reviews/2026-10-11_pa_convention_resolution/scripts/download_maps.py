"""Download numerical 350 um Hi-GAL HiPS cutouts, preserving exact query URLs.
These CADE maps are smoothed to 37 arcsec; they are NOT native DR1 pixels.
"""
from pathlib import Path
import csv,json,subprocess,hashlib,argparse
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor
BASE=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--esa',action='store_true')
opt=parser.parse_args()
mapdir=BASE/'maps'/('esa' if opt.esa else '')
mapdir.mkdir(exist_ok=True)
rows=list(csv.DictReader((BASE/'outputs/selected_sources.csv').open()))
def run(row):
    # hips2fits ra/dec are ALWAYS equatorial; coordsys sets output projection.
    args=dict(hips='https://skies.esac.esa.int/Herschel/SPIRE350' if opt.esa else 'ov-gso/P/Higal/350',width=120,height=120,fov=0.1,
              projection='TAN',coordsys='galactic',ra=row['RAJ2000'],dec=row['DEJ2000'],format='fits')
    url='https://alasky.cds.unistra.fr/hips-image-services/hips2fits?'+urlencode(args)
    path=mapdir/f"{row['Name']}.fits"
    receipt=path.with_suffix('.url')
    if not path.exists() or path.read_bytes()[:6]!=b'SIMPLE' or not receipt.exists() or receipt.read_text()!=url:
        p=subprocess.run(['curl','-f','-sSL','--max-time','50','--retry','1',url,'-o',str(path)],capture_output=True,text=True)
        if p.returncode: return dict(source=row['Name'],url=url,error=p.stderr)
        receipt.write_text(url)
    b=path.read_bytes()
    rec=dict(source=row['Name'],url=url,path=str(path.relative_to(BASE)),bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),fits=b[:6]==b'SIMPLE')
    print(row['Name'],rec['fits'],flush=True)
    return rec
with ThreadPoolExecutor(max_workers=3) as pool:
    results=list(pool.map(run,rows))
(BASE/'outputs'/('esa_map_download_manifest.json' if opt.esa else 'map_download_manifest.json')).write_text(json.dumps(results,indent=2))
print('Downloaded',sum(r.get('fits',False) for r in results),'/',len(results),flush=True)
