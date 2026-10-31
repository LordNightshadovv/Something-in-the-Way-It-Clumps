"""Verify restored research files against the original snapshot manifest."""
from pathlib import Path
import hashlib,json,os,sys
root=Path(__file__).resolve().parent.parent
manifest=json.loads((root/'backup/manifest.json').read_text())
errors=[]
for row in manifest['files']:
 p=root/row['path']
 if 'symlink' in row:
  ok=p.is_symlink() and os.readlink(p)==row['symlink']
 else:
  ok=p.is_file() and p.stat().st_size==row['bytes']
  if ok:
   h=hashlib.sha256()
   with p.open('rb') as f:
    for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
   ok=h.hexdigest()==row['sha256']
 if not ok:errors.append(row['path'])
print(f"Checked {len(manifest['files'])} paths; {len(errors)} missing or mismatched.")
for p in errors:print(p)
sys.exit(bool(errors))
