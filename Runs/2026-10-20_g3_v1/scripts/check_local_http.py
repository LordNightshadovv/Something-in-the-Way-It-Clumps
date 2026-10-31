from pathlib import Path
import hashlib, json, urllib.request
ROOT = Path(__file__).resolve().parents[3] / "Reviews/2026-10-20_g3_manual_clump_review"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
names = ["index.html", "review.js", "style.css"]
names += [f"cases/C{i:02d}.html" for i in range(1,17)]
names += ["cases/C01_350.png", "cases/C01_W1.png", "cases/C09_350.png", "cases/C09_W1.png"]
checked=[]
for name in names:
    with opener.open("http://127.0.0.1:8770/"+name,timeout=10) as r:
        body=r.read()
        assert r.status==200
    assert hashlib.sha256(body).digest()==hashlib.sha256((ROOT/name).read_bytes()).digest(), name
    checked.append({"path":name,"bytes":len(body),"status":200})
(ROOT/"http_validation.json").write_text(json.dumps({"status":"passed","responses":checked},indent=2))
print("HTTP readback matches disk:",len(checked),"resources.")
