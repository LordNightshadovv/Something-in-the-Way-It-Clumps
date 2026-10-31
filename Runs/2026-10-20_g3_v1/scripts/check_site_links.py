from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit, unquote
import json
ROOT = Path(__file__).resolve().parents[3] / "Reviews/2026-10-20_g3_manual_clump_review"
class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]
    def handle_starttag(self, tag, attrs):
        for k,v in attrs:
            if k in {"href","src"} and v:
                self.links.append(v)
count=0
for f in [ROOT/"index.html", *sorted((ROOT/"cases").glob("*.html"))]:
    parser=Links()
    parser.feed(f.read_text())
    for href in parser.links:
        u=urlsplit(href)
        if u.scheme or u.netloc or not u.path:
            continue
        target=(f.parent/unquote(u.path)).resolve()
        assert target.exists(), (str(f),href)
        count+=1
(ROOT/"link_validation.json").write_text(json.dumps({"status":"passed","pages":17,"local_links_checked":count},indent=2))
print("Passed:",count,"local references across 17 pages.")
