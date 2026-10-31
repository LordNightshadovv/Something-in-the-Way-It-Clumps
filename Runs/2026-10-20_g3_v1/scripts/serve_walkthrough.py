"""Run from Warp/Terminal: python serve_walkthrough.py start|status|stop.

Starts a detached, localhost-only server. Closing Terminal does not stop it.
It stops on explicit stop, logout/reboot, or OS termination; it is not an OS service.
"""
from pathlib import Path
import http.server, json, os, signal, subprocess, sys, time, urllib.request

ROOT = Path(__file__).resolve().parents[3]
DIRECTORY = ROOT / "Reviews/2026-10-20_g3_manual_clump_review"
PIDFILE = DIRECTORY / "server.pid"
URL = "http://127.0.0.1:8770/"
TOKEN = "g3-manual-review-2026-10-20"
LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def healthy():
    try:
        with LOCAL_HTTP.open(URL + "__review_server_identity__", timeout=2) as response:
            return json.load(response).get("identity") == TOKEN
    except Exception:
        return False

if len(sys.argv) != 2 or sys.argv[1] not in {"start", "stop", "status", "_serve"}:
    raise SystemExit("Usage: python serve_walkthrough.py start|stop|status")
action = sys.argv[1]
if action == "_serve":
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(DIRECTORY), **kw)
        def do_GET(self):
            if self.path == "/__review_server_identity__":
                data = json.dumps({"identity": TOKEN, "pid": os.getpid()}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                super().do_GET()
    http.server.ThreadingHTTPServer(("127.0.0.1", 8770), Handler).serve_forever()
elif action == "status":
    print("Running: " + URL + "index.html" if healthy() else "Not running.")
elif action == "start":
    if not healthy():
        if not (DIRECTORY / "index.html").exists():
            raise SystemExit("Walkthrough has not been rendered yet.")
        with (DIRECTORY / "server.log").open("ab") as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_serve"],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        PIDFILE.write_text(str(process.pid))
        for _ in range(20):
            if healthy():
                break
            time.sleep(.2)
        if not healthy():
            raise SystemExit("Server did not start; inspect server.log (port may already be occupied).")
    print(URL + "index.html")
else:
    if healthy():
        with LOCAL_HTTP.open(URL + "__review_server_identity__", timeout=2) as r:
            identity = json.load(r)
        pid = int(identity["pid"])
        if not PIDFILE.exists() or int(PIDFILE.read_text()) != pid:
            raise SystemExit("PID record differs; refusing to stop an unverified process.")
        os.kill(pid, signal.SIGTERM)
        PIDFILE.unlink()
        print("Stopped this G3 walkthrough server.")
    else:
        print("This walkthrough server is not running.")
