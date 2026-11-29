"""Human labelling of generations: draw the audit sample and serve a small LAN labelling app.

Example: python tools/label_app.py sample             # draw the 200-image audit set and contact sheets
         python tools/label_app.py serve --port 8765  # annotators open http://<this-machine>:8765
         python tools/label_app.py export             # write one id,human_ok CSV per annotator and set
"""
import argparse
import io
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw

from synthaudit.boxes import label_tile
from synthaudit.config import AUDIT_SAMPLE, LABELS_DIR, VOC
from synthaudit.labelling import AUDIT_POOL_SEEDS, audit_items, audit_sample, oracle_items, save_audit_sample

LOCK = threading.Lock()
SHEET_COLS, SHEET_ROWS, TILE = 5, 4, 256


def build_tasks(synth: Path, sample_path: Path) -> dict:
    sample = json.loads(sample_path.read_text())
    tasks = {
        "audit200": {"title": "Audit set (200 images, all n)", "items": audit_items(sample)},
        "oracle750": {"title": "Oracle set (750 images, n=10)", "items": oracle_items(synth)},
    }
    for t in tasks.values():
        for it in t["items"]:
            it["path"] = synth / it["pool"] / "images" / f"{it['name']}.jpg"
        t["index"] = {it["id"]: it for it in t["items"]}
    return tasks


def clean_name(name) -> str:
    return re.sub(r"[^A-Za-z0-9 _.-]", "", (name or "")).strip()[:40]


def read_labels(store: Path, task: str) -> dict:
    out = {}
    f = store / f"{task}.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out.setdefault(r["name"], {})[r["id"]] = r["label"]
    return out


def make_handler(tasks: dict, store: Path):
    cache = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store" if ctype != "image/jpeg" else "max-age=86400")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/":
                return self.send(200, PAGE, "text/html; charset=utf-8")
            if u.path == "/api/tasks":
                return self.send(200, [{"key": k, "title": t["title"], "n": len(t["items"])} for k, t in tasks.items()])
            task = tasks.get(q.get("task"))
            if task is None:
                return self.send(404, {"error": "unknown task"})
            if u.path == "/api/items":
                return self.send(200, [{"id": it["id"], "cls": it["cls"]} for it in task["items"]])
            if u.path == "/api/labels":
                return self.send(200, read_labels(store, q["task"]).get(clean_name(q.get("name")), {}))
            if u.path == "/api/progress":
                return self.send(200, {k: len(v) for k, v in read_labels(store, q["task"]).items()})
            if u.path == "/img":
                it = task["index"].get(q.get("id"))
                if it is None:
                    return self.send(404, {"error": "unknown id"})
                key = (q["task"], it["id"])
                if key not in cache:
                    buf = io.BytesIO()
                    label_tile(it["path"], it["box"]).save(buf, "JPEG", quality=88)
                    cache[key] = buf.getvalue()
                return self.send(200, cache[key], "image/jpeg")
            self.send(404, {"error": "not found"})

        def do_POST(self):
            if urlparse(self.path).path != "/api/label":
                return self.send(404, {"error": "not found"})
            try:
                r = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                name, task, iid, label = clean_name(r.get("name")), r.get("task"), str(r.get("id")), int(r.get("label"))
                assert name and task in tasks and iid in tasks[task]["index"] and label in (0, 1)
            except Exception:
                return self.send(400, {"error": "bad request"})
            rec = {"task": task, "id": iid, "name": name, "label": label, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
            with LOCK:
                store.mkdir(parents=True, exist_ok=True)
                with open(store / f"{task}.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
            self.send(200, {"ok": True})

    return Handler


def contact_sheets(picked: list[dict], synth: Path, out_dir: Path):
    per_sheet = SHEET_COLS * SHEET_ROWS
    tiles = [label_tile(synth / m["pool"] / "images" / f"{m['name']}.jpg", m["box"]) for m in picked]
    for g in range(0, len(picked), per_sheet):
        sheet = Image.new("RGB", (SHEET_COLS * TILE, SHEET_ROWS * (TILE + 20)), (255, 255, 255))
        for k, (m, tile) in enumerate(zip(picked[g:g + per_sheet], tiles[g:g + per_sheet])):
            x, y = (k % SHEET_COLS) * TILE, (k // SHEET_COLS) * (TILE + 20)
            sheet.paste(tile, (x, y + 20))
            ImageDraw.Draw(sheet).text((x + 4, y + 4), f"#{m['id']} {m['cls']}", fill=(0, 0, 0))
        sheet.save(out_dir / f"sheet_{g // per_sheet:02d}.jpg", quality=88)


def cmd_sample(a):
    picked = audit_sample(a.synth, a.pool_seeds)
    a.sample.parent.mkdir(parents=True, exist_ok=True)
    save_audit_sample(picked, a.sample)
    if a.sheets:
        a.sheets.mkdir(parents=True, exist_ok=True)
        contact_sheets(picked, a.synth, a.sheets)
    print("wrote", a.sample)


def cmd_serve(a):
    tasks = build_tasks(a.synth, a.sample)
    print(f"serving on {a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(tasks, a.store)).serve_forever()


def cmd_export(a):
    tasks = build_tasks(a.synth, a.sample)
    for task, t in tasks.items():
        for name, labels in read_labels(a.store, task).items():
            path = a.store / f"{task}__{name.replace(' ', '_')}.csv"
            rows = [f"{it['id']},{labels[it['id']]}" for it in t["items"] if it["id"] in labels]
            path.write_text("id,human_ok\n" + "\n".join(rows) + "\n")
            print(path, len(rows))


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Synthetic Label Check</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#fafafa;--fg:#111;--card:#fff;--mute:#666;--line:#ddd;--ok:#059669;--bad:#dc2626;--acc:#2563eb}
@media (prefers-color-scheme:dark){:root{--bg:#111;--fg:#eee;--card:#1c1c1c;--mute:#aaa;--line:#333}}
body{background:var(--bg);color:var(--fg);font:15px system-ui;margin:0;padding:16px}
.wrap{max-width:640px;margin:auto;text-align:center}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:12px 0;text-align:left}
img{width:100%;max-width:384px;border-radius:6px;background:#191919;aspect-ratio:1}
button{font-size:18px;padding:12px 22px;margin:8px;border-radius:8px;border:0;cursor:pointer;color:#fff}
.y{background:var(--ok)}.n{background:var(--bad)}.u{background:#6b7280}.go{background:var(--acc)}
input,select{font-size:16px;padding:8px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg);width:100%;box-sizing:border-box;margin:6px 0}
.bar{height:6px;background:var(--line);border-radius:3px;margin:10px 0}.bar>div{height:6px;background:var(--ok);border-radius:3px}
small,.mute{color:var(--mute)}ul{padding-left:20px;margin:6px 0}#saved{min-height:1.2em}
</style></head><body><div class="wrap">
<div id="start"><h2>Synthetic image check</h2>
<div class="card"><b>The rule.</b> Each picture is a generated object pasted into a real photo; the red box is where it should be.
Answer <b>Yes</b> only if a <b>recognisable, reasonably realistic</b> object of the named class is present and <b>roughly fills the red box</b>.
<ul><li>No: melted / distorted / wrong object, mostly empty box, object far too small, only a fragment.</li>
<li>Yes: a normal-looking example you would accept as a training label, even if not perfect.</li></ul>
Work on your own and don't discuss images with other annotators.</div>
<div class="card"><label>Your annotator code<input id="nm" placeholder="e.g. A2" maxlength="40"></label>
<label>Set<select id="ts"></select></label><button class="go" onclick="begin()">Start / resume</button>
<div id="prog" class="mute"></div></div></div>
<div id="lab" hidden><p><small><span id="who"></span> · Keys: Y = yes, N = no, B = back</small></p>
<h2>Is this a usable <span id="c"></span>?</h2>
<div class="bar"><div id="p"></div></div><div id="k"></div>
<img id="im" alt="generated example"><div>
<button class="y" onclick="lab(1)">Yes (Y)</button><button class="n" onclick="lab(0)">No (N)</button><button class="u" onclick="back()">Back (B)</button></div>
<div id="saved" class="mute"></div><p><button class="u" onclick="location.reload()">Switch user / set</button></p></div></div>
<script>
let items=[],L={},i=0,name='',task='';const $=id=>document.getElementById(id);
fetch('api/tasks').then(r=>r.json()).then(ts=>{for(const t of ts){const o=document.createElement('option');o.value=t.key;o.textContent=t.title;$('ts').appendChild(o)}prog()});
try{$('nm').value=localStorage.getItem('annot_name')||''}catch(e){}
$('ts').onchange=prog;
function prog(){fetch('api/progress?task='+$('ts').value).then(r=>r.json()).then(p=>{const e=Object.entries(p);$('prog').textContent=e.length?'Progress: '+e.map(([k,v])=>k+' '+v).join(', '):'No one has started this set yet.'})}
async function begin(){name=$('nm').value.trim();task=$('ts').value;if(!name){alert('Please enter your annotator code');return}
try{localStorage.setItem('annot_name',name)}catch(e){}
items=await (await fetch('api/items?task='+task)).json();L=await (await fetch('api/labels?task='+task+'&name='+encodeURIComponent(name))).json();
i=0;while(i<items.length&&L[items[i].id]!==undefined)i++;$('start').hidden=true;$('lab').hidden=false;$('who').textContent=name+' · '+$('ts').selectedOptions[0].textContent;show()}
function src(j){return 'img?task='+task+'&id='+encodeURIComponent(items[j].id)}
function show(){const done=Object.keys(L).length;$('p').style.width=(100*done/items.length)+'%';
if(i>=items.length){$('k').textContent='All done ('+done+' / '+items.length+'). Thank you!';$('im').hidden=true;return}
$('im').hidden=false;const it=items[i];$('im').src=src(i);$('c').textContent=it.cls;
$('k').textContent=(i+1)+' / '+items.length+(L[it.id]!==undefined?'  (current answer: '+(L[it.id]?'Yes':'No')+')':'');
for(let j=i+1;j<Math.min(items.length,i+4);j++)new Image().src=src(j)}
async function lab(v){if(i>=items.length)return;const it=items[i];
const r=await fetch('api/label',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({task,name,id:it.id,label:v})});
if(!r.ok){$('saved').textContent='Not saved - check the connection and try again.';return}
L[it.id]=v;$('saved').textContent='Saved #'+(i+1)+': '+(v?'Yes':'No');i++;show()}
function back(){if(i>0){i--;show()}}
document.addEventListener('keydown',e=>{if($('lab').hidden)return;const k=e.key.toLowerCase();if(k==='y')lab(1);if(k==='n')lab(0);if(k==='b')back()});
</script></body></html>"""


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synth", type=Path, default=VOC.synth_dir, help="VOC pools n{n}_s{seed} with images and meta.jsonl")
    ap.add_argument("--sample", type=Path, default=AUDIT_SAMPLE, help="audit sample json (written by 'sample', read by the others)")
    ap.add_argument("--store", type=Path, default=LABELS_DIR / "raw", help="where the app stores raw answers and exports")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="draw the random 200-image audit set")
    s.add_argument("--sheets", type=Path, help="also write printable contact sheets to this folder")
    s.add_argument("--pool-seeds", type=int, nargs="+", default=AUDIT_POOL_SEEDS,
                   help="draw only from pools of these seeds (the released sample used seeds 0-2)")
    v = sub.add_parser("serve", help="run the labelling app")
    v.add_argument("--host", default="0.0.0.0", help="bind address")
    v.add_argument("--port", type=int, default=8765, help="port")
    sub.add_parser("export", help="write one id,human_ok CSV per annotator and set")
    return ap.parse_args()


def main():
    a = parse_args()
    {"sample": cmd_sample, "serve": cmd_serve, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
