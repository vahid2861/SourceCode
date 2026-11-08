# -*- coding: utf-8 -*-
import os, sys, json, time
sys.stdout.reconfigure(encoding="utf-8")
import requests

BASE = "http://127.0.0.1:8000"
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(EVAL_DIR, "results", "web_e2e_1000.jsonl")
USER, PWD = "ttft_bench", "bench1234"
S = requests.Session(); S.trust_env = False          # بدون پروکسی سیستم

r = S.post(f"{BASE}/api/auth/register/", json={"username": USER, "email": "bench@example.com", "display_name": "کاربر آزمایشی سنجش", "password": PWD}, timeout=30)
print("register:", r.status_code)
r = S.post(f"{BASE}/api/auth/login/", json={"username": USER, "password": PWD}, timeout=30); r.raise_for_status()
H = {"Authorization": "Bearer " + r.json()["access"]}
print("login ok, user id", r.json()["user"]["id"])

data = json.load(open(os.path.join(os.path.dirname(EVAL_DIR), "eval1000", "eval1000.json"), encoding="utf-8"))
done = set()
if os.path.exists(OUT):
    for line in open(OUT, encoding="utf-8"):
        try: done.add(json.loads(line)["id"])
        except Exception: pass
todo = [d for d in data if d["id"] not in done]
print(f"{len(done)} done, {len(todo)} todo", flush=True)

def one(q):
    t0 = time.perf_counter(); first = None; ntok = 0; server_ms = None; fallback = None; err = None
    with S.post(f"{BASE}/api/chat/ask/stream/", json={"message": q}, headers=H, stream=True, timeout=(10, 120)) as resp:
        resp.raise_for_status()
        buf = b""
        for chunk in resp.iter_content(chunk_size=1):
            if not chunk:
                continue
            buf += chunk
            while True:
                nl = buf.find(b"\n\n")
                if nl == -1: break
                raw = buf[:nl].decode("utf-8", "replace").strip(); buf = buf[nl + 2:]
                if not raw.startswith("data:"): continue
                ev = json.loads(raw[5:].strip())
                if ev["type"] == "token":
                    ntok += 1
                    if first is None: first = time.perf_counter() - t0
                elif ev["type"] == "done":
                    server_ms = ev.get("response_ms"); fallback = ev.get("fallback")
                elif ev["type"] == "error":
                    err = ev.get("detail")
    total = time.perf_counter() - t0
    return dict(ttft=round(first, 3) if first is not None else None, total=round(total, 3), ntok=ntok, server_ms=server_ms, fallback=fallback, error=err)

if todo:
    one(todo[0]["question"])
with open(OUT, "a", encoding="utf-8") as f:
    for i, it in enumerate(todo):
        rec = None
        for attempt in range(3):
            try:
                rec = one(it["question"]); break
            except Exception as e:
                print(f"  retry {attempt+1} on {it['id']}: {type(e).__name__}: {e}", flush=True); time.sleep(10 * (attempt + 1))
        if rec is None:
            rec = dict(ttft=None, total=None, ntok=0, server_ms=None, fallback=None, error="failed after retries")
        rec.update(id=it["id"], type=it["type"])
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        if (i + 1) % 50 == 0: print(f"  {i+1}/{len(todo)}", flush=True)

rows = [json.loads(l) for l in open(OUT, encoding="utf-8") if l.strip()]
ok = [r for r in rows if r["ttft"] is not None and not r["error"]]
import statistics as st
print(f"\n=== لایه‌ی وب ({len(ok)}/{len(rows)} پرسش) ===")
for m in ("ttft", "total"):
    v = [r[m] for r in ok]; print(f"{m}: mean={st.mean(v):.2f}s median={st.median(v):.2f}s")
print("fallback:", sum(1 for r in ok if r["fallback"]), "errors:", len(rows) - len(ok))
print("DONE web_e2e")
