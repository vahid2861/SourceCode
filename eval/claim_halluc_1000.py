# -*- coding: utf-8 -*-
import argparse, json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
os.environ["NO_PROXY"] = "*"
for k in ("HTTP_PROXY", "HTTPS_PROXY"): os.environ.pop(k, None)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(BASE)
sys.path.insert(0, BASE); sys.path.insert(0, os.path.join(BASE, "eval"))
import dotenv; dotenv.load_dotenv(os.path.join(BASE, ".env"))
from concurrent.futures import ThreadPoolExecutor
from claim_judge import make_judge, judge_claims, summarize

ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int); a = ap.parse_args()
rows = [json.loads(l) for l in open("eval1000/eval1000_answers.jsonl", encoding="utf-8") if l.strip()]
if a.limit: rows = rows[:a.limit]
J = make_judge()
todo = [r for r in rows if r.get("fallback") not in (True, "True") and (r.get("answer") or "").strip()]
print("پاسخ‌های ارائه‌شده:", len(todo), "از", len(rows), flush=True)


def work(r):
    r = dict(r); r["claim_judge"] = judge_claims(J, r.get("context"), r.get("answer"))
    for k in ("context", "ret_texts"): r.pop(k, None)
    return r


with ThreadPoolExecutor(max_workers=8) as ex:
    R = list(ex.map(work, todo))
with open("eval1000/claim_halluc_1000.jsonl", "w", encoding="utf-8") as f:
    for r in R: f.write(json.dumps(r, ensure_ascii=False) + "\n")
S = {"overall": summarize(R), "عادی": summarize([r for r in R if r["type"] == "عادی"]),
     "چندپرشی": summarize([r for r in R if r["type"] == "چندپرشی"]),
     "judge_fail": sum(1 for r in R if r["claim_judge"] is None)}
json.dump(S, open("eval1000/claim_halluc_1000_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(S, ensure_ascii=False, indent=1))
