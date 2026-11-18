# -*- coding: utf-8 -*-
import json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["NO_PROXY"] = "*"
for k in ("HTTP_PROXY", "HTTPS_PROXY"): os.environ.pop(k, None)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(BASE)
import dotenv; dotenv.load_dotenv(os.path.join(BASE, ".env"))
from concurrent.futures import ThreadPoolExecutor
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

V = ChatOpenAI(model="gpt-4o", temperature=0, timeout=120, max_retries=2,
               model_kwargs={"response_format": {"type": "json_object"}})
VSYS = ("تو داورِ دقیقِ سنجشِ پشتوانه‌ی ادعا هستی. «متنِ مرجع» و فهرستی از «ادعا»ها داده می‌شود. برای هر ادعا بگو آیا "
        "متنِ مرجع آن را پشتیبانی می‌کند: true اگر صریحا آمده یا مستقیما و بدونِ فرضِ اضافه از آن نتیجه می‌شود (بیانِ هم‌معنا "
        "با واژه‌های دیگر هم پشتیبانی‌شده است)؛ false اگر در متن نیست، با آن تناقض دارد، یا تعمیم/گمانه‌ای فراتر از متن است.\n"
        'فقط JSON: {"verdicts": [true, false, ...]} به همان ترتیبِ ادعاها.')
ctx = {}
for l in open("eval1000/eval1000_answers.jsonl", encoding="utf-8"):
    r = json.loads(l); ctx[r["id"]] = r.get("context") or ""
R = [json.loads(l) for l in open("eval1000/claim_halluc_1000.jsonl", encoding="utf-8")]


def work(r):
    cj = r["claim_judge"]
    if cj is None:
        r["verified_unsupported"] = None; return r
    uns = [i for i, c in enumerate(cj["claims"]) if not c.get("supported")]
    r["verified_unsupported"] = 0
    if not uns:
        return r
    h = f"متنِ مرجع:\n{ctx[r['id']]}\n\nادعاها:\n" + "\n".join(f"{k + 1}. {cj['claims'][i]['claim']}" for k, i in enumerate(uns))
    for a in range(6):
        try:
            v = json.loads(V.invoke([SystemMessage(VSYS), HumanMessage(h)]).content).get("verdicts", [])
            if len(v) != len(uns):
                raise ValueError("len")
            for i, ok in zip(uns, v):
                cj["claims"][i]["supported_4o"] = bool(ok)
            r["verified_unsupported"] = sum(1 for ok in v if not ok)
            return r
        except Exception:
            time.sleep(3 + 3 * a)
    r["verified_unsupported"] = None
    return r


with ThreadPoolExecutor(max_workers=6) as ex:
    R = list(ex.map(work, R))
with open("eval1000/claim_halluc_1000_verified.jsonl", "w", encoding="utf-8") as f:
    for r in R: f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summ(rs):
    ok = [r for r in rs if r["verified_unsupported"] is not None]
    nc = sum(r["claim_judge"]["n_claims"] for r in ok)
    nu = sum(r["verified_unsupported"] for r in ok)
    return {"n": len(ok), "halluc_rate": sum(r["verified_unsupported"] > 0 for r in ok) / max(1, len(ok)),
            "n_hallucinated": sum(r["verified_unsupported"] > 0 for r in ok),
            "unsupported_claim_rate": nu / max(1, nc), "n_claims": nc, "n_unsupported": nu}


S = {"overall": summ(R), "عادی": summ([r for r in R if r["type"] == "عادی"]),
     "چندپرشی": summ([r for r in R if r["type"] == "چندپرشی"]), "fail": sum(r["verified_unsupported"] is None for r in R)}
json.dump(S, open("eval1000/claim_halluc_1000_verified_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(S, ensure_ascii=False, indent=1))
