# -*- coding: utf-8 -*-
import json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1"); os.environ["NO_PROXY"] = "*"
for k in ("HTTP_PROXY", "HTTPS_PROXY"): os.environ.pop(k, None)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(BASE); sys.path.insert(0, BASE)
import dotenv; dotenv.load_dotenv(os.path.join(BASE, ".env"))
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
import main

OUT = os.path.join(BASE, "eval_real", "new102")
R = [json.loads(l) for l in open(os.path.join(OUT, "recs.jsonl"), encoding="utf-8")]
G = ChatOpenAI(model="gpt-4o", temperature=0, timeout=120, max_retries=2, model_kwargs={"response_format": {"type": "json_object"}})
GSYS = ("تو داورِ دقیقِ ارزیابیِ یک سامانه‌ی پرسش‌وپاسخِ فارسی هستی. «سؤال»، «شواهد» (قطعه‌هایی از اسناد سازمان) و «پاسخِ سامانه» داده می‌شود.\n"
        "۱) از روی شواهد تعیین کن پاسخِ درستِ سؤال در اسناد هست یا نه (in_docs) و اگر هست، آن را کوتاه بنویس (reference).\n"
        "۲) اگر پاسخِ سامانه جمله‌ی ارجاع به کارشناس است، score را null بگذار. وگرنه پاسخِ سامانه را با پاسخِ درست مقایسه کن: "
        "۱ = درست و کامل؛ ۰٫۵ = تاحدی درست یا ناقص؛ ۰ = نادرست یا بی‌ربط. اگر پاسخِ درست در اسناد نیست و سامانه پاسخ داده، ۰ بده "
        "مگر پاسخ صرفا راهنمایی کلی و درست باشد.\n"
        'فقط JSON: {"in_docs": true|false, "reference": "...", "score": 1|0.5|0|null}')


def work(r):
    top = main._expand_parents(main.vectorstore.similarity_search(r["question"], k=20))
    ev = "\n\n---\n\n".join(d.page_content for d in top)[:16000]
    for a in range(6):
        try:
            o = json.loads(G.invoke([SystemMessage(GSYS), HumanMessage(
                f"سؤال: {r['question']}\n\nشواهد:\n{ev}\n\nپاسخِ سامانه: {r['answer']}")]).content)
            r = dict(r); r.pop("context", None)
            r["in_docs"] = bool(o.get("in_docs")); r["reference_from_docs"] = o.get("reference")
            r["score"] = None if r["fallback"] else (None if o.get("score") is None else float(o["score"]))
            return r
        except Exception:
            time.sleep(3 + 3 * a)
    r = dict(r); r.pop("context", None); r["in_docs"] = None; r["score"] = None
    return r


with ThreadPoolExecutor(max_workers=8) as ex:
    X = list(ex.map(work, R))
with open(os.path.join(OUT, "grade_recs.jsonl"), "w", encoding="utf-8") as f:
    for r in X: f.write(json.dumps(r, ensure_ascii=False) + "\n")
A = [r for r in X if not r["fallback"] and r["score"] is not None]
F = [r for r in X if r["fallback"]]
H = [r for r in A if r.get("unsupported_verified", 0) > 0]
B = [r for r in A if r["sim_faq"] < 0.95 and r["sim_eval"] < 0.95]
S = {"n": len(X), "n_answered": len(A), "answered_rate": len(A) / len(X),
     "mean_score": float(np.mean([r["score"] for r in A])),
     "correct_1": sum(r["score"] == 1 for r in A), "partial": sum(r["score"] == 0.5 for r in A), "wrong": sum(r["score"] == 0 for r in A),
     "fully_correct_rate": float(np.mean([r["score"] == 1 for r in A])),
     "n_referred": len(F), "referred_not_in_docs": sum(r["in_docs"] is False for r in F), "referred_in_docs": sum(r["in_docs"] is True for r in F),
     "answered_but_not_in_docs": sum(r["in_docs"] is False for r in A),
     "answers_with_unsupported_claim": len(H), "their_scores": [r["score"] for r in H],
     "no_near_dup": {"n": sum(1 for r in X if r["sim_faq"] < 0.95 and r["sim_eval"] < 0.95), "n_answered": len(B),
                     "mean_score": float(np.mean([r["score"] for r in B])), "fully_correct_rate": float(np.mean([r["score"] == 1 for r in B]))}}
S["no_near_dup"]["answered_rate"] = S["no_near_dup"]["n_answered"] / S["no_near_dup"]["n"]
json.dump(S, open(os.path.join(OUT, "grade_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(S, ensure_ascii=False, indent=1))
