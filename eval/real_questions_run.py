# -*- coding: utf-8 -*-
import json, os, re, sys, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1"); os.environ["NO_PROXY"] = "*"
for k in ("HTTP_PROXY", "HTTPS_PROXY"): os.environ.pop(k, None)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(BASE)
sys.path.insert(0, BASE); sys.path.insert(0, os.path.join(BASE, "eval"))
import dotenv; dotenv.load_dotenv(os.path.join(BASE, ".env"))
import numpy as np
from docx import Document
from concurrent.futures import ThreadPoolExecutor
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
import unanswered, main
from eval_answers import eval_answer
from claim_judge import make_judge, judge_claims

SRC = os.path.join(BASE, "eval_real", "real_questions.docx")
OUT = os.path.join(BASE, "eval_real", "new102"); os.makedirs(OUT, exist_ok=True)
FAQ_DOC = "پرسش و پاسخ بورس کالا.pdf"
qs = [p.text.strip() for p in Document(SRC).paragraphs if p.text.strip()]
print("پرسش‌ها:", len(qs), flush=True)

faq = main.vectorstore.get(where={"source": FAQ_DOC}, include=["documents"])["documents"]
faq_q = [m.group(1).strip()[:300] for d in faq for m in [re.search(r"پرسش\s*:\s*(.+)", d)] if m]
ev = [d["question"] for d in json.load(open(os.path.join(BASE, "eval1000", "eval1000.json"), encoding="utf-8"))]
E = lambda xs: (lambda a: a / np.linalg.norm(a, axis=1, keepdims=True))(np.asarray(main.embeddings.embed_documents(xs), dtype=np.float32))
Q, V1 = E(qs), E(ev)
sim_faq = (Q @ E(faq_q).T).max(axis=1) if faq_q else np.zeros(len(qs))
sim_eval = (Q @ V1.T).max(axis=1)

V = ChatOpenAI(model="gpt-4o", temperature=0, timeout=120, max_retries=2, model_kwargs={"response_format": {"type": "json_object"}})
VSYS = ("تو داورِ دقیقِ سنجشِ پشتوانه‌ی ادعا هستی. «متنِ مرجع» و فهرستی از «ادعا»ها داده می‌شود. برای هر ادعا بگو آیا "
        "متنِ مرجع آن را پشتیبانی می‌کند: true اگر صریحا آمده یا مستقیما و بدونِ فرضِ اضافه از آن نتیجه می‌شود (بیانِ هم‌معنا "
        "با واژه‌های دیگر هم پشتیبانی‌شده است)؛ false اگر در متن نیست، با آن تناقض دارد، یا تعمیم/گمانه‌ای فراتر از متن است.\n"
        'فقط JSON: {"verdicts": [true, false, ...]} به همان ترتیبِ ادعاها.')
CJ = make_judge()


def jcall(llm, s, h):
    for a in range(6):
        try:
            return json.loads(llm.invoke([SystemMessage(s), HumanMessage(h)]).content)
        except Exception:
            time.sleep(3 + 3 * a)
    return None


def work(i):
    q = qs[i]; r = eval_answer(q); fb = bool(unanswered.is_fallback(r["answer"]))
    rec = {"i": i, "question": q, "answer": r["answer"], "context": r["context"], "sources": r.get("ret_sources", []),
           "fallback": fb, "sim_faq": float(sim_faq[i]), "sim_eval": float(sim_eval[i]), "latency_ms": r.get("latency_ms")}
    if not fb:
        cj = judge_claims(CJ, r["context"], r["answer"])
        uns = [c for c in (cj or {}).get("claims", []) if not c.get("supported")]
        ver = 0
        if uns:
            v = (jcall(V, VSYS, f"متنِ مرجع:\n{r['context']}\n\nادعاها:\n" + "\n".join(f"{n + 1}. {c['claim']}" for n, c in enumerate(uns))) or {}).get("verdicts", [])
            ver = sum(1 for x in v if not x) if len(v) == len(uns) else len(uns)
        rec["n_claims"] = (cj or {}).get("n_claims", 0); rec["unsupported_verified"] = ver
    return rec


_ = eval_answer(qs[0])
with ThreadPoolExecutor(max_workers=6) as ex:
    R = list(ex.map(work, range(len(qs))))
with open(os.path.join(OUT, "recs.jsonl"), "w", encoding="utf-8") as f:
    for r in R: f.write(json.dumps(r, ensure_ascii=False) + "\n")


def agg(rs):
    a = [r for r in rs if not r["fallback"]]
    nc = sum(r.get("n_claims", 0) for r in a); nu = sum(r.get("unsupported_verified", 0) for r in a)
    return {"n": len(rs), "answered": len(a) / len(rs) if rs else None, "n_answered": len(a),
            "halluc_answers": (sum(r.get("unsupported_verified", 0) > 0 for r in a) / len(a)) if a else None,
            "unsupported_claim_rate": (nu / nc) if nc else None}


S = {"all": agg(R), "max_sim_faq_ge_0.95": int(sum(r["sim_faq"] >= 0.95 for r in R)),
     "max_sim_eval_ge_0.95": int(sum(r["sim_eval"] >= 0.95 for r in R)),
     "no_near_dup": agg([r for r in R if r["sim_faq"] < 0.95 and r["sim_eval"] < 0.95])}
json.dump(S, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(S, ensure_ascii=False, indent=1))
