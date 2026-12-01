# -*- coding: utf-8 -*-
"""Expert-knowledge loop test (EKEL): are expert-answered questions answerable afterwards?

The 21 questions that experts answered and that were ingested into the knowledge base
(status «وارد پایگاه داده شد» in unanswered_questions.xlsx) are asked twice each:
the original wording and an LLM paraphrase (same meaning, different words).
Each query runs in two conditions with the same pipeline as the ablation (k=5 + graph):
  before: expert answers excluded from retrieval (filter source != unanswered_kb)
  after : normal knowledge base (expert answers included)
Measured: fallback rate, whether the expert Q/A chunk is in the top-5, and correctness
of the answer against the expert's answer (same judge as table 5-5).
Output: eval1000/expert_loop_results.json (+ _recs.json). Does not modify the knowledge base."""
import json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"; os.environ["NO_PROXY"] = "*"
for k in ("HTTP_PROXY", "HTTPS_PROXY"): os.environ.pop(k, None)
BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root; os.chdir(BASE); sys.path.insert(0, BASE)
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
import dotenv; dotenv.load_dotenv(os.path.join(BASE, ".env"))
import config, kg
_KG = kg.load_graph(); kg.load_graph = lambda path=None: _KG
import main, unanswered
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

OUT = os.path.join(BASE, "eval1000")
VS = Chroma(collection_name="RAG_VDB", embedding_function=main.embeddings, persist_directory=config.PERSIST_DIR)
GEN = ChatOpenAI(model=main.llm.model_name, temperature=main.llm.temperature, timeout=60, max_retries=3)
PARA = ChatOpenAI(model="gpt-4o-mini", temperature=0.7, timeout=60, max_retries=3)
judge = ChatOpenAI(model="gpt-4o-mini", temperature=0, timeout=60, max_retries=2,
                   model_kwargs={"response_format": {"type": "json_object"}})
JSYS = ("تو داورِ دقیقِ ارزیابیِ یک سیستمِ پرسش‌وپاسخِ فارسی هستی. با توجه به «سؤال»، «متنِ مرجع»، "
        "«پاسخِ درست» و «پاسخِ سیستم»، سه امتیازِ اعشاریِ بین ۰ تا ۱ بده:\n"
        "• faithfulness: چه نسبتی از «پاسخِ سیستم» بر پایهٔ «متنِ مرجع» قابل‌استناد است؟\n"
        "• relevancy: «پاسخِ سیستم» چقدر مرتبط به «سؤال» است؟\n"
        "• correctness: «پاسخِ سیستم» چقدر با «پاسخِ درست» می‌خواند؟\n"
        'فقط JSON: {"faithfulness": x, "relevancy": x, "correctness": x}')

df = pd.read_excel(os.path.join(BASE, "unanswered_questions.xlsx"))
items = df[df["وضعیت"] == "وارد پایگاه داده شد"][["سوال", "پاسخ"]].to_dict("records")
n_kb = len(VS.get(where={"source": "unanswered_kb"})["ids"])
print("expert items:", len(items), "| expert chunks in Chroma:", n_kb, flush=True)


def paraphrase(q):
    msg = ("این پرسش کاربر را با واژه‌ها و ساختار جمله‌ی متفاوت، اما با همان معنا بازنویسی کن. "
           "نام سامانه‌ها، منوها، کدها و اصطلاح‌های تخصصی را حفظ کن. فقط خود پرسش بازنویسی‌شده را بنویس.")
    for a in range(5):
        try: return PARA.invoke([SystemMessage(msg), HumanMessage(q)]).content.strip()
        except Exception: time.sleep(3 + 3 * a)
    return q


def answer(q, exclude_expert):
    flt = {"source": {"$ne": "unanswered_kb"}} if exclude_expert else None
    docs = VS.similarity_search(q, k=config.RETRIEVER_K, filter=flt)
    ctx = "\n\n---\n\n".join(d.page_content for d in docs)
    try:
        g = kg.graph_context(q)
        if g: ctx += "\n\n---\n\nروابطِ گراف دانش:\n" + g
    except Exception: pass
    ans = ""
    for a in range(5):
        try:
            ans = GEN.invoke([SystemMessage(f"{main.SYSTEM_PROMPT}\n\nمتن مرجع:\n{ctx}"), HumanMessage(q)]).content; break
        except Exception: time.sleep(3 + 3 * a)
    return ans, ctx, docs


def judge_one(q, ctx, ref, ans):
    h = f"سؤال: {q}\n\nمتنِ مرجع:\n{(ctx or '')[:2600]}\n\nپاسخِ درست: {ref}\n\nپاسخِ سیستم: {ans}"
    for a in range(6):
        try:
            o = json.loads(judge.invoke([SystemMessage(JSYS), HumanMessage(h)]).content)
            return max(0.0, min(1.0, float(o.get("correctness", 0))))
        except Exception: time.sleep(3 + 3 * a)
    return None


def expert_hit(docs, expert_q):
    key = main.normalize_fa(str(expert_q)).strip()[:40]
    return any((d.metadata or {}).get("source") == "unanswered_kb" and key in main.normalize_fa(d.page_content) for d in docs)


queries = []
for i, it in enumerate(items):
    queries.append((i, "original", str(it["سوال"])))
    queries.append((i, "paraphrase", paraphrase(str(it["سوال"]))))


def work(t):
    i, form, q = t; ref = str(items[i]["پاسخ"]); out = []
    for cond, excl in (("before", True), ("after", False)):
        ans, ctx, docs = answer(main.normalize_fa(q), excl)
        fb = 1.0 if unanswered.is_fallback(ans) else 0.0
        out.append({"item": i, "form": form, "cond": cond, "question": q, "answer": ans, "fallback": fb,
                    "expert_in_top5": expert_hit(docs, items[i]["سوال"]),
                    "correctness": judge_one(q, ctx, ref, ans)})
    return out


with ThreadPoolExecutor(max_workers=6) as ex:
    R = [r for rs in ex.map(work, queries) for r in rs]
json.dump(R, open(os.path.join(OUT, "expert_loop_recs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def agg(rows):
    c = [r["correctness"] for r in rows if r["correctness"] is not None]
    return {"n": len(rows), "fallback": float(np.mean([r["fallback"] for r in rows])),
            "answered": float(1 - np.mean([r["fallback"] for r in rows])),
            "expert_in_top5": float(np.mean([r["expert_in_top5"] for r in rows])),
            "correctness": float(np.mean(c)) if c else None,
            "correct_ge_0_7": float(np.mean([x >= 0.7 for x in c])) if c else None}


S = {"n_items": len(items), "n_expert_chunks": n_kb}
for cond in ("before", "after"):
    for form in ("original", "paraphrase", "all"):
        rows = [r for r in R if r["cond"] == cond and (form == "all" or r["form"] == form)]
        S[f"{cond}_{form}"] = agg(rows)
json.dump(S, open(os.path.join(OUT, "expert_loop_results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(S, ensure_ascii=False, indent=1))
