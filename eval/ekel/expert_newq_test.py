# -*- coding: utf-8 -*-
"""آزمونِ تعمیمِ لایه‌ی استخراج دانش کارشناس با پرسش‌های «جدید و متفاوت» (درخواستِ استاد، ۱۴۰۵/۰۷/۱۷).

آزمونِ قبلی (expert_loop_test.py) فقط متنِ اصلی و یک بازنویسیِ هم‌معنا را می‌پرسید؛ این فقط نشان
می‌دهد همان پاسخ دوباره بازیابی می‌شود. اینجا برای هر یک از ۲۱ پاسخِ کارشناس، دو پرسشِ تازه
ساخته می‌شود که جوابشان در پاسخِ کارشناس هست ولی «جنبه‌ی دیگری» از آن را می‌پرسند (نه بازنویسی):
  • نوع A — جزئیات/پیامد: یک جزء، شرط، گام یا پیامدِ مشخص از پاسخِ کارشناس که پرسشِ اصلی نپرسیده بود
  • نوع B — موقعیتِ کاربردی: سناریوی عملیِ یک کاربرِ دیگر که برای حلش همان دانش لازم است
پرسش‌ها با gpt-4o ساخته می‌شوند، همراهِ «پاسخِ مرجع» که فقط از متنِ پاسخِ کارشناس برداشته شده.
کنترلِ «تازه بودن»: شباهتِ کسینوسیِ پرسشِ تازه با پرسشِ اصلی (e5) گزارش می‌شود؛ پرسشی که
از آستانه‌ی حذفِ تکراریِ سامانه (۰٫۹۰۵) بالاتر باشد، بازنویسی به حساب می‌آید و کنار گذاشته می‌شود.
هر پرسش دو بار اجرا می‌شود (همان خط لوله‌ی expert_loop_test: k=5 + گراف):
  before: پاسخ‌های کارشناس از بازیابی حذف (source != unanswered_kb) — after: پایگاهِ کامل
خروجی: eval1000/expert_newq_questions.json ، expert_newq_recs.json ، expert_newq_results.json
"""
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
QGEN = ChatOpenAI(model="gpt-4o", temperature=0.4, timeout=90, max_retries=3,
                  model_kwargs={"response_format": {"type": "json_object"}})
judge = ChatOpenAI(model="gpt-4o-mini", temperature=0, timeout=60, max_retries=2,
                   model_kwargs={"response_format": {"type": "json_object"}})
JSYS = ("تو داورِ دقیقِ ارزیابیِ یک سیستمِ پرسش‌وپاسخِ فارسی هستی. با توجه به «سؤال»، «متنِ مرجع»، "
        "«پاسخِ درست» و «پاسخِ سیستم»، سه امتیازِ اعشاریِ بین ۰ تا ۱ بده:\n"
        "• faithfulness: چه نسبتی از «پاسخِ سیستم» بر پایهٔ «متنِ مرجع» قابل‌استناد است؟\n"
        "• relevancy: «پاسخِ سیستم» چقدر مرتبط به «سؤال» است؟\n"
        "• correctness: «پاسخِ سیستم» چقدر با «پاسخِ درست» می‌خواند؟\n"
        'فقط JSON: {"faithfulness": x, "relevancy": x, "correctness": x}')
QSYS = ("تو طراحِ پرسشِ آزمون برای یک سامانه‌ی پرسش‌وپاسخِ سازمانیِ فارسی هستی. یک «پرسشِ اصلی» و "
        "«پاسخِ کارشناس» به تو داده می‌شود. دو پرسشِ تازه بساز که هر دو فقط با اطلاعاتِ همین پاسخِ "
        "کارشناس جواب داده شوند ولی بازنویسیِ پرسشِ اصلی نباشند:\n"
        "• A: درباره‌ی یک جزء، شرط، گام یا پیامدِ مشخص از پاسخِ کارشناس که پرسشِ اصلی مستقیما نپرسیده است.\n"
        "• B: یک موقعیتِ عملی از زبانِ کاربرِ دیگری (مثلا کارمندِ کارگزاری یا مشتری) که برای حلش همین دانش لازم است؛ "
        "با واژه‌ها و ساختارِ متفاوت از پرسشِ اصلی.\n"
        "برای هر پرسش یک «پاسخِ مرجعِ» کوتاه بنویس که فقط از متنِ پاسخِ کارشناس برداشته شده باشد (چیزی اضافه نکن). "
        "نام سامانه‌ها، منوها و اصطلاح‌های تخصصی را حفظ کن. اگر پاسخِ کارشناس آن‌قدر کوتاه است که جنبه‌ی دیگری ندارد، "
        "پرسشِ A را درباره‌ی شرایط یا زمانِ کاربردِ همان پاسخ بساز.\n"
        "از هر نوع دو پرسش بساز (A1، A2، B1، B2) که با هم و با پرسشِ اصلی فرق داشته باشند؛ "
        "واژه‌های کلیدیِ پرسشِ اصلی را تا جای ممکن تکرار نکن.\n"
        'فقط JSON: {"A1": {"q": "...", "ref": "..."}, "A2": {...}, "B1": {...}, "B2": {...}}')
PER_ITEM = 2           # نسخه‌ی ۲: از چهار نامزد، حداکثر دو پرسشِ غیربازنویسی با کمترین شباهت به پرسشِ اصلی

df = pd.read_excel(os.path.join(BASE, "unanswered_questions.xlsx"))
items = df[df["وضعیت"] == "وارد پایگاه داده شد"][["سوال", "پاسخ"]].to_dict("records")
print("expert items:", len(items), flush=True)


def jcall(llm, sysm, h):
    for a in range(6):
        try: return json.loads(llm.invoke([SystemMessage(sysm), HumanMessage(h)]).content)
        except Exception: time.sleep(3 + 3 * a)
    return None


QF = os.path.join(OUT, "expert_newq_questions.json")
if os.path.exists(QF):
    QS = json.load(open(QF, encoding="utf-8"))
else:
    def mk(i):
        o = jcall(QGEN, QSYS, f"پرسشِ اصلی: {items[i]['سوال']}\n\nپاسخِ کارشناس: {items[i]['پاسخ']}") or {}
        return [{"item": i, "kind": k[0], "slot": k, "question": (o.get(k) or {}).get("q", "").strip(),
                 "ref": (o.get(k) or {}).get("ref", "").strip()} for k in ("A1", "A2", "B1", "B2")]
    with ThreadPoolExecutor(max_workers=6) as ex:
        QS = [q for qs in ex.map(mk, range(len(items))) for q in qs if q["question"]]
    O = np.asarray(main.embeddings.embed_documents([str(items[q["item"]]["سوال"]) for q in QS]), dtype=np.float32)
    N = np.asarray(main.embeddings.embed_documents([q["question"] for q in QS]), dtype=np.float32)
    O /= np.linalg.norm(O, axis=1, keepdims=True); N /= np.linalg.norm(N, axis=1, keepdims=True)
    for q, s in zip(QS, np.sum(O * N, axis=1)):
        q["sim_to_original"] = float(s); q["is_paraphrase"] = bool(s >= 0.905)
    for i in range(len(items)):                       # انتخاب: کمترین شباهت، حداکثر PER_ITEM پرسش برای هر قلم
        cand = sorted([q for q in QS if q["item"] == i and not q["is_paraphrase"]], key=lambda q: q["sim_to_original"])
        for j, q in enumerate(cand):
            q["selected"] = j < PER_ITEM
    for q in QS:
        q.setdefault("selected", False)
    json.dump(QS, open(QF, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("پرسش‌های تازه:", len(QS), "| بازنویسی‌گونه (کنار گذاشته):", sum(q["is_paraphrase"] for q in QS), flush=True)


def answer(q, exclude_expert):
    flt = {"source": {"$ne": "unanswered_kb"}} if exclude_expert else None
    docs = VS.similarity_search(q, k=config.RETRIEVER_K, filter=flt)
    ctx = main._format_docs(main._expand_parents(docs))
    try:
        g = kg.graph_context(q)
        if g: ctx += "\n\n---\n\n" + g
    except Exception: pass
    ans = ""
    for a in range(5):
        try:
            ans = GEN.invoke([SystemMessage(f"{main.SYSTEM_PROMPT}\n\nمتن مرجع:\n{ctx}"), HumanMessage(q)]).content; break
        except Exception: time.sleep(3 + 3 * a)
    return ans, ctx, docs


def expert_hit(docs, expert_q):
    key = main.normalize_fa(str(expert_q)).strip()[:40]
    return any((d.metadata or {}).get("source") == "unanswered_kb" and key in main.normalize_fa(d.page_content) for d in docs)


def work(q):
    out = []
    for cond, excl in (("before", True), ("after", False)):
        ans, ctx, docs = answer(main.normalize_fa(q["question"]), excl)
        o = jcall(judge, JSYS, f"سؤال: {q['question']}\n\nمتنِ مرجع:\n{(ctx or '')[:2600]}\n\n"
                               f"پاسخِ درست: {q['ref']}\n\nپاسخِ سیستم: {ans}")
        c = None if o is None else max(0.0, min(1.0, float(o.get("correctness", 0))))
        f = None if o is None else max(0.0, min(1.0, float(o.get("faithfulness", 0))))
        out.append({**q, "cond": cond, "answer": ans, "fallback": 1.0 if unanswered.is_fallback(ans) else 0.0,
                    "expert_in_top5": expert_hit(docs, items[q["item"]]["سوال"]), "correctness": c, "faithfulness": f})
    return out


use = [q for q in QS if q.get("selected")]
print("پرسش‌های انتخاب‌شده:", len(use), "| اقلامِ پوشش‌داده‌شده:", len({q["item"] for q in use}), flush=True)
with ThreadPoolExecutor(max_workers=6) as ex:
    R = [r for rs in ex.map(work, use) for r in rs]
json.dump(R, open(os.path.join(OUT, "expert_newq_recs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def agg(rows):
    c = [r["correctness"] for r in rows if r["correctness"] is not None]
    return {"n": len(rows), "fallback": float(np.mean([r["fallback"] for r in rows])) if rows else None,
            "expert_in_top5": float(np.mean([r["expert_in_top5"] for r in rows])) if rows else None,
            "correctness": float(np.mean(c)) if c else None,
            "correct_ge_0_7": float(np.mean([x >= 0.7 for x in c])) if c else None}


S = {"n_items": len(items), "n_questions": len(QS), "n_used": len(use),
     "n_items_covered": len({q["item"] for q in use}),
     "n_paraphrase_rejected": sum(q["is_paraphrase"] for q in QS),
     "sim_to_original_mean": float(np.mean([q["sim_to_original"] for q in use])),
     "sim_to_original_max": float(np.max([q["sim_to_original"] for q in use]))}
for cond in ("before", "after"):
    for kind in ("A", "B", "all"):
        S[f"{cond}_{kind}"] = agg([r for r in R if r["cond"] == cond and (kind == "all" or r["kind"] == kind)])
json.dump(S, open(os.path.join(OUT, "expert_newq_results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(S, ensure_ascii=False, indent=1))
