# -*- coding: utf-8 -*-
import json, os, re, sys, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"; os.environ["NO_PROXY"] = "*"
for k in ("HTTP_PROXY", "HTTPS_PROXY"): os.environ.pop(k, None)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(BASE); sys.path.insert(0, BASE)
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import dotenv; dotenv.load_dotenv(os.path.join(BASE, ".env"))
import config, kg
_KG = kg.load_graph(); kg.load_graph = lambda path=None: _KG
import main, unanswered
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

OUT = os.path.join(BASE, "eval1000")
emb = main.embeddings
VS = {"cr": Chroma(collection_name="RAG_VDB", embedding_function=emb, persist_directory=config.PERSIST_DIR),
      "nocr": Chroma(collection_name="RAG_VDB_NOCTX", embedding_function=emb, persist_directory=config.PERSIST_DIR)}
CONFIGS = {"full": ("cr", True), "no_kg": ("cr", False), "no_cr": ("nocr", True), "none": ("nocr", False)}
GEN = ChatOpenAI(model=main.llm.model_name, temperature=main.llm.temperature, timeout=60, max_retries=3)
judge = ChatOpenAI(model="gpt-4o-mini", temperature=0, timeout=60, max_retries=2,
                   model_kwargs={"response_format": {"type": "json_object"}})
# داور: همان دستورالعمل داوری آزمون حذفی (جدول ۵-۵)
JSYS = ("تو داورِ دقیقِ ارزیابیِ یک سیستمِ پرسش‌وپاسخِ فارسی هستی. با توجه به «سؤال»، «متنِ مرجع»، "
        "«پاسخِ درست» و «پاسخِ سیستم»، سه امتیازِ اعشاریِ بین ۰ تا ۱ بده:\n"
        "• faithfulness: چه نسبتی از «پاسخِ سیستم» بر پایهٔ «متنِ مرجع» قابل‌استناد است؟\n"
        "• relevancy: «پاسخِ سیستم» چقدر مرتبط به «سؤال» است؟\n"
        "• correctness: «پاسخِ سیستم» چقدر با «پاسخِ درست» می‌خواند؟\n"
        'فقط JSON: {"faithfulness": x, "relevancy": x, "correctness": x}')

def answer_cfg(q, ckey, use_kg):
    t0 = time.perf_counter()
    docs = VS[ckey].similarity_search(q, k=config.RETRIEVER_K)
    ctx = "\n\n---\n\n".join(d.page_content for d in docs)
    if use_kg:
        try:
            g = kg.graph_context(q)
            if g: ctx += "\n\n---\n\nروابطِ گراف دانش:\n" + g
        except Exception: pass
    for a in range(5):
        try:
            ans = GEN.invoke([SystemMessage(f"{main.SYSTEM_PROMPT}\n\nمتن مرجع:\n{ctx}"), HumanMessage(q)]).content; break
        except Exception: time.sleep(3 + 3 * a); ans = ""
    return ans, ctx, (time.perf_counter() - t0) * 1000

def judge_one(q, ctx, ref, ans):
    h = f"سؤال: {q}\n\nمتنِ مرجع:\n{(ctx or '')[:2600]}\n\nپاسخِ درست: {ref}\n\nپاسخِ سیستم: {ans}"
    clip = lambda x: max(0.0, min(1.0, float(x)))
    for a in range(6):
        try:
            o = json.loads(judge.invoke([SystemMessage(JSYS), HumanMessage(h)]).content)
            return clip(o.get("faithfulness", 0)), clip(o.get("relevancy", 0)), clip(o.get("correctness", 0))
        except Exception: time.sleep(3 + 3 * a)
    return None

_WS = re.compile(r"\s+"); _STOP = {"و", "به", "از", "را", "که", "با", "در", "این", "یک", "است", "های", "ها", "برای"}
_norm = lambda s: _WS.sub(" ", str(s).replace("‌", " ").replace("‏", "")).strip()
_toks = lambda s: {w for w in _norm(s).split() if len(w) >= 2 and w not in _STOP}
def present(e, t):
    et = _toks(e); return bool(et) and len(et & _toks(t)) / len(et) >= 0.6

QFILE = sys.argv[2] if len(sys.argv) > 2 else os.path.join(OUT, "agg_questions_docs.json")
TAG = sys.argv[3] if len(sys.argv) > 3 else "docs"
GQ = json.load(open(QFILE, encoding="utf-8"))
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0
if LIMIT: GQ = GQ[:LIMIT]
tasks = [(c, q) for c in CONFIGS for q in GQ]
done = [0]

def work(t):
    cfg, it = t; ckey, use_kg = CONFIGS[cfg]
    ans, ctx, lat = answer_cfg(it["question"], ckey, use_kg)
    j = judge_one(it["question"], ctx, it["answer"], ans)
    f, rel, c = j if j else (None, None, None)
    fb = 1.0 if unanswered.is_fallback(ans) else 0.0
    gold = it["gold_entities"] if isinstance(it["gold_entities"], list) else eval(it["gold_entities"])
    done[0] += 1
    if done[0] % 50 == 0: print(f"  {done[0]}/{len(tasks)}", flush=True)
    return {"cfg": cfg, "type": TAG, "subtype": it["type"], "question": it["question"], "reference": it["answer"],
            "answer": ans, "faithfulness": f, "relevancy": rel, "correctness": c, "fallback": fb,
            "hallucination": None if f is None else (1.0 if f < 0.5 else 0.0), "latency_ms": lat,
            "ctx_cov": float(np.mean([present(g, ctx) for g in gold])),
            "ans_cov": float(np.mean([present(g, ans) for g in gold]))}

with ThreadPoolExecutor(max_workers=6) as ex:
    G = list(ex.map(work, tasks))
json.dump(G, open(os.path.join(OUT, f"ablation300_{TAG}_recs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

B = json.load(open(os.path.join(OUT, "ablation200_recs.json"), encoding="utf-8"))   # ۲۰۰ پرسش عادی و چندگامی (ablation_eval.py)
METS = ["faithfulness", "correctness", "relevancy", "fallback", "hallucination", "latency_ms", "ctx_recall", "ctx_cov", "ans_cov"]

def agg(rows):
    out = {"n": len(rows)}
    ans = [r for r in rows if r.get("fallback") != 1.0]
    for m in METS:
        src = ans if m in ("faithfulness", "correctness", "relevancy", "hallucination") else rows
        v = [r[m] for r in src if r.get(m) is not None]
        out[m] = float(np.mean(v)) if v else None
    return out

S = {}
for cfg in CONFIGS:
    b = [r for r in B if r["cfg"] == cfg]; g = [r for r in G if r["cfg"] == cfg]
    S[cfg] = {"200": agg(b), "agg100": agg(g), "combined300": agg(b + g)}
json.dump(S, open(os.path.join(OUT, f"ablation300_{TAG}_results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for part in ("200", "agg100", "combined300"):
    print("==", part)
    for m in ["faithfulness", "correctness", "relevancy", "fallback", "hallucination", "ctx_recall", "ctx_cov", "ans_cov", "latency_ms"]:
        vals = [S[c][part][m] for c in CONFIGS]
        print("  %-14s" % m + "".join(("%10.3f" % v if v is not None else "%10s" % "-") for v in vals))
print("ستون‌ها:", list(CONFIGS))

