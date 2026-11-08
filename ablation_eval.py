# -*- coding: utf-8 -*-
import os, sys, json, time, re, random
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import dotenv; dotenv.load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
assert os.getenv("OPENAI_API_KEY")
import config, kg
_KG_GRAPH = kg.load_graph()
kg.load_graph = lambda path=None: _KG_GRAPH
print(f"KG graph cached: {_KG_GRAPH.number_of_edges()} edge")
import main   # e5 + SYSTEM_PROMPT + llm
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

OUT = os.path.join(config.BASE_DIR, "eval1000")
WORKERS = 6
random.seed(20260715)

emb = main.embeddings
VS = {
    "cr":   Chroma(collection_name="RAG_VDB", embedding_function=emb, persist_directory=config.PERSIST_DIR),
    "nocr": Chroma(collection_name="RAG_VDB_NOCTX", embedding_function=emb, persist_directory=config.PERSIST_DIR),
}
CONFIGS = {  # name -> (collection_key, use_kg)
    "full":  ("cr", True),
    "no_kg": ("cr", False),
    "no_cr": ("nocr", True),
    "none":  ("nocr", False),
}

data = json.load(open(os.path.join(OUT, "eval1000.json"), encoding="utf-8"))
singles = [d for d in data if d["type"] == "عادی"]
multis = [d for d in data if d["type"] == "چندپرشی"]
subset = random.sample(singles, 120) + random.sample(multis, 80)
random.shuffle(subset)
print(f"subset: {len(subset)} (120 عادی + 80 چندپرشی)")

def answer_cfg(q, ckey, use_kg):
    t0 = time.perf_counter()
    docs = VS[ckey].similarity_search(q, k=config.RETRIEVER_K)
    ret_sources = [os.path.basename(str((d.metadata or {}).get("source", ""))) for d in docs]
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    if use_kg:
        try:
            g = kg.graph_context(q)
            if g:
                context += f"\n\n---\n\nروابطِ گراف دانش:\n{g}"
        except Exception:
            pass
    system = SystemMessage(f"{main.SYSTEM_PROMPT}\n\nمتن مرجع:\n{context}")
    resp = main.llm.invoke([system, HumanMessage(q)])
    return resp.content, context, ret_sources, (time.perf_counter() - t0) * 1000

judge = ChatOpenAI(model="gpt-4o-mini", temperature=0, model_kwargs={"response_format": {"type": "json_object"}})
JSYS = (
    "تو داورِ دقیقِ ارزیابیِ یک سیستمِ پرسش‌وپاسخِ فارسی هستی. با توجه به «سؤال»، «متنِ مرجع»، "
    "«پاسخِ درست» و «پاسخِ سیستم»، سه امتیازِ اعشاریِ بین ۰ تا ۱ بده:\n"
    "• faithfulness: چه نسبتی از «پاسخِ سیستم» بر پایهٔ «متنِ مرجع» قابل‌استناد است؟\n"
    "• relevancy: «پاسخِ سیستم» چقدر مرتبط به «سؤال» است؟\n"
    "• correctness: «پاسخِ سیستم» چقدر با «پاسخِ درست» می‌خواند؟\n"
    'فقط JSON: {"faithfulness": x, "relevancy": x, "correctness": x}'
)

def judge_one(q, context, reference, answer):
    h = (f"سؤال: {q}\n\nمتنِ مرجع:\n{(context or '')[:2600]}\n\nپاسخِ درست: {reference}\n\nپاسخِ سیستم: {answer}")
    clip = lambda x: max(0.0, min(1.0, float(x)))
    for attempt in range(6):
        try:
            o = json.loads(judge.invoke([SystemMessage(JSYS), HumanMessage(h)]).content)
            return clip(o.get("faithfulness", 0)), clip(o.get("relevancy", 0)), clip(o.get("correctness", 0))
        except Exception as e:
            m = str(e).lower()
            time.sleep((4 + attempt * 3) if ("rate" in m or "429" in m) else 2)
    return None

def is_fallback(a):
    import unanswered
    return bool(unanswered.is_fallback(a))

tasks = [(cfg, item) for cfg in CONFIGS for item in subset]
print(f"tasks: {len(tasks)} ({len(CONFIGS)} configs × {len(subset)})")
done = [0]

def work(t):
    cfg, item = t
    ckey, use_kg = CONFIGS[cfg]
    q, ref, typ, gold = item["question"], item["answer"], item["type"], set(item.get("sources", []))
    try:
        ans, ctx, rs, lat = answer_cfg(q, ckey, use_kg)
        j = judge_one(q, ctx, ref, ans)
        f, rel, c = j if j else (None, None, None)
        rec = {"cfg": cfg, "type": typ, "question": q, "faithfulness": f, "relevancy": rel, "correctness": c,
               "semantic": None, "answer": ans, "reference": ref,
               "ctx_recall": 1.0 if (gold and any(s in gold for s in rs)) else 0.0,
               "fallback": 1.0 if is_fallback(ans) else 0.0,
               "hallucination": (None if f is None else (1.0 if f < 0.5 else 0.0)),
               "latency_ms": lat}
    except Exception as e:
        rec = {"cfg": cfg, "type": typ, "question": q, "error": f"{type(e).__name__}: {e}",
               "faithfulness": None, "relevancy": None, "correctness": None, "semantic": None,
               "answer": "", "reference": ref, "ctx_recall": 0.0, "fallback": 0.0,
               "hallucination": None, "latency_ms": 0.0}
    done[0] += 1
    if done[0] % 40 == 0:
        print(f"  ... {done[0]}/{len(tasks)}", flush=True)
    return rec

with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    recs = list(ex.map(work, tasks))

# شباهت معنایی e5 (دسته‌ای)
print("شباهتِ معنایی...")
A = np.array(emb.embed_documents([r["answer"] or "" for r in recs]))
R = np.array(emb.embed_documents([r["reference"] for r in recs]))
An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
for i, r in enumerate(recs):
    r["semantic"] = float(np.sum(An[i] * Rn[i]))

json.dump(recs, open(os.path.join(OUT, "ablation200_recs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

METS = ["faithfulness", "relevancy", "correctness", "semantic", "ctx_recall", "fallback", "hallucination", "latency_ms"]

def agg(sub):
    out = {}
    for m in METS:
        v = [x[m] for x in sub if x[m] is not None]
        out[m] = float(np.mean(v)) if v else 0.0
    out["n"] = len(sub)
    return out

summary = {}
for cfg in CONFIGS:
    cr = [r for r in recs if r["cfg"] == cfg]
    summary[cfg] = {"overall": agg(cr),
                    "عادی": agg([r for r in cr if r["type"] == "عادی"]),
                    "چندپرشی": agg([r for r in cr if r["type"] == "چندپرشی"])}

json.dump({"summary": summary, "n_tasks": len(recs),
           "fails": sum(1 for r in recs if r.get("error"))},
          open(os.path.join(OUT, "ablation_results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

import csv
key_mets = ["faithfulness", "correctness", "relevancy", "semantic", "ctx_recall", "fallback", "hallucination", "latency_ms"]
with open(os.path.join(OUT, "ablation_table.csv"), "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.writer(fp)
    w.writerow(["metric"] + list(CONFIGS.keys()))
    for m in key_mets:
        w.writerow([m] + [f"{summary[c]['overall'][m]:.4f}" for c in CONFIGS])

print("\n=== ablation (overall) ===")
print("metric".ljust(15) + "".join(c.ljust(10) for c in CONFIGS))
for m in key_mets:
    print(m.ljust(15) + "".join(f"{summary[c]['overall'][m]:.3f}".ljust(10) for c in CONFIGS))
print("\n=== correctness تفکیکِ نوع ===")
for c in CONFIGS:
    print(f"  {c:7s} عادی={summary[c]['عادی']['correctness']:.3f}  چندپرشی={summary[c]['چندپرشی']['correctness']:.3f}")
print("\n✓ ablation_results.json + ablation_table.csv")
