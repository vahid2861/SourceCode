# -*- coding: utf-8 -*-
import os, sys, json, time, argparse
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ThreadPoolExecutor
from langchain_core.messages import SystemMessage, HumanMessage
import config, unanswered
import main   # e5 + vectorstore + graph آماده می‌شود

IN = os.path.join(config.BASE_DIR, "eval1000", "eval1000.json")
OUT = os.path.join(config.BASE_DIR, "eval1000", "eval1000_answers.jsonl")
WORKERS = 8

def eval_answer(q):
    t0 = time.perf_counter()
    if main._is_pure_greeting(q):
        return {"answer": main.GREETING_REPLY, "context": "", "ret_texts": [],
                "ret_sources": [], "direct": False, "latency_ms": (time.perf_counter() - t0) * 1000}
    gfut = main.graph_context_async(q)
    qvec = main.embeddings.embed_query(q)
    docs = main.vectorstore.similarity_search(q, k=config.RETRIEVER_K)
    ret_sources = [os.path.basename(str((d.metadata or {}).get("source", ""))) for d in docs]
    ret_texts = [d.page_content for d in docs]
    edocs = main._expand_parents(docs)
    context = main._format_docs(edocs)
    if gfut is not None:
        try:
            gctx = gfut.result(timeout=60)
            if gctx:
                context = f"{context}\n\n---\n\n{gctx}"
        except Exception:
            pass
    system = SystemMessage(f"{main.SYSTEM_PROMPT}\n\nمتن مرجع:\n{context}")
    resp = main.llm.invoke([system, HumanMessage(q)])
    return {"answer": resp.content, "context": context, "ret_texts": ret_texts,
            "ret_sources": ret_sources, "direct": False, "latency_ms": (time.perf_counter() - t0) * 1000}

def run(limit=None):
    data = json.load(open(IN, encoding="utf-8"))
    if limit:
        data = data[:limit]
    print(f"سؤال‌ها: {len(data)} | k={config.RETRIEVER_K} | backend={config.EMBED_BACKEND}")
    # پیش‌گرم‌کردن کش (تک‌نخی) تا در حالت موازی رقابت نوشتن پیش نیاید
    _ = eval_answer(data[0]["question"])
    print("warm-up ok")

    done = [0]

    def work(item):
        try:
            r = eval_answer(item["question"])
            r["fallback"] = bool(unanswered.is_fallback(r["answer"]))
        except Exception as e:
            r = {"answer": "", "context": "", "ret_texts": [], "ret_sources": [],
                 "direct": False, "latency_ms": 0, "fallback": False, "error": f"{type(e).__name__}: {e}"}
        rec = {"id": item["id"], "type": item["type"], "question": item["question"],
               "reference": item["answer"], "gold_sources": item.get("sources", [])}
        rec.update(r)
        done[0] += 1
        if done[0] % 25 == 0:
            print(f"  ... {done[0]}/{len(data)}", flush=True)
        return rec

    results = [None] * len(data)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for i, rec in zip(range(len(data)), ex.map(work, data)):
            results[i] = rec

    results.sort(key=lambda r: r["id"])
    with open(OUT, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_fb = sum(1 for r in results if r.get("fallback"))
    n_err = sum(1 for r in results if r.get("error"))
    avg_lat = sum(r.get("latency_ms", 0) for r in results) / max(1, len(results))
    print(f"\n✓ {len(results)} پاسخ ذخیره شد → {OUT}")
    print(f"  fallback={n_fb} | errors={n_err} | avg latency={avg_lat:.0f}ms")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run(a.limit)
