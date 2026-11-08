# -*- coding: utf-8 -*-
import os, sys, json, time, random, statistics
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"; os.environ["NO_PROXY"] = "*"
for k in ("HTTP_PROXY", "HTTPS_PROXY"): os.environ.pop(k, None)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(BASE); sys.path.insert(0, BASE)
from concurrent.futures import ThreadPoolExecutor
import dotenv; dotenv.load_dotenv(os.path.join(BASE, ".env"))
import config, kg
_G = kg.load_graph(); kg.load_graph = lambda path=None: _G
import main
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
GEN = ChatOpenAI(model=main.llm.model_name, temperature=main.llm.temperature, timeout=60, max_retries=3)
data = json.load(open("eval1000/eval1000.json", encoding="utf-8"))
random.seed(20260715)
singles = [d for d in data if d["type"] == "عادی"]; multis = [d for d in data if d["type"] == "چندپرشی"]
subset = random.sample(singles, 120) + random.sample(multis, 80); random.shuffle(subset)
Q = [d["question"] for d in subset] + [q["question"] for q in json.load(open("eval1000/agg_questions_docs.json", encoding="utf-8"))]
VS = {"cr": Chroma(collection_name="RAG_VDB", embedding_function=main.embeddings, persist_directory=config.PERSIST_DIR),
      "nocr": Chroma(collection_name="RAG_VDB_NOCTX", embedding_function=main.embeddings, persist_directory=config.PERSIST_DIR)}
CFG = {"full": ("cr", True), "no_kg": ("cr", False), "no_cr": ("nocr", True), "none": ("nocr", False)}

def one(q, ckey, use_kg):
    for a in range(4):
        try:
            t0 = time.perf_counter()
            f = main.graph_context_async(q) if use_kg else None
            docs = VS[ckey].similarity_search(q, k=config.RETRIEVER_K)
            ctx = "\n\n---\n\n".join(d.page_content for d in docs)
            if f is not None:
                try:
                    g = f.result(timeout=60)
                    if g: ctx += f"\n\n---\n\nروابطِ گراف دانش:\n{g}"
                except Exception: pass
            GEN.invoke([SystemMessage(f"{main.SYSTEM_PROMPT}\n\nمتن مرجع:\n{ctx}"), HumanMessage(q)])
            return (time.perf_counter() - t0) * 1000
        except Exception:
            time.sleep(10 * (a + 1))
    return None

out = {}
for cfg, (ckey, use_kg) in CFG.items():
    config.USE_KNOWLEDGE_GRAPH = use_kg
    with ThreadPoolExecutor(max_workers=3) as ex:
        lats = [x for x in ex.map(lambda q: one(q, ckey, use_kg), Q) if x]
    out[cfg] = {"n": len(lats), "mean_ms": statistics.mean(lats), "median_ms": statistics.median(lats),
                "mean_200_ms": statistics.mean(lats[:200]) if len(lats) >= 200 else None}
    print(cfg, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in out[cfg].items()}, flush=True)
config.USE_KNOWLEDGE_GRAPH = True
json.dump(out, open("eval1000/timing300.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("DONE")
