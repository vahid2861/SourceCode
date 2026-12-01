# -*- coding: utf-8 -*-
# LlamaIndex default configuration (CHUNK_LLAMADEF) on the same 300 questions as chunk_ablation3_expert.py.
# "with_expert" adds the expert-answer entries, as given to every method in Table 5-3 (thesis value: 0.827).
import os, sys, json, random
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, config, embed_factory
from langchain_chroma import Chroma
emb = embed_factory.get_embeddings(); K = config.RETRIEVER_K
ns = lambda s: os.path.basename(str(s)).strip()
def load(c):
    g = Chroma(collection_name=c, embedding_function=emb, persist_directory=config.PERSIST_DIR)._collection.get(include=["embeddings","metadatas","documents"])
    E = np.asarray(g["embeddings"], dtype=np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True)
    return E, g["documents"], [m or {} for m in g["metadatas"]]
E, D, M = load("CHUNK_LLAMADEF"); Ea, Da, Ma = load("RAG_VDB_NOCTX")
XI = [i for i, m in enumerate(Ma) if ns(m.get("source","")) == "unanswered_kb"]
random.seed(20260715)
data = json.load(open("eval1000/eval1000.json", encoding="utf-8"))
singles = [d for d in data if d["type"] == "عادی"]; multis = [d for d in data if d["type"] == "چندپرشی"]
subset = random.sample(singles, 200) + random.sample(multis, 100); random.shuffle(subset)
QV = np.asarray([emb.embed_query(d["question"]) for d in subset], dtype=np.float32); QV /= np.linalg.norm(QV, axis=1, keepdims=True)
GA = np.asarray(emb.embed_documents([d["answer"] for d in subset]), dtype=np.float32); GA /= np.linalg.norm(GA, axis=1, keepdims=True)
res = {}
for label, (EE, DD, MM) in (("orig", (E, D, M)), ("with_expert", (np.vstack([E, Ea[XI]]), list(D)+[Da[i] for i in XI], list(M)+[Ma[i] for i in XI]))):
    hits, cov = [], []
    for q, d in enumerate(subset):
        top = np.lexsort((np.arange(len(DD)), -(EE @ QV[q])))[:K]
        gold = {ns(s) for s in d.get("sources") or []}
        hits.append(1 if gold & {ns(MM[i].get("source","")) for i in top} else 0)
        tv = np.asarray(emb.embed_documents([DD[i] for i in top]), dtype=np.float32); tv /= np.linalg.norm(tv, axis=1, keepdims=True)
        cov.append(float(np.clip(tv @ GA[q], 0, 1).max()))
    res[label] = {"src_hit": round(float(np.mean(hits)), 4), "cov_max": round(float(np.mean(cov)), 4), "n": len(subset)}
    print(label, "hit %.4f cov_max %.4f" % (np.mean(hits), np.mean(cov)), flush=True)
json.dump(res, open(os.path.join("eval1000", "llama_expert_baseline.json"), "w", encoding="utf-8"), indent=1)
