# -*- coding: utf-8 -*-
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["NO_PROXY"] = "*"
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(BASE); sys.path.insert(0, BASE)
import numpy as np
import config, embed_factory
from langchain_chroma import Chroma
emb = embed_factory.get_embeddings()
VS = {"cr": Chroma(collection_name="RAG_VDB", embedding_function=emb, persist_directory=config.PERSIST_DIR),
      "nocr": Chroma(collection_name="RAG_VDB_NOCTX", embedding_function=emb, persist_directory=config.PERSIST_DIR)}
CFG = {"full": "cr", "no_kg": "cr", "no_cr": "nocr", "none": "nocr"}
AQ = json.load(open("eval1000/agg_questions_docs.json", encoding="utf-8"))
gold = {q["question"]: set(q["sources"]) for q in AQ}
rec = {}
for q in AQ:
    for k, vs in VS.items():
        docs = vs.similarity_search(q["question"], k=config.RETRIEVER_K)
        rec[(q["question"], k)] = 1.0 if any(os.path.basename(str(d.metadata.get("source", ""))) in gold[q["question"]] for d in docs) else 0.0
G = json.load(open("eval1000/ablation300_docs_recs.json", encoding="utf-8"))
for r in G: r["ctx_recall"] = rec[(r["question"], CFG[r["cfg"]])]
B = json.load(open("eval1000/ablation200_recs.json", encoding="utf-8"))
ALL = B + G
Q = lambda rows, c: {r["question"]: r for r in rows if r["cfg"] == c}
by = {c: Q(ALL, c) for c in CFG}
common = [q for q in by["full"] if all(q in by[c] and by[c][q]["fallback"] != 1 and by[c][q]["correctness"] is not None for c in CFG)]

def mean(v): v = [x for x in v if x is not None]; return float(np.mean(v)) if v else None

T = {}
for c in CFG:
    rows = list(by[c].values()); ans = [r for r in rows if r["fallback"] != 1]
    agg = [r for r in G if r["cfg"] == c]
    T[c] = {"faithfulness": mean([r["faithfulness"] for r in ans]), "correctness": mean([r["correctness"] for r in ans]),
            "relevancy": mean([r["relevancy"] for r in ans]), "ctx_recall": mean([r["ctx_recall"] for r in rows]),
            "fallback": mean([r["fallback"] for r in rows]), "hallucination": mean([r["hallucination"] for r in ans]),
            "latency_s": mean([r["latency_ms"] for r in rows]) / 1000,
            "correctness_common": mean([by[c][q]["correctness"] for q in common]),
            "agg_ctx_cov": mean([r["ctx_cov"] for r in agg]), "agg_fallback": mean([r["fallback"] for r in agg]),
            "n": len(rows)}
T["n_common"] = len(common)
json.dump(T, open("eval1000/ablation300_final.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for m in ["faithfulness", "correctness", "relevancy", "ctx_recall", "fallback", "hallucination", "latency_s", "correctness_common", "agg_ctx_cov", "agg_fallback", "n"]:
    print("%-20s" % m + "".join("%9.3f" % T[c][m] for c in CFG))
print("common questions:", len(common))
