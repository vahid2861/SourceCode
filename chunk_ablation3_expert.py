# -*- coding: utf-8 -*-
# Table 5-3: eight chunking methods on 300 questions (k=5); the expert-answer entries are given to every method (fair comparison).
import csv
import json
import os
import random
import sys

sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import config
import embed_factory
from langchain_chroma import Chroma

OUT = os.path.join(config.BASE_DIR, "chunk_ablation")
K = config.RETRIEVER_K
random.seed(20260715)

emb = embed_factory.get_embeddings()
print("e5 آماده شد", flush=True)

COLLECTIONS = {"agent": "RAG_VDB_NOCTX", "struct": "CHUNK_STRUCT2", "parent": "CHUNK_PARENT2",
               "fixed": "CHUNK_FIXED", "overlap": "CHUNK_OVERLAP", "sliding": "CHUNK_SLIDING",
               "recursive": "CHUNK_RECURSIVE", "semantic": "CHUNK_SEMANTIC"}
ORDER = ["agent", "struct", "parent", "fixed", "overlap", "sliding", "recursive", "semantic"]

PARENTS = {}
pmap = os.path.join(OUT, "parent_map.json")
if os.path.exists(pmap):
    for k, v in json.load(open(pmap, encoding="utf-8")).items():
        src, pid = k.rsplit("#", 1)
        PARENTS[(src, int(pid))] = v
print("والدهای بارگذاری‌شده:", len(PARENTS), flush=True)

def _norm_src(s):
    return os.path.basename(str(s)).strip()

def load(coll):
    vs = Chroma(collection_name=coll, embedding_function=emb, persist_directory=config.PERSIST_DIR)
    got = vs._collection.get(include=["embeddings", "metadatas", "documents"])
    E = np.asarray(got["embeddings"], dtype=np.float32)
    E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    return E, got["documents"], got["metadatas"]

STORE = {}
for name in ORDER:
    E, D, M = load(COLLECTIONS[name])
    STORE[name] = (E, D, M)
    sizes = np.array([len(d) for d in D])
    print("  %-10s %5d بردار | میانگین %.0f نویسه" % (name, len(D), sizes.mean()), flush=True)

# --- variant: give the expert-answer entries (source=unanswered_kb, only in the agent index) to every method ---
Ea, Da, Ma = STORE["agent"]
XI = [i for i, m in enumerate(Ma) if _norm_src((m or {}).get("source", "")) == "unanswered_kb"]
print("expert entries:", len(XI), flush=True)
for name in ORDER:
    if name == "agent": continue
    E, D, M = STORE[name]
    xm = [dict(Ma[i] or {}, pid=-1000 - j) for j, i in enumerate(XI)]   # unique pid so parent dedup keeps them
    STORE[name] = (np.vstack([E, Ea[XI]]), list(D) + [Da[i] for i in XI], list(M) + xm)

# ─── مجموعه‌ی ارزیابی: ۳۰۰ پرسش متوازن از مجموعه‌ی هزارتایی ───
data = json.load(open(os.path.join(config.BASE_DIR, "eval1000", "eval1000.json"), encoding="utf-8"))
singles = [d for d in data if d["type"] == "عادی"]
multis = [d for d in data if d["type"] == "چندپرشی"]
subset = random.sample(singles, min(200, len(singles))) + random.sample(multis, min(100, len(multis)))
random.shuffle(subset)
print("زیرمجموعهٔ ارزیابی:", len(subset), flush=True)

QV = np.asarray([emb.embed_query(d["question"]) for d in subset], dtype=np.float32)
QV /= (np.linalg.norm(QV, axis=1, keepdims=True) + 1e-12)
GA = np.asarray(emb.embed_documents([d["answer"] for d in subset]), dtype=np.float32)
GA /= (np.linalg.norm(GA, axis=1, keepdims=True) + 1e-12)
print("بردارهای پرسش و پاسخِ طلایی آماده شد", flush=True)

def topk_exact(sims, k):
    idx = np.lexsort((np.arange(sims.size), -sims))
    return idx[:k]

def evaluate(name):
    E, D, M = STORE[name]
    per = []
    for qi in range(len(subset)):
        sims = E @ QV[qi]
        if name != "parent":
            top = topk_exact(sims, K)
            texts = [D[i] for i in top]
            srcs = [_norm_src((M[i] or {}).get("source", "")) for i in top]
        else:
            top = topk_exact(sims, K)          # همان بودجه‌ی k فرزند
            texts, srcs, seen = [], [], set()
            for i in top:
                m = M[i] or {}
                key = (m.get("source", ""), int(m.get("pid", -1)))
                if key in seen:
                    continue
                seen.add(key)
                texts.append(PARENTS.get(key, D[i]))
                srcs.append(_norm_src(key[0]))
        gold = {_norm_src(s) for s in (subset[qi].get("sources") or [])}
        hit = 1.0 if (gold and any(s in gold for s in srcs)) else 0.0
        TV = np.asarray(emb.embed_documents(texts), dtype=np.float32)
        TV /= (np.linalg.norm(TV, axis=1, keepdims=True) + 1e-12)
        sim2 = np.clip(TV @ GA[qi], 0.0, 1.0)
        per.append({"type": subset[qi]["type"], "src_hit": hit, "expert_q": "unanswered_kb" in gold,
                    "cov_max": float(sim2.max()), "cov_mean": float(sim2.mean()),
                    "n_ctx": len(texts), "ctx_chars": float(np.mean([len(t) for t in texts]))})
    return per

METS = ["src_hit", "cov_max", "cov_mean", "n_ctx", "ctx_chars"]

def agg(rows):
    return {m: (float(np.mean([r[m] for r in rows])) if rows else 0.0) for m in METS} | {"n": len(rows)}

summary = {}
for name in ORDER:
    per = evaluate(name)
    E, D, _ = STORE[name]
    sizes = np.array([len(d) for d in D])
    summary[name] = {
        "overall": agg(per) | {"n_chunks": int(len(D)), "mean_chars": float(sizes.mean())},
        "عادی": agg([r for r in per if r["type"] == "عادی"]),
        "چندگامی": agg([r for r in per if r["type"] == "چندپرشی"]),
        "drop_expert_q": agg([r for r in per if not r["expert_q"]]),
        "expert_q_only": agg([r for r in per if r["expert_q"]]),
    }
    o = summary[name]["overall"]
    print("  %-10s اصابت سند=%.4f  پوشش‌بیشینه=%.4f  پوشش‌میانگین=%.4f  "
          "قطعه=%d  ~%.0fنویسه  زمینه=%.1f تکه/%.0f نویسه"
          % (name, o["src_hit"], o["cov_max"], o["cov_mean"], o["n_chunks"],
             o["mean_chars"], o["n_ctx"], o["ctx_chars"]), flush=True)

json.dump({"summary": summary, "k": K, "n_eval": len(subset), "order": ORDER,
           "search": "exact (brute-force cosine)"},
          open(os.path.join(OUT, "chunk_ablation3_expert_results.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)

with open(os.path.join(OUT, "chunk_ablation3_expert_table.csv"), "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.writer(fp)
    w.writerow(["metric"] + ORDER)
    for m in ["src_hit", "cov_max", "cov_mean", "n_chunks", "mean_chars", "n_ctx", "ctx_chars"]:
        w.writerow([m] + ["%.4f" % summary[c]["overall"][m] for c in ORDER])
print("\n✓ chunk_ablation3_expert_results.json + chunk_ablation3_expert_table.csv", flush=True)
