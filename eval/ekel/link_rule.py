# -*- coding: utf-8 -*-
"""Which linking rule (expert answer → dependent documents) gives the best precision at full recall?
Tune on set T (the same 140 as expiry_test, seed 7), validate on a disjoint set V (next 10 per doc)."""
import os, sys, json, random, collections
sys.stdout.reconfigure(encoding="utf-8")
THESIS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
SB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sandbox2")
sys.path.insert(0, THESIS); os.chdir(THESIS)
import shutil
if not os.path.exists(os.path.join(SB, "Chroma_DB", "chroma.sqlite3")):  # read-only sandbox copy; the real DB is never opened
    os.makedirs(SB, exist_ok=True)
    shutil.copytree(os.path.join(THESIS, "Chroma_DB"), os.path.join(SB, "Chroma_DB"), dirs_exist_ok=True)
import config
config.PERSIST_DIR = os.path.join(SB, "Chroma_DB")
import embed_factory
from langchain_chroma import Chroma
vs = Chroma(persist_directory=config.PERSIST_DIR, collection_name=config.COLLECTION_NAME,
            embedding_function=embed_factory.get_embeddings())
# restore the deleted doc's absence is irrelevant: use only docs that still have chunks
ev = json.load(open(os.path.join(THESIS, "eval1000", "eval1000.json"), encoding="utf-8"))
docs = sorted(os.listdir(os.path.join(THESIS, "Documents")))
by_doc = collections.defaultdict(list)
for e in ev:
    s = e.get("sources") or []
    if len(s) == 1 and s[0] in docs:
        by_doc[s[0]].append(e)
rng = random.Random(7)
T, V = [], []
for d in sorted(by_doc):
    items = by_doc[d][:]; rng.shuffle(items)
    T += [(d, x) for x in items[:10]]; V += [(d, x) for x in items[10:20]]

present = {d for d in docs if vs._collection.get(where={"source": d}, limit=1)["ids"]}
print("docs with chunks in sandbox:", len(present), "of", len(docs))

def doc_scores(text, k=20):
    best = {}
    for doc, dist in vs.similarity_search_with_score(text, k=k):
        src = os.path.basename(str((doc.metadata or {}).get("source", "")))
        if not src or src == "unanswered_kb":
            continue
        best[src] = min(best.get(src, 9), dist)
    return sorted(best.items(), key=lambda t: t[1])

def feats(S):
    out = []
    for d, x in S:
        if d not in present:
            continue
        out.append((d, doc_scores(f"سؤال: {x['question']}\nپاسخ: {x['answer']}")))
    return out
FT, FV = feats(T), feats(V)

def current(sc):          # = kb_agent._related_sources: top-3 distinct docs inside the top-6 chunks
    return None
def topn(sc, n): return [s for s, _ in sc[:n]]
def margin(sc, m):
    if not sc: return []
    b = sc[0][1]
    return [s for s, dd in sc if dd <= b + m][:3]

def evaluate(F, rule):
    hit = links = 0
    for d, sc in F:
        L = rule(sc); links += len(L); hit += d in L
    return {"recall": round(hit / len(F), 3), "precision": round(hit / links, 3) if links else 0,
            "mean_links": round(links / len(F), 2), "missed": len(F) - hit}

# reproduce the current rule exactly (k=6 chunk window, top-3 docs)
def cur_rule_text(F_src):
    pass
res = {"n_T": len(FT), "n_V": len(FV)}
for n in (1, 2, 3):
    res[f"top{n}"] = {"T": evaluate(FT, lambda sc, n=n: topn(sc, n)), "V": evaluate(FV, lambda sc, n=n: topn(sc, n))}
grid = [round(0.005 * i, 3) for i in range(0, 41)]
tune = []
for m in grid:
    r = evaluate(FT, lambda sc, m=m: margin(sc, m)); tune.append((m, r))
full = [(m, r) for m, r in tune if r["missed"] == 0]
best_m = min(full, key=lambda t: t[1]["mean_links"])[0] if full else None
res["margin_tuning_T"] = {str(m): r for m, r in tune}
res["chosen_margin"] = best_m
if best_m is not None:
    res["margin_chosen"] = {"T": evaluate(FT, lambda sc: margin(sc, best_m)), "V": evaluate(FV, lambda sc: margin(sc, best_m))}
    # one step safer (next grid value) for robustness
    m2 = round(best_m + 0.01, 3)
    res["margin_plus_0.01"] = {"m": m2, "T": evaluate(FT, lambda sc: margin(sc, m2)), "V": evaluate(FV, lambda sc: margin(sc, m2))}
json.dump(res, open(os.path.join(os.path.dirname(SB), "link_rule_results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in res.items():
    if k != "margin_tuning_T": print(k, v)
print("tuning (m: recall/prec/links):", [(m, r["recall"], r["precision"], r["mean_links"]) for m, r in tune[::4]])
