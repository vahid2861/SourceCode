# -*- coding: utf-8 -*-
# Section-level (MMCA) vs document-level chunking choice (thesis section 5-4-3).
# Document-level: one method (structure-aware or parent-child) per whole document, chosen on one half of the
# questions and evaluated on the other (2-fold, 5 random splits). Rank metrics MRR@k and nDCG@k at document level.
# Thesis numbers are in res["thesis_981"] (questions whose only source is an expert entry excluded).
import json, os, sys, random, collections
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import config, embed_factory
from langchain_chroma import Chroma

OUT = os.path.join(config.BASE_DIR, "chunk_ablation")
K = config.RETRIEVER_K
emb = embed_factory.get_embeddings()
PARENTS = {}
for k, v in json.load(open(os.path.join(OUT, "parent_map.json"), encoding="utf-8")).items():
    src, pid = k.rsplit("#", 1); PARENTS[(src, int(pid))] = v
ns = lambda s: os.path.basename(str(s)).strip()

def load(coll):
    vs = Chroma(collection_name=coll, embedding_function=emb, persist_directory=config.PERSIST_DIR)
    g = vs._collection.get(include=["embeddings", "metadatas", "documents"])
    E = np.asarray(g["embeddings"], dtype=np.float32); E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    return E, g["documents"], [m or {} for m in g["metadatas"]]

data = json.load(open(os.path.join(config.BASE_DIR, "eval1000", "eval1000.json"), encoding="utf-8"))
QT = np.array([d["type"] for d in data])
print("questions", len(data), collections.Counter(QT), flush=True)
QV = np.asarray(emb.embed_documents(["query: "+d["question"] for d in data]) if False else [emb.embed_query(d["question"]) for d in data], dtype=np.float32)
QV /= np.linalg.norm(QV, axis=1, keepdims=True) + 1e-12
GA = np.asarray(emb.embed_documents([d["answer"] for d in data]), dtype=np.float32); GA /= np.linalg.norm(GA, axis=1, keepdims=True) + 1e-12
GOLD = [{ns(s) for s in (d.get("sources") or [])} for d in data]

items = []; agent_mode = collections.defaultdict(collections.Counter); agent_role = collections.defaultdict(collections.Counter)
for kind, coll in (("struct", "CHUNK_STRUCT2"), ("parent", "CHUNK_PARENT2"), ("agent", "RAG_VDB_NOCTX")):
    E, D, M = load(coll)
    for i in range(len(D)):
        src = M[i].get("source", "")
        pk = (src, int(M[i].get("pid", -1))) if kind == "parent" else None
        txt = PARENTS.get(pk, D[i]) if kind == "parent" else D[i]
        if kind == "agent":
            agent_mode[ns(src)][M[i].get("chunk_mode")] += 1; agent_role[ns(src)][M[i].get("role")] += 1
        items.append((kind, E[i], ns(src), txt, pk))
EM = np.stack([it[1] for it in items])
KIND = np.array([it[0] for it in items]); DOC = np.array([it[2] for it in items])
docs = sorted(set(DOC[KIND == "struct"]) | set(DOC[KIND == "parent"]))
uniq = sorted(set(it[3] for it in items)); tix = {t: i for i, t in enumerate(uniq)}
TE = np.asarray(emb.embed_documents(uniq), dtype=np.float32); TE /= np.linalg.norm(TE, axis=1, keepdims=True) + 1e-12
TIX = np.array([tix[it[3]] for it in items])
COV = np.clip(TE @ GA.T, 0, 1); SIMS = EM @ QV.T
NQ = len(data)

def run(mask):
    idx = np.where(mask)[0]
    R = np.zeros((5, NQ))   # hit, mrr, ndcg, cov_max, cov_mean
    for q in range(NQ):
        s = SIMS[idx, q]
        order = idx[np.lexsort((np.arange(s.size), -s))[:K]]
        texts, srcs, seen = [], [], set()
        for i in order:
            pk = items[i][4]
            if pk is not None:
                if pk in seen: continue
                seen.add(pk)
            texts.append(TIX[i]); srcs.append(items[i][2])
        rank = next((r + 1 for r, s_ in enumerate(srcs) if s_ in GOLD[q]), None)
        if rank:
            R[0, q] = 1; R[1, q] = 1.0 / rank; R[2, q] = 1.0 / np.log2(rank + 1)
        c = COV[texts, q]; R[3, q] = c.max(); R[4, q] = c.mean()
    return R

def mask_for(choice):
    m = np.zeros(len(items), bool)
    for d, k in choice.items(): m |= (DOC == d) & (KIND == k)
    return m
NAMES = ["src_hit", "mrr", "ndcg", "cov_max", "cov_mean"]
def summ(R, qs=None):
    qs = np.arange(NQ) if qs is None else qs
    return {n: round(float(R[i, qs].mean()), 4) for i, n in enumerate(NAMES)} | {"n": int(len(qs))}
score = lambda R, qs: R[0, qs].mean() + R[3, qs].mean()

def ascent(qs, start):
    best = dict(start); bR = run(mask_for(best)); bs = score(bR, qs); imp = True; rounds = 0
    while imp and rounds < 10:
        imp = False; rounds += 1
        for d in docs:
            c2 = dict(best); c2[d] = "struct" if best[d] == "parent" else "parent"
            R2 = run(mask_for(c2)); s2 = score(R2, qs)
            if s2 > bs + 1e-9: best, bR, bs, imp = c2, R2, s2, True
    return best

runs = {}
runs["mmca"] = run(KIND == "agent")
runs["mmca_no_expert_kb"] = run((KIND == "agent") & (DOC != "unanswered_kb"))
runs["struct_all"] = run(mask_for({d: "struct" for d in docs}))
runs["parent_all"] = run(mask_for({d: "parent" for d in docs}))
ALL = np.arange(NQ)
start = {d: "parent" for d in docs}
oracle = ascent(ALL, start); runs["perdoc_oracle"] = run(mask_for(oracle))
print("oracle choice", oracle, flush=True)
# fair per-doc: choose on one half, evaluate on the other (2-fold, 5 random splits)
rng = random.Random(20261122); cv = []
for rep in range(5):
    perm = list(range(NQ)); rng.shuffle(perm); A, B = np.array(sorted(perm[:NQ//2])), np.array(sorted(perm[NQ//2:]))
    R = np.zeros((5, NQ))
    for tr, te in ((A, B), (B, A)):
        ch = ascent(tr, start); R[:, te] = run(mask_for(ch))[:, te]
    cv.append(R)
runs["perdoc_cv"] = np.mean(cv, axis=0)

res = {"k": K, "overall": {n: summ(R) for n, R in runs.items()}}
res["by_qtype"] = {t: {n: summ(R, np.where(QT == t)[0]) for n, R in runs.items()} for t in sorted(set(QT))}
# document groups: from the agent's own decisions
grp = {}
for d in docs:
    m = agent_mode[d]; st, pc = m.get("structure", 0), m.get("parent_child", 0)
    grp[d] = "mixed" if st and pc else ("structure_only" if st else "parent_only")
res["doc_groups"] = {d: {"group": grp[d], "agent_modes": dict(agent_mode[d]), "roles": {str(k): v for k, v in agent_role[d].items()}} for d in docs}
gq = collections.defaultdict(list)
for q in range(NQ):
    gs = {grp.get(s) for s in GOLD[q] if s in grp}
    gq["mixed" if "mixed" in gs else (gs.pop() if len(gs) == 1 else "other")].append(q)
res["by_docgroup"] = {g: {n: summ(R, np.array(qs)) for n, R in runs.items()} for g, qs in gq.items()}
tq = [q for q in range(NQ) if any(agent_role[s].get("table_row") for s in GOLD[q])]
res["table_docs"] = {n: summ(R, np.array(tq)) for n, R in runs.items()}
res["oracle_choice"] = oracle
# thesis section 5-4-3: drop the questions whose only source is an expert entry (not present in the document-level indexes)
keep = np.array([any(s.endswith(".pdf") for s in g) for g in GOLD])
res["thesis_981"] = {"n": int(keep.sum()),
                     "section_level": summ(runs["mmca_no_expert_kb"], np.where(keep)[0]),
                     "document_level_cv": summ(runs["perdoc_cv"], np.where(keep)[0]),
                     "section_better": int((runs["mmca_no_expert_kb"][1, keep] > runs["perdoc_cv"][1, keep] + 1e-9).sum()),
                     "document_better": int((runs["mmca_no_expert_kb"][1, keep] < runs["perdoc_cv"][1, keep] - 1e-9).sum())}
np.save(os.path.join(OUT, "perdoc1000_runs.npy"), {k: v for k, v in runs.items()}, allow_pickle=True)
json.dump(res, open(os.path.join(OUT, "perdoc_vs_mmca_1000.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(res["thesis_981"], ensure_ascii=False, indent=1)); print("done")
