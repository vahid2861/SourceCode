# -*- coding: utf-8 -*-
"""EKEL auto-expiry test (no LLM). Runs on a SANDBOX copy of Chroma/Documents/Excel/KG.

Ground truth: eval1000 single-source questions; the reference answer acts as the expert answer,
and its gold document is the true dependency.
  Part A: ingest N expert entries via kb_agent.sync_answered_to_kb → dependency linking (related_sources)
  Part B: per document, which entries flag_stale_for_source would flag → precision / recall vs gold
  Part C: end-to-end via doc_agent.sync_once: (1) delete a document, (2) change a document
          (re-ingest replaced by a no-op because it needs an LLM; the flagging path is unchanged)
          → status, vector removal, retrievability, latency
  Part D: expert re-approval → back in KB
"""
import os, sys, json, time, shutil, random, collections
sys.stdout.reconfigure(encoding="utf-8")
THESIS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
SB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sandbox")
sys.path.insert(0, THESIS)
os.chdir(THESIS)

# ---------- sandbox ----------
if os.path.exists(SB):
    shutil.rmtree(SB)
os.makedirs(SB)
shutil.copytree(os.path.join(THESIS, "Chroma_DB"), os.path.join(SB, "Chroma_DB"))
shutil.copytree(os.path.join(THESIS, "Documents"), os.path.join(SB, "Documents"))
for f in ("doc_index.json", "kg_graph.json"):
    if os.path.exists(os.path.join(THESIS, f)):
        shutil.copy(os.path.join(THESIS, f), os.path.join(SB, f))

import config
config.PERSIST_DIR = os.path.join(SB, "Chroma_DB")
config.DOCUMENTS_DIR = os.path.join(SB, "Documents")
config.DOC_INDEX_PATH = os.path.join(SB, "doc_index.json")
config.KG_PATH = os.path.join(SB, "kg_graph.json")
config.EXCEL_PATH = os.path.join(SB, "unanswered_test.xlsx")
config.EMB_CACHE_PATH = os.path.join(SB, "emb.pkl")
config.CONFLICT_CHECK_ENABLED = False  # this test isolates expiry; the conflict guard is tested in conflict_test.py

import unanswered, kb_agent, doc_agent, main  # noqa: E402  (main opens the sandbox Chroma)
OLD_RULE = "--old-rule" in sys.argv
if OLD_RULE:  # previous linking rule (thesis 5-6-3 baseline): the three nearest documents among six nearest chunks
    def _related_sources_old(vs, text, top=3):
        try:
            docs = vs.similarity_search(text, k=6)
        except Exception:
            return []
        seen, out = set(), []
        for d in docs:
            src = os.path.basename(str((d.metadata or {}).get("source", "")))
            if not src or src == "unanswered_kb" or src in seen:
                continue
            seen.add(src); out.append(src)
            if len(out) >= top:
                break
        return out
    kb_agent._related_sources = _related_sources_old
assert os.path.normpath(main.PERSIST_DIR) == os.path.normpath(config.PERSIST_DIR), main.PERSIST_DIR
import pandas as pd

# ---------- Part A: build expert entries ----------
ev = json.load(open(os.path.join(THESIS, "eval1000", "eval1000.json"), encoding="utf-8"))
docs_present = set(os.listdir(config.DOCUMENTS_DIR))
by_doc = collections.defaultdict(list)
for e in ev:
    s = e.get("sources") or []
    if len(s) == 1 and s[0] in docs_present:
        by_doc[s[0]].append(e)
rng = random.Random(7)
PER_DOC = 10
sample = []
for d in sorted(by_doc):
    items = by_doc[d][:]
    rng.shuffle(items)
    sample += [(d, x) for x in items[:PER_DOC]]
rows = []
for i, (d, x) in enumerate(sample):
    rows.append({"ردیف": str(5001 + i), "سوال": x["question"], "موضوع": "", "تاریخ ثبت سوال": "",
                 "وضعیت": config.STATUS_ANSWERED, "پاسخ": x["answer"], "پاسخ‌دهنده": "test", "اسناد مرتبط": ""})
gold = {r["ردیف"]: d for r, (d, _) in zip(rows, sample)}
pd.DataFrame(rows, columns=config.COLUMNS).to_excel(config.EXCEL_PATH, sheet_name=config.SHEET_NAME, index=False)
t0 = time.perf_counter()
n_in = kb_agent.sync_answered_to_kb()
t_ingest = time.perf_counter() - t0
df = unanswered._load_df()
link = {r["ردیف"]: [s.strip() for s in r["اسناد مرتبط"].split(";") if s.strip()] for _, r in df.iterrows()}
link_hit = sum(gold[k] in v for k, v in link.items())
link_top1 = sum(bool(v) and v[0] == gold[k] for k, v in link.items())
n_links = [len(v) for v in link.values()]

# ---------- Part B: per-document flag precision/recall (same mask as flag_stale_for_source) ----------
per_doc = {}
TP = FP = FN = 0
for d in sorted(by_doc):
    flagged = {k for k, v in link.items() if any(d in s for s in v)}
    truth = {k for k, g in gold.items() if g == d}
    tp, fp, fn = len(flagged & truth), len(flagged - truth), len(truth - flagged)
    TP += tp; FP += fp; FN += fn
    per_doc[d] = {"true": len(truth), "flagged": len(flagged), "tp": tp, "fp": fp, "fn": fn}
prec = TP / (TP + FP) if TP + FP else 0
rec = TP / (TP + FN) if TP + FN else 0


# ---------- helpers ----------
vs = kb_agent._get_vectorstore()
def vec_rows():
    got = vs._collection.get(where={"source": "unanswered_kb"}, include=["metadatas"])
    return {str(m.get("answered_from_row")) for m in got["metadatas"]}
def retrievable(rid):
    q = df.loc[df["ردیف"] == rid, "سوال"].iloc[0]
    hits = main.vectorstore.similarity_search(q, k=config.RETRIEVER_K)
    return any(str((h.metadata or {}).get("answered_from_row")) == rid for h in hits)

ours = set(gold)
before_vec = vec_rows() & ours
before_retr = sum(retrievable(r) for r in sorted(ours))

# ---------- Part C1: delete a document ----------
cnt = collections.Counter(gold.values())
doc_del = cnt.most_common(1)[0][0]
os.remove(os.path.join(config.DOCUMENTS_DIR, doc_del))
t0 = time.perf_counter(); r1 = doc_agent.sync_once(); t_del = time.perf_counter() - t0
df = unanswered._load_df()
stale1 = set(df.loc[df["وضعیت"] == config.STATUS_STALE, "ردیف"]) & ours
exp1 = {k for k, v in link.items() if any(doc_del in s for s in v)}
vec_after1 = vec_rows() & ours
stale1_still_vec = len(stale1 & vec_after1)
stale1_retr = sum(retrievable(r) for r in sorted(stale1))
doc_chunks_left = len(vs._collection.get(where={"source": doc_del})["ids"])

# ---------- Part C2: change a document (re-ingest simulated) ----------
cands = [d for d, _ in cnt.most_common() if d != doc_del]
doc_chg = cands[0]
calls = []
main.ingest_file = lambda full, source: (calls.append(source), 0)[1]
with open(os.path.join(config.DOCUMENTS_DIR, doc_chg), "ab") as f:
    f.write(b"\n%changed\n")
t0 = time.perf_counter(); r2 = doc_agent.sync_once(); t_chg = time.perf_counter() - t0
df = unanswered._load_df()
stale_all = set(df.loc[df["وضعیت"] == config.STATUS_STALE, "ردیف"]) & ours
stale2 = stale_all - stale1
exp2 = {k for k, v in link.items() if any(doc_chg in s for s in v)} - stale1
vec_after2 = vec_rows() & ours
stale_retr_all = sum(retrievable(r) for r in sorted(stale_all))
fresh = ours - stale_all
fresh_still_vec = len(fresh & vec_after2)

# gold-based view of the end-to-end runs: did every entry whose TRUE source changed get expired?
true_dep = {k for k, g in gold.items() if g in (doc_del, doc_chg)}
missed = true_dep - stale_all

# ---------- Part D: re-approval ----------
df.loc[df["ردیف"].isin(stale2), "وضعیت"] = config.STATUS_ANSWERED
unanswered._save_df(df)
t0 = time.perf_counter(); n_back = kb_agent.sync_answered_to_kb(); t_back = time.perf_counter() - t0
back_vec = len(vec_rows() & stale2)

out = {
    "n_entries": len(rows), "n_docs": len(by_doc), "per_doc_cap": PER_DOC, "ingested": n_in,
    "ingest_sec_total": round(t_ingest, 2),
    "A_link": {"gold_in_related@3": link_hit, "gold_is_top1": link_top1, "mean_links": round(sum(n_links) / len(n_links), 2)},
    "B_flag_micro": {"TP": TP, "FP": FP, "FN": FN, "precision": round(prec, 3), "recall": round(rec, 3)},
    "B_per_doc": per_doc,
    "before": {"in_vector_db": len(before_vec), "retrievable_top5": before_retr},
    "C1_delete": {"doc": doc_del, "sync": r1, "sec": round(t_del, 2), "flagged": len(stale1), "expected_by_links": len(exp1),
                  "flagged_equals_links": stale1 == exp1, "stale_still_in_vector_db": stale1_still_vec,
                  "stale_retrievable_top5": stale1_retr, "doc_chunks_left": doc_chunks_left},
    "C2_change": {"doc": doc_chg, "sync": r2, "sec": round(t_chg, 2), "reingest_called_for": calls,
                  "newly_flagged": len(stale2), "expected_by_links": len(exp2), "flagged_equals_links": stale2 == exp2},
    "C_total": {"stale": len(stale_all), "stale_retrievable_top5": stale_retr_all,
                "fresh_kept_in_vector_db": f"{fresh_still_vec}/{len(fresh)}",
                "true_dependents": len(true_dep), "true_dependents_missed": len(missed)},
    "D_reapprove": {"reapproved": len(stale2), "reingested": n_back, "back_in_vector_db": back_vec, "sec": round(t_back, 2)},
}
json.dump(out, open(os.path.join(os.path.dirname(SB), ("expiry_results_old_rule.json" if OLD_RULE else "expiry_results.json")), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=2))
