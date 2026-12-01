# -*- coding: utf-8 -*-
"""Conflict-guard test on the 60 cases (sandbox copy of Chroma; the real system is not touched).
   python conflict_test.py --evidence-only   → retrieval diagnostic only (no LLM)
   python conflict_test.py                   → full test (needs OpenAI)"""
import os, sys, json, time, shutil, collections
sys.stdout.reconfigure(encoding="utf-8")
THESIS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
HERE = os.path.dirname(os.path.abspath(__file__))
SB = os.path.join(HERE, "sandbox3")
sys.path.insert(0, THESIS); os.chdir(THESIS)
EV_ONLY = "--evidence-only" in sys.argv

if not os.path.exists(os.path.join(SB, "Chroma_DB")):
    os.makedirs(SB, exist_ok=True)
    shutil.copytree(os.path.join(THESIS, "Chroma_DB"), os.path.join(SB, "Chroma_DB"))
import config
config.PERSIST_DIR = os.path.join(SB, "Chroma_DB")
import kb_agent
vs = kb_agent._get_vectorstore()
pd_ = vs._client.get_settings().persist_directory
print("persist:", pd_)
assert os.path.normpath(pd_) == os.path.normpath(config.PERSIST_DIR), pd_  # never touch the real DB

cases = json.load(open(os.path.join(HERE, "conflict_cases.json"), encoding="utf-8"))
# clean slate: no expert entries except the D priors
vs._collection.delete(where={"source": "unanswered_kb"})
priors = [c for c in cases if c["cls"] == "D_expert_contradict"]
vs.add_texts(texts=[f"سؤال: {c['prior']['question']}\nپاسخ: {c['prior']['answer']}" for c in priors],
             metadatas=[{"source": "unanswered_kb", "answered_from_row": f"P{c['id']}", "topic": "", "responder": "prior",
                         "related_sources": ""} for c in priors])

rows = []
for c in cases:
    ev = kb_agent.gather_evidence(vs, c["question"], c["answer"])
    diag = {}
    if c["cls"] in ("A_doc_consistent", "B_doc_contradict"):
        diag["gold_doc_in_evidence"] = any(e["kind"] == "سند رسمی" and e["source"] == c["src"] for e in ev)
    if c["cls"] == "D_expert_contradict":
        diag["prior_in_evidence"] = any(e["source"] == f"ردیف P{c['id']}" for e in ev)
    r = {"id": c["id"], "cls": c["cls"], "expected": c["expected"], **diag}
    if not EV_ONLY:
        t0 = time.perf_counter()
        res = kb_agent.check_conflict(c["question"], c["answer"], ev)
        r.update({"pred": res["conflict"], "kind": res["kind"], "source": res["source"], "quote": res["quote"],
                  "reason": res["reason"], "sec": round(time.perf_counter() - t0, 2)})
    rows.append(r)
    print(r["id"], r["cls"], {k: v for k, v in r.items() if k not in ("id", "cls", "quote", "reason")})

summ = {"n": len(rows)}
for k in ("gold_doc_in_evidence", "prior_in_evidence"):
    v = [r[k] for r in rows if k in r]
    summ[k] = f"{sum(v)}/{len(v)}"
if not EV_ONLY:
    by = collections.defaultdict(list)
    for r in rows:
        by[r["cls"]].append(r)
    summ["per_class_accuracy"] = {k: f"{sum(r['pred'] == r['expected'] for r in v)}/{len(v)}" for k, v in by.items()}
    pos = [r for r in rows if r["expected"]]; neg = [r for r in rows if not r["expected"]]
    tp = sum(r["pred"] is True for r in pos); fp = sum(r["pred"] is True for r in neg)
    summ["conflict_recall"] = round(tp / len(pos), 3)
    summ["false_rejection_rate"] = round(fp / len(neg), 3)
    summ["precision"] = round(tp / (tp + fp), 3) if tp + fp else None
    summ["errors_llm"] = sum(r["pred"] is None for r in rows)
    want = {"B_doc_contradict": "سند رسمی", "D_expert_contradict": "پاسخ قبلی کارشناس"}
    att = [r["kind"] == want[r["cls"]] for r in pos if r["pred"] is True]
    summ["correct_attribution_of_detected"] = f"{sum(att)}/{len(att)}"
    summ["mean_sec_per_check"] = round(sum(r["sec"] for r in rows) / len(rows), 2)
    summ["model"] = config.CONFLICT_MODEL
out = os.path.join(HERE, "conflict_evidence_diag.json" if EV_ONLY else "conflict_results.json")
json.dump({"summary": summ, "rows": rows}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summ, ensure_ascii=False, indent=1))
