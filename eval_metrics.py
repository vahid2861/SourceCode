# -*- coding: utf-8 -*-
import os, sys, json, re, math, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import dotenv; dotenv.load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
import config
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY لود نشد"

IN = os.path.join(config.BASE_DIR, "eval1000", "eval1000_answers.jsonl")
OUT_DIR = os.path.join(config.BASE_DIR, "eval1000")
WORKERS = 6

rows = [json.loads(l) for l in open(IN, encoding="utf-8") if l.strip()]
print(f"پاسخ‌ها: {len(rows)}")

judge = ChatOpenAI(model="gpt-4o-mini", temperature=0,
                   model_kwargs={"response_format": {"type": "json_object"}})
JSYS = (
    "تو داورِ دقیقِ ارزیابیِ یک سیستمِ پرسش‌وپاسخِ فارسی هستی. با توجه به «سؤال»، «متنِ مرجع»، "
    "«پاسخِ درست» و «پاسخِ سیستم»، سه امتیازِ اعشاریِ بین ۰ تا ۱ بده (سخت‌گیر و منصف):\n"
    "• faithfulness: چه نسبتی از «پاسخِ سیستم» بر پایهٔ «متنِ مرجع» قابل‌استناد است؟ "
    "(۱=کاملاً مستند و بدونِ توهم، ۰=بی‌پشتوانه)\n"
    "• relevancy: «پاسخِ سیستم» چقدر مستقیم و مرتبط به «سؤال» پاسخ می‌دهد؟\n"
    "• correctness: «پاسخِ سیستم» از نظرِ محتوایی چقدر با «پاسخِ درست» می‌خواند؟\n"
    'فقط JSON بده: {"faithfulness": x, "relevancy": x, "correctness": x}'
)

def judge_one(r):
    h = (f"سؤال: {r['question']}\n\nمتنِ مرجع:\n{(r.get('context') or '')[:2600]}\n\n"
         f"پاسخِ درست: {r['reference']}\n\nپاسخِ سیستم: {r.get('answer') or ''}")
    clip = lambda x: max(0.0, min(1.0, float(x)))
    for attempt in range(6):
        try:
            o = json.loads(judge.invoke([SystemMessage(JSYS), HumanMessage(h)]).content)
            return clip(o.get("faithfulness", 0)), clip(o.get("relevancy", 0)), clip(o.get("correctness", 0))
        except Exception as e:
            msg = str(e).lower()
            if "rate" in msg or "429" in msg or "timeout" in msg or "connection" in msg:
                time.sleep(4 + attempt * 3)
                continue
            try:  # خطای parse → یک‌بار دیگر
                o = json.loads(judge.invoke([SystemMessage(JSYS), HumanMessage(h)]).content)
                return clip(o.get("faithfulness", 0)), clip(o.get("relevancy", 0)), clip(o.get("correctness", 0))
            except Exception:
                time.sleep(2)
                continue
    return None

print("داوریِ LLM (Faithfulness/Relevancy/Correctness)...")
done = [0]
def _w(r):
    v = judge_one(r); done[0] += 1
    if done[0] % 50 == 0: print(f"  ... {done[0]}/{len(rows)}", flush=True)
    return v
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    judged = list(ex.map(_w, rows))

print("شباهتِ معنایی (e5)...")
import embed_factory
emb = embed_factory.get_embeddings()
A = np.array(emb.embed_documents([r.get("answer") or "" for r in rows]))
R = np.array(emb.embed_documents([r["reference"] for r in rows]))
An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
sem = np.sum(An * Rn, axis=1)

def norm_tok(t):
    t = (t or "").replace("ي", "ی").replace("ك", "ک")
    t = re.sub(r"[^\w؀-ۿ\s]", " ", t)
    return [w for w in t.split() if w]

def token_f1(a, b):
    ta, tb = norm_tok(a), norm_tok(b)
    if not ta or not tb: return 0.0
    from collections import Counter
    ca, cb = Counter(ta), Counter(tb)
    overlap = sum((ca & cb).values())
    if overlap == 0: return 0.0
    p, rc = overlap / len(ta), overlap / len(tb)
    return 2 * p * rc / (p + rc)

def rouge_l(a, b):
    ta, tb = norm_tok(a), norm_tok(b)
    if not ta or not tb: return 0.0
    # LCS
    m, n = len(ta), len(tb)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i-1][j-1] + 1 if ta[i-1] == tb[j-1] else max(dp[i-1][j], dp[i][j-1])
    lcs = dp[m][n]
    if lcs == 0: return 0.0
    p, rc = lcs / m, lcs / n
    return 2 * p * rc / (p + rc)

n_judge_fail = sum(1 for j in judged if j is None)
print(f"judge failures (excluded, not counted as 0): {n_judge_fail}/{len(rows)}")
recs = []
for i, r in enumerate(rows):
    j = judged[i]
    f, rel, c = j if j else (None, None, None)
    gold = set(r.get("gold_sources", []))
    ret = r.get("ret_sources", [])
    ctx_recall = 1.0 if (gold and any(s in gold for s in ret)) else 0.0
    ctx_prec = (sum(1 for s in ret if s in gold) / len(ret)) if ret else 0.0
    recs.append({
        "id": r["id"], "type": r["type"],
        "faithfulness": f, "relevancy": rel, "correctness": c,
        "semantic": float(sem[i]),
        "rougeL": rouge_l(r.get("answer"), r["reference"]),
        "tokenF1": token_f1(r.get("answer"), r["reference"]),
        "ctx_recall": ctx_recall, "ctx_precision": ctx_prec,
        "fallback": 1.0 if r.get("fallback") else 0.0,
        "hallucination": (None if f is None else (1.0 if f < 0.5 else 0.0)),
        "latency_ms": r.get("latency_ms", 0.0),
    })

METS = ["faithfulness", "relevancy", "correctness", "semantic", "rougeL", "tokenF1",
        "ctx_recall", "ctx_precision", "fallback", "hallucination", "latency_ms"]

def agg(subset):
    out = {}
    for m in METS:
        vals = [x[m] for x in subset if x[m] is not None]
        out[m] = float(np.mean(vals)) if vals else 0.0
    out["n"] = len(subset)
    return out

def agg_answered(subset):
    out = agg([x for x in subset if not x["fallback"]])
    out["fallback"] = float(np.mean([x["fallback"] for x in subset])) if subset else 0.0
    out["n_all"] = len(subset)
    return out

summary = {
    "overall": agg(recs),
    "عادی": agg([x for x in recs if x["type"] == "عادی"]),
    "چندپرشی": agg([x for x in recs if x["type"] == "چندپرشی"]),
    "latency_p95": float(np.percentile([x["latency_ms"] for x in recs], 95)),
    "answered": {"overall": agg_answered(recs),
                 "عادی": agg_answered([x for x in recs if x["type"] == "عادی"]),
                 "چندپرشی": agg_answered([x for x in recs if x["type"] == "چندپرشی"])},
}
json.dump({"summary": summary, "per_question": recs},
          open(os.path.join(OUT_DIR, "eval1000_metrics.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)

# CSV جدول
import csv
with open(os.path.join(OUT_DIR, "eval1000_metrics.csv"), "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.writer(fp)
    w.writerow(["metric", "overall", "عادی", "چندپرشی"])
    for m in METS:
        w.writerow([m, f"{summary['overall'][m]:.4f}", f"{summary['عادی'][m]:.4f}", f"{summary['چندپرشی'][m]:.4f}"])
    w.writerow(["n", summary['overall']['n'], summary['عادی']['n'], summary['چندپرشی']['n']])

print("\n=== خلاصه (overall) ===")
for m in METS:
    print(f"  {m:15s} {summary['overall'][m]:.3f}")
print(f"  latency_p95     {summary['latency_p95']:.0f}ms")
print("\n=== جدول ۵-۴ (معیارهای کیفیت روی پاسخ‌های ارائه‌شده؛ نرخ پاسخ جایگزین روی همه‌ی پرسش‌ها) ===")
for m in METS:
    print(f"  {m:15s} " + "  ".join(f"{summary['answered'][g][m]:.3f}" for g in ("overall", "عادی", "چندپرشی")))
print("\n✓ eval1000_metrics.json + eval1000_metrics.csv")
