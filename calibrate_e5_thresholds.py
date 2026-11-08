# -*- coding: utf-8 -*-
import os, sys, json, random
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import dotenv; dotenv.load_dotenv()
import embed_factory

N = 45                      # تعداد سؤال نمونه برای پارافریز
random.seed(1234)

evalset = json.load(open("eval_set.json", encoding="utf-8"))
questions = [e["question"] for e in evalset if e.get("question")]
sample = random.sample(questions, min(N, len(questions)))

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
SYS = ("این سؤالِ فارسی را با کلماتِ متفاوت بازنویسی کن طوری‌که معنی و پاسخش «کاملاً یکسان» بماند "
       "(پارافریزِ واقعی، نه سؤالِ جدید). فقط خودِ سؤالِ بازنویسی‌شده را بنویس.")
paras = []
for i, q in enumerate(sample):
    try:
        p = llm.invoke([SystemMessage(content=SYS), HumanMessage(content=q)]).content.strip()
    except Exception as e:
        p = None
        print("  ! paraphrase fail:", e)
    paras.append(p)
    print(f"  [{i+1}/{len(sample)}] {q[:45]}  ⇄  {(p or '')[:45]}")

emb = embed_factory.get_embeddings()
print("backend:", type(emb).__name__, "device:", getattr(emb, "device", "?"))

def vec(t):
    return np.asarray(emb.embed_query(t), dtype=float)

def cos(a, b):
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d else 0.0

qvecs = [vec(q) for q in sample]
pvecs = [vec(p) if p else None for p in paras]

# مثبت‌ها: orig ↔ para
pos = [cos(qvecs[i], pvecs[i]) for i in range(len(sample)) if pvecs[i] is not None]
# منفی‌ها: همهٔ جفت‌های origها (متفاوت)
neg = [cos(qvecs[i], qvecs[j]) for i in range(len(sample)) for j in range(i + 1, len(sample))]

pos, neg = np.array(pos), np.array(neg)
def pct(a, p): return float(np.percentile(a, p))
print("\n--- مثبت‌ها (پارافریز) ---")
print(f"  n={len(pos)} min={pos.min():.3f} p5={pct(pos,5):.3f} p25={pct(pos,25):.3f} median={pct(pos,50):.3f} mean={pos.mean():.3f}")
print("--- منفی‌ها (سؤالِ متفاوت) ---")
print(f"  n={len(neg)} median={pct(neg,50):.3f} p95={pct(neg,95):.3f} p99={pct(neg,99):.3f} max={neg.max():.3f}")

dup = max(pct(neg, 97), min(pct(neg, 97), pct(pos, 10)))
dup = round(pct(neg, 97) + (pct(pos, 10) - pct(neg, 97)) * 0.3, 3) if pct(pos, 10) > pct(neg, 97) else round(pct(neg, 97), 3)
amatch = round(min(max(neg.max() + 0.005, pct(neg, 99)), pct(pos, 50)), 3)
if amatch <= dup:
    amatch = round(dup + 0.03, 3)

# نرخ بازیافت با این آستانه‌ها
dup_recall = float((pos >= dup).mean())
am_recall = float((pos >= amatch).mean())
dup_fp = float((neg >= dup).mean())
am_fp = float((neg >= amatch).mean())
print("\n=== پیشنهادِ آستانه‌ها (e5) ===")
print(f"  DUP_THRESHOLD         = {dup}   (پارافریز-recall={dup_recall:.0%}, false-merge={dup_fp:.1%})")
print(f"  ANSWER_MATCH_THRESHOLD= {amatch}   (پارافریز-recall={am_recall:.0%}, false-answer={am_fp:.1%})")

json.dump({"DUP_THRESHOLD": dup, "ANSWER_MATCH_THRESHOLD": amatch,
           "pos_stats": {"min": float(pos.min()), "p25": pct(pos,25), "median": pct(pos,50)},
           "neg_stats": {"median": pct(neg,50), "p95": pct(neg,95), "p99": pct(neg,99), "max": float(neg.max())}},
          open("e5_threshold_calib.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\n✓ e5_threshold_calib.json ذخیره شد")
