# -*- coding: utf-8 -*-
import os
import sys
import json
import time
import math
import hashlib
import argparse

sys.stdout.reconfigure(encoding="utf-8")

K_MIN, K_MAX = 3, 16
N_EVAL = 300               # تعداد سؤال ارزیابی
WORKERS = 8                # هم‌روندی فراخوانی LLM (ساخت سؤال و داوری)
GEN_MODEL = "gpt-4o-mini"  # تولید سؤال
JUDGE_MODEL = "gpt-4o-mini"  # داوری ارتباط
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "k_study_out")
EVAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_set.json")

METRICS = ["Hit@k", "MRR@k", "nDCG@k", "Precision@k", "ContextRel", "Latency(ms)"]

def _key(text: str) -> str:
    return hashlib.md5((text or "").strip().encode("utf-8")).hexdigest()

def _pmap(fn, items, workers=WORKERS):
    from concurrent.futures import ThreadPoolExecutor
    out = [None] * len(items)

    def _wrap(pair):
        i, it = pair
        try:
            return i, fn(i, it)
        except Exception as e:
            print(f"  ! آیتم {i} ناموفق: {type(e).__name__}: {e}")
            return i, None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, r in ex.map(_wrap, list(enumerate(items))):
            out[i] = r
    return out

def build_eval_set(n=N_EVAL):
    import config
    import chromadb
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import SystemMessage, HumanMessage
    import dotenv; dotenv.load_dotenv()

    client = chromadb.PersistentClient(path=config.PERSIST_DIR)
    col = client.get_collection(config.COLLECTION_NAME)
    data = col.get(include=["documents", "metadatas"])
    ids, docs = data["ids"], data["documents"]
    if not ids:
        raise SystemExit("KB خالی است؛ اول ingestion را کامل کن.")

    total = len(ids)
    n = min(n, total)
    step = max(1, total // n)
    picks = list(range(0, total, step))[:n]

    llm = ChatOpenAI(model=GEN_MODEL, temperature=0.2)
    sys_p = (
        "از متنِ زیر یک سؤالِ طبیعیِ فارسی بساز که پاسخِ دقیقش فقط در همین متن باشد. "
        "سؤال باید مثلِ سؤالِ یک کاربرِ واقعی باشد (نه بازنویسیِ عینِ متن). فقط خودِ سؤال را بنویس."
    )
    chunks = [docs[idx] for idx in picks]

    def _gen(i, chunk_text):
        if not chunk_text or len(chunk_text.strip()) < 40:
            return None
        q = llm.invoke([SystemMessage(content=sys_p),
                        HumanMessage(content=chunk_text[:1500])]).content.strip()
        if not q:
            return None
        print(f"  [{i+1}/{len(chunks)}] {q[:70]}")
        return {"question": q, "gold_key": _key(chunk_text), "gold_preview": chunk_text[:160]}

    eval_set = [r for r in _pmap(_gen, chunks) if r]
    with open(EVAL_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_set, f, ensure_ascii=False, indent=2)
    print(f"✓ مجموعهٔ ارزیابی ({len(eval_set)} سؤال) در {EVAL_PATH} ذخیره شد.")
    return eval_set

def load_eval_set():
    if os.path.exists(EVAL_PATH):
        with open(EVAL_PATH, encoding="utf-8") as f:
            return json.load(f)
    return build_eval_set()

_judge_llm = None
_JUDGE_SYS = (
    "آیا «متن» زیر برای پاسخ به «سؤال» مرتبط و مفید است؟ فقط یک عدد بین 0 تا 1 بنویس "
    "(1=کاملاً مرتبط، 0=نامرتبط). فقط عدد."
)

def _judge(question, chunk):
    global _judge_llm
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import SystemMessage, HumanMessage
    if _judge_llm is None:
        _judge_llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0)
    try:
        r = _judge_llm.invoke([SystemMessage(content=_JUDGE_SYS),
                               HumanMessage(content=f"سؤال: {question}\n\nمتن: {chunk[:1200]}")]).content
        m = "".join(c for c in r if c in "0123456789.")
        v = float(m) if m else 0.0
        return max(0.0, min(1.0, v))
    except Exception:
        return 0.0

def run_sweep():
    import main  # vectorstore + embeddings آماده
    global _judge_llm
    from langchain_openai import ChatOpenAI
    _judge_llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0)  # پیش‌سازی؛ رفع رقابت نخ‌ها
    eval_set = load_eval_set()
    kmax = K_MAX
    n_total = len(eval_set)

    def _one(i, ex):
        q, gold = ex["question"], ex["gold_key"]
        t0 = time.perf_counter()
        docs = main.vectorstore.similarity_search(q, k=kmax)
        latency = (time.perf_counter() - t0) * 1000.0
        keys = [_key(d.page_content) for d in docs]
        rels = [_judge(q, d.page_content) for d in docs]   # ارتباط هر chunk (0..1)
        gold_rank = keys.index(gold) + 1 if gold in keys else None
        print(f"  [{i+1}/{n_total}] gold_rank={gold_rank}  "
              f"rel@1={(rels[0] if rels else 0):.2f}  {latency:.0f}ms")
        return {"keys": keys, "rels": rels, "gold_rank": gold_rank, "latency": latency}

    per_q = [r for r in _pmap(_one, eval_set) if r]

    results = {m: [] for m in METRICS}
    ks = list(range(K_MIN, kmax + 1))
    for k in ks:
        hit = mrr = ndcg = prec = crel = 0.0
        for pq in per_q:
            gr = pq["gold_rank"]
            in_k = gr is not None and gr <= k
            hit += 1.0 if in_k else 0.0
            mrr += (1.0 / gr) if in_k else 0.0
            ndcg += (1.0 / math.log2(gr + 1)) if in_k else 0.0   # IDCG=1 (تک‌طلایی)
            topk = pq["rels"][:k]
            prec += (sum(1 for r in topk if r >= 0.5) / k)        # نسبت مرتبط‌ها
            crel += (sum(topk) / k)                                # میانگین ارتباط
        n = len(per_q)
        results["Hit@k"].append(hit / n)
        results["MRR@k"].append(mrr / n)
        results["nDCG@k"].append(ndcg / n)
        results["Precision@k"].append(prec / n)
        results["ContextRel"].append(crel / n)
        results["Latency(ms)"].append(sum(pq["latency"] for pq in per_q) / n)
    return ks, results

_BNAZANIN_TTF = r"C:\Windows\Fonts\SNAZANIN.TTF"
NAVY = "#1F3A5F"          # رنگ واحد همهٔ نمودارها (سرمه‌ای)

def _fa_prop(size=13, weight="normal"):
    from matplotlib.font_manager import FontProperties
    if os.path.exists(_BNAZANIN_TTF):
        return FontProperties(fname=_BNAZANIN_TTF, size=size, weight=weight)
    return FontProperties(size=size, weight=weight)

def _fa(text):
    return text

TITLE_FA = {
    "Hit@k": "نرخ اصابت", "MRR@k": "میانگین عکس رتبه", "nDCG@k": "کیفیت رتبه‌بندی",
    "Precision@k": "دقت", "ContextRel": "ارتباط متن بازیابی‌شده", "Latency(ms)": "زمان بازیابی",
}
ABBR = {"Hit@k": "Hit@k", "MRR@k": "MRR@k", "nDCG@k": "nDCG@k",
        "Precision@k": "Precision@k", "ContextRel": "Context Relevance", "Latency(ms)": "Latency (ms)"}

def plot(ks, results):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = "DejaVu Sans"   # لاتین برای k و اعداد
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    import numpy as np
    os.makedirs(OUT_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10.5))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.85, bottom=0.075, hspace=0.55, wspace=0.20)
    for ax, metric in zip(axes.flat, METRICS):
        vals = results[metric]
        bars = ax.bar([str(k) for k in ks], vals, color=NAVY, edgecolor="white", linewidth=0.6)
        ax.set_title(_fa(TITLE_FA[metric]), fontproperties=_fa_prop(14, "bold"), pad=36)
        ax.text(0.5, 1.03, ABBR[metric], transform=ax.transAxes, ha="center", va="bottom",
                fontsize=9, color="#555")
        ax.set_xlabel("k", fontsize=11, labelpad=6)
        ax.grid(axis="y", linestyle="--", alpha=0.4); ax.set_axisbelow(True)
        rng = (max(vals) - min(vals)) or 1
        for b, v in zip(bars, vals):
            lab = f"{v:.0f}" if metric == "Latency(ms)" else f"{v:.2f}"
            ax.text(b.get_x() + b.get_width() / 2, v + rng * 0.02, lab,
                    ha="center", va="bottom", fontsize=8)
        if metric != "Latency(ms)":
            ax.set_ylim(0, min(1.06, max(vals) * 1.12) or 1)
    fig.suptitle(_fa("اثر تعداد اسناد بازیابی‌شده بر معیارها"),
                 fontproperties=_fa_prop(16, "bold"), y=0.955)
    p1 = os.path.join(OUT_DIR, "k_study_grid.png")
    fig.savefig(p1, dpi=160, bbox_inches="tight"); plt.close(fig)

    # ۲) نمودار خطی ترکیبی — تک‌رنگ سرمه‌ای، تفکیک با سبک خط و نشانگر
    fig2, ax2 = plt.subplots(figsize=(11, 6.5))
    styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    markers = ["o", "s", "^", "D", "v"]
    qual = [m for m in METRICS if m != "Latency(ms)"]
    handles = []
    for metric, ls, mk in zip(qual, styles, markers):
        (h,) = ax2.plot(ks, results[metric], linestyle=ls, marker=mk, linewidth=2.0,
                        color=NAVY, markerfacecolor="white", markeredgecolor=NAVY, markersize=7)
        handles.append((h, ABBR[metric]))
    ax2.set_xlabel("k", fontsize=12); ax2.set_xticks(ks)
    ax2.set_ylabel(_fa("مقدار معیار"), fontproperties=_fa_prop(12))
    ax2.set_title(_fa("روند معیارها بر حسب تعداد بازیابی"), fontproperties=_fa_prop(15, "bold"), pad=10)
    ax2.grid(True, linestyle="--", alpha=0.4); ax2.set_axisbelow(True)
    ax2.legend([h for h, _ in handles], [l for _, l in handles], loc="best", fontsize=10, framealpha=0.9)
    fig2.tight_layout()
    p2 = os.path.join(OUT_DIR, "k_study_trends.png")
    fig2.savefig(p2, dpi=160, bbox_inches="tight"); plt.close(fig2)

    # ۳) نمودار خطی تک‌متغیرهٔ زمان بازیابی (سرمه‌ای)
    fig3, ax3 = plt.subplots(figsize=(9, 5.2))
    ax3.plot(ks, results["Latency(ms)"], linestyle="-", marker="o", linewidth=2.2,
             color=NAVY, markerfacecolor="white", markeredgecolor=NAVY, markersize=7)
    for x, y in zip(ks, results["Latency(ms)"]):
        ax3.text(x, y + (max(results["Latency(ms)"]) * 0.01), f"{y:.0f}", ha="center", fontsize=8)
    ax3.set_xlabel("k", fontsize=12); ax3.set_xticks(ks)
    ax3.set_ylabel("ms", fontsize=11)
    ax3.set_title(_fa("زمان بازیابی بر حسب تعداد بازیابی"), fontproperties=_fa_prop(14, "bold"), pad=8)
    ax3.text(0.5, 1.02, "Latency (ms)", transform=ax3.transAxes, ha="center", fontsize=9, color="#555")
    ax3.grid(True, linestyle="--", alpha=0.4); ax3.set_axisbelow(True)
    fig3.tight_layout()
    p3 = os.path.join(OUT_DIR, "k_study_latency.png")
    fig3.savefig(p3, dpi=160, bbox_inches="tight"); plt.close(fig3)
    return [p1, p2, p3]

def save_table(ks, results):
    import csv
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "k_study_results.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["k"] + METRICS)
        for i, k in enumerate(ks):
            w.writerow([k] + [f"{results[m][i]:.4f}" for m in METRICS])
    return path

def _mock():
    import numpy as np
    ks = list(range(K_MIN, K_MAX + 1))
    x = np.array(ks, dtype=float)
    results = {
        "Hit@k":       list(np.clip(0.55 + 0.35 * (1 - np.exp(-(x - 2) / 5)), 0, 1)),
        "MRR@k":       list(np.clip(0.62 + 0.06 * (1 - np.exp(-(x - 2) / 4)), 0, 1)),
        "nDCG@k":      list(np.clip(0.60 + 0.20 * (1 - np.exp(-(x - 2) / 5)), 0, 1)),
        "Precision@k": list(np.clip(0.82 - 0.030 * (x - 3), 0, 1)),
        "ContextRel":  list(np.clip(0.78 - 0.018 * (x - 3), 0, 1)),
        "Latency(ms)": list(120 + 8 * (x - 3) + np.linspace(0, 10, len(x))),
    }
    return ks, results

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="تستِ نمودارها با دادهٔ ساختگی")
    ap.add_argument("--build-eval", action="store_true", help="فقط ساختِ مجموعهٔ ارزیابی")
    args = ap.parse_args()

    if args.build_eval:
        build_eval_set(); sys.exit(0)
    if args.mock:
        ks, results = _mock()
    else:
        ks, results = run_sweep()

    csvp = save_table(ks, results)
    pngs = plot(ks, results)
    print("\n✓ CSV:", csvp)
    for p in pngs:
        print("✓ PNG:", p)
    print("\nخلاصهٔ معیارها (بدونِ اعلامِ «بهترین k» — انتخاب تحلیلی است):")
    for i, k in enumerate(ks):
        print(f"  k={k:>2}  " + "  ".join(f"{m}={results[m][i]:.3f}" for m in METRICS))
