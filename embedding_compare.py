# -*- coding: utf-8 -*-
# مقایسه‌ی سه مدل تعبیه روی ۳۰۰ پرسش (جدول ۵-۲ و شکل ۵-۲)
import os, sys, json, time, hashlib, math
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "emb_bench", "data")   # chunks.json و eval_set.json
OUT = os.path.join(BASE, "emb_bench", "out")
os.makedirs(OUT, exist_ok=True)
K_MIN, K_MAX = 3, 16
LAT_SAMPLE = 30          # تعداد پرسش برای زمان تک‌پرسش


def _key(t):
    return hashlib.md5((t or "").strip().encode("utf-8")).hexdigest()


chunks = json.load(open(os.path.join(DATA, "chunks.json"), encoding="utf-8"))
evalset = json.load(open(os.path.join(DATA, "eval_set.json"), encoding="utf-8"))
chunk_keys = [_key(c) for c in chunks]
key_to_idx = {k: i for i, k in enumerate(chunk_keys)}
questions = [e["question"] for e in evalset]
golds = [e["gold_key"] for e in evalset]
print(f"chunks={len(chunks)}  questions={len(questions)}")


def gold_ranks_from(chunk_vecs, query_vecs):
    C = chunk_vecs / (np.linalg.norm(chunk_vecs, axis=1, keepdims=True) + 1e-12)
    Q = query_vecs / (np.linalg.norm(query_vecs, axis=1, keepdims=True) + 1e-12)
    sims = Q @ C.T
    topk = np.argsort(-sims, axis=1)[:, :K_MAX]
    ranks = []
    for i, g in enumerate(golds):
        gi = key_to_idx.get(g)
        r = None
        if gi is not None:
            pos = np.where(topk[i] == gi)[0]
            if len(pos):
                r = int(pos[0]) + 1
        ranks.append(r)
    return ranks


def metrics_from_ranks(ranks):
    ks = list(range(K_MIN, K_MAX + 1))
    res = {"Hit@k": [], "MRR@k": [], "nDCG@k": []}
    n = len(ranks)
    for k in ks:
        hit = mrr = ndcg = 0.0
        for gr in ranks:
            if gr is not None and gr <= k:
                hit += 1.0
                mrr += 1.0 / gr
                ndcg += 1.0 / math.log2(gr + 1)
        res["Hit@k"].append(hit / n)
        res["MRR@k"].append(mrr / n)
        res["nDCG@k"].append(ndcg / n)
    return ks, res


def st_model(hf, trust=False):
    from sentence_transformers import SentenceTransformer
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = SentenceTransformer(hf, trust_remote_code=trust, device=dev)
    return m, dev


def run_st(cfg):
    m, dev = st_model(cfg["hf"], cfg.get("trust", False))
    dim = m.get_sentence_embedding_dimension()
    enc = dict(batch_size=32, convert_to_numpy=True, normalize_embeddings=False,
               show_progress_bar=False)
    task = cfg.get("task")
    qp, dp = cfg.get("q_prefix", ""), cfg.get("d_prefix", "")

    def emb(texts, is_query):
        kw = dict(enc)
        if task:
            kw["task"] = "retrieval.query" if is_query else "retrieval.passage"
            return m.encode(list(texts), **kw)
        pre = qp if is_query else dp
        return m.encode([pre + t for t in texts], **kw)

    t0 = time.perf_counter()
    C = emb(chunks, False)
    idx_t = time.perf_counter() - t0
    Q = emb(questions, True)
    t0 = time.perf_counter()
    for q in questions[:LAT_SAMPLE]:
        emb([q], True)
    lat_ms = (time.perf_counter() - t0) / LAT_SAMPLE * 1000.0
    return C, Q, dim, idx_t, lat_ms, dev


def run_openai(cfg):
    import dotenv
    dotenv.load_dotenv(os.path.join(BASE, ".env"))
    from openai import OpenAI
    cli = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    model = cfg["model"]

    def emb(texts, batch=100):
        out = []
        for i in range(0, len(texts), batch):
            r = cli.embeddings.create(model=model, input=list(texts[i:i + batch]))
            out.extend(d.embedding for d in r.data)
        return np.array(out, dtype=np.float32)

    t0 = time.perf_counter()
    C = emb(chunks)
    idx_t = time.perf_counter() - t0
    Q = emb(questions)
    t0 = time.perf_counter()
    for q in questions[:LAT_SAMPLE]:
        emb([q])
    lat_ms = (time.perf_counter() - t0) / LAT_SAMPLE * 1000.0
    return C, Q, C.shape[1], idx_t, lat_ms, "api"


MODELS = [
    {"name": "openai-3-large", "kind": "openai", "model": "text-embedding-3-large"},
    {"name": "e5-large", "kind": "st", "hf": "intfloat/multilingual-e5-large",
     "q_prefix": "query: ", "d_prefix": "passage: "},
    {"name": "jina-v3", "kind": "st", "hf": os.environ.get("JINA_MODEL") or os.path.join(BASE, "models", "jina-v3"), "task": True, "trust": True},
]

RUNNERS = {"st": run_st, "openai": run_openai}


def save_tables(summary, curves):
    # بعد از هر مدل ذخیره می‌شود
    import csv
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump(curves, open(os.path.join(OUT, "curves.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    with open(os.path.join(OUT, "compare.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "dim", "device", "index_s", "chunks_per_s", "query_ms",
                    "Hit@3", "Hit@6", "Hit@10", "MRR@6", "nDCG@6"])
        for n, s in summary.items():
            w.writerow([n, s["dim"], s["device"], f"{s['index_s']:.1f}", f"{s['chunks_per_s']:.0f}",
                        f"{s['query_ms']:.0f}", f"{s['Hit@3']:.4f}", f"{s['Hit@6']:.4f}",
                        f"{s['Hit@10']:.4f}", f"{s['MRR@6']:.4f}", f"{s['nDCG@6']:.4f}"])


def main():
    summary, curves = {}, {}
    # نتایج قبلی نگه داشته می‌شود تا اجرای یک مدل، بقیه را پاک نکند
    try:
        sp = os.path.join(OUT, "summary.json")
        if os.path.exists(sp):
            summary = json.load(open(sp, encoding="utf-8"))
        cp = os.path.join(OUT, "curves.json")
        if os.path.exists(cp):
            cj = json.load(open(cp, encoding="utf-8"))
            curves = {k: [v[0], v[1]] for k, v in cj.items()}
    except Exception:
        pass
    only = os.getenv("BENCH_MODELS", "").strip()
    wanted = set(x.strip() for x in only.split(",") if x.strip()) if only else None
    for cfg in MODELS:
        name = cfg["name"]
        if wanted is not None and name not in wanted:
            continue
        print(f"\n=== {name} ===", flush=True)
        try:
            C, Q, dim, idx_t, lat_ms, dev = RUNNERS[cfg["kind"]](cfg)
            ranks = gold_ranks_from(C, Q)
            ks, res = metrics_from_ranks(ranks)
            curves[name] = [ks, res]
            i6 = ks.index(6)
            summary[name] = {
                "dim": dim, "device": dev,
                "index_s": idx_t, "chunks_per_s": len(chunks) / idx_t,
                "query_ms": lat_ms,
                "Hit@6": res["Hit@k"][i6], "MRR@6": res["MRR@k"][i6], "nDCG@6": res["nDCG@k"][i6],
                "Hit@3": res["Hit@k"][0], "Hit@10": res["Hit@k"][ks.index(10)],
            }
            s = summary[name]
            print(f"  dim={dim} dev={dev} | idx {idx_t:.1f}s ({s['chunks_per_s']:.0f} ch/s) "
                  f"| q {lat_ms:.0f}ms | Hit@6={s['Hit@6']:.3f} MRR@6={s['MRR@6']:.3f} "
                  f"nDCG@6={s['nDCG@6']:.3f}", flush=True)
            save_tables(summary, curves)
            try:
                import torch, gc
                del C, Q
                gc.collect(); torch.cuda.empty_cache()
            except Exception:
                pass
        except Exception as e:
            import traceback
            print(f"  ! {name} failed: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()

    print("\nsummary.json + compare.csv ->", OUT, flush=True)
    try:
        make_charts(summary, {k: tuple(v) for k, v in curves.items()})
    except Exception as e:
        print("chart error:", e, flush=True)
    return summary


_BNAZANIN = r"C:\Windows\Fonts\SNAZANIN.TTF"
NAVY = ["#1F3A5F", "#3E6EA5", "#8FB4D9"]


def _fa_prop(size=13, weight="normal"):
    from matplotlib.font_manager import FontProperties
    if os.path.exists(_BNAZANIN):
        return FontProperties(fname=_BNAZANIN, size=size, weight=weight)
    return FontProperties(size=size, weight=weight)


def make_charts(summary, curves):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = "DejaVu Sans"
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    names = list(summary.keys())

    mets = ["Hit@6", "MRR@6", "nDCG@6"]
    x = np.arange(len(mets)); w = 0.8 / max(1, len(names))
    fig, ax = plt.subplots(figsize=(10, 6))
    for j, n in enumerate(names):
        vals = [summary[n][m] for m in mets]
        b = ax.bar(x + j * w, vals, w, label=n, color=NAVY[j % len(NAVY)], edgecolor="white")
        for bi, v in zip(b, vals):
            ax.text(bi.get_x() + bi.get_width() / 2, v + 0.008, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x + w * (len(names) - 1) / 2); ax.set_xticklabels(mets, fontsize=11)
    ax.set_ylim(0, 1.0); ax.set_ylabel("مقدار", fontproperties=_fa_prop(12))
    ax.set_title("مقایسه کیفیت بازیابی سه مدل برداری", fontproperties=_fa_prop(15, "bold"), pad=12)
    ax.legend(fontsize=10); ax.grid(axis="y", linestyle="--", alpha=0.4); ax.set_axisbelow(True)
    fig.tight_layout(); p1 = os.path.join(OUT, "compare_quality.png")
    fig.savefig(p1, dpi=160, bbox_inches="tight"); plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    styles = ["-o", "--s", "-.^"]
    for j, n in enumerate(names):
        ks, res = curves[n]
        ax2.plot(ks, res["Hit@k"], styles[j % 3], color=NAVY[j % len(NAVY)], linewidth=2,
                 markerfacecolor="white", label=n)
    ax2.set_xlabel("k", fontsize=12); ax2.set_xticks(ks)
    ax2.set_ylabel("Hit@k", fontsize=12)
    ax2.set_title("نرخ اصابت بر حسب تعداد بازیابی", fontproperties=_fa_prop(15, "bold"), pad=10)
    ax2.legend(fontsize=10); ax2.grid(True, linestyle="--", alpha=0.4); ax2.set_axisbelow(True)
    fig2.tight_layout(); p2 = os.path.join(OUT, "compare_hit_curve.png")
    fig2.savefig(p2, dpi=160, bbox_inches="tight"); plt.close(fig2)

    fig3, (a, b) = plt.subplots(1, 2, figsize=(13, 5.5))
    cps = [summary[n]["chunks_per_s"] for n in names]
    a.bar(names, cps, color=NAVY[:len(names)], edgecolor="white")
    for i, v in enumerate(cps):
        a.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    a.set_title("سرعت نمایه‌سازی (قطعه بر ثانیه، بیشتر بهتر)", fontproperties=_fa_prop(12, "bold"))
    a.grid(axis="y", linestyle="--", alpha=0.4); a.set_axisbelow(True)
    ql = [summary[n]["query_ms"] for n in names]
    b.bar(names, ql, color=NAVY[:len(names)], edgecolor="white")
    for i, v in enumerate(ql):
        b.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    b.set_title("تاخیر تک‌پرسش (میلی‌ثانیه، کمتر بهتر)", fontproperties=_fa_prop(12, "bold"))
    b.grid(axis="y", linestyle="--", alpha=0.4); b.set_axisbelow(True)
    fig3.tight_layout(); p3 = os.path.join(OUT, "compare_speed.png")
    fig3.savefig(p3, dpi=160, bbox_inches="tight"); plt.close(fig3)
    print("charts:", os.path.basename(p1), os.path.basename(p2), os.path.basename(p3))


if __name__ == "__main__":
    main()
