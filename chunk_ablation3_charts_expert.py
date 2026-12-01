# -*- coding: utf-8 -*-
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import config
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties

OUT = os.path.join(config.BASE_DIR, "chunk_ablation")
S = json.load(open(os.path.join(OUT, "chunk_ablation3_expert_results.json"), encoding="utf-8"))["summary"]
TTF = r"C:\Windows\Fonts\SNAZANIN.TTF"

def fa(sz=13, w="normal"):
    return FontProperties(fname=TTF, size=sz, weight=w) if os.path.exists(TTF) else FontProperties(size=sz)

_FA = str.maketrans("0123456789.", "۰۱۲۳۴۵۶۷۸۹/")

def fanum(v, nd=3):
    return ("%.*f" % (nd, v)).translate(_FA)

CFGS = ["agent", "struct", "parent", "overlap", "fixed", "recursive", "sliding", "semantic"]
CLAB = ["عامل چندروشی", "ساختارآگاه", "والد-فرزند", "هم‌پوشانی",
        "طول ثابت", "بازگشتی", "پنجره‌ای", "معنایی"]
# رنگ‌ها عمدا تیره‌اند؛ آبی روشن روی کاغذ خوانا نبود
COL = ["#0E2136",   # عامل — تیره‌ترین
       "#7E2E20", "#A84E3A",          # دو روش خود عامل
       "#2C4766", "#3A5878", "#48688A", "#56799C", "#6589AE"]

mets = ["src_hit", "cov_max", "cov_mean"]
mlab = ["نرخ اصابت سند", "پوشش پاسخ (بیشینه)", "پوشش پاسخ (میانگین)"]

fig, ax = plt.subplots(figsize=(10, 5.4))
x = np.arange(len(mets))
n = len(CFGS)
w = 0.105
for j, c in enumerate(CFGS):
    vals = [S[c]["overall"][m] for m in mets]
    b = ax.bar(x + (j - (n - 1) / 2) * w, vals, w, color=COL[j],
               edgecolor="white", linewidth=0.7, label=CLAB[j])
    for bi, v in zip(b, vals):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 0.008, fanum(v),
                ha="center", va="bottom", fontproperties=fa(8.5), color="#0F1720")

ax.set_xticks(x)
ax.set_xticklabels(mlab, fontproperties=fa(13))
ax.set_ylim(0, 1.06)
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.set_yticklabels([fanum(t, 1) for t in np.arange(0, 1.01, 0.2)], fontproperties=fa(11))
ax.set_ylabel("مقدار معیار", fontproperties=fa(12))
ax.legend(prop=fa(12), ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.07), frameon=False)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)

fig.tight_layout()
p1 = os.path.join(OUT, "chunk_ablation3_quality_expert.png")
fig.savefig(p1, dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ── شکل کمکی: بده‌بستان «اندازه‌ی زمینه» در برابر «نرخ اصابت سند» ──
fig2, ax2 = plt.subplots(figsize=(9.5, 6))
ctx = [S[c]["overall"]["n_ctx"] * S[c]["overall"]["ctx_chars"] for c in CFGS]
hit = [S[c]["overall"]["src_hit"] for c in CFGS]
OFFS = {"agent": (0, 20), "struct": (0, 22), "parent": (0, 20),
        "recursive": (0, 22), "semantic": (0, 20)}
LEAD = {"overlap": (4150, 0.9335), "fixed": (4150, 0.9205), "sliding": (4150, 0.9075)}
for j, c in enumerate(CFGS):
    ax2.scatter(ctx[j], hit[j], s=230, color=COL[j], edgecolor="white", linewidth=1.5, zorder=3)
    if c in LEAD:
        ax2.annotate(CLAB[j], (ctx[j], hit[j]), xytext=LEAD[c], textcoords="data",
                     ha="left", va="center", fontproperties=fa(12), color="#16202B", zorder=4,
                     arrowprops=dict(arrowstyle="-", color="#6B7280", linewidth=0.8,
                                     shrinkA=2, shrinkB=7))
    else:
        ax2.annotate(CLAB[j], (ctx[j], hit[j]), textcoords="offset points",
                     xytext=OFFS[c], ha="center", fontproperties=fa(12),
                     color="#16202B", zorder=4)
ax2.set_xlabel("اندازه‌ی متن مرجع تحویل‌شده به مدل (نویسه)", fontproperties=fa(12.5))
ax2.set_ylabel("نرخ اصابت سند", fontproperties=fa(12.5))
ax2.set_ylim(0.80, 1.0)
ax2.set_yticks(np.arange(0.80, 1.001, 0.05))
ax2.set_yticklabels([fanum(t, 2) for t in np.arange(0.80, 1.001, 0.05)], fontproperties=fa(11))
ax2.set_xticks(np.arange(2000, 8001, 1000))
ax2.set_xticklabels([str(int(t)).translate(_FA) for t in np.arange(2000, 8001, 1000)],
                    fontproperties=fa(11))
ax2.grid(linestyle="--", alpha=0.35)
ax2.set_axisbelow(True)
for sp in ("top", "right"):
    ax2.spines[sp].set_visible(False)
fig2.tight_layout()
p2 = os.path.join(OUT, "chunk_ablation3_tradeoff_expert.png")
fig2.savefig(p2, dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig2)

print("✓", os.path.basename(p1))
print("✓", os.path.basename(p2))
for c in CFGS:
    o = S[c]["overall"]
    print("   %-10s اصابت=%.3f  زمینه=%.0f نویسه" % (c, o["src_hit"], o["n_ctx"] * o["ctx_chars"]))
