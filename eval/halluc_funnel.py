# -*- coding: utf-8 -*-
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(BASE)
from openpyxl import load_workbook

R = [json.loads(l) for l in open("eval1000/claim_halluc_1000_verified.jsonl", encoding="utf-8")]
C = {str(o["id"]): o for o in (json.loads(l) for l in open("eval1000/claim_roles.jsonl", encoding="utf-8")) if not o.get("error")}
sheet = sys.argv[1] if len(sys.argv) > 1 else "eval1000/halluc_review.xlsx"
ws = load_workbook(sheet).worksheets[0]
H = [ws.cell(1, j).value for j in range(1, ws.max_column + 1)]
ci, cv = H.index("شناسه") + 1, H.index("نظر کارشناس") + 1


def is_halluc(v):
    v = (v or "").replace("‌", " ")
    return "غلط" in v or ("گمراه" in v and "درست" not in v)


verdict = {str(ws.cell(r, ci).value): ws.cell(r, cv).value for r in range(2, ws.max_row + 1)}
unreviewed = [k for k, v in verdict.items() if not (v or "").strip()]
if unreviewed: print("هشدار: ردیف‌های بدون نظر کارشناس:", unreviewed)


def stats(t):
    rs = [r for r in R if r.get("verified_unsupported") is not None and (t is None or r["type"] == t)]
    n = len(rs); nc = sum(r["claim_judge"]["n_claims"] for r in rs)
    real = {k: [c for c in o["claims"] if c["in_answer"]] for k, o in C.items() if t is None or o["type"] == t}
    any_ = [k for k, cl in real.items() if cl]
    core = [k for k, cl in real.items() if any(c["role"] == "core" for c in cl)]
    hall = [k for k in core if is_halluc(verdict.get(k))]
    return {"answers": n, "claims": nc,
            "unsupported_claims": sum(len(cl) for cl in real.values()),
            "unsupported_claim_rate": sum(len(cl) for cl in real.values()) / max(1, nc),
            "answers_ge1_unsupported": len(any_), "rate_ge1_unsupported": len(any_) / max(1, n),
            "answers_core_unsupported": len(core), "rate_core_unsupported": len(core) / max(1, n),
            "hallucinated_answers": len(hall), "hallucination_rate": len(hall) / max(1, n),
            "hallucinated_ids": sorted(hall, key=int)}


S = {"کل": stats(None), "عادی": stats("عادی"), "چندگامی": stats("چندپرشی")}
json.dump(S, open("eval1000/halluc_funnel.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for t, s in S.items():
    print(f"[{t}] پاسخ {s['answers']} | ادعای بی‌پشتوانه {s['unsupported_claim_rate']:.3f} | "
          f"پاسخ دارای ادعای بی‌پشتوانه {s['rate_ge1_unsupported']:.3f} | بخش اصلی {s['rate_core_unsupported']:.3f} | "
          f"نرخ توهم {s['hallucination_rate']:.3f} ({s['hallucinated_answers']})")
