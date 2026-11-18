# -*- coding: utf-8 -*-
import json, time
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

CSYS = ("تو داورِ دقیقِ سنجشِ توهم در یک سامانه‌ی پرسش‌وپاسخِ فارسی هستی. «متنِ مرجع» و «پاسخِ سامانه» به تو داده می‌شود.\n"
        "۱) پاسخ را به ادعاهای اتمی بشکن: هر ادعا یک واقعیتِ مستقل و قابل‌بررسی است (عدد، نام، شرط، گام، مسیرِ منو، حکم). "
        "جمله‌های تعارفی، پیشنهادِ تماس با پشتیبانی یا کارشناس، و جمله‌هایی که فقط پرسش را تکرار می‌کنند ادعا نیستند.\n"
        "۲) برای هر ادعا تعیین کن آیا «متنِ مرجع» آن را پشتیبانی می‌کند: supported=true اگر صریحا در متن آمده یا مستقیما و "
        "بدونِ فرضِ اضافه از آن نتیجه می‌شود؛ در غیر این صورت false (حتی اگر در دنیای واقعی درست باشد).\n"
        "سخت‌گیر و منصف باش. فقط JSON بده:\n"
        '{"claims": [{"claim": "...", "supported": true}]}')


def make_judge():
    return ChatOpenAI(model="gpt-4o-mini", temperature=0, timeout=90, max_retries=2,
                      model_kwargs={"response_format": {"type": "json_object"}})


def judge_claims(judge, context, answer, ctx_chars=6000):
    h = f"متنِ مرجع:\n{(context or '')[:ctx_chars]}\n\nپاسخِ سامانه:\n{answer or ''}"
    for a in range(6):
        try:
            o = json.loads(judge.invoke([SystemMessage(CSYS), HumanMessage(h)]).content)
            cl = [c for c in (o.get("claims") or []) if isinstance(c, dict) and str(c.get("claim", "")).strip()]
            n = len(cl); u = sum(1 for c in cl if not c.get("supported", False))
            return {"n_claims": n, "n_unsupported": u, "hallucinated": u > 0, "claims": cl}
        except Exception:
            time.sleep(3 + 3 * a)
    return None


def summarize(recs):
    J = [r for r in recs if r.get("claim_judge")]
    if not J:
        return {"n_judged": 0}
    nc = sum(r["claim_judge"]["n_claims"] for r in J); nu = sum(r["claim_judge"]["n_unsupported"] for r in J)
    return {"n_judged": len(J), "halluc_rate": sum(r["claim_judge"]["hallucinated"] for r in J) / len(J),
            "n_hallucinated": sum(r["claim_judge"]["hallucinated"] for r in J),
            "unsupported_claim_rate": (nu / nc) if nc else 0.0, "n_claims": nc, "n_unsupported": nu,
            "zero_claim_answers": sum(1 for r in J if r["claim_judge"]["n_claims"] == 0)}
