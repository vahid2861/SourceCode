# -*- coding: utf-8 -*-
import json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ["NO_PROXY"] = "*"
for k in ("HTTP_PROXY", "HTTPS_PROXY"): os.environ.pop(k, None)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(BASE)
import dotenv; dotenv.load_dotenv(os.path.join(BASE, ".env"))
from concurrent.futures import ThreadPoolExecutor
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

M = ChatOpenAI(model="gpt-4o", temperature=0, timeout=120, max_retries=2,
               model_kwargs={"response_format": {"type": "json_object"}})
ROLE_SYS = ("تو داورِ دقیقِ ارزیابیِ یک سامانه‌ی پرسش‌وپاسخ هستی. «پرسش»، «پاسخ سامانه» و فهرستی از ادعاهای پاسخ داده می‌شود "
            "که در متن مرجع پشتوانه نداشته‌اند. برای هر ادعا نقش آن در پاسخ را تعیین کن:\n"
            "core: بخشی از پاسخ اصلی به پرسش است؛ یعنی اطلاعاتی که پرسش مستقیما خواسته (عدد، نام، شرط، مهلت، گام، حکم، "
            "نتیجه‌ی محاسبه، یا پاسخ بله/خیر به بخشی از پرسش). اگر این ادعا حذف شود پاسخ پرسش ناقص یا متفاوت می‌شود.\n"
            "supplementary: مکمل است و پاسخ اصلی را تغییر نمی‌دهد؛ مانند هشدار، توصیه، نکته‌ی عمومی، نظر، جمع‌بندی کلی، "
            "یا پیامد و اهمیت کلی که پرسش مستقیما نخواسته. اگر حذف شود پاسخ اصلی همچنان کامل است.\n"
            "در صورت تردید core بده.\n"
            'فقط JSON: {"roles": ["core" | "supplementary", ...]} به همان ترتیب ادعاها.')
IN_SYS = ("«پاسخ سامانه» و فهرستی از «ادعا»ها داده می‌شود که ادعی شده از این پاسخ استخراج شده‌اند. برای هر ادعا بگو آیا "
          "پاسخ سامانه واقعا این ادعا را بیان کرده است: true اگر پاسخ صریحا یا با همان معنا آن را گفته؛ false اگر پاسخ آن را "
          "نگفته، خلاف آن را گفته، یا ادعا فقط بازگویی پرسش است و پاسخ آن را تایید نکرده.\n"
          'فقط JSON: {"in_answer": [true, false, ...]} به همان ترتیب ادعاها.')


def ask(sys_, h, key, n):
    for a in range(6):
        try:
            v = json.loads(M.invoke([SystemMessage(sys_), HumanMessage(h)]).content).get(key, [])
            if len(v) != n: raise ValueError("len")
            return v
        except Exception:
            time.sleep(3 + 3 * a)
    return None


def work(r):
    cl = [c for c in r["claim_judge"]["claims"] if not c.get("supported") and c.get("supported_4o") is False]
    lst = "\n".join(f"{i + 1}. {c['claim']}" for i, c in enumerate(cl))
    roles = ask(ROLE_SYS, f"پرسش: {r['question']}\n\nپاسخ سامانه:\n{r['answer']}\n\nادعاها:\n{lst}", "roles", len(cl))
    ina = ask(IN_SYS, f"پاسخ سامانه:\n{r['answer']}\n\nادعاها:\n{lst}", "in_answer", len(cl))
    if roles is None or ina is None:
        return {"id": r["id"], "type": r["type"], "error": True}
    return {"id": r["id"], "type": r["type"], "n_claims": r["claim_judge"]["n_claims"],
            "claims": [{"claim": c["claim"], "role": ro, "in_answer": bool(x)} for c, ro, x in zip(cl, roles, ina)]}


R = [json.loads(l) for l in open("eval1000/claim_halluc_1000_verified.jsonl", encoding="utf-8")]
todo = [r for r in R if r.get("verified_unsupported")]
with ThreadPoolExecutor(max_workers=6) as ex:
    out = list(ex.map(work, todo))
with open("eval1000/claim_roles.jsonl", "w", encoding="utf-8") as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
print("پاسخ‌های دارای ادعای بی‌پشتوانه:", len(todo), "| خطا:", sum(1 for o in out if o.get("error")))
