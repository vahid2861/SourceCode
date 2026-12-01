# -*- coding: utf-8 -*-
import os, sys, json, re, random
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import config, chromadb
import dotenv; dotenv.load_dotenv()
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

random.seed(20260715)
N_SINGLE, N_MULTI = 720, 320   # کمی بیشتر تا بعد ددوپ ~۱۰۰۰ بماند
WORKERS = 10
OUT_DIR = os.path.join(config.BASE_DIR, "eval1000")
os.makedirs(OUT_DIR, exist_ok=True)

col = chromadb.PersistentClient(path=config.PERSIST_DIR).get_collection(config.COLLECTION_NAME)
data = col.get(include=["documents", "metadatas"])
items = [(d, (m or {}).get("source", "?")) for d, m in zip(data["documents"], data["metadatas"])
         if d and len(d.strip()) >= 80]
by_src = defaultdict(list)
for d, s in items:
    by_src[s].append(d)
print(f"usable chunks: {len(items)} | sources: {len(by_src)}")

# نمونه‌ی تک‌پرشی: chunkهای یکتا
single_pick = random.sample(items, min(N_SINGLE, len(items)))
# نمونه‌ی چندپرشی: جفت chunk از یک سند
multi_pick = []
srcs_multi = [s for s, lst in by_src.items() if len(lst) >= 2]
for _ in range(N_MULTI):
    s = random.choice(srcs_multi)
    a, b = random.sample(by_src[s], 2)
    multi_pick.append((a, b, s))

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.6,
                 model_kwargs={"response_format": {"type": "json_object"}})

SINGLE_SYS = (
    "تو یک کاربرِ واقعیِ سامانهٔ معاملاتیِ «بورس کالای ایران» هستی. از «متن» زیر یک سؤالِ "
    "طبیعیِ فارسی بپرس که واقعاً یک کاربر می‌پرسد و پاسخش دقیقاً در همین متن هست؛ سپس پاسخِ "
    "دقیق، درست و مختصر را فقط بر اساسِ همین متن بنویس. قواعد مهم: (۱) سؤال کاملاً مستقل و "
    "خودبسنده باشد و به «متن»/«سند»/سؤالِ دیگری ارجاع ندهد. (۲) طبیعی و کاربردی باشد نه "
    "بازنویسیِ عینِ متن. (۳) اگر متن عددی/تعریفی است، سؤال را روی همان دقیق کن. "
    'خروجی فقط JSON: {"question": "...", "answer": "..."}'
)
MULTI_SYS = (
    "تو یک کاربرِ واقعیِ «بورس کالای ایران» هستی. از دو «متن» زیر یک سؤالِ «چندپرشی» بساز که "
    "برای پاسخ‌دادن باید اطلاعاتِ هر دو متن با هم ترکیب شود (مثلاً مقایسه، محاسبه، شرط، یا "
    "ارتباطِ دو مفهوم) — نه سؤالی که فقط از یک متن جواب بگیرد. سپس پاسخِ دقیق و مختصر را بر "
    "اساسِ ترکیبِ هر دو متن بنویس. قواعد: سؤال کاملاً مستقل و خودبسنده باشد و به متن‌ها ارجاع "
    "ندهد؛ طبیعی باشد. اگر ترکیبِ معنادار ممکن نبود، یک سؤالِ چندبخشی از دلِ همین دو متن بساز. "
    'خروجی فقط JSON: {"question": "...", "answer": "..."}'
)

def _parse(txt):
    try:
        o = json.loads(txt)
        q = (o.get("question") or "").strip()
        a = (o.get("answer") or "").strip()
        return (q, a) if q and a else None
    except Exception:
        return None

def gen_single(i, item):
    chunk, src = item
    try:
        r = llm.invoke([SystemMessage(content=SINGLE_SYS),
                        HumanMessage(content="متن:\n" + chunk[:1600])]).content
        p = _parse(r)
        if not p:
            return None
        return {"type": "عادی", "question": p[0], "answer": p[1], "sources": [os.path.basename(str(src))]}
    except Exception as e:
        print(f"  ! single {i}: {type(e).__name__}")
        return None

def gen_multi(i, tup):
    a, b, src = tup
    try:
        r = llm.invoke([SystemMessage(content=MULTI_SYS),
                        HumanMessage(content="متن ۱:\n" + a[:1100] + "\n\nمتن ۲:\n" + b[:1100])]).content
        p = _parse(r)
        if not p:
            return None
        return {"type": "چندپرشی", "question": p[0], "answer": p[1], "sources": [os.path.basename(str(src))]}
    except Exception as e:
        print(f"  ! multi {i}: {type(e).__name__}")
        return None

def pmap(fn, xs):
    out = [None] * len(xs)
    done = [0]

    def w(pair):
        i, x = pair
        r = fn(i, x)
        done[0] += 1
        if done[0] % 50 == 0:
            print(f"  ... {done[0]}/{len(xs)}", flush=True)
        return i, r
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for i, r in ex.map(w, list(enumerate(xs))):
            out[i] = r
    return [r for r in out if r]

print("تولیدِ تک‌پرشی‌ها...")
singles = pmap(gen_single, single_pick)
print(f"single ok: {len(singles)}")
print("تولیدِ چندپرشی‌ها...")
multis = pmap(gen_multi, multi_pick)
print(f"multi ok: {len(multis)}")

def norm(q):
    q = re.sub(r"\s+", " ", q).strip()
    q = q.replace("ي", "ی").replace("ك", "ک")
    return re.sub(r"[؟?.،,:؛\s]", "", q)

seen, final = set(), []
for qa in singles + multis:
    k = norm(qa["question"])
    if k and k not in seen:
        seen.add(k)
        final.append(qa)

# ترتیب: ترکیب عادی/چندپرشی، سقف ~۱۰۰۰
random.shuffle(final)
final = final[:1000]
for idx, qa in enumerate(final, 1):
    qa["id"] = idx
print(f"\nنهایی بعدِ ددوپ: {len(final)}  (عادی={sum(1 for x in final if x['type']=='عادی')}, "
      f"چندپرشی={sum(1 for x in final if x['type']=='چندپرشی')})")

json.dump(final, open(os.path.join(OUT_DIR, "eval1000.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)

lines = ["# مجموعهٔ ارزیابیِ بورس کالا — {} سؤال (گراندد بر دادهٔ واقعی)".format(len(final)),
         "# نوعِ هر سؤال کنارِ شماره مشخص است. سؤال‌ها مستقل و خودبسنده‌اند.",
         "", "=" * 60, "بخش ۱ — سؤال‌ها", "=" * 60, ""]
for qa in final:
    lines.append(f"{qa['id']}. ({qa['type']}) {qa['question']}")
lines += ["", "=" * 60, "بخش ۲ — پاسخ‌ها", "=" * 60, ""]
for qa in final:
    lines.append(f"{qa['id']}. {qa['answer']}")
open(os.path.join(OUT_DIR, "eval1000.txt"), "w", encoding="utf-8").write("\n".join(lines))

print("✓ ذخیره شد در", OUT_DIR)
print("   - eval1000.json  (ساختاریافته برای ارزیابیِ خودکار)")
print("   - eval1000.txt   (اول سؤال‌ها، بعد پاسخ‌ها)")
