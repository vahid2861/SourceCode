# -*- coding: utf-8 -*-
import os, sys, json, time, random, math
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["NO_PROXY"] = "*"
for k in ("HTTP_PROXY", "HTTPS_PROXY"): os.environ.pop(k, None)
BASE = os.path.dirname(os.path.abspath(__file__)); os.chdir(BASE); sys.path.insert(0, BASE)
import numpy as np
import dotenv; dotenv.load_dotenv(os.path.join(BASE, ".env"))
import config, chromadb
from concurrent.futures import ThreadPoolExecutor
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

TARGET, WIN, SEED = 100, 6, 20260929
DUP = 0.965
rng = random.Random(SEED)
col = chromadb.PersistentClient(path=config.PERSIST_DIR).get_collection("RAG_VDB")
got = col.get(include=["documents", "metadatas"])
by_doc = {}
for cid, doc, m in zip(got["ids"], got["documents"], got["metadatas"]):
    src = str(m.get("source", "")).split("\\")[-1]
    if not src.endswith(".pdf"): continue                     # پاسخ‌های کارشناس (unanswered_kb) کنار
    by_doc.setdefault(src, []).append((cid, doc, m.get("headings", "")))
tot = sum(len(v) for v in by_doc.values())
# سهم هر سند متناسب با حجمش، حداقل ۳
quota = {d: max(3, round(TARGET * 5 * len(v) / tot)) for d, v in by_doc.items()}   # ۱.۶ برابر برای جبران ردشده‌ها
windows = []
for d, chunks in by_doc.items():
    starts = list(range(0, max(1, len(chunks) - WIN + 1), max(1, WIN // 2)))
    rng.shuffle(starts)
    for s in starts[:quota[d]]:
        windows.append((d, chunks[s:s + WIN]))
rng.shuffle(windows)
print(f"اسناد: {len(by_doc)} | قطعه‌ها: {tot} | پنجره‌های نامزد: {len(windows)}", flush=True)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.4, timeout=60, max_retries=2,
                 model_kwargs={"response_format": {"type": "json_object"}})
chk = ChatOpenAI(model="gpt-4o-mini", temperature=0, timeout=60, max_retries=2,
                 model_kwargs={"response_format": {"type": "json_object"}})
GSYS = ("تو برای ارزیابی یک چت‌بات پرسش‌وپاسخ بورس کالا، از روی چند «قطعه»ی شماره‌دار از یک سند، یک پرسش «تجمیعی» "
        "فارسی می‌سازی: پرسشی که کاربر واقعی می‌پرسد و پاسخ کاملش نیازمند گردآوری چند مورد از «دست‌کم سه قطعه‌ی مختلف» است؛ "
        "مانند «همه‌ی ... کدام‌اند؟»، «چه شرایط/مدارک/مراحل/تعهداتی ...؟» یا «X و Y از نظر ... چه تفاوتی دارند؟». "
        "پرسش باید مستقل و بدون ارجاع به «این متن» یا «قطعه» باشد و موضوع مشخص همین قطعه‌ها را با نام دقیقش بیاورد (نام دقیق قرارداد، کالا، سامانه، ماده، نقش یا فرایند)، نه یک پرسش کلی مثل «مراحل ثبت‌نام چیست؟». از قالب‌های تکراری «مراحل و شرایط ... چیست؟» پرهیز کن.\n"
        'فقط JSON: {"question": "...", "answer": "پاسخ کامل و فهرست‌وار", '
        '"facts": ["هر مورد لازم به‌صورت یک عبارت کوتاه که عینا در متن هست"], "chunks": [شماره‌ی قطعه‌های لازم]}\n'
        "اگر از این قطعه‌ها نمی‌شود چنین پرسشی ساخت، {\"question\": \"\"} برگردان.")
CSYS = ("تو ناظر کیفیت داده‌ی ارزیابی هستی. با توجه به قطعه‌ها، پرسش، پاسخ و فهرست موارد، سه بررسی انجام بده و JSON بده:\n"
        '{"grounded": true/false (همه‌ی پاسخ عینا از قطعه‌ها قابل استخراج است؟), '
        '"multi_chunk": true/false (پاسخ کامل واقعا به اطلاعات دست‌کم سه قطعه‌ی متفاوت نیاز دارد؟), '
        '"natural": true/false (پرسشی طبیعی و مستقل است که یک کاربر واقعی می‌پرسد؟)}')

def body(chunks):
    return "\n\n".join(f"[قطعه {i + 1}] {c[1][:1400]}" for i, c in enumerate(chunks))

def make(win):
    d, chunks = win
    b = body(chunks)
    for a in range(3):
        try:
            o = json.loads(llm.invoke([SystemMessage(GSYS), HumanMessage(f"سند: {d}\n\n{b}")]).content)
            q = (o.get("question") or "").strip()
            if not q: return None
            facts = [str(x).strip() for x in o.get("facts", []) if str(x).strip()]
            used = sorted({int(x) for x in o.get("chunks", []) if str(x).isdigit() and 1 <= int(x) <= len(chunks)})
            if len(facts) < 3 or len(used) < 3: return None
            c = json.loads(chk.invoke([SystemMessage(CSYS), HumanMessage(
                f"{b}\n\nپرسش: {q}\nپاسخ: {o.get('answer', '')}\nموارد: {facts}")]).content)
            if not (c.get("grounded") and c.get("multi_chunk") and c.get("natural")): return None
            return {"question": q, "answer": o.get("answer", "").strip(), "gold_entities": facts,
                    "sources": [d], "chunk_ids": [chunks[i - 1][0] for i in used], "n_chunks": len(used),
                    "n_facts": len(facts), "type": "تجمیعی"}
        except Exception:
            time.sleep(3)
    return None

with ThreadPoolExecutor(max_workers=8) as ex:
    cands = [r for r in ex.map(make, windows) if r]
print(f"پرسش‌های پذیرفته‌شده پس از کنترل: {len(cands)} از {len(windows)}", flush=True)
json.dump(cands, open(os.path.join(BASE, "eval1000", "agg_candidates.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

import embed_factory
emb = embed_factory.get_embeddings()
ev = [x["question"] for x in json.load(open(os.path.join(BASE, "eval1000", "eval1000.json"), encoding="utf-8"))]
E = np.array(emb.embed_documents(ev)); E /= np.linalg.norm(E, axis=1, keepdims=True)
C = np.array(emb.embed_documents([c["question"] for c in cands])); C /= np.linalg.norm(C, axis=1, keepdims=True)
keep, kept_vecs = [], []
per_doc = {}
order = sorted(range(len(cands)), key=lambda i: rng.random())
for i in order:
    if float((C[i] @ E.T).max()) >= DUP: continue
    if kept_vecs and float(max(C[i] @ v for v in kept_vecs)) >= DUP: continue
    keep.append(cands[i]); kept_vecs.append(C[i])
# پخش متوازن بین اسناد تا سقف ۱۰۰
final, cnt = [], {}
share = {d: max(3, round(TARGET * len(v) / tot)) for d, v in by_doc.items()}
for c in keep:
    d = c["sources"][0]
    if cnt.get(d, 0) < share[d]: final.append(c); cnt[d] = cnt.get(d, 0) + 1
for c in keep:
    if len(final) >= TARGET: break
    if c not in final: final.append(c)
final = final[:TARGET]
for i, c in enumerate(final, 1): c["id"] = f"agg{i}"
json.dump(final, open(os.path.join(BASE, "eval1000", "agg_questions_docs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
from collections import Counter
print(f"✓ {len(final)} پرسش تجمیعی | پس از حذف تکراری {len(keep)}", flush=True)
print(Counter(c["sources"][0] for c in final).most_common(), flush=True)
print("میانگین قطعه‌ی لازم: %.1f | میانگین مورد لازم: %.1f" % (np.mean([c["n_chunks"] for c in final]), np.mean([c["n_facts"] for c in final])))
for c in final[:6]: print("  •", c["question"])

