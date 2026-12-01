# -*- coding: utf-8 -*-
import os
import sys
import time

import dotenv

import config
import unanswered

dotenv.load_dotenv()

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

_vectorstore = None

def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        import embed_factory
        from langchain_chroma import Chroma
        _vectorstore = Chroma(
            persist_directory=config.PERSIST_DIR,
            collection_name=config.COLLECTION_NAME,
            embedding_function=embed_factory.get_embeddings(),
        )
    return _vectorstore

def _related_sources(vs, text: str, top: int = 3) -> list[str]:
    # نزدیک‌ترین سند همیشه وابسته است؛ سندهای دیگر فقط اگر فاصله‌شان حداکثر LINK_MARGIN بیشتر باشد
    try:
        hits = vs.similarity_search_with_score(text, k=20)
    except Exception:
        return []
    best = {}
    for d, dist in hits:
        src = os.path.basename(str((d.metadata or {}).get("source", "")))
        if not src or src == "unanswered_kb":
            continue
        best[src] = min(best.get(src, float("inf")), dist)
    if not best:
        return []
    ranked = sorted(best.items(), key=lambda t: t[1])
    margin = getattr(config, "LINK_MARGIN", 0.035)
    b = ranked[0][1]
    return [s for s, dist in ranked if dist <= b + margin][:top]

# نگهبان تعارض: پیش از ورود پاسخ کارشناس به پایگاه دانش
_conflict_llm = None

CONFLICT_PROMPT = """تو بازبینِ پایگاه دانشِ پشتیبانیِ یک سازمان هستی. یک کارشناس به سؤالی پاسخ داده و این پاسخ قرار است وارد پایگاه دانش شود.
کارِ تو فقط این است: آیا «پاسخِ جدید» با یکی از «شواهد» (متنِ اسنادِ رسمی یا پاسخ‌های قبلیِ کارشناسان) تعارض دارد؟

تعارض یعنی پاسخِ جدید ادعایی دارد که نمی‌تواند هم‌زمان با ادعای یک شاهد درست باشد، دربارهٔ «همان موضوع»؛ مثلاً:
عدد/درصد/مبلغِ متفاوت، مهلت یا ساعتِ متفاوت، مرجع یا مسئولِ متفاوت، مسیرِ منو یا مراحلِ متفاوت، مجاز/ممنوع یا بله/خیرِ متضاد، نام یا شمارهٔ متفاوت برای همان موجودیت.

این‌ها تعارض نیستند:
- پاسخِ جدید اطلاعاتی دارد که در شواهد نیامده (اطلاعاتِ تازه) — این طبیعی است، چون سؤال به کارشناس ارجاع شده.
- پاسخِ جدید خلاصه‌تر، کامل‌تر یا با کلماتِ دیگر همان چیزِ شاهد را می‌گوید.
- شاهد دربارهٔ موضوعِ دیگری است (مثلاً قراردادِ دیگر، کارگزاریِ دیگر، راهبردِ دیگر).
اگر مطمئن نیستی، تعارض نزن.

سؤال: {question}
پاسخِ جدیدِ کارشناس: {answer}

شواهد:
{evidence}

فقط یک JSON برگردان، بدونِ هیچ متنِ دیگر:
{{"conflict": true یا false, "evidence_id": شمارهٔ شاهدِ متعارض یا null, "quote": "عبارتِ متعارض از شاهد (کوتاه) یا رشتهٔ خالی", "reason": "یک جملهٔ کوتاه: چه چیزی با چه چیزی جور درنمی‌آید"}}"""


def _get_conflict_llm():
    global _conflict_llm
    if _conflict_llm is None:
        from langchain_openai import ChatOpenAI
        _conflict_llm = ChatOpenAI(model=getattr(config, "CONFLICT_MODEL", "gpt-4o-mini"), temperature=0)
    return _conflict_llm


def gather_evidence(vs, question: str, answer: str) -> list[dict]:
    """شواهدِ مقایسه: نزدیک‌ترین chunkهای اسنادِ رسمی + نزدیک‌ترین پاسخ‌های قبلیِ کارشناس."""
    text = f"سؤال: {question}\nپاسخ: {answer}"
    ev = []
    try:
        for d in vs.similarity_search(text, k=getattr(config, "CONFLICT_DOC_K", 5),
                                      filter={"source": {"$ne": "unanswered_kb"}}):
            ev.append({"kind": "سند رسمی", "source": os.path.basename(str(d.metadata.get("source", ""))),
                       "text": d.page_content})
    except Exception as e:
        print(f"  هشدار: بازیابیِ شواهدِ سند ناموفق: {e}")
    try:
        for d in vs.similarity_search(text, k=getattr(config, "CONFLICT_EXPERT_K", 3),
                                      filter={"source": "unanswered_kb"}):
            ev.append({"kind": "پاسخ قبلی کارشناس", "source": f"ردیف {d.metadata.get('answered_from_row', '')}",
                       "text": d.page_content})
    except Exception as e:
        print(f"  هشدار: بازیابیِ پاسخ‌های قبلی ناموفق: {e}")
    return ev


def check_conflict(question: str, answer: str, evidence: list[dict]) -> dict:
    """پاسخِ کارشناس را با شواهد می‌سنجد. خروجی: {conflict, evidence_id, kind, source, quote, reason}.
    در صورتِ خطای LLM، conflict=None برمی‌گرداند (فراخواننده تصمیم می‌گیرد)."""
    import json, re
    if not evidence:
        return {"conflict": False, "evidence_id": None, "kind": "", "source": "", "quote": "", "reason": "شاهدی نبود"}
    ev_txt = "\n\n".join(f"[{i + 1}] ({e['kind']} — {e['source']})\n{e['text'][:1200]}" for i, e in enumerate(evidence))
    msg = CONFLICT_PROMPT.format(question=question, answer=answer, evidence=ev_txt)
    try:
        out = _get_conflict_llm().invoke(msg).content
        m = re.search(r"\{.*\}", out, re.S)
        res = json.loads(m.group(0))
    except Exception as e:
        return {"conflict": None, "evidence_id": None, "kind": "", "source": "", "quote": "",
                "reason": f"خطای بررسی: {type(e).__name__}"}
    eid = res.get("evidence_id")
    src = kind = ""
    if isinstance(eid, int) and 1 <= eid <= len(evidence):
        kind, src = evidence[eid - 1]["kind"], evidence[eid - 1]["source"]
    return {"conflict": bool(res.get("conflict")), "evidence_id": eid, "kind": kind, "source": src,
            "quote": str(res.get("quote", "")), "reason": str(res.get("reason", ""))}


def _answer_hash(answer: str) -> str:
    import hashlib
    return hashlib.sha1(str(answer).strip().encode("utf-8")).hexdigest()[:10]

def sync_answered_to_kb() -> int:
    df = unanswered._load_df()
    mask = df["وضعیت"] == config.STATUS_ANSWERED
    todo = df[mask]
    if todo.empty:
        print(f"[{time.strftime('%H:%M:%S')}] سؤال پاسخ‌داده‌شده‌ای برای ورود به پایگاه داده نیست.")
        return 0

    vs = _get_vectorstore()

    # نگهبان تعارض: پاسخ‌های متعارض وارد نمی‌شوند و به کارشناس برمی‌گردند
    if getattr(config, "CONFLICT_CHECK_ENABLED", False):
        blocked = []
        for i, r in todo.iterrows():
            h = _answer_hash(r["پاسخ"])
            if str(r.get("توضیح تعارض", "")).startswith(f"[h:{h}]"):
                continue                       # کارشناس همین پاسخ را آگاهانه دوباره تأیید کرده
            res = check_conflict(r["سوال"], r["پاسخ"], gather_evidence(vs, r["سوال"], r["پاسخ"]))
            if res["conflict"] is None:
                print(f"  هشدار: بررسیِ تعارضِ ردیف {r['ردیف']} انجام نشد ({res['reason']}); بدونِ بررسی وارد می‌شود.")
                continue
            if res["conflict"]:
                df.at[i, "وضعیت"] = config.STATUS_CONFLICT
                df.at[i, "توضیح تعارض"] = (f"[h:{h}] تعارض با {res['kind']} ({res['source']}): "
                                           f"«{res['quote']}» — {res['reason']}")
                blocked.append(i)
        if blocked:
            print(f"[{time.strftime('%H:%M:%S')}] {len(blocked)} پاسخ به‌خاطرِ تعارض وارد نشد و به کارشناس برگشت.")
            mask = mask & ~df.index.isin(blocked)
            todo = df[mask]
            if todo.empty:
                unanswered._save_df(df)
                return 0

    texts, metadatas, related = [], [], []
    for _, r in todo.iterrows():
        # متنی که embed و ذخیره می‌شود: سؤال + پاسخ کنار هم
        text = f"سؤال: {r['سوال']}\nپاسخ: {r['پاسخ']}"
        rel = _related_sources(vs, text)
        texts.append(text)
        related.append("; ".join(rel))
        metadatas.append({
            "source": "unanswered_kb",
            "topic": r["موضوع"],
            "responder": r["پاسخ‌دهنده"],
            "answered_from_row": r["ردیف"],
            "related_sources": "; ".join(rel),
        })

    vs.add_texts(texts=texts, metadatas=metadatas)

    # تغییر وضعیت به «وارد پایگاه داده شد» + ثبت اسناد مرتبط
    df.loc[mask, "اسناد مرتبط"] = related
    df.loc[mask, "وضعیت"] = config.STATUS_INGESTED
    unanswered._save_df(df)

    print(f"[{time.strftime('%H:%M:%S')}] {len(todo)} سؤال به پایگاه داده اضافه و وضعیتشان به‌روزرسانی شد.")
    return len(todo)

def flag_stale_for_source(source: str) -> int:
    base = os.path.basename(str(source)).strip()
    if not base:
        return 0
    df = unanswered._load_df()
    mask = (df["وضعیت"] == config.STATUS_INGESTED) & \
           df["اسناد مرتبط"].fillna("").str.contains(base, regex=False)
    rows = df.loc[mask, "ردیف"].astype(str).tolist()
    if not rows:
        return 0
    vs = _get_vectorstore()
    for rid in rows:
        try:
            vs._collection.delete(where={"answered_from_row": rid})
        except Exception as e:
            print(f"  هشدار: حذفِ رکوردِ برداریِ ردیف {rid} ناموفق: {e}")
    df.loc[mask, "وضعیت"] = config.STATUS_STALE
    unanswered._save_df(df)
    print(f"[{time.strftime('%H:%M:%S')}] {len(rows)} پاسخِ وابسته به «{base}» پرچمِ «نیازمند بازبینی» خورد.")
    return len(rows)

def backfill_related_sources() -> int:
    df = unanswered._load_df()
    mask = (df["وضعیت"] == config.STATUS_INGESTED) & (df["اسناد مرتبط"].fillna("") == "")
    todo = df[mask]
    if todo.empty:
        print("رکوردی برای backfill نیست.")
        return 0
    vs = _get_vectorstore()
    for i, r in todo.iterrows():
        rel = _related_sources(vs, f"سؤال: {r['سوال']}\nپاسخ: {r['پاسخ']}")
        df.at[i, "اسناد مرتبط"] = "; ".join(rel)
    unanswered._save_df(df)
    print(f"{len(todo)} رکورد backfill شد.")
    return len(todo)

def run_loop(interval_hours: float = 12) -> None:
    print(f"Agent همگام‌سازی هر {interval_hours} ساعت اجرا می‌شود. (Ctrl+C برای توقف)")
    while True:
        try:
            sync_answered_to_kb()
        except Exception as e:
            print(f"خطا در اجرای sync: {type(e).__name__}: {e}")
        time.sleep(interval_hours * 3600)

if __name__ == "__main__":
    if "--loop" in sys.argv:
        run_loop(12)
    elif "--backfill" in sys.argv:
        backfill_related_sources()
    else:
        sync_answered_to_kb()
