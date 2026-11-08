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
    try:
        docs = vs.similarity_search(text, k=6)
    except Exception:
        return []
    seen, out = set(), []
    for d in docs:
        src = os.path.basename(str((d.metadata or {}).get("source", "")))
        if not src or src == "unanswered_kb" or src in seen:
            continue
        seen.add(src)
        out.append(src)
        if len(out) >= top:
            break
    return out

def sync_answered_to_kb() -> int:
    df = unanswered._load_df()
    mask = df["وضعیت"] == config.STATUS_ANSWERED
    todo = df[mask]
    if todo.empty:
        print(f"[{time.strftime('%H:%M:%S')}] سؤال پاسخ‌داده‌شده‌ای برای ورود به پایگاه داده نیست.")
        return 0

    vs = _get_vectorstore()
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
