# -*- coding: utf-8 -*-
import os
import sys
import json
import time
import hashlib

import dotenv

import config
import main

dotenv.load_dotenv()

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

def _file_hash(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()

def _load_index() -> dict:
    if os.path.exists(config.DOC_INDEX_PATH):
        with open(config.DOC_INDEX_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def _save_index(idx: dict) -> None:
    with open(config.DOC_INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=2)

def _scan_files() -> dict:
    found = {}
    for root, _, files in os.walk(config.DOCUMENTS_DIR):
        for name in files:
            ext = os.path.splitext(name)[1].lower()
            if ext in config.DOC_EXTS and not name.startswith("~$"):  # ~$ = فایل موقت Word
                full = os.path.join(root, name)
                source = os.path.relpath(full, config.DOCUMENTS_DIR).replace("\\", "/")
                found[source] = full
    return found

def sync_once() -> dict:
    os.makedirs(config.DOCUMENTS_DIR, exist_ok=True)
    idx = _load_index()
    found = _scan_files()
    added = changed = removed = 0

    # فایل‌های جدید یا تغییریافته
    for source, full in found.items():
        try:
            h = _file_hash(full)
        except Exception as e:
            print(f"  هشدار: خواندنِ «{source}» ناموفق بود: {e}")
            continue
        prev = idx.get(source)
        if prev and prev.get("hash") == h:
            continue                                  # بدون تغییر → رد می‌شویم
        is_new = prev is None
        print(f"[{time.strftime('%H:%M:%S')}] {'جدید' if is_new else 'تغییریافته'}: {source} …")
        try:
            n = main.ingest_file(full, source)
        except Exception as e:
            print(f"  خطا در ingest «{source}»: {type(e).__name__}: {e}")
            continue
        idx[source] = {"hash": h, "chunks": n,
                       "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        added += is_new
        changed += (not is_new)
        print(f"   ✓ {n} chunk وارد پایگاه داده شد.")
        if not is_new:
            try:
                import kb_agent
                kb_agent.flag_stale_for_source(source)
            except Exception as e:
                print(f"  هشدار: پرچمِ بازبینیِ «{source}» ناموفق: {e}")

    # فایل‌هایی که از پوشه حذف شده‌اند → از پایگاه دانش هم پاک شوند
    for source in [s for s in idx if s not in found]:
        print(f"[{time.strftime('%H:%M:%S')}] حذف‌شده: {source} → پاک‌سازی از KB")
        main.delete_source(source)
        if getattr(config, "USE_KNOWLEDGE_GRAPH", False):
            try:
                import kg
                n_kg = kg.remove_source(source)
                print(f"   ✓ {n_kg} یالِ منسوب به این سند از گراف دانش پاک شد.")
            except Exception as e:
                print(f"  هشدار: پاک‌سازیِ گراف برای «{source}» ناموفق: {e}")
        try:
            import kb_agent
            kb_agent.flag_stale_for_source(source)
        except Exception as e:
            print(f"  هشدار: پرچمِ بازبینیِ «{source}» ناموفق: {e}")
        del idx[source]
        removed += 1

    _save_index(idx)
    if added or changed or removed:
        print(f"خلاصه: {added} جدید، {changed} تغییریافته، {removed} حذف‌شده.")
    else:
        print(f"[{time.strftime('%H:%M:%S')}] تغییری نبود.")
    return {"added": added, "changed": changed, "removed": removed}

def run_loop(interval: int = None) -> None:
    interval = interval or config.DOC_WATCH_INTERVAL
    print(f"Agent اسناد هر {interval} ثانیه پوشه‌ی Documents را پایش می‌کند. (Ctrl+C برای توقف)")
    while True:
        try:
            sync_once()
        except Exception as e:
            print(f"خطا در پایش: {type(e).__name__}: {e}")
        time.sleep(interval)

if __name__ == "__main__":
    if "--loop" in sys.argv:
        run_loop()
    else:
        sync_once()
