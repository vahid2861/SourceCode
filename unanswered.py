# -*- coding: utf-8 -*-
import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd

import config

_FALLBACK_ANCHOR = "از مسئول مربوطه"

def is_fallback(answer: str) -> bool:
    return bool(answer) and _FALLBACK_ANCHOR in answer

def _load_df() -> pd.DataFrame:
    if os.path.exists(config.EXCEL_PATH):
        df = pd.read_excel(config.EXCEL_PATH, sheet_name=config.SHEET_NAME,
                           dtype=str).fillna("")
        # اطمینان از وجود همه‌ی ستون‌ها
        for col in config.COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[config.COLUMNS]
    return pd.DataFrame(columns=config.COLUMNS)

def _save_df(df: pd.DataFrame) -> None:
    df.to_excel(config.EXCEL_PATH, sheet_name=config.SHEET_NAME, index=False)
    _apply_status_dropdown()

def _apply_status_dropdown() -> None:
    from openpyxl import load_workbook
    from openpyxl.worksheet.datavalidation import DataValidation

    col = config.COLUMNS.index("وضعیت") + 1          # شماره‌ی ستون «وضعیت» (۱-مبنا)
    letter = chr(ord("A") + col - 1)                  # حرف ستون (مثلا E)
    wb = load_workbook(config.EXCEL_PATH)
    ws = wb[config.SHEET_NAME]
    formula = '"' + ",".join(config.ALL_STATUSES) + '"'
    dv = DataValidation(type="list", formula1=formula, allow_blank=True)
    dv.add(f"{letter}2:{letter}1000")                 # ردیف‌های داده (تا ۱۰۰۰ ردیف)
    ws.add_data_validation(dv)
    wb.save(config.EXCEL_PATH)

def _load_cache() -> dict:
    if os.path.exists(config.EMB_CACHE_PATH):
        with open(config.EMB_CACHE_PATH, "rb") as f:
            return pickle.load(f)
    return {}

def _save_cache(cache: dict) -> None:
    with open(config.EMB_CACHE_PATH, "wb") as f:
        pickle.dump(cache, f)

_embeddings = None

def _default_embed(text: str) -> list[float]:
    global _embeddings
    if _embeddings is None:
        import embed_factory
        _embeddings = embed_factory.get_embeddings()
    return _embeddings.embed_query(text)

def _cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom else 0.0

def _best_match(qvec, df, cache, statuses, embed_fn, require_answer=False):
    best_score, best_row, changed = 0.0, None, False
    subset = df[df["وضعیت"].isin(statuses)]
    for _, row in subset.iterrows():
        if require_answer and not str(row["پاسخ"]).strip():
            continue
        rid = str(row["ردیف"])
        vec = cache.get(rid)
        if vec is None:                       # اگر در کش نبود، یک‌بار embed و کش می‌کنیم
            vec = embed_fn(row["سوال"])
            cache[rid] = vec
            changed = True
        s = _cosine(qvec, vec)
        if s > best_score:
            best_score, best_row = s, row
    return best_score, best_row, changed

def add_question(question: str, topic: str | None = None, embed_fn=None,
                 precomputed_vec=None, thread_id: str | None = None) -> int | None:
    question = (question or "").strip()
    if not question:
        return None

    embed_fn = embed_fn or _default_embed
    new_vec = precomputed_vec if precomputed_vec is not None else embed_fn(question)

    df = _load_df()
    cache = _load_cache()

    score_w, _, ch1 = _best_match(
        new_vec, df, cache, [config.STATUS_WAITING], embed_fn
    )
    if score_w >= config.DUP_THRESHOLD:
        if ch1:
            _save_cache(cache)
        return None                           # تکراری است → ثبت نمی‌شود

    existing_ids = pd.to_numeric(df["ردیف"], errors="coerce").dropna()
    next_id = int(existing_ids.max()) + 1 if len(existing_ids) else 1

    new_row = {
        "ردیف": str(next_id),
        "سوال": question,
        "موضوع": (topic or "").strip(),
        "تاریخ ثبت سوال": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "وضعیت": config.STATUS_WAITING,
        "پاسخ": "",
        "پاسخ‌دهنده": "",
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    _save_df(df)

    cache[str(next_id)] = new_vec
    _save_cache(cache)
    return next_id

def print_report() -> None:
    df = _load_df()
    if df.empty:
        print("هنوز هیچ سؤال بی‌پاسخی ذخیره نشده است.")
        return
    print(f"تعداد سؤال‌ها: {len(df)}  →  {config.EXCEL_PATH}\n")
    for status in config.ALL_STATUSES:
        sub = df[df["وضعیت"] == status]
        print(f"■ {status}: {len(sub)}")
        for _, r in sub.iterrows():
            print(f"   [{r['ردیف']}] ({r['موضوع']}) {r['سوال']}")

if __name__ == "__main__":
    try:
        import sys
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print_report()
