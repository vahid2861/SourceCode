from datetime import datetime

from django.utils import timezone

import config
import unanswered
import kb_agent

from .models import Question

def _parse_row_id(val) -> int | None:
    try:
        return int(str(val).strip())
    except (ValueError, TypeError):
        return None

def sync_excel_to_sql() -> int:
    df = unanswered._load_df()
    count = 0
    for _, r in df.iterrows():
        rid = _parse_row_id(r["ردیف"])
        if rid is None:
            continue
        Question.objects.update_or_create(
            row_id=rid,
            defaults={
                "question": str(r["سوال"]).strip(),
                "topic": str(r["موضوع"]).strip(),
                "registered_at": str(r["تاریخ ثبت سوال"]).strip(),
                "status": str(r["وضعیت"]).strip() or Question.STATUS_WAITING,
                "answer": str(r["پاسخ"]).strip(),
                "responder": str(r["پاسخ‌دهنده"]).strip(),
                "conflict_note": str(r.get("توضیح تعارض", "")).strip(),
            },
        )
        count += 1
    return count

def mark_irrelevant(row_id: int) -> Question:
    df = unanswered._load_df()
    mask = df["ردیف"].astype(str).str.strip() == str(row_id)
    if not mask.any():
        raise ValueError(f"سؤال با ردیف {row_id} در اکسل یافت نشد.")

    df.loc[mask, "وضعیت"] = config.STATUS_IRRELEVANT
    unanswered._save_df(df)
    sync_excel_to_sql()
    return Question.objects.get(row_id=row_id)

def answer_question(row_id: int, answer: str, responder: str) -> Question:
    answer = (answer or "").strip()
    if not answer:
        raise ValueError("پاسخ خالی است.")

    df = unanswered._load_df()
    mask = df["ردیف"].astype(str).str.strip() == str(row_id)
    if not mask.any():
        raise ValueError(f"سؤال با ردیف {row_id} در اکسل یافت نشد.")

    # نوشتن پاسخ در اکسل و تغییر وضعیت به «پاسخ داده شده»
    df.loc[mask, "پاسخ"] = answer
    df.loc[mask, "پاسخ‌دهنده"] = responder or ""
    df.loc[mask, "وضعیت"] = config.STATUS_ANSWERED
    unanswered._save_df(df)

    kb_agent.sync_answered_to_kb()

    # برگرداندن وضعیت‌های نهایی اکسل به SQL
    sync_excel_to_sql()

    q = Question.objects.get(row_id=row_id)
    if not q.answered_at:
        q.answered_at = timezone.now()
        q.save(update_fields=["answered_at"])
    return q
