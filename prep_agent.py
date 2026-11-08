# -*- coding: utf-8 -*-
import os
import re
import unicodedata

import config

# نگاشت حروف عربی → فارسی (ي/ك/ى/ة و همزه‌های عربی روی الف)
_AR2FA = {
    "ي": "ی",  # ي → ی
    "ى": "ی",  # ى (الف مقصوره) → ی
    "ك": "ک",  # ك → ک
    "ة": "ه",  # ة → ه
    "أ": "ا",  # أ → ا
    "إ": "ا",  # إ → ا
    "ﻻ": "لا",  # ﻻ → لا
    "‌": "‌",  # ZWNJ (نگه داشته می‌شود)
}
_AR2FA_TABLE = {ord(k): v for k, v in _AR2FA.items() if k != v}

# ارقام عربی هندی (٠..٩) → ارقام فارسی (۰..۹)
_ARABIC_DIGITS = {ord("٠") + i: chr(0x06F0 + i) for i in range(10)}

_HARAKAT_RE = re.compile("[ً-ْٰـ]")  # + ـ (کشش/تطویل U+0640)

_INVISIBLE_RE = re.compile("[​‎‏﻿­⁠]")

# امضاها/آرتیفکت‌های رایج اسکنر و شماره‌صفحه‌های تکی
_SCANNER_RE = re.compile(
    r"(?im)^\s*(scanned\s+with\s+camscanner|scanned\s+by\s+\w+|"
    r"cam\s?scanner|www\.\S+scanner\S*)\s*$"
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

# کلماتی که در انتهای خط با خط‌تیره شکسته شده‌اند: «کلمـ-\nه» → «کلمـه»
_HYPHEN_BREAK_RE = re.compile(r"(\S)[-‐]\s*\n\s*(\S)")

# نیم‌فاصلهٔ پیشوندها: «می / نمی» چسبیده به فعل بعدی
_PREFIX_MI_RE = re.compile(r"(?<![ء-ی])(ن?می)\s+(?=[ء-ی])")
# نیم‌فاصلهٔ پسوندهای پرکاربرد پس از حرف
_SUFFIX_RE = re.compile(
    r"([ء-ی])\s+(های|هایی|ها|تری?ن|ترین|تر|ام|ات|اش|مان|تان|شان)"
    r"(?=[\s،؛۔\.\!\?\)\]]|$)"
)

# فاصله پیش از علائم نگارشی و بعد از پرانتز باز، و فشرده‌سازی فاصله
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([،؛؟۔\.\!\?:;،؛؟])")
_MULTISPACE_RE = re.compile(r"[ \t ]{2,}")
_MULTINEWLINE_RE = re.compile(r"\n{3,}")

# علائم نگارشی لاتین → فارسی وقتی در بافت فارسی باشند
_COMMA_FA_RE = re.compile(r"([ء-ی])\s*,\s*(?=[ء-ی])")
_QMARK_FA_RE = re.compile(r"([ء-ی])\s*\?")
_SEMI_FA_RE = re.compile(r"([ء-ی])\s*;\s*")

def _rule_clean(text: str, stats: dict):
    if not text:
        return text, [], []
    original = text

    text = unicodedata.normalize("NFKC", text)

    # استخراج URL/ایمیل به متادیتا (پیش از حذف، ثبت شوند)
    urls = _URL_RE.findall(text)
    emails = _EMAIL_RE.findall(text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)

    # حذف امضای اسکنر و کاراکترهای نامرئی
    text = _SCANNER_RE.sub("", text)
    text = _INVISIBLE_RE.sub("", text)

    # حروف عربی → فارسی، ارقام عربی → فارسی، حذف اعراب
    text = text.translate(_AR2FA_TABLE)
    text = text.translate(_ARABIC_DIGITS)
    n_harakat = len(_HARAKAT_RE.findall(text))
    text = _HARAKAT_RE.sub("", text)

    # اتصال کلمات شکسته در انتهای خط
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)

    # نیم‌فاصله‌ها
    n_mi = len(_PREFIX_MI_RE.findall(text))
    text = _PREFIX_MI_RE.sub(r"\1‌", text)
    n_suffix = len(_SUFFIX_RE.findall(text))
    text = _SUFFIX_RE.sub(r"\1‌\2", text)

    # علائم نگارشی فارسی
    text = _COMMA_FA_RE.sub(r"\1، ", text)
    text = _SEMI_FA_RE.sub(r"\1؛ ", text)
    text = _QMARK_FA_RE.sub(r"\1؟", text)

    # فاصله‌ها
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _MULTISPACE_RE.sub(" ", text)
    text = _MULTINEWLINE_RE.sub("\n\n", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = text.strip()

    stats["harakat_removed"] += n_harakat
    stats["nimfasele_fixed"] += n_mi + n_suffix
    stats["chars_before"] += len(original)
    stats["chars_after"] += len(text)
    if urls or emails:
        stats["urls_extracted"] += len(urls) + len(emails)
    return text, urls, emails

def preprocess(text: str):
    stats = _new_stats()
    clean, urls, emails = _rule_clean(text, stats)
    return clean, stats

_prep_llm = None

_LLM_SYSTEM = (
    "تو یک ویراستارِ متنِ فارسی هستی. متنِ خامِ استخراج‌شده از یک سند (احتمالاً از PDF یا OCR) "
    "به تو داده می‌شود. وظیفهٔ تو:\n"
    "۱) تصحیحِ غلط‌های آشکارِ املایی و OCR بدونِ تغییرِ معنا.\n"
    "۲) اصلاحِ نیم‌فاصله و فاصله‌گذاری.\n"
    "۳) اگر متن با یک تیتر/عنوان شروع می‌شود، آن را در فیلدِ heading بده.\n"
    "۴) چند کلیدواژهٔ اصلی را در keywords بده.\n"
    "هیچ محتوایی را حذف، خلاصه یا اضافه نکن. فقط پاسخ را به‌صورتِ JSON با کلیدهای "
    '"text"، "heading"، "keywords" برگردان و هیچ توضیحِ دیگری ننویس.'
)

def _get_llm():
    global _prep_llm
    if _prep_llm is None:
        from langchain_openai import ChatOpenAI
        model = getattr(config, "PREP_LLM_MODEL", "gpt-4o-mini")
        _prep_llm = ChatOpenAI(model=model, temperature=0)
    return _prep_llm

def _strip_json_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()

def _llm_enhance(text: str, stats: dict):
    import json
    max_chars = getattr(config, "PREP_LLM_MAX_CHARS", 6000)
    if not text or len(text) > max_chars:
        return text, "", []
    try:
        from langchain_core.messages import SystemMessage, HumanMessage
        resp = _get_llm().invoke([
            SystemMessage(content=_LLM_SYSTEM),
            HumanMessage(content=text),
        ]).content
        data = json.loads(_strip_json_fence(resp))
        new_text = (data.get("text") or "").strip() or text
        heading = (data.get("heading") or "").strip()
        kws = data.get("keywords") or []
        if isinstance(kws, str):
            kws = [kws]
        kws = [str(k).strip() for k in kws if str(k).strip()][:8]
        stats["llm_ok"] += 1
        return new_text, heading, kws
    except Exception as e:
        stats["llm_failed"] += 1
        stats["last_error"] = f"{type(e).__name__}: {e}"
        return text, "", []

def _new_stats() -> dict:
    return {
        "docs": 0, "chars_before": 0, "chars_after": 0,
        "harakat_removed": 0, "nimfasele_fixed": 0, "urls_extracted": 0,
        "llm_ok": 0, "llm_failed": 0, "headings_added": 0, "last_error": "",
    }

class PrepStats(dict):
    def summary(self) -> str:
        delta = self["chars_before"] - self["chars_after"]
        s = (f"{self['docs']} chunk | نیم‌فاصله:{self['nimfasele_fixed']} "
             f"| اعراب:{self['harakat_removed']} | URL:{self['urls_extracted']} "
             f"| Δchars:{delta}")
        if self["llm_ok"] or self["llm_failed"]:
            s += f" | LLM ✓{self['llm_ok']}/✗{self['llm_failed']}"
        if self["headings_added"]:
            s += f" | headings:{self['headings_added']}"
        return s

def preprocess_docs(docs) -> PrepStats:
    stats = PrepStats(_new_stats())
    use_llm = getattr(config, "PREP_USE_LLM", False)
    for d in docs:
        stats["docs"] += 1
        clean, urls, emails = _rule_clean(d.page_content, stats)
        heading, kws = "", []
        if use_llm:
            clean, heading, kws = _llm_enhance(clean, stats)
        d.page_content = clean
        # غنی‌سازی متادیتا (فیلدهای سادهٔ سازگار با Chroma)
        try:
            if urls:
                d.metadata["urls"] = " ".join(urls[:10])
            if emails:
                d.metadata["emails"] = " ".join(emails[:10])
            if heading and not d.metadata.get("headings"):
                d.metadata["headings"] = heading
                stats["headings_added"] += 1
            if kws:
                d.metadata["keywords"] = "، ".join(kws)
        except Exception:
            pass
    return stats

# اجرای مستقیم برای تست سریع روی یک نمونه متن
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    sample = (
        "ماده ۲۷ قانون كار در انجام وظايف محوله قصور مي كند و آيين نامه ها را نقض "
        "مي نمايد.\nScanned with CamScanner\nاطلاعات بيشتر در www.example.com موجود است."
    )
    out, st = preprocess(sample)
    print("--- ورودی ---"); print(sample)
    print("--- خروجی ---"); print(out)
    print("--- آمار ---"); print(st)
