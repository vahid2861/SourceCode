# -*- coding: utf-8 -*-
import os
import re
import json
import uuid

import config
from langchain_core.documents import Document

_chunk_llm = None

def _get_llm():
    global _chunk_llm
    if _chunk_llm is None:
        from langchain_openai import ChatOpenAI
        model = getattr(config, "CHUNK_AGENT_MODEL", "gpt-4o")
        _chunk_llm = ChatOpenAI(model=model, temperature=0)
    return _chunk_llm

def _doc_markdown(file_path: str) -> str:
    import main
    conv = main._get_converter()
    result = conv.convert(file_path)
    import digit_check  # تطبیق ترتیب ارقام با متن خود PDF
    return digit_check.fix_for_pdf(result.document.export_to_markdown(), file_path)[0]

_BOUNDARY_RE = re.compile(r"(?m)^(?:#{1,6}\s|\s*ماده\s+[\d۰-۹]+|\s*تبصره\b|\s*\|)")

def _windows(md: str, max_chars: int):
    if len(md) <= max_chars:
        return [md]
    starts = [m.start() for m in _BOUNDARY_RE.finditer(md)]
    if not starts or starts[0] != 0:
        starts = [0] + starts
    starts.append(len(md))
    units = [md[starts[i]:starts[i + 1]] for i in range(len(starts) - 1)]
    windows, buf = [], ""
    for u in units:
        if buf and len(buf) + len(u) > max_chars:
            windows.append(buf); buf = u
        else:
            buf += u
    if buf:
        windows.append(buf)
    return windows

_SYSTEM = (
    "تو یک متخصصِ ساختاردهیِ اسنادِ فارسی (به‌ویژه حقوقی/آیین‌نامه‌ای) برای سیستمِ RAG هستی. "
    "بخشی از یک سند به‌صورتِ markdown به تو داده می‌شود. باید آن را به «چانک»های معنادار بشکنی و "
    "برای هر چانک تصمیم بگیری از کدام روش استفاده شود. قوانینِ سخت را مو‌به‌مو رعایت کن:\n\n"
    "۱) هر عنوان/تیتر → یک چانکِ مستقل (mode=structure, role=heading).\n"
    "۲) هر «ماده» به‌همراهِ همهٔ بندها و تبصره‌هایش → دقیقاً یک چانک (mode=structure, role=article). "
    "هرگز چند ماده را در یک چانک نگذار و هرگز یک ماده را بینِ دو چانک نشکن.\n"
    "۳) هر سطرِ جدول (که به‌صورتِ یک جمله آمده) → یک چانکِ مستقل (mode=structure, role=table_row).\n"
    "۴) متنِ آزاد/توضیحیِ طولانی و بی‌ساختار (بدونِ ماده و تیتر) → روشِ parent-child "
    "(mode=parent_child): متن را به بخش‌های منطقی (هر گام یا هر موضوعِ مستقل) تقسیم کن؛ هر "
    "بخش یک «والد» است با text کاملِ همان بخش و ۲ تا ۵ «فرزندِ» خوداتکا. هر فرزند باید یک "
    "پاراگراف یا یک گامِ کاملِ معنادار باشد، نه یک جملهٔ تک؛ چانک‌ها را بیش‌ازحد ریز نکن.\n\n"
    "خروجی فقط یک JSON معتبر با این ساختار، بدونِ هیچ توضیحِ اضافه:\n"
    '{"chunks":[\n'
    '  {"mode":"structure","role":"heading|article|table_row","title":"عنوانِ کوتاه","text":"متنِ کاملِ چانک"},\n'
    '  {"mode":"parent_child","title":"عنوانِ بخش","text":"متنِ کاملِ والد","children":["فرزند ۱","فرزند ۲"]}\n'
    "]}\n"
    "متن را کلمه‌به‌کلمه حفظ کن؛ چیزی را خلاصه، حذف یا اضافه نکن. فقط مرزبندی کن."
)

def _strip_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()

def _llm_segment(section_md: str):
    from langchain_core.messages import SystemMessage, HumanMessage
    resp = _get_llm().invoke(
        [SystemMessage(content=_SYSTEM), HumanMessage(content=section_md)]
    ).content
    data = json.loads(_strip_fence(resp))
    chunks = data.get("chunks", [])
    return chunks if isinstance(chunks, list) else []

def _split_article_children(text: str):
    parts = re.split(r"(?m)(?=^\s*(?:تبصره|بند|[\d۰-۹]+\s*[-ـ.)]))", text)
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) >= 2:
        return parts
    # fallback: تقسیم بر اساس جمله
    sents = re.split(r"(?<=[.؟!])\s+", text)
    sents = [s.strip() for s in sents if s.strip()]
    return sents if len(sents) >= 2 else [text]

def _mk_parent_children(parent_text, children_texts, source, title):
    pid = uuid.uuid4().hex[:16]
    docs = []
    for ch in children_texts:
        ch = (ch or "").strip()
        if not ch:
            continue
        md = {"source": source, "chunk_mode": "parent_child", "is_child": True,
              "parent_id": pid, "parent_text": parent_text}
        if title:
            md["headings"] = title
        docs.append(Document(page_content=ch, metadata=md))
    if not docs:  # اگر فرزندی نبود، خود والد یک chunk می‌شود
        md = {"source": source, "chunk_mode": "parent_only"}
        if title:
            md["headings"] = title
        docs.append(Document(page_content=parent_text, metadata=md))
    return docs

def _specs_to_docs(specs, source: str):
    art_max = getattr(config, "CHUNK_ARTICLE_MAX_CHARS", 3500)
    docs = []
    for sp in specs:
        mode = (sp.get("mode") or "structure").strip()
        title = (sp.get("title") or "").strip()
        text = (sp.get("text") or "").strip()
        if not text:
            continue
        if mode == "parent_child":
            children = sp.get("children") or []
            docs += _mk_parent_children(text, children, source, title)
            continue
        role = (sp.get("role") or "text").strip()
        if role == "article" and len(text) > art_max:
            docs += _mk_parent_children(text, _split_article_children(text), source, title or "ماده")
        else:
            md = {"source": source, "chunk_mode": "structure", "role": role}
            if title:
                md["headings"] = title
            docs.append(Document(page_content=text, metadata=md))
    return docs

def chunk_file(file_path: str):
    source = os.path.basename(file_path)
    md = _doc_markdown(file_path)
    if not md or not md.strip():
        return []
    max_in = getattr(config, "CHUNK_AGENT_MAX_INPUT_CHARS", 16000)
    all_docs = []
    for win in _windows(md, max_in):
        if not win.strip():
            continue
        specs = _llm_segment(win)
        all_docs += _specs_to_docs(specs, source)
    return all_docs

if __name__ == "__main__":
    import sys, dotenv
    sys.stdout.reconfigure(encoding="utf-8")
    dotenv.load_dotenv()
    if len(sys.argv) < 2:
        print("usage: python chunk_agent.py <file.pdf>"); sys.exit(1)
    docs = chunk_file(sys.argv[1])
    print(f"تعداد chunk: {len(docs)}")
    from collections import Counter
    modes = Counter(d.metadata.get("chunk_mode") for d in docs)
    roles = Counter(d.metadata.get("role") for d in docs if d.metadata.get("role"))
    parents = set(d.metadata.get("parent_id") for d in docs if d.metadata.get("parent_id"))
    print("modes:", dict(modes)); print("roles:", dict(roles))
    if parents:
        print(f"parent-child: {len(parents)} والد | "
              f"{sum(1 for d in docs if d.metadata.get('parent_id'))} فرزند")
    for i, d in enumerate(docs[:6]):
        print(f"\n--- chunk {i} [{d.metadata.get('chunk_mode')}/{d.metadata.get('role','')}] "
              f"({len(d.page_content)} chars) ---")
        print(d.page_content[:300])
