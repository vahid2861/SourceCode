# -*- coding: utf-8 -*-
"""Digit-order check against the PDF's own text layer.

When text is extracted from right-to-left (Persian) PDFs, the digits of some multi-digit numbers can come out
reversed (for example 10645 becomes 54601). Each whole number in the extracted text is compared with the numbers
in the PDF's text layer (PyMuPDF): if a number does not occur in the PDF but its reverse does, it is reversed back.
Decimals, dates and identifiers are left untouched."""
import os
import re

_DIGITS = "0-9۰-۹٠-٩"
_TR = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "0123456789" * 2)
# whole integers only: not part of a decimal, a date or a longer number
_RUN = re.compile(rf"(?<![{_DIGITS}.٫/,])[{_DIGITS}]{{2,}}(?![{_DIGITS}]|[.٫/][{_DIGITS}])")
_cache = {}


def pdf_numbers(pdf_path: str) -> set:
    if pdf_path not in _cache:
        import fitz  # PyMuPDF
        text = "".join(page.get_text() for page in fitz.open(pdf_path)).translate(_TR)
        _cache[pdf_path] = set(re.findall(r"\d+", text))
    return _cache[pdf_path]


def fix_text(text: str, numbers: set):
    """Return (fixed_text, number_of_reversed_runs_repaired)."""
    n = [0]

    def rep(m):
        s = m.group(0); v = s.translate(_TR)
        if v != v[::-1] and v not in numbers and v[::-1] in numbers:
            n[0] += 1
            return s[::-1]
        return s

    return _RUN.sub(rep, text or ""), n[0]


def fix_for_pdf(text: str, pdf_path: str):
    if not pdf_path.lower().endswith(".pdf") or not os.path.exists(pdf_path):
        return text, 0
    return fix_text(text, pdf_numbers(pdf_path))
