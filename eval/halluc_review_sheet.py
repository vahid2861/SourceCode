# -*- coding: utf-8 -*-
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(BASE)
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

A = {str(json.loads(l)["id"]): json.loads(l) for l in open("eval1000/eval1000_answers.jsonl", encoding="utf-8")}
C = [json.loads(l) for l in open("eval1000/claim_roles.jsonl", encoding="utf-8")]
C = [o for o in C if not o.get("error") and any(c["in_answer"] and c["role"] == "core" for c in o["claims"])]
C.sort(key=lambda o: (o["type"] != "عادی", int(o["id"])))

wb = Workbook(); ws = wb.active; ws.title = "بررسی کارشناس"; ws.sheet_view.rightToLeft = True
ws.append(["ردیف", "شناسه", "نوع پرسش", "پرسش", "پاسخ سامانه", "ادعای بی‌پشتوانه (اصلی)", "ادعای بی‌پشتوانه (مکمل)",
           "پاسخ مرجع", "نظر کارشناس", "توضیح", "متن بازیابی‌شده (منبع)"])
for i, o in enumerate(C, 1):
    r = A[str(o["id"])]
    core = "\n".join("• " + c["claim"] for c in o["claims"] if c["in_answer"] and c["role"] == "core")
    sup = "\n".join("• " + c["claim"] for c in o["claims"] if c["in_answer"] and c["role"] != "core")
    ws.append([i, o["id"], "چندگامی" if o["type"] == "چندپرشی" else "عادی", r["question"], r["answer"], core, sup,
               r["reference"], "", "", (r.get("context") or "")[:32000]])
for j, w in enumerate([6, 8, 10, 40, 60, 45, 35, 45, 16, 30, 80], 1):
    ws.column_dimensions[ws.cell(1, j).column_letter].width = w
for row in ws.iter_rows():
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top", horizontal="right", readingOrder=2)
        c.font = Font(name="B Nazanin", size=12, bold=c.row == 1, color="FFFFFF" if c.row == 1 else "000000")
        if c.row == 1: c.fill = PatternFill("solid", fgColor="1F3864")
ws.freeze_panes = "E2"
dv = DataValidation(type="list", formula1='"درست,غلط,گمراه‌کننده"', allow_blank=True)
ws.add_data_validation(dv); dv.add(f"I2:I{ws.max_row}")
wb.save("eval1000/halluc_review.xlsx")
print("eval1000/halluc_review.xlsx:", len(C), "پاسخ")
