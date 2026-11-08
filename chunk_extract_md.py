# -*- coding: utf-8 -*-
import os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("GANJINEH_OCR", "0")  # اسناد متنی‌اند؛ OCR لازم نیست
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import dotenv; dotenv.load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
import config, chunk_agent

OUT = os.path.join(config.BASE_DIR, "chunk_ablation", "md")
os.makedirs(OUT, exist_ok=True)
pdfs = sorted(f for f in os.listdir(config.DOCUMENTS_DIR) if f.lower().endswith(".pdf"))
print(f"{len(pdfs)} سندِ PDF", flush=True)
for i, f in enumerate(pdfs, 1):
    dst = os.path.join(OUT, f[:-4] + ".md")
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"  [{i}/{len(pdfs)}] cached: {f}", flush=True); continue
    t0 = time.time()
    md = chunk_agent._doc_markdown(os.path.join(config.DOCUMENTS_DIR, f)) or ""
    with open(dst, "w", encoding="utf-8") as fp:
        fp.write(md)
    print(f"  [{i}/{len(pdfs)}] {f}: {len(md)} chars ({time.time()-t0:.0f}s)", flush=True)
print("✓ markdown آماده شد در chunk_ablation/md", flush=True)
