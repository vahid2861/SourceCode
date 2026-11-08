# -*- coding: utf-8 -*-
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PERSIST_DIR = os.path.join(BASE_DIR, "Chroma_DB")
COLLECTION_NAME = "RAG_VDB"
EMBED_MODEL = "text-embedding-3-large"   # مدل OpenAI (خط پایه/فالبک)

EMBED_BACKEND = "e5"
# پوشه‌ی محلی مدل e5 (روی سیستم دیگر، این مسیر را به محل دانلود مدل تغییر دهید)
EMBED_MODEL_E5 = r"E:\python\models\e5-large"

EXCEL_PATH = os.path.join(BASE_DIR, "unanswered_questions.xlsx")
SHEET_NAME = "questions"
EMB_CACHE_PATH = os.path.join(BASE_DIR, "unanswered_emb.pkl")

# ستون‌های اکسل (به همین ترتیب)
COLUMNS = ["ردیف", "سوال", "موضوع", "تاریخ ثبت سوال", "وضعیت", "پاسخ", "پاسخ‌دهنده", "اسناد مرتبط"]

# حالت‌های وضعیت
STATUS_WAITING = "در انتظار پاسخ"
STATUS_ANSWERED = "پاسخ داده شده"
STATUS_INGESTED = "وارد پایگاه داده شد"
STATUS_IRRELEVANT = "نامرتبط"   # سؤال خارج از حوزه‌ی سازمان؛ پیگیری نمی‌شود
STATUS_STALE = "نیازمند بازبینی"

# همه‌ی وضعیت‌ها (برای منوی کشویی ستون «وضعیت» در اکسل)
ALL_STATUSES = [STATUS_WAITING, STATUS_ANSWERED, STATUS_INGESTED, STATUS_IRRELEVANT, STATUS_STALE]

# شباهت بالاتر از این = سؤال تکراری (روی e5 کالیبره شد)
DUP_THRESHOLD = 0.905

# تعداد chunk بازیابی‌شده؛ از آزمایش k روی ۳۰۰ سؤال
RETRIEVER_K = 5

DOCUMENTS_DIR = os.path.join(BASE_DIR, "Documents")
# سایدکار ردگیری: hash هر فایل برای تشخیص تغییر/فایل جدید/حذف‌شده
DOC_INDEX_PATH = os.path.join(BASE_DIR, "doc_index.json")
# پسوندهای پشتیبانی‌شده (فعلا فقط PDF)
DOC_EXTS = {".pdf"}
# هر چند ثانیه پوشه پایش شود (حالت --loop)
DOC_WATCH_INTERVAL = 60
CHUNK_MAX_TOKENS = 800
# توضیح جایگاه هر chunk در سند، قبل از embedding
DOC_CONTEXTUAL_RETRIEVAL = True

# پیش‌پردازش متن (قاعده‌محور + LLM)
PREP_ENABLED = True
PREP_USE_LLM = True
PREP_LLM_MODEL = "gpt-4o-mini"
PREP_LLM_MAX_CHARS = 6000

# عامل قطعه‌بندی: ساختارآگاه برای ماده/تبصره، والد-فرزند برای متن آزاد
CHUNK_AGENT_ENABLED = True
CHUNK_AGENT_MODEL = "gpt-4o"          # مدل قوی؛ چانک‌کردن یک‌بار اتفاق می‌افتد
CHUNK_AGENT_MAX_INPUT_CHARS = 16000
CHUNK_ARTICLE_MAX_CHARS = 3500

USE_KNOWLEDGE_GRAPH = True
KG_PATH = os.path.join(BASE_DIR, "kg_graph.json")
# هنگام پاسخ، از گره‌های منطبق تا این تعداد پرش (hop) همسایه جمع می‌شود
KG_MAX_HOPS = 2
# سقف تعداد سه‌تایی‌هایی که به‌عنوان «زمینه‌ی گراف» به مدل داده می‌شود
KG_MAX_TRIPLES = 30
