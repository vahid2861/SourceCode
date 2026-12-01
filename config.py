# -*- coding: utf-8 -*-
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PERSIST_DIR = os.path.join(BASE_DIR, "Chroma_DB")
COLLECTION_NAME = "RAG_VDB"
EMBED_MODEL = "text-embedding-3-large"   # مدل OpenAI (خط پایه/فالبک)

EMBED_BACKEND = "e5"
# پوشه‌ی محلی مدل e5؛ با متغیر محیطی EMBED_MODEL_E5 هم می‌توان آن را تعیین کرد
EMBED_MODEL_E5 = os.environ.get("EMBED_MODEL_E5") or os.path.join(BASE_DIR, "models", "e5-large")

EXCEL_PATH = os.path.join(BASE_DIR, "unanswered_questions.xlsx")
SHEET_NAME = "questions"
EMB_CACHE_PATH = os.path.join(BASE_DIR, "unanswered_emb.pkl")

# ستون‌های اکسل (به همین ترتیب)
COLUMNS = ["ردیف", "سوال", "موضوع", "تاریخ ثبت سوال", "وضعیت", "پاسخ", "پاسخ‌دهنده", "اسناد مرتبط",
           "توضیح تعارض"]

# حالت‌های وضعیت
STATUS_WAITING = "در انتظار پاسخ"
STATUS_ANSWERED = "پاسخ داده شده"
STATUS_INGESTED = "وارد پایگاه داده شد"
STATUS_IRRELEVANT = "نامرتبط"   # سؤال خارج از حوزه‌ی سازمان؛ پیگیری نمی‌شود
STATUS_STALE = "نیازمند بازبینی"
STATUS_CONFLICT = "تعارض با منابع"  # پاسخ با سند رسمی یا پاسخ قبلی کارشناس تعارض دارد

# همه‌ی وضعیت‌ها (برای منوی کشویی ستون «وضعیت» در اکسل)
ALL_STATUSES = [STATUS_WAITING, STATUS_ANSWERED, STATUS_INGESTED, STATUS_IRRELEVANT, STATUS_STALE,
                STATUS_CONFLICT]

# نگهبان تعارض (kb_agent.check_conflict): پاسخ کارشناس پیش از ورود با اسناد و پاسخ‌های قبلی مقایسه می‌شود
CONFLICT_CHECK_ENABLED = True
CONFLICT_MODEL = "gpt-4o-mini"
CONFLICT_DOC_K = 5        # تعداد قطعه‌ی سند رسمی به‌عنوان شاهد
CONFLICT_EXPERT_K = 3     # تعداد پاسخ قبلی کارشناس به‌عنوان شاهد

# شباهت بالاتر از این = سؤال تکراری (روی e5 کالیبره شد)
DUP_THRESHOLD = 0.905

# حاشیه‌ی وابستگی پاسخ کارشناس به سند (انقضای خودکار، kb_agent._related_sources)
# کالیبره روی ۱۴۰ پاسخ و اعتبارسنجی روی ۱۴۰ پاسخ جدا (eval/expiry): recall ۱۰۰٪، دقت علامت‌گذاری ۰٫۷۳
LINK_MARGIN = 0.035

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
