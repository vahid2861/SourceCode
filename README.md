# چت‌بات پرسش‌وپاسخ سازمانی مبتنی بر RAG

کد پایان‌نامه‌ی کارشناسی ارشد: دستیار پرسش‌وپاسخ فارسی برای مدیریت دانش سازمانی و پاسخ‌گویی به مشتریان، بر پایه‌ی تولید تقویت‌شده با بازیابی (RAG).

> **برای اجرای کد، راهنمای قدم‌به‌قدم را در فایل [HOW_TO_RUN.md](HOW_TO_RUN.md) ببینید** (نسخه‌ی یک‌صفحه‌ای PDF: «راهنمای اجرا برای داوران.pdf»).

## ساختار

موتور سامانه:

```
config.py                    تنظیمات مشترک (مسیرها، مدل‌ها، k، آستانه‌ها)
main.py                      فایل اصلی: گراف پاسخ‌گویی (LangGraph) بازیابی ← تولید پاسخ ← ثبت پرسش بی‌پاسخ؛ چت در خط فرمان
doc_agent.py                 پایش پوشه‌ی Documents و ورود خودکار اسناد جدید، تغییرکرده و حذف‌شده
prep_agent.py                پیش‌پردازش متن (قاعده‌محور + مدل زبانی)
chunk_agent.py               عامل قطعه‌بندی چندروشی (ساختارآگاه / والد-فرزند)
kg.py                        ساخت و پیمایش گراف دانش
embed_factory.py             بارگذاری مدل تعبیه (e5 محلی یا OpenAI)
unanswered.py                ثبت پرسش‌های بی‌پاسخ و حذف تکراری معنایی
kb_agent.py                  ورود پاسخ تاییدشده‌ی کارشناس به پایگاه دانش
```

وب‌اپ (`webapp/`):

```
start.bat                    اجرای هم‌زمان بک‌اند (پورت 8000) و رابط کاربری (پورت 3000)
backend/                     بک‌اند Django: accounts (کاربران و نقش‌ها)، chat (گفت‌وگو و پاسخ جریانی)، qa (پنل پرسش‌های بی‌پاسخ)
frontend-glass/              رابط کاربری HTML/CSS/JS
```

ساخت مجموعه‌ی پرسش و آزمایش‌های فصل ۵:

```
generate_eval1000.py         ساخت هزار پرسش و پاسخ مرجع از روی اسناد
gen_agg_questions_docs.py    ساخت پرسش‌های تجمیعی آزمون حذفی
k_study.py                   ساخت مجموعه‌ی ۳۰۰ پرسشی و مطالعه‌ی مقدار k
embedding_compare.py         مقایسه‌ی سه مدل تعبیه
chunk_extract_md.py          استخراج متن اسناد برای مقایسه‌ی روش‌های قطعه‌بندی
chunk_ablation2.py           ساخت نمایه‌ی هفت روش قطعه‌بندی مقایسه‌ای
chunk_ablation3.py           ارزیابی هشت روش قطعه‌بندی
chunk_ablation3_charts.py    نمودار مقایسه‌ی روش‌های قطعه‌بندی
eval_answers.py              گرفتن پاسخ سامانه برای هزار پرسش
eval_metrics.py              محاسبه‌ی معیارهای راگاس، معنایی و بازیابی روی پاسخ‌ها
build_noctx_e5.py            ساخت نمایه‌ی بدون بازیابی زمینه‌ای برای آزمون حذفی
ablation_eval.py             آزمون حذفی روی ۲۰۰ پرسش عادی و چندگامی
eval/ablation300_test.py     آزمون حذفی روی ۱۰۰ پرسش تجمیعی
eval/ablation300_final.py    جمع‌بندی آزمون حذفی ۳۰۰ پرسشی
cost_table.py                برآورد هزینه‌ی فراخوانی مدل‌ها
llama_default_baseline.py    محک پیکربندی پیش‌فرض LlamaIndex
eval/timing300.py            زمان پاسخ در سطح موتور
eval/web_e2e_1000.py         زمان پاسخ انتها به انتها از مسیر وب‌اپ
eval/expert_loop_test.py     آزمون حلقه‌ی کارشناس (پیش و پس از ورود پاسخ کارشناس)
calibrate_e5_thresholds.py   کالیبره‌کردن آستانه‌ی حذف تکراری
fig_chunk_example.py         شکل ۲-۲ (مقایسه‌ی دو روش قطعه‌بندی)
```
## پیش‌نیازها

- Python 3.13 (ویندوز؛ برای تعبیه‌سازی سریع، کارت گرافیک NVIDIA با CUDA توصیه می‌شود)
- کلید API سرویس OpenAI (برای تولید پاسخ، عامل قطعه‌بندی، بازیابی زمینه‌ای و گراف)
- مدل تعبیه‌ی `intfloat/multilingual-e5-large` (حدود ۲٫۲ گیگابایت) که باید دانلود شود (بخش ۱)
- فقط برای مقایسه‌ی مدل‌های تعبیه (`embedding_compare.py`): مدل `jinaai/jina-embeddings-v3`
- فقط برای وب‌اپ: SQL Server با یک دیتابیس خالی به نام `Thesis` و ODBC Driver 18 (یا بدون آن، با SQLite؛ بخش ۴)

## فرایند اجرا

### ۱) نصب

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install -r webapp/requirements-web.txt
copy .env.example .env
```

در فایل `.env` مقدار `OPENAI_API_KEY` را بگذارید.

مدل تعبیه را دانلود کنید (مسیر مقصد دلخواه است):

```
python -c "from huggingface_hub import snapshot_download; snapshot_download('intfloat/multilingual-e5-large', local_dir=r'C:\models\e5-large')"
```

**مسیر مدل را در کد عوض کنید:** در `config.py` مقدار `EMBED_MODEL_E5` (اکنون `E:\python\models\e5-large`، مسیر سیستم نویسنده) را به پوشه‌ی دانلودشده تغییر دهید. برای مقایسه‌ی مدل‌های تعبیه هم `jinaai/jina-embeddings-v3` را به همین روش دانلود کنید و مسیرش را در فهرست `MODELS` فایل `embedding_compare.py` (اکنون `E:\python\emb_bench\jina_model`) بگذارید.

### ۲) ساخت پایگاه دانش

اسناد مرجع (PDF) را در پوشه‌ی `Documents/` بگذارید و اجرا کنید:

```
python doc_agent.py            # یک بار پایش و ورود اسناد
python doc_agent.py --loop     # پایش دائمی پوشه (هر ۶۰ ثانیه)
```

برای هر سند جدید یا تغییرکرده این مراحل به ترتیب انجام می‌شود: استخراج متن با Docling ← پیش‌پردازش (`prep_agent`) ← قطعه‌بندی با عامل چندروشی (`chunk_agent`) ← بازیابی زمینه‌ای ← تعبیه‌سازی با e5 و ذخیره در `Chroma_DB/` ← استخراج سه‌تایی‌ها و به‌روزرسانی `kg_graph.json`. سند حذف‌شده از پایگاه هم حذف می‌شود. این مرحله فقط یک بار (و پس از تغییر اسناد) لازم است و به دلیل فراخوانی‌های مدل زبانی برای هر سند کوچک چند دقیقه طول می‌کشد.

### ۳) چت در خط فرمان

```
python main.py
```

ابتدا یک شناسه‌ی کاربر می‌پرسد (تاریخچه‌ی گفت‌وگوی هر شناسه در `chat_memory.sqlite` می‌ماند) و سپس پرسش‌ها را پاسخ می‌دهد.

### ۴) وب‌اپ

```
cd webapp\backend
python manage.py migrate
python manage.py seed_users
cd ..
start.bat
```

بدون SQL Server، پیش از این دستورها در همان خط فرمان `set THESIS_DB=sqlite` را اجرا کنید تا دیتابیس SQLite ساخته و استفاده شود.

`seed_users` سه کاربر نمونه می‌سازد: `admin`، `personnel` (کارشناس) و `user`. `start.bat` بک‌اند را روی پورت 8000 و رابط کاربری را روی پورت 3000 بالا می‌آورد و مرورگر را باز می‌کند.

### ۵) حلقه‌ی کارشناس (پرسش‌های بی‌پاسخ)

1. پرسشی که پاسخش در اسناد پیدا نشود، پس از حذف تکراری معنایی، در `unanswered_questions.xlsx` (و پنل کارشناس وب‌اپ) با وضعیت «در انتظار پاسخ» ثبت می‌شود.
2. کارشناس پاسخ را می‌نویسد و وضعیت را «پاسخ داده شده» می‌کند (در اکسل یا پنل وب).
3. اجرای `python kb_agent.py` (یا `--loop` برای اجرای دوره‌ای) پاسخ‌های تاییدشده را وارد پایگاه برداری می‌کند و وضعیت به «وارد پایگاه داده شد» تغییر می‌کند؛ از این به بعد پرسش‌های مشابه با پاسخ کارشناس جواب می‌گیرند.

### ۶) ارزیابی‌ها (فصل ۵)

ارزیابی‌ها روی اسناد خودتان اجرا می‌شوند. ابتدا (پس از ساخت پایگاه دانش در بخش ۲) مجموعه‌ی پرسش را از روی همان اسناد بسازید:

```
python generate_eval1000.py          # هزار پرسش و پاسخ مرجع → eval1000\eval1000.json
python gen_agg_questions_docs.py     # پرسش‌های تجمیعی آزمون حذفی → eval1000\agg_questions_docs.json
```

مجموعه‌ی ۳۰۰ پرسشی آزمون‌های بازیابی (`eval_set.json`) در اولین اجرای `k_study.py` ساخته می‌شود.

| ارزیابی | اجرا (به ترتیب) |
|---|---|
| مطالعه‌ی k (داده‌های شکل ۵-۱) | `k_study.py` |
| مقایسه‌ی سه مدل تعبیه (جدول ۵-۲ و داده‌های شکل ۵-۲) | `embedding_compare.py` (پس از `k_study.py`؛ ورودی‌ها را با دستور زیر جدول آماده کنید) |
| مقایسه‌ی هشت روش قطعه‌بندی (جدول ۵-۳، شکل ۵-۳) | `chunk_extract_md.py` (استخراج متن اسناد) ← `chunk_ablation2.py` (ساخت نمایه‌ی هفت روش مقایسه‌ای) ← `chunk_ablation3.py` ← `chunk_ablation3_charts.py` |
| کیفیت پاسخ روی هزار پرسش با معیارهای راگاس (جدول ۵-۴) | `eval_answers.py` ← `eval_metrics.py` |
| آزمون حذفی مولفه‌ها (جدول ۵-۵) | `build_noctx_e5.py` (نمایه‌ی بدون بازیابی زمینه‌ای) ← `ablation_eval.py` (۲۰۰ پرسش عادی و چندگامی) ← `eval\ablation300_test.py` (۱۰۰ پرسش تجمیعی) ← `eval\ablation300_final.py` |
| هزینه (جدول ۵-۶) | `cost_table.py` (پس از `eval_answers.py` و `chunk_extract_md.py`) |
| محک LlamaIndex | `llama_default_baseline.py` |
| زمان پاسخ در سطح موتور | `eval\timing300.py` |
| زمان پاسخ انتها به انتها در وب | وب‌اپ را روشن کنید، سپس `eval\web_e2e_1000.py` |
| حلقه‌ی کارشناس | `eval\expert_loop_test.py` (پس از پاسخ کارشناس به چند پرسش بی‌پاسخ، بخش ۵) |
| کالیبره‌کردن آستانه‌ی حذف تکراری (داده‌های شکل ۴-۵) | `calibrate_e5_thresholds.py` |
| شکل ۲-۲ | `fig_chunk_example.py` |

ورودی‌های `embedding_compare.py` (متن همه‌ی قطعه‌های پایگاه دانش و مجموعه‌ی ۳۰۰ پرسشی):

```
mkdir emb_bench\data
copy eval_set.json emb_bench\data\
python -c "import json, chromadb, config; d = chromadb.PersistentClient(path=config.PERSIST_DIR).get_collection(config.COLLECTION_NAME).get(include=['documents'])['documents']; json.dump(d, open(r'emb_bench\data\chunks.json', 'w', encoding='utf-8'), ensure_ascii=False)"
```

همه‌ی اسکریپت‌ها را از ریشه‌ی مخزن اجرا کنید (مثلا `python eval\timing300.py`). خروجی‌ها در پوشه‌های `eval1000/`، `k_study_out/`، `chunk_ablation/` و `emb_bench/out/` ذخیره می‌شوند. معیارهای کیفیت پاسخ (وفاداری، درستی و ارتباط) روی پاسخ‌های ارائه‌شده، یعنی پرسش‌هایی که پاسخ جایگزین نگرفته‌اند، میانگین گرفته می‌شوند.

اسناد سازمان، پایگاه برداری (`Chroma_DB/`)، گراف (`kg_graph.json`) و داده‌های ارزیابی به دلیل محرمانگی در مخزن قرار ندارند.