# بازتولید نتایج (فصل‌های ۴ و ۵)

پیش از شروع، قدم‌های ۱ تا ۳ [HOW_TO_RUN.md](HOW_TO_RUN.md) را انجام دهید. همه‌ی دستورها از پوشه‌ی اصلی مخزن اجرا می‌شوند.

**داده‌ها:** در صورت دسترسی به داده‌های پژوهش، محتوای آن را در پوشه‌ی اصلی مخزن (کنار `main.py`) قرار دهید. در این حالت پایگاه دانش و پرسش‌ها آماده‌اند و فایل‌هایی که با ✱ مشخص شده‌اند (ساخت پایگاه و نمایه‌ها) نباید اجرا شوند، زیرا نمایه‌ها را از نو می‌سازند و عددها تغییر می‌کند. خروجی‌هایی که عددهای پایان‌نامه از آن‌ها گرفته شده، برای مقایسه در پوشه‌ی `thesis_results` داده‌ها قرار دارند. بدون داده‌های پژوهش، همه‌ی قدم‌ها روی اسناد خودتان اجرا می‌شوند و عددها متفاوت خواهند بود.

**تکرارپذیری:** در آزمون‌هایی که مدل زبانی پاسخ می‌سازد یا داوری می‌کند، اختلاف جزئی طبیعی است (در حد رقم دوم اعشار، یا یکی دو مورد در آزمون‌های کوچک مانند لایه‌ی کارشناس). آزمون‌هایی که فقط به مدل تعبیه‌ی محلی وابسته‌اند (قدم‌های ۶، ۶-ب و انقضا و پیوند در قدم ۱۲) با داده‌های پژوهش دقیقا همان عدد را می‌دهند.

| قدم | بخش پایان‌نامه | دستور | نتیجه‌ی مورد انتظار |
|---|---|---|---|
| ۱ | ساخت پایگاه دانش (فصل ۴) | ✱ `doc_agent.py` | ۱۴۷۶ قطعه از ۱۴ سند |
| ۲ | مجموعه‌های پرسش (۵-۳) | ✱ `generate_eval1000.py` ← ✱ `gen_agg_questions_docs.py` | ۱۰۰۰ پرسش + ۱۰۰ پرسش تجمیعی |
| ۳ | آستانه‌ی پرسش تکراری (شکل ۴-۵) | `calibrate_e5_thresholds.py` | ۰٫۹۰۵ |
| ۴ | انتخاب k (شکل ۵-۱) | `k_study.py` | k = ۵ |
| ۵ | مقایسه‌ی مدل‌های تعبیه (جدول ۵-۲) | `embedding_compare.py` (*) | Hit@5: e5 ۰٫۹۵۷، Jina ۰٫۹۴۷، OpenAI ۰٫۸۹۳ |
| ۶ | مقایسه‌ی روش‌های قطعه‌بندی (جدول ۵-۳) | ✱ `chunk_extract_md.py` ← ✱ `chunk_ablation2.py` ← `chunk_ablation3_expert.py` ← `chunk_ablation3_charts_expert.py` ← `llama_default_baseline.py` ← `llama_expert.py` | نرخ اصابت سند: MMCA ۰٫۹۶۳، والد-فرزند ۰٫۹۵۰، ساختارآگاه ۰٫۹۲۳؛ LlamaIndex ۰٫۸۲۷ |
| ۶-ب | انتخاب در سطح بخش در برابر سطح سند (بخش ۵-۴-۳) | `perdoc_vs_mmca_1000.py` | روی ۹۸۱ پرسش، MRR ۰٫۸۷۶ در برابر ۰٫۸۳۰ |
| ۷ | کیفیت پاسخ (جدول ۵-۴) | `eval_answers.py` ← `eval_metrics.py` | وفاداری ۰٫۹۳۹، درستی ۰٫۹۰۱ |
| ۸ | توهم در سطح ادعا (جدول ۵-۴) | `eval\claim_halluc_1000.py` ← `eval\claim_verify_4o.py` ← `eval\claim_roles.py` ← `eval\halluc_review_sheet.py` ← (داوری کارشناس در `eval1000\halluc_review.xlsx`) ← `eval\halluc_funnel.py` | نرخ توهم ۰٫۸٪ |
| ۹ | آزمون حذفی (جدول ۵-۵) | ✱ `build_noctx_e5.py` ← `ablation_eval.py` ← `eval\ablation300_test.py` ← `eval\ablation300_final.py` ← `eval\timing300.py` | نرخ پاسخ جایگزین: کامل ۰٫۰۶۰، بدون گراف ۰٫۰۹۰ |
| ۱۰ | پرسش‌های واقعی (۵-۴-۶) | `eval\real_questions_run.py` ← `eval\real_questions_grade.py` | پاسخ به ۸۶ از ۱۰۲؛ ۹۳٪ درست و کامل |
| ۱۱ | هزینه و زمان (جدول‌های ۵-۶ و ۵-۷) | `cost_table.py`؛ زمان وب: `eval\web_e2e_1000.py` (وب‌اپ در حال اجرا) | ورود اسناد ۴٫۹۴ دلار + پیش‌پردازش قطعه‌ها ۰٫۱۳ = ۵٫۰۷ دلار (**)؛ هزار پرسش ۰٫۲۹ دلار؛ وب: ۲ و ۲٫۹ ثانیه |
| ۱۲ | لایه‌ی EKEL (۵-۶-۳) | `eval\ekel\expert_loop_test.py`، `expert_newq_test.py`، `link_rule.py`، `expiry_test.py`، `conflict_test.py` | ۹۳٪ پرسش‌های ارجاعی پاسخ درست؛ ۳۰ از ۳۰ تعارض شناسایی‌شده |

(*) پیش از قدم ۵ (با داده‌های پژوهش لازم نیست؛ پوشه‌ی `emb_bench\data` در داده‌ها وجود دارد):

```
mkdir emb_bench\data
copy eval_set.json emb_bench\data\
python -c "import json, chromadb, config; d = chromadb.PersistentClient(path=config.PERSIST_DIR).get_collection(config.COLLECTION_NAME).get(include=['documents'])['documents']; json.dump(d, open(r'emb_bench\data\chunks.json', 'w', encoding='utf-8'), ensure_ascii=False)"
```

**قدم ۶:** در جدول ۵-۳ پاسخ‌های تاییدشده‌ی کارشناس به پایگاه همه‌ی روش‌ها افزوده شده است تا مقایسه منصفانه باشد (`chunk_ablation3_expert.py` و `llama_expert.py`، ردیف `with_expert`).

(**) ردیف «پیش‌پردازش قطعه‌ها»ی جدول ۵-۶ با `cost_table.py` محاسبه نمی‌شود و مقدار آن در `thesis_results\5-6_cost\cost_prep.json` آمده است.

**قدم ۸:** گام داوری کارشناس انسانی است و با کد تکرار نمی‌شود؛ نتیجه‌ی نهایی آن در `thesis_results\5-4_hallucination` آمده است.

**بدون بازتولید با کد:** وضعیت سنتی (جدول ۵-۷، مصاحبه با کارشناسان)، رضایت کاربران (جدول ۵-۸، پرسش‌نامه) و داوری‌های انسانی.
