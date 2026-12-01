# بازتولید نتایج (فصل‌های ۴ و ۵)

پیش از شروع، قدم‌های ۱ تا ۳ [HOW_TO_RUN.md](HOW_TO_RUN.md) را انجام دهید. همه‌ی دستورها مانند همان راهنما در خط فرمان و از پوشه‌ی اصلی کد اجرا می‌شوند، به شکل `python <نام فایل>`؛ مثلا `python k_study.py` یا `python eval\real_questions_run.py`. هر قدم را می‌توان جداگانه اجرا کرد و فایل‌های هر قدم به ترتیب نوشته‌شده (←) اجرا می‌شوند.

**داده‌ها:** اگر داده‌های پژوهش را دارید، محتوای آن را در پوشه‌ی اصلی کد (کنار `main.py`) کپی کنید. فایل‌های ✱ پایگاه دانش و مجموعه‌های پرسش را می‌سازند؛ این‌ها در داده‌های پژوهش وجود دارند و اجرای ✱ لازم نیست.

**تطبیق ارقام:** در استخراج متن PDF فارسی، ارقام برخی عددهای چندرقمی ممکن است برعکس شوند؛ `digit_check.py` هنگام ورود سند، هر عدد را با متن خود PDF تطبیق می‌دهد.

**مدل زبانی:** در آزمون‌هایی که مدل زبانی پاسخ می‌سازد یا داوری می‌کند، نتیجه‌ی اجراهای مختلف ممکن است اندکی متفاوت باشد.

| قدم | بخش پایان‌نامه | دستور |
|---|---|---|
| ۱ | ساخت پایگاه دانش (فصل ۴) | ✱ `doc_agent.py` |
| ۲ | مجموعه‌های پرسش (۵-۳) | ✱ `generate_eval1000.py` ← ✱ `gen_agg_questions_docs.py` |
| ۳ | آستانه‌ی پرسش تکراری (شکل ۴-۵) | `calibrate_e5_thresholds.py` |
| ۴ | انتخاب k (شکل ۵-۱) | `k_study.py` |
| ۵ | مقایسه‌ی مدل‌های تعبیه (جدول ۵-۲) | `embedding_compare.py` (*) |
| ۶ | مقایسه‌ی روش‌های قطعه‌بندی (جدول ۵-۳) | ✱ `chunk_extract_md.py` ← ✱ `chunk_ablation2.py` ← `chunk_ablation3_expert.py` ← `chunk_ablation3_charts_expert.py` ← `llama_default_baseline.py` ← `llama_expert.py` |
| ۶-ب | انتخاب در سطح بخش در برابر سطح سند (بخش ۵-۴-۳) | `perdoc_vs_mmca_1000.py` |
| ۷ | کیفیت پاسخ (جدول ۵-۴) | `eval_answers.py` ← `eval_metrics.py` |
| ۸ | توهم در سطح ادعا (جدول ۵-۴) | `eval\claim_halluc_1000.py` ← `eval\claim_verify_4o.py` ← `eval\claim_roles.py` ← `eval\halluc_review_sheet.py` ← (داوری کارشناس در `eval1000\halluc_review.xlsx`) ← `eval\halluc_funnel.py` |
| ۹ | آزمون حذفی (جدول ۵-۵) | ✱ `build_noctx_e5.py` ← `ablation_eval.py` ← `eval\ablation300_test.py` ← `eval\ablation300_final.py` ← `eval\timing300.py` |
| ۱۰ | پرسش‌های واقعی (۵-۴-۶) | `eval\real_questions_run.py` ← `eval\real_questions_grade.py` |
| ۱۱ | هزینه و زمان (جدول‌های ۵-۶ و ۵-۷) | `cost_table.py`؛ زمان وب: `eval\web_e2e_1000.py` (وب‌اپ در حال اجرا) |
| ۱۲ | لایه‌ی EKEL (۵-۶-۳) | `eval\ekel\expert_loop_test.py`، `expert_newq_test.py`، `link_rule.py`، `expiry_test.py`، `conflict_test.py` |
| ۱۳ | شکل ۲-۲ (مقایسه‌ی دو روش قطعه‌بندی) | `fig_chunk_example.py` |

(*) بدون داده‌های پژوهش، پیش از قدم ۵ اجرا کنید (پوشه‌ی `emb_bench\data` در داده‌های پژوهش وجود دارد):

```
mkdir emb_bench\data
copy eval_set.json emb_bench\data\
python -c "import json, chromadb, config; d = chromadb.PersistentClient(path=config.PERSIST_DIR).get_collection(config.COLLECTION_NAME).get(include=['documents'])['documents']; json.dump(d, open(r'emb_bench\data\chunks.json', 'w', encoding='utf-8'), ensure_ascii=False)"
```

(**) ردیف «پیش‌پردازش قطعه‌ها»ی جدول ۵-۶ با `cost_table.py` محاسبه نمی‌شود و مقدار آن در `thesis_results\5-6_cost\cost_prep.json` آمده است.

(***) مدل Jina با نسخه‌ی کتابخانه‌های `requirements.txt` اجرا نمی‌شود و به محیطی جداگانه با `transformers==4.49.0` و `einops` نیاز دارد.

**قدم ۶:** در جدول ۵-۳ پاسخ‌های تاییدشده‌ی کارشناس به پایگاه همه‌ی روش‌ها افزوده شده است تا مقایسه منصفانه باشد (`chunk_ablation3_expert.py` و `llama_expert.py`، ردیف `with_expert`).

**قدم ۸:** گام داوری کارشناس انسانی است و با کد تکرار نمی‌شود؛ نتیجه‌ی نهایی آن در `thesis_results\5-4_hallucination` آمده است.

**بدون بازتولید با کد:** وضعیت سنتی (جدول ۵-۷، مصاحبه با کارشناسان)، رضایت کاربران (جدول ۵-۸، پرسش‌نامه) و داوری‌های انسانی.
