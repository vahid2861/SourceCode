# راهنمای اجرا

**پیش‌نیاز:** ویندوز، Python 3.13، کلید API از OpenAI، حدود ۱۰ گیگابایت فضای خالی. کارت گرافیک لازم نیست.

## ۱. نصب

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## ۲. مدل تعبیه (حدود ۲٫۲ گیگابایت)

```
python -c "from huggingface_hub import snapshot_download; snapshot_download('intfloat/multilingual-e5-large', local_dir=r'models\e5-large')"
```

برای مسیر دیگر: `set EMBED_MODEL_E5=<مسیر>`

## ۳. کلید API

```
copy .env.example .env
```

کلید را جلوی `OPENAI_API_KEY=` در فایل `.env` بنویسید. اگر داده‌های پژوهش را دارید، فایل `.env` در آن وجود دارد و این قدم لازم نیست.

## ۴. ساخت پایگاه دانش

اگر داده‌های پژوهش را دارید، آن‌ها را در پوشه‌ی اصلی مخزن قرار دهید و این قدم را اجرا نکنید (پایگاه دانش آماده است). در غیر این صورت، فایل‌های PDF را در پوشه‌ی `Documents` بگذارید و اجرا کنید:

```
python doc_agent.py
```

## ۵. پرسش و پاسخ

```
python main.py
```

پرسش بی‌پاسخ در `unanswered_questions.xlsx` ثبت می‌شود.

## ۶. حلقه‌ی کارشناس (اختیاری)

در `unanswered_questions.xlsx` ستون «پاسخ» را پر و «وضعیت» را «پاسخ داده شده» کنید، سپس:

```
python kb_agent.py
```

- بدون تعارض: وضعیت ← «وارد پایگاه داده شد»
- با تعارض: وضعیت ← «تعارض با منابع» (دلیل در ستون «توضیح تعارض»)
- تغییر یا حذف سند مرتبط: وضعیت ← «نیازمند بازبینی»

## ۷. وب‌اپ (اختیاری)

```
pip install -r webapp\requirements-web.txt
set THESIS_DB=sqlite
cd webapp\backend
python manage.py migrate
python manage.py seed_users
cd ..
start.bat
```

نشانی: `http://localhost:3000` — حساب‌ها: `user` / `user1234` (کاربر) و `personnel` / `personnel1234` (کارشناس)

## مشکلات رایج

| خطا | راه حل |
|---|---|
| `AuthenticationError` | کلید در `.env` را بررسی کنید |
| `'python' is not recognized` | Python را با گزینه‌ی «Add Python to PATH» نصب کنید |
| پیدا نشدن مدل e5 | قدم ۲ |
| «پایگاه دانش خالی است» | قدم ۴ |
