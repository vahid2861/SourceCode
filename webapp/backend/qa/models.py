from django.db import models

class Question(models.Model):

    # وضعیت‌ها دقیقا مطابق config.ALL_STATUSES (فارسی) ذخیره می‌شوند
    STATUS_WAITING = "در انتظار پاسخ"
    STATUS_ANSWERED = "پاسخ داده شده"
    STATUS_INGESTED = "وارد پایگاه داده شد"
    STATUS_IRRELEVANT = "نامرتبط"
    STATUS_STALE = "نیازمند بازبینی"

    row_id = models.IntegerField(unique=True, db_index=True)
    question = models.TextField()
    topic = models.CharField(max_length=255, blank=True)
    registered_at = models.CharField(max_length=40, blank=True)
    status = models.CharField(max_length=40, default=STATUS_WAITING)
    answer = models.TextField(blank=True)
    responder = models.CharField(max_length=150, blank=True)
    answered_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-row_id"]

    def __str__(self):
        return f"[{self.row_id}] ({self.status}) {self.question[:50]}"
