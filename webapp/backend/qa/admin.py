from django.contrib import admin
from .models import Question

@admin.register(Question)
class QuestionAdmin(admin.ModelAdmin):
    list_display = ("row_id", "question", "topic", "status", "responder", "answered_at")
    list_filter = ("status",)
    search_fields = ("question", "topic", "answer")
