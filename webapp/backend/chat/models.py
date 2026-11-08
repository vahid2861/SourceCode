from django.conf import settings
from django.db import models

class ChatSession(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="sessions"
    )
    title = models.CharField(max_length=200, blank=True, default="گفتگوی جدید")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]

    @property
    def thread_id(self) -> str:
        return f"web-{self.pk}"

    def __str__(self):
        return f"[{self.pk}] {self.title} — {self.user}"

class ChatMessage(models.Model):
    class Role(models.TextChoices):
        USER = "user", "کاربر"
        ASSISTANT = "assistant", "دستیار"

    class Feedback(models.TextChoices):
        NONE = "", "بدون بازخورد"
        LIKE = "like", "پسندید"
        DISLIKE = "dislike", "نپسندید"

    session = models.ForeignKey(
        ChatSession, on_delete=models.CASCADE, related_name="messages"
    )
    role = models.CharField(max_length=20, choices=Role.choices)
    content = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)
    feedback = models.CharField(
        max_length=10, choices=Feedback.choices, blank=True, default=""
    )
    response_ms = models.IntegerField(null=True, blank=True)

    class Meta:
        ordering = ["created_at"]

    def __str__(self):
        return f"{self.role}: {self.content[:40]}"
