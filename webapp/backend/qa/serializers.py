import re

from rest_framework import serializers
from .models import Question

class QuestionSerializer(serializers.ModelSerializer):
    class Meta:
        model = Question
        fields = [
            "id", "row_id", "question", "topic", "registered_at",
            "status", "answer", "responder", "answered_at", "conflict_note",
        ]
        read_only_fields = fields
    def to_representation(self, obj):
        data = super().to_representation(obj)
        data["conflict_note"] = re.sub(r"^\[h:[0-9a-f]+\]\s*", "", data.get("conflict_note") or "")
        return data


class AnswerSerializer(serializers.Serializer):
    answer = serializers.CharField()
