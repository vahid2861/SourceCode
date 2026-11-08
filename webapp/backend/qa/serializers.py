from rest_framework import serializers
from .models import Question

class QuestionSerializer(serializers.ModelSerializer):
    class Meta:
        model = Question
        fields = [
            "id", "row_id", "question", "topic", "registered_at",
            "status", "answer", "responder", "answered_at",
        ]
        read_only_fields = fields

class AnswerSerializer(serializers.Serializer):
    answer = serializers.CharField()
