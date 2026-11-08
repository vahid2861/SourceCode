from rest_framework import status as http_status
from rest_framework.decorators import api_view, permission_classes
from rest_framework.response import Response

from accounts.permissions import IsPersonnel

from .models import Question
from .serializers import QuestionSerializer, AnswerSerializer
from . import services

@api_view(["GET"])
@permission_classes([IsPersonnel])
def question_list(request):
    qs = Question.objects.all()
    status_filter = request.query_params.get("status")
    if status_filter:
        qs = qs.filter(status=status_filter)
    return Response(QuestionSerializer(qs, many=True).data)

@api_view(["POST"])
@permission_classes([IsPersonnel])
def answer_question(request, row_id: int):
    ser = AnswerSerializer(data=request.data)
    ser.is_valid(raise_exception=True)

    responder = request.user.display_name or request.user.username
    try:
        q = services.answer_question(
            row_id=row_id, answer=ser.validated_data["answer"], responder=responder
        )
    except ValueError as e:
        return Response({"detail": str(e)}, status=http_status.HTTP_400_BAD_REQUEST)
    except Exception as e:  # noqa: BLE001
        return Response(
            {"detail": f"خطا در ثبت پاسخ/اجرای kb_agent: {type(e).__name__}: {e}"},
            status=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    return Response(QuestionSerializer(q).data)

@api_view(["POST"])
@permission_classes([IsPersonnel])
def mark_irrelevant(request, row_id: int):
    try:
        q = services.mark_irrelevant(row_id)
    except ValueError as e:
        return Response({"detail": str(e)}, status=http_status.HTTP_400_BAD_REQUEST)
    except Exception as e:  # noqa: BLE001
        return Response(
            {"detail": f"خطا در علامت‌گذاری نامرتبط: {type(e).__name__}: {e}"},
            status=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    return Response(QuestionSerializer(q).data)

@api_view(["POST"])
@permission_classes([IsPersonnel])
def sync(request):
    n = services.sync_excel_to_sql()
    return Response({"synced": n})
