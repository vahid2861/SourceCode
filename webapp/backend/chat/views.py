import json
import time

from django.http import StreamingHttpResponse
from rest_framework import viewsets, status
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response

from .models import ChatSession, ChatMessage
from .serializers import (
    ChatSessionSerializer,
    ChatSessionDetailSerializer,
    ChatMessageSerializer,
)
from . import rag

class ChatSessionViewSet(viewsets.ModelViewSet):
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return ChatSession.objects.filter(user=self.request.user)

    def get_serializer_class(self):
        if self.action == "retrieve":
            return ChatSessionDetailSerializer
        return ChatSessionSerializer

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)

@api_view(["POST"])
@permission_classes([IsAuthenticated])
def ask(request):
    message = (request.data.get("message") or "").strip()
    if not message:
        return Response({"detail": "پیام خالی است."}, status=status.HTTP_400_BAD_REQUEST)

    session_id = request.data.get("session_id")
    if session_id:
        try:
            session = ChatSession.objects.get(pk=session_id, user=request.user)
        except ChatSession.DoesNotExist:
            return Response({"detail": "نشست یافت نشد."}, status=status.HTTP_404_NOT_FOUND)
    else:
        session = ChatSession.objects.create(
            user=request.user, title=message[:40] or "گفتگوی جدید"
        )

    # ثبت پیام کاربر
    ChatMessage.objects.create(session=session, role=ChatMessage.Role.USER, content=message)

    # فراخوانی موتور RAG (حافظه per-thread بر اساس thread_id نشست)
    t0 = time.perf_counter()
    try:
        answer_text = rag.answer(message, thread_id=session.thread_id)
        fallback = rag.is_fallback(answer_text)
    except Exception as e:
        return Response(
            {"detail": f"خطا در موتور پاسخ‌گویی: {type(e).__name__}: {e}"},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    # ثبت پاسخ دستیار (به‌همراه زمان تولید)
    assistant_msg = ChatMessage.objects.create(
        session=session, role=ChatMessage.Role.ASSISTANT,
        content=answer_text, response_ms=elapsed_ms,
    )
    session.save()  # به‌روزرسانی updated_at

    if fallback:
        try:
            from qa.services import sync_excel_to_sql
            sync_excel_to_sql()
        except Exception:
            pass

    return Response({
        "session_id": session.id,
        "fallback": fallback,
        "message": ChatMessageSerializer(assistant_msg).data,
    })

def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

@api_view(["POST"])
@permission_classes([IsAuthenticated])
def ask_stream(request):
    message = (request.data.get("message") or "").strip()
    if not message:
        return Response({"detail": "پیام خالی است."}, status=status.HTTP_400_BAD_REQUEST)

    session_id = request.data.get("session_id")
    if session_id:
        try:
            session = ChatSession.objects.get(pk=session_id, user=request.user)
        except ChatSession.DoesNotExist:
            return Response({"detail": "نشست یافت نشد."}, status=status.HTTP_404_NOT_FOUND)
    else:
        session = ChatSession.objects.create(
            user=request.user, title=message[:40] or "گفتگوی جدید"
        )

    ChatMessage.objects.create(session=session, role=ChatMessage.Role.USER, content=message)

    def event_stream():
        yield _sse({"type": "meta", "session_id": session.id})
        full = ""
        t0 = time.perf_counter()
        first_ms = None
        try:
            for chunk in rag.stream(message, thread_id=session.thread_id):
                if not chunk:
                    continue
                if first_ms is None:  # زمان تا لحظه‌ی چاپ اولین توکن (TTFT)
                    first_ms = int((time.perf_counter() - t0) * 1000)
                full += chunk
                yield _sse({"type": "token", "v": chunk})
        except Exception as e:  # noqa: BLE001 — خطا را تمیز به فرانت برگردان
            yield _sse({"type": "error", "detail": f"خطا در موتور پاسخ‌گویی: {type(e).__name__}: {e}"})
            return
        elapsed_ms = first_ms if first_ms is not None else int((time.perf_counter() - t0) * 1000)

        # ثبت پاسخ دستیار پس از پایان استریم (به‌همراه زمان تولید)
        assistant_msg = ChatMessage.objects.create(
            session=session, role=ChatMessage.Role.ASSISTANT,
            content=full, response_ms=elapsed_ms,
        )
        session.save()  # به‌روزرسانی updated_at

        fallback = rag.is_fallback(full)
        if fallback:
            try:
                from qa.services import sync_excel_to_sql
                sync_excel_to_sql()
            except Exception:
                pass

        yield _sse({
            "type": "done",
            "session_id": session.id,
            "fallback": fallback,
            "id": assistant_msg.id,
            "response_ms": elapsed_ms,
        })

    resp = StreamingHttpResponse(event_stream(), content_type="text/event-stream")
    resp["Cache-Control"] = "no-cache"
    resp["X-Accel-Buffering"] = "no"  # غیرفعال‌کردن بافر پراکسی‌ها
    return resp

@api_view(["POST"])
@permission_classes([IsAuthenticated])
def message_feedback(request, message_id: int):
    value = (request.data.get("feedback") or "").strip()
    valid = {c[0] for c in ChatMessage.Feedback.choices}
    if value not in valid:
        return Response({"detail": "بازخورد نامعتبر است."}, status=status.HTTP_400_BAD_REQUEST)
    try:
        msg = ChatMessage.objects.get(
            pk=message_id,
            session__user=request.user,
            role=ChatMessage.Role.ASSISTANT,
        )
    except ChatMessage.DoesNotExist:
        return Response({"detail": "پیام یافت نشد."}, status=status.HTTP_404_NOT_FOUND)
    msg.feedback = value
    msg.save(update_fields=["feedback"])
    return Response({"id": msg.id, "feedback": msg.feedback})
