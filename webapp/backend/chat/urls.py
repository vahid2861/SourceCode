from django.urls import path, include
from rest_framework.routers import DefaultRouter

from .views import ChatSessionViewSet, ask, ask_stream, message_feedback

router = DefaultRouter()
router.register("sessions", ChatSessionViewSet, basename="session")

urlpatterns = [
    path("ask/", ask, name="ask"),
    path("ask/stream/", ask_stream, name="ask-stream"),
    path("messages/<int:message_id>/feedback/", message_feedback, name="message-feedback"),
    path("", include(router.urls)),
]
