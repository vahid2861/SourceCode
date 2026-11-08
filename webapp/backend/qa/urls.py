from django.urls import path
from .views import question_list, answer_question, mark_irrelevant, sync

urlpatterns = [
    path("questions/", question_list, name="question-list"),
    path("questions/<int:row_id>/answer/", answer_question, name="question-answer"),
    path("questions/<int:row_id>/irrelevant/", mark_irrelevant, name="question-irrelevant"),
    path("sync/", sync, name="qa-sync"),
]
