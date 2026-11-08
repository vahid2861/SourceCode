
_main = None
_unanswered = None

def _load():
    global _main, _unanswered
    if _main is None:
        import main as _m
        import unanswered as _u
        _main = _m
        _unanswered = _u
    return _main, _unanswered

def answer(question: str, thread_id: str) -> str:
    main, _ = _load()
    return main.answer_api(question, thread_id=thread_id)

def stream(question: str, thread_id: str):
    main, _ = _load()
    return main.stream_answer(question, thread_id=thread_id)

def is_fallback(answer_text: str) -> bool:
    _, unanswered = _load()
    return unanswered.is_fallback(answer_text)
