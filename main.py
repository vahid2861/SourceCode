import os
import sys
import re
import sqlite3
import dotenv
import time
import unicodedata

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.runnables import RunnableConfig

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.sqlite import SqliteSaver

import config
import unanswered

# خواندن متغیرهای محیطی (OPENAI_API_KEY و HF_TOKEN) از فایل .env
# باید قبل از ساخت loader و دانلود tokenizer از HF Hub اجرا شود
dotenv.load_dotenv()

BASE_DIR = config.BASE_DIR
PERSIST_DIR = config.PERSIST_DIR
COLLECTION_NAME = config.COLLECTION_NAME

import embed_factory
embeddings = embed_factory.get_embeddings()

def get_vectorstore() -> Chroma:
    if not (os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR)):
        print("هشدار: پایگاه دانش خالی است. فایل‌های PDF را در پوشه‌ی Documents بگذار "
              "و `python doc_agent.py` را اجرا کن.")
    return Chroma(
        persist_directory=PERSIST_DIR,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )

vectorstore = get_vectorstore()

retriever = vectorstore.as_retriever(search_kwargs={"k": config.RETRIEVER_K})

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1, verbose=False)

_converter = None
_ctx_llm = None

def _get_converter():
    global _converter
    if _converter is None:
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions, EasyOcrOptions
        full_ocr = os.environ.get("GANJINEH_FULL_OCR", "0") == "1"
        ocr_options = EasyOcrOptions(lang=["fa", "en"], force_full_page_ocr=full_ocr)
        use_ocr = os.environ.get("GANJINEH_OCR", "1") != "0"
        pdf_opts = PdfPipelineOptions(
            do_ocr=use_ocr, ocr_options=ocr_options, do_table_structure=True,
        )
        pdf_opts.table_structure_options.do_cell_matching = False
        _converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts)}
        )
    return _converter

def _load_chunks(file_path: str):
    if getattr(config, "CHUNK_AGENT_ENABLED", False):
        try:
            import chunk_agent
            docs = chunk_agent.chunk_file(file_path)
            if docs:
                return docs
            print("  هشدار: Chunk_agent چانکی برنگرداند؛ fallback به HybridChunker.")
        except Exception as e:
            print(f"  هشدار: Chunk_agent ناموفق بود، fallback به HybridChunker: {type(e).__name__}: {e}")

    from langchain_docling import DoclingLoader
    from langchain_docling.loader import ExportType
    from docling.chunking import HybridChunker
    loader = DoclingLoader(
        file_path=file_path,
        converter=_get_converter(),
        export_type=ExportType.DOC_CHUNKS,
        chunker=HybridChunker(tokenizer="BAAI/bge-m3", max_tokens=config.CHUNK_MAX_TOKENS),
    )
    return loader.load()

def _apply_contextual_retrieval(docs):
    global _ctx_llm
    if _ctx_llm is None:
        _ctx_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    full_document = "\n\n".join(d.page_content for d in docs)
    tpl = (
        "<document>\n{document}\n</document>\n"
        "این تکه‌ای است که می‌خواهیم جایگاهش را در کل سند مشخص کنیم:\n"
        "<chunk>\n{chunk}\n</chunk>\n"
        "یک توضیح کوتاه و مختصر بده که این تکه کجای سند قرار دارد، فقط برای بهبود جستجو. "
        "فقط همان توضیح کوتاه را بنویس و چیز دیگری اضافه نکن."
    )
    for d in docs:
        ctx = _ctx_llm.invoke(
            tpl.format(document=full_document, chunk=d.page_content)
        ).content.strip()
        d.page_content = f"{ctx}\n\n{d.page_content}"
        time.sleep(0.3)

def _clean_metadata(meta: dict, source: str) -> dict:
    clean = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            clean[k] = v
    dl = meta.get("dl_meta", {})
    headings = dl.get("headings") or []
    if headings:
        clean["headings"] = " > ".join(str(h) for h in headings)
    pages = sorted({
        prov.get("page_no")
        for item in dl.get("doc_items", [])
        for prov in item.get("prov", [])
        if prov.get("page_no") is not None
    })
    if pages:
        clean["pages"] = ", ".join(str(p) for p in pages)
    clean["source"] = source
    return clean

def delete_source(source: str) -> None:
    try:
        vectorstore._collection.delete(where={"source": source})
    except Exception as e:
        print(f"  هشدار: حذف نسخه‌ی قبلیِ «{source}» ناموفق بود: {e}")

def normalize_fa(text: str) -> str:
    if not text:
        return text
    text = unicodedata.normalize("NFKC", text)
    return text.replace("ي", "ی").replace("ك", "ک").replace("ﷲ", "الله")

def ingest_file(file_path: str, source: str) -> int:
    docs = _load_chunks(file_path)
    if not docs:
        return 0
    # تطبیق ترتیب ارقام با متن خود PDF (ارقامی که در استخراج متن راست‌به‌چپ برعکس شده‌اند اصلاح می‌شوند)
    try:
        import digit_check
        n_fixed = 0
        for d in docs:
            d.page_content, n = digit_check.fix_for_pdf(d.page_content, file_path); n_fixed += n
        if n_fixed:
            print(f"   ✓ ترتیب ارقام {n_fixed} عدد با متن PDF تطبیق داده شد.")
    except Exception as e:
        print(f"  هشدار: تطبیق ارقام ناموفق بود: {type(e).__name__}: {e}")
    if getattr(config, "PREP_ENABLED", True):
        try:
            import prep_agent
            stats = prep_agent.preprocess_docs(docs)
            print(f"   ✓ Prep_agent: {stats.summary()}")
        except Exception as e:
            print(f"  هشدار: Prep_agent ناموفق بود، fallback به normalize_fa: {type(e).__name__}: {e}")
            for d in docs:
                d.page_content = normalize_fa(d.page_content)
    else:
        # نرمال‌سازی فرم‌های نمایشی (fallback ساده)
        for d in docs:
            d.page_content = normalize_fa(d.page_content)
    if config.DOC_CONTEXTUAL_RETRIEVAL:
        _apply_contextual_retrieval(docs)
    for d in docs:
        d.metadata = _clean_metadata(d.metadata, source)
    delete_source(source)
    vectorstore.add_documents(docs)

    # گراف دانش را هم با همان chunkها به‌روزرسانی می‌کنیم (موجودیت/رابطه)
    if getattr(config, "USE_KNOWLEDGE_GRAPH", False):
        try:
            import kg
            ntr = kg.add_documents_to_graph(docs, source)
            print(f"   ✓ {ntr} سه‌تایی به گراف دانش اضافه شد.")
        except Exception as e:
            print(f"  هشدار: افزودن به گراف دانش ناموفق بود: {type(e).__name__}: {e}")

    return len(docs)

SYSTEM_PROMPT = (
    "تو یک دستیار پاسخگوی فارسی‌زبانِ حوزه‌ی بورس کالا هستی که بر اساس «متن مرجع» داده‌شده پاسخ می‌دهی. "
    "مستقیم به سؤالِ کاربر پاسخ بده و پاسخ را با سلام، احوال‌پرسی یا مقدمه‌چینی شروع نکن. "
    "اگر پاسخِ مستقیم در متن نبود ولی اطلاعاتِ مرتبطی درباره‌ی موضوع سؤال هست، از همان اطلاعاتِ مرتبط "
    "یک پاسخِ مفید و دقیق بساز؛ مثلاً برای «X چیست؟» از توضیحاتِ شرایط، ضوابط و ویژگی‌های X در متن "
    "یک تعریفِ جمع‌بندی‌شده بده. "
    "فقط زمانی که متنِ مرجع هیچ ربطی به موضوع سؤال ندارد، عینا و کلمه‌به‌کلمه همین جمله را بنویس و "
    "حتی یک کلمه‌اش را عوض نکن و چیزی به آن اضافه یا از آن کم نکن: "
    "در سندهای موجود پاسخی برای این سوال پیدا نشد. حتما از مسئول مربوطه میپرسم. "
    "عدد، مبلغ یا شرطِ بی‌پایه نساز و حدس نزن؛ پاسخ را دقیق، خلاصه و به زبان فارسی بده."
)

CONTEXTUALIZE_PROMPT = (
    "با توجه به تاریخچه‌ی گفتگوی زیر و آخرین سؤال کاربر که ممکن است به تاریخچه اشاره داشته باشد، "
    "یک پرس‌وجوی جستجوی مستقل و کامل به فارسی بنویس که بدون دیدن تاریخچه هم قابل فهم باشد. "
    "به سؤال پاسخ نده؛ فقط پرس‌وجو را برگردان."
)

class State(MessagesState):
    context: str
    q_vec: list

GREETING_REPLY = "سلام! چطور می‌توانم کمکتان کنم؟"

_GREET_UNIT = (
    r"سلام(?:\s*علیکم)?|علیک(?:\s*سلام)?|سلام‌علیک|درود|هالو|هلو|های|هی|"
    r"صبح\s*بخیر|ظهر\s*بخیر|عصر\s*بخیر|شب\s*بخیر|وقت\s*بخیر|روز\s*بخیر|"
    r"خوبی|خوبید|خوبین|چطوری|چطورید|چطورین|چطوره|"
    r"حالت\s*چطوره|حالتون\s*چطوره|حال\s*شما|احوالت|احوال\s*شما|"
    r"خسته\s*نباشید|خدا\s*قوت|خداقوت|چه\s*خبر"
)
_SEP = r"(?:\s|[!?؟.,،؛:()\-—…]|[\U0001F300-\U0001FAFF☀-➿←-⇿])*"
_GREET_RE = re.compile(r"^" + _SEP + r"(?:(?:" + _GREET_UNIT + r")" + _SEP + r")+$")

def _is_pure_greeting(text: str) -> bool:
    if not text:
        return False
    t = unicodedata.normalize("NFKC", text).replace("‌", " ")
    t = t.replace("ي", "ی").replace("ك", "ک").strip()
    if not t or len(t) > 40:          # پیام‌های بلند قطعا سؤال‌اند
        return False
    return bool(_GREET_RE.match(t))

def _format_docs(docs) -> str:
    return "\n\n---\n\n".join(d.page_content for d in docs)

def _expand_parents(docs):
    from langchain_core.documents import Document
    seen = set()
    out = []
    for d in docs:
        pid = d.metadata.get("parent_id")
        if pid:
            if pid in seen:
                continue
            seen.add(pid)
            ptext = d.metadata.get("parent_text") or d.page_content
            out.append(Document(page_content=ptext, metadata=d.metadata))
        else:
            out.append(d)
    return out

from concurrent.futures import ThreadPoolExecutor as _TPE
_KG_POOL = _TPE(max_workers=8, thread_name_prefix="kg")

def graph_context_async(question: str):
    if not getattr(config, "USE_KNOWLEDGE_GRAPH", False):
        return None
    import kg
    return _KG_POOL.submit(kg.graph_context, question)

def join_graph_context(fut, context: str) -> str:
    if fut is None:
        return context
    try:
        gctx = fut.result(timeout=60)
        if gctx:
            context = f"{context}\n\n---\n\n{gctx}"
    except Exception as e:
        print(f"  هشدار: گراف دانش در دسترس نبود: {type(e).__name__}: {e}")
    return context

def retrieve(state: State) -> dict:
    messages = state["messages"]
    question = messages[-1].content

    if _is_pure_greeting(question):     # احوال‌پرسی خالص → بازیابی لازم نیست
        return {"context": ""}

    if len(messages) > 1:
        history = messages[:-1]
        rewrite_msgs = (
            [SystemMessage(CONTEXTUALIZE_PROMPT)]
            + history
            + [HumanMessage(f"سؤال آخر: {question}")]
        )
        question = llm.invoke(rewrite_msgs).content.strip()

    question = normalize_fa(question)

    gfut = graph_context_async(question)
    docs = retriever.invoke(question)
    docs = _expand_parents(docs)
    context = _format_docs(docs)
    context = join_graph_context(gfut, context)

    return {"context": context}

def generate(state: State) -> dict:
    if _is_pure_greeting(state["messages"][-1].content):
        return {"messages": [AIMessage(GREETING_REPLY)]}
    system = SystemMessage(f"{SYSTEM_PROMPT}\n\nمتن مرجع:\n{state['context']}")
    response = llm.invoke([system] + state["messages"])
    return {"messages": [response]}

TOPIC_PROMPT = (
    "موضوع و محور اصلی این سؤال را در حداکثر سه تا پنج کلمه‌ی فارسی بنویس. "
    "فقط عنوان موضوع را برگردان، بدون توضیح اضافه و بدون علامت نگارشی."
)

def extract_topic(question: str) -> str:
    msgs = [SystemMessage(TOPIC_PROMPT), HumanMessage(question)]
    return llm.invoke(msgs).content.strip()

def record(state: State, config: RunnableConfig) -> dict:
    answer = state["messages"][-1].content
    if unanswered.is_fallback(answer):
        # آخرین پیام انسانی همان سؤال اصلی کاربر است (نه نسخه‌ی بازنویسی‌شده)
        question = next(
            (m.content for m in reversed(state["messages"])
             if isinstance(m, HumanMessage)),
            "",
        )
        topic = extract_topic(question)
        thread_id = config.get("configurable", {}).get("thread_id")
        new_id = unanswered.add_question(
            question, topic=topic, embed_fn=embeddings.embed_query,
            precomputed_vec=state.get("q_vec"), thread_id=thread_id,
        )
        if new_id is None:
            print("\n[سؤال مشابهی از قبل ثبت شده یا جوابش در پایگاه دانش هست؛ دوباره ثبت نشد]")
    return {}

# ساخت گراف: START → retrieve → generate → record
_builder = StateGraph(State)
_builder.add_node("retrieve", retrieve)
_builder.add_node("generate", generate)
_builder.add_node("record", record)
_builder.add_edge(START, "retrieve")
_builder.add_edge("retrieve", "generate")
_builder.add_edge("generate", "record")
_builder.add_edge("record", END)

MEMORY_DB = os.path.join(BASE_DIR, "chat_memory.sqlite")
_conn = sqlite3.connect(MEMORY_DB, check_same_thread=False)
checkpointer = SqliteSaver(_conn)

graph = _builder.compile(checkpointer=checkpointer)

def ask(question: str, thread_id: str) -> str:
    cfg = {"configurable": {"thread_id": thread_id}}
    print("\nپاسخ:\n", end="", flush=True)
    answer = ""
    for token, meta in graph.stream(
        {"messages": [HumanMessage(question)]},
        config=cfg,
        stream_mode="messages",
    ):
        if meta.get("langgraph_node") == "generate" and token.content:
            print(token.content, end="", flush=True)
            answer += token.content
    # پاسخ احوال‌پرسی توکن‌به‌توکن استریم نمی‌شود؛ از وضعیت نهایی می‌خوانیمش
    if not answer:
        msgs = get_history(thread_id)
        if msgs:
            answer = msgs[-1].content
            print(answer, end="", flush=True)
    print()
    return answer

def answer_api(question: str, thread_id: str) -> str:
    cfg = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [HumanMessage(question)]}, config=cfg)
    msgs = result.get("messages", [])
    return msgs[-1].content if msgs else ""

def stream_answer(question: str, thread_id: str):
    cfg = {"configurable": {"thread_id": thread_id}}
    answer = ""
    for token, meta in graph.stream(
        {"messages": [HumanMessage(question)]},
        config=cfg,
        stream_mode="messages",
    ):
        if meta.get("langgraph_node") == "generate" and token.content:
            answer += token.content
            yield token.content
    # پاسخ احوال‌پرسی توکن‌به‌توکن نیست؛ پاسخ نهایی را یک‌جا می‌فرستیم
    if not answer:
        msgs = get_history(thread_id)
        if msgs:
            yield msgs[-1].content

def get_history(thread_id: str):
    cfg = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(cfg)
    return snapshot.values.get("messages", [])

if __name__ == "__main__":
    print("چت‌بات RAG با حافظه‌ی ماندگار (LangGraph + SQLite) — برای خروج «exit» را تایپ کنید.")
    user_id = input("شناسه‌ی کاربر / thread_id (مثلاً نام یا chat_id): ").strip() or "default"
    print(f"نشست برای thread «{user_id}» شروع شد. (حافظه per-thread روی دیسک ذخیره می‌شود)")

    while True:
        q = input("\nشما: ").strip()
        if q.lower() in {"exit", "quit", "خروج"}:
            break
        if not q:
            continue
        ask(q, thread_id=user_id)
