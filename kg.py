# -*- coding: utf-8 -*-
import os
import re
import json
import time

import networkx as nx

import config

_llm = None

def _get_llm():
    global _llm
    if _llm is None:
        from langchain_openai import ChatOpenAI
        _llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return _llm

_WS = re.compile(r"\s+")

def _norm(s: str) -> str:
    if not s:
        return ""
    s = s.replace("‌", " ").replace("‏", "").strip()
    s = _WS.sub(" ", s)
    return s

def _strip_context_prefix(text: str) -> str:
    parts = text.split("\n\n", 1)
    if len(parts) == 2 and parts[0].strip().startswith("این تکه"):
        return parts[1]
    return text

_EXTRACT_PROMPT = (
    "تو یک استخراج‌گرِ گرافِ دانش برای متونِ فارسیِ حوزه‌ی بورس کالا هستی. از «متن» زیر همه‌ی روابطِ "
    "معنادار را به‌صورتِ سه‌تایی (s, r, o) دربیاور و فقط یک آرایه‌ی JSON بده (هر عضو شیئی با "
    "کلیدهای s و r و o).\n"
    "چه چیزهایی را استخراج کن (نه فقط جدول):\n"
    "- تعریف و نوع: «X نوعی از Y است»، «X یعنی ...».\n"
    "- پوشش و خدمت: «X خدمتِ Y را ارائه می‌دهد»، «X پوششِ Y را دارد».\n"
    "- شرط و مدرک: «برای X مدرکِ Y لازم است»، «شرطِ X داشتنِ Y است».\n"
    "- مقدار و عدد: سقف، کارمزد، مبلغ، درصد، تاریخ، مدت (عدد را دقیق در o نگه دار).\n"
    "قواعد:\n"
    "- s و o موجودیت/مفهومِ کوتاه و مشخص؛ r رابطه‌ی کوتاه و گویا.\n"
    "- اگر متن یک «جدول» است (هر ردیف یک خدمت/قلم با مقدارهایی مانند «سقف تعهدات»/«کارمزد»/«ردیف»)، برای هر "
    "  ردیف خودِ «نام خدمت» را s بگذار و مقدارهای همان ردیف را به آن وصل کن؛ از "
    "  موجودیتِ عمومیِ تنها مثل «سقف تعهدات» استفاده نکن.\n"
    "- فقط از خودِ متن استخراج کن و چیزی از خودت نساز. اگر واقعاً رابطه‌ای نبود [] بده.\n"
    "- چیزی جز JSON ننویس.\n\n"
    "مثال ۱ (متنِ روایی): «کارگزار برای دریافت کد مشتری باید کپی شناسنامه و کارت ملی را "
    "دریافت و برابر اصل کند و نمایندگان کارگزاران باید دارای گواهینامه حرفه‌ای مرتبط باشند.»\n"
    'خروجی: [{{"s":"کارگزار","r":"باید دریافت کند","o":"کپی شناسنامه"}},'
    '{{"s":"کارگزار","r":"باید دریافت کند","o":"کارت ملی"}},'
    '{{"s":"نمایندگان کارگزاران","r":"باید دارای","o":"گواهینامه حرفه‌ای مرتبط"}}]\n\n'
    "مثال ۲ (جدول): «15, کارمزد تاخیر در تسویه = 0.25 درصد ارزش کالا. 15, تعهد = کارگزار خریدار. 15, ردیف = 3.»\n"
    'خروجی: [{{"s":"کارگزار خریدار","r":"کارمزد تاخیر در تسویه","o":"0.25 درصد ارزش کالا"}}]\n\n'
    "متن:\n{text}"
)

def _parse_json_array(raw: str):
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw).strip()
    # تلاش برای پیدا کردن اولین آرایه‌ی JSON
    start = raw.find("[")
    end = raw.rfind("]")
    if start != -1 and end != -1 and end > start:
        raw = raw[start:end + 1]
    try:
        data = json.loads(raw)
        return data if isinstance(data, list) else []
    except Exception:
        return []

def extract_triples(text: str) -> list:
    text = _strip_context_prefix(text).strip()
    if len(text) < 15:
        return []
    resp = None
    for attempt in range(3):
        try:
            resp = _get_llm().invoke(_EXTRACT_PROMPT.format(text=text[:4000])).content
            break
        except Exception as e:
            msg = str(e).lower()
            if ("rate" in msg or "429" in msg) and attempt < 2:
                time.sleep(2 * (attempt + 1))  # عقب‌نشینی برای محدودیت نرخ و تلاش دوباره
                continue
            print(f"  هشدار: استخراجِ سه‌تایی ناموفق بود: {type(e).__name__}: {e}")
            return []
    if resp is None:
        return []
    out = []
    for item in _parse_json_array(resp):
        if not isinstance(item, dict):
            continue
        s, r, o = _norm(str(item.get("s", ""))), _norm(str(item.get("r", ""))), _norm(str(item.get("o", "")))
        # حذف مقادیر بی‌معنی مثل [] یا فقط علامت
        if s in _BAD or r in _BAD or o in _BAD:
            continue
        if s and r and o:
            out.append((s, r, o))
    return out

_BAD = {"[]", "[ ]", "()", "{}", "-", "_", "null", "none", "نامشخص", "ندارد"}

def _add_triples(G: nx.MultiDiGraph, triples: list, source: str) -> int:
    n = 0
    for s, r, o in triples:
        G.add_node(s)
        G.add_node(o)
        G.add_edge(s, o, key=r, relation=r, doc=source)
        n += 1
    return n

def save_graph(G: nx.MultiDiGraph, path: str = None) -> None:
    path = path or config.KG_PATH
    data = nx.node_link_data(G, edges="links")
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)

def _read_graph_file(path: str) -> nx.MultiDiGraph:
    if not os.path.exists(path):
        return nx.MultiDiGraph()
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return nx.node_link_graph(data, multigraph=True, directed=True, edges="links")

_GRAPH_CACHE = {"path": None, "mtime": None, "graph": None}

def load_graph(path: str = None) -> nx.MultiDiGraph:
    path = path or config.KG_PATH
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = None
    c = _GRAPH_CACHE
    if c["graph"] is not None and c["path"] == path and c["mtime"] == mtime:
        return c["graph"]
    G = _read_graph_file(path)
    c.update(path=path, mtime=mtime, graph=G)
    return G

def add_documents_to_graph(docs, source: str, save: bool = True) -> int:
    G = _read_graph_file(config.KG_PATH)
    _delete_source_edges(G, source)
    total = 0
    for d in docs:
        text = d.page_content if hasattr(d, "page_content") else str(d)
        triples = extract_triples(text)
        total += _add_triples(G, triples, source)
        time.sleep(0.2)
    _drop_orphans(G)
    if save:
        save_graph(G)
    return total

def _delete_source_edges(G: nx.MultiDiGraph, source: str) -> int:
    to_del = [(u, v, k) for u, v, k, dd in G.edges(keys=True, data=True)
              if dd.get("doc") == source]
    G.remove_edges_from(to_del)
    return len(to_del)

def remove_source(source: str) -> int:
    G = _read_graph_file(config.KG_PATH)
    n = _delete_source_edges(G, source)
    if n:
        _drop_orphans(G)
        save_graph(G)
    return n

def _drop_orphans(G: nx.MultiDiGraph) -> None:
    G.remove_nodes_from([n for n in list(G.nodes()) if G.degree(n) == 0])

def build_from_chroma(verbose: bool = True) -> nx.MultiDiGraph:
    import embed_factory
    from langchain_chroma import Chroma
    vs = Chroma(
        persist_directory=config.PERSIST_DIR,
        collection_name=config.COLLECTION_NAME,
        embedding_function=embed_factory.get_embeddings(),
    )
    got = vs._collection.get(include=["documents", "metadatas"])
    docs = got.get("documents", []) or []
    metas = got.get("metadatas", []) or []
    if verbose:
        print(f"تعداد chunk برای ساختِ گراف: {len(docs)}")
    G = nx.MultiDiGraph()
    for i, (text, meta) in enumerate(zip(docs, metas), 1):
        source = (meta or {}).get("source", "unknown")
        triples = extract_triples(text)
        _add_triples(G, triples, source)
        if verbose:
            print(f"  [{i}/{len(docs)}] {len(triples)} سه‌تایی  (source={os.path.basename(str(source))})")
        time.sleep(0.2)
    _drop_orphans(G)
    save_graph(G)
    if verbose:
        print(f"گراف ساخته شد: {G.number_of_nodes()} گره، {G.number_of_edges()} یال → {config.KG_PATH}")
    return G

_ENTITY_PROMPT = (
    "از پرسشِ زیر، فقط «موجودیت‌ها/کلیدواژه‌های اصلی» را به صورت یک آرایه‌ی JSON از "
    "رشته‌های کوتاه دربیاور (نه جمله). چیزی جز JSON ننویس.\n\nپرسش: {q}"
)

def _question_entities(question: str) -> list:
    try:
        resp = _get_llm().invoke(_ENTITY_PROMPT.format(q=question)).content
    except Exception:
        return []
    ents = []
    for x in _parse_json_array(resp):
        e = _norm(str(x))
        if e:
            ents.append(e)
    return ents

_TERM_STOP = {"سقف", "هزینه", "هزینه‌ها", "هزینه ها", "تعهد", "تعهدات",
              "مبلغ", "قیمت", "چقدر", "درصد", "میزان", "مقدار",
              "خسارت", "پوشش", "مدارک", "مدرک", "شرایط", "شرط",
              "جبران", "خدمات", "پرداخت", "نوع", "انواع"}

def _generic_tokens(G) -> set:
    from collections import Counter
    cnt = Counter()
    n_nodes = max(1, G.number_of_nodes())
    for node in G.nodes():
        for w in {w for w in _norm(node).split() if len(w) >= 3}:
            cnt[w] += 1
    thr = max(3, int(0.30 * n_nodes))
    return {w for w, c in cnt.items() if c >= thr}

def _match_nodes(G, terms: list) -> list:
    nodes = list(G.nodes())
    generic = _generic_tokens(G)
    matched = set()
    for raw in terms:
        t = _norm(raw)
        if not t or len(t) < 3:
            continue
        toks = t.split()
        is_phrase = len(toks) >= 2
        # توکن‌های «خاص» عبارت: نه عمومی گراف، نه دسته‌ای/صفتی
        ttoks = {w for w in toks if len(w) >= 3 and w not in generic and w not in _TERM_STOP}

        # ۱) تطبیق زیررشته‌ای کل عبارت — فقط برای عبارت «مشخص»:
        #    چندواژه‌ای، یا تک‌واژه‌ی خاص نسبتا بلند (نه دسته‌ای و نه عمومی).
        specific = is_phrase or (t not in _TERM_STOP and t not in generic and len(t) >= 4)
        if specific and t not in _TERM_STOP:
            for n in nodes:
                if t in _norm(n):
                    matched.add(n)

        if len(ttoks) >= 2:
            for n in nodes:
                ntoks = {w for w in _norm(n).split() if len(w) >= 3}
                if ttoks <= ntoks:
                    matched.add(n)
    return list(matched)

def _neighborhood_triples(G, seeds, max_hops, cap, hub_degree: int = 8) -> list:
    triples = []
    visited = set()
    frontier = list(dict.fromkeys(seeds))
    for _ in range(max_hops):
        nxt = []
        for u in frontier:
            if u in visited:
                continue
            visited.add(u)
            for _, v, dd in G.out_edges(u, data=True):
                triples.append((u, dd.get("relation", ""), v))
                if G.degree(v) <= hub_degree and v not in visited:
                    nxt.append(v)
            for v, _, dd in G.in_edges(u, data=True):
                triples.append((v, dd.get("relation", ""), u))
                if G.degree(v) <= hub_degree and v not in visited:
                    nxt.append(v)
        frontier = nxt
        if len(triples) >= cap or not frontier:
            break
    uniq = list(dict.fromkeys(triples))
    return uniq[:cap]

def _keyword_triples(G, question, cap) -> list:
    q = _norm(question)
    qtok = {w for w in q.split() if len(w) >= 3 and w not in _TERM_STOP}
    hits = []
    for u, v, dd in G.edges(data=True):
        r = _norm(dd.get("relation", ""))
        blob = set(f"{_norm(u)} {r} {_norm(v)}".split())
        if len(qtok & blob) >= 2:  # حداقل دو کلمه‌ی مشترک غیردسته‌ای
            hits.append((u, dd.get("relation", ""), v))
    return list(dict.fromkeys(hits))[:cap]

def graph_context(question: str, max_hops: int = None, cap: int = None) -> str:
    max_hops = max_hops or config.KG_MAX_HOPS
    cap = cap or config.KG_MAX_TRIPLES
    G = load_graph()
    if G.number_of_edges() == 0:
        return ""
    ents = _question_entities(question)
    seeds = _match_nodes(G, ents)
    triples = []
    if seeds:
        triples = _neighborhood_triples(G, seeds, max_hops, cap)
    else:
        # اگر هیچ گره‌ای منطبق نشد، به جست‌وجوی واژگانی برمی‌گردیم
        triples = _keyword_triples(G, question, cap)
    if not triples:
        return ""
    lines = [f"- {s} | {r} | {o}" for s, r, o in triples[:cap]]
    return "روابطِ مرتبط از گرافِ دانش:\n" + "\n".join(lines)

def stats() -> dict:
    G = load_graph()
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges()}

if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    import dotenv
    dotenv.load_dotenv(os.path.join(config.BASE_DIR, ".env"))
    if "--build" in sys.argv:
        build_from_chroma()
    elif "--stats" in sys.argv:
        print(stats())
    elif "--ask" in sys.argv:
        i = sys.argv.index("--ask")
        q = sys.argv[i + 1] if i + 1 < len(sys.argv) else input("پرسش: ")
        print(graph_context(q))
    else:
        print("usage: python kg.py --build | --stats | --ask \"<question>\"")
