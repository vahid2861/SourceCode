# -*- coding: utf-8 -*-
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import config
import embed_factory
import tiktoken
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter

_ENC = tiktoken.get_encoding("cl100k_base")

OUT = os.path.join(config.BASE_DIR, "chunk_ablation")
MD_DIR = os.path.join(OUT, "md")
os.makedirs(OUT, exist_ok=True)
K = config.RETRIEVER_K

emb = embed_factory.get_embeddings()
print("e5 آماده شد", flush=True)

docs_md = {}
for f in sorted(os.listdir(MD_DIR)):
    if f.endswith(".md"):
        txt = open(os.path.join(MD_DIR, f), encoding="utf-8").read()
        if txt.strip():
            docs_md[f[:-3] + ".pdf"] = txt
print(f"{len(docs_md)} سند markdown", flush=True)

# ─────────────────── پنج روش پایه ───────────────────
def split_recursive(text):
    sp = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120,
                                        separators=["\n\n", "\n", "。", ".", "؟", "!", " ", ""])
    return [c for c in sp.split_text(text) if c.strip()]

def split_fixed(text):
    sp = TokenTextSplitter(encoding_name="cl100k_base", chunk_size=256, chunk_overlap=0)
    return [c for c in sp.split_text(text) if c.strip()]

def split_overlap(text):
    sp = TokenTextSplitter(encoding_name="cl100k_base", chunk_size=256, chunk_overlap=64)
    return [c for c in sp.split_text(text) if c.strip()]

def split_sliding(text, window=256, step=96):
    toks = _ENC.encode(text)
    if len(toks) <= window:
        return [text.strip()] if text.strip() else []
    out = []
    for i in range(0, len(toks), step):
        ch = _ENC.decode(toks[i:i + window]).strip()
        if ch:
            out.append(ch)
        if i + window >= len(toks):
            break
    return out

_SENT = re.compile(r"(?<=[.؟!\n])\s+")

def _sentences(text):
    text = re.sub(r"\n{2,}", "\n", text)
    return [s.strip() for s in _SENT.split(text) if s.strip()]

def split_semantic(text, max_chars=1400, pct=88):
    sents = _sentences(text)
    if len(sents) <= 1:
        return [text.strip()] if text.strip() else []
    vecs = np.array(emb.embed_documents(sents))
    dists = [1.0 - float(vecs[i] @ vecs[i + 1]) for i in range(len(sents) - 1)]
    thr = float(np.percentile(dists, pct)) if dists else 1.0
    chunks, cur = [], [sents[0]]
    for i in range(1, len(sents)):
        cur_len = sum(len(x) for x in cur)
        if (dists[i - 1] > thr and cur_len > 200) or cur_len > max_chars:
            chunks.append(" ".join(cur)); cur = [sents[i]]
        else:
            cur.append(sents[i])
    if cur:
        chunks.append(" ".join(cur))
    return [c for c in chunks if c.strip()]

# ─────────────────── تازه ۱: ساختارآگاه ───────────────────
_H = re.compile(r"^(#{1,6})\s+(.*)$")

def _sections(md):
    secs, head, cur = [], "", []

    def flush():
        body = "\n".join(cur).strip()
        if body:
            secs.append((head, body))
        cur.clear()

    for ln in md.split("\n"):
        m = _H.match(ln)
        if m:
            flush()
            head = m.group(2).strip()
            continue
        cur.append(ln)
    flush()
    return secs

def _is_table_line(ln):
    s = ln.strip()
    return s.startswith("|") and s.count("|") >= 2

def _split_section(head, body, max_chars, min_chars):
    prefix = (head + "\n") if head else ""
    lines = body.split("\n")
    out, buf, tbl = [], [], []

    def flush_buf():
        t = "\n".join(buf).strip()
        buf.clear()
        if not t:
            return
        if len(t) <= max_chars:
            out.append(prefix + t)
            return
        sp = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=0,
                                            separators=["\n\n", "\n", "؟", ".", " ", ""])
        for piece in sp.split_text(t):
            if piece.strip():
                out.append(prefix + piece.strip())

    def flush_tbl():
        if not tbl:
            return
        # سرستون = اولین سطر؛ سطر جداکننده (---) دور ریخته می‌شود
        header = tbl[0]
        rows = [r for r in tbl[1:] if not set(r.replace("|", "").strip()) <= set("-: ")]
        for r in rows:
            out.append(prefix + header + "\n" + r)
        tbl.clear()

    for ln in lines:
        if _is_table_line(ln):
            flush_buf()
            tbl.append(ln.strip())
        else:
            flush_tbl()
            if ln.strip():
                buf.append(ln)
            else:
                flush_buf()
    flush_tbl()
    flush_buf()

    # قطعه‌های خیلی کوتاه را با بعدی ادغام کن تا زمینه‌ی بی‌معنا نسازیم
    merged = []
    for c in out:
        if merged and len(merged[-1]) < min_chars:
            merged[-1] = merged[-1] + "\n" + c
        else:
            merged.append(c)
    return [c.strip() for c in merged if c.strip()]

def split_struct(text, max_chars=700, min_chars=120):
    res = []
    for head, body in _sections(text):
        res.extend(_split_section(head, body, max_chars, min_chars))
    return res

# ─────────────────── تازه ۲: والد-فرزند ───────────────────
PARENT_MAX = 2500      # سقف اندازه‌ی والد
CHILD_CHARS = 250      # اندازه‌ی فرزند نمایه‌شده

def build_parent_child(md):
    parents, children = [], []
    for head, body in _sections(md):
        prefix = (head + "\n") if head else ""
        block = (prefix + body).strip()
        if not block:
            continue
        # والد خیلی بزرگ را به والدهای کوچک‌تر بشکن تا زمینه از کنترل خارج نشود
        if len(block) <= PARENT_MAX:
            pieces = [block]
        else:
            sp = RecursiveCharacterTextSplitter(chunk_size=PARENT_MAX, chunk_overlap=0,
                                                separators=["\n\n", "\n", "؟", ".", " ", ""])
            pieces = [p.strip() for p in sp.split_text(block) if p.strip()]
        for p in pieces:
            pid = len(parents)
            parents.append(p)
            sp = RecursiveCharacterTextSplitter(chunk_size=CHILD_CHARS, chunk_overlap=40,
                                                separators=["\n", "؟", ".", "،", " ", ""])
            for c in sp.split_text(p):
                if c.strip():
                    children.append((pid, c.strip()))
    return parents, children

SPLITTERS = {"fixed": split_fixed, "overlap": split_overlap, "sliding": split_sliding,
             "recursive": split_recursive, "semantic": split_semantic, "struct": split_struct}
COLLECTIONS = {"agent": "RAG_VDB_NOCTX", "struct": "CHUNK_STRUCT2", "parent": "CHUNK_PARENT2",
               "fixed": "CHUNK_FIXED", "overlap": "CHUNK_OVERLAP", "sliding": "CHUNK_SLIDING",
               "recursive": "CHUNK_RECURSIVE", "semantic": "CHUNK_SEMANTIC"}
ORDER = ["agent", "struct", "parent", "fixed", "overlap", "sliding", "recursive", "semantic"]

PARENTS = {}          # (source, pid) -> متن والد

def build_baseline(name):
    coll = COLLECTIONS[name]
    vs = Chroma(collection_name=coll, embedding_function=emb, persist_directory=config.PERSIST_DIR)
    if vs._collection.count() > 0:
        print(f"  {name}: از قبل ساخته ({vs._collection.count()} chunk)", flush=True)
        return vs, None
    splitter = SPLITTERS[name]
    texts, metas, sizes = [], [], []
    for src, md in docs_md.items():
        for ch in splitter(md):
            texts.append(ch); metas.append({"source": src}); sizes.append(len(ch))
    ids = [f"{name}_{i}" for i in range(len(texts))]
    for i in range(0, len(texts), 128):
        vs.add_texts(texts=texts[i:i + 128], metadatas=metas[i:i + 128], ids=ids[i:i + 128])
    print(f"  {name}: {len(texts)} chunk ساخته شد", flush=True)
    return vs, sizes

def build_parent_index():
    coll = COLLECTIONS["parent"]
    vs = Chroma(collection_name=coll, embedding_function=emb, persist_directory=config.PERSIST_DIR)
    pmap_path = os.path.join(OUT, "parent_map.json")
    if vs._collection.count() > 0 and os.path.exists(pmap_path):
        raw = json.load(open(pmap_path, encoding="utf-8"))
        for k, v in raw.items():
            src, pid = k.rsplit("#", 1)
            PARENTS[(src, int(pid))] = v
        sizes = [len(v) for v in PARENTS.values()]
        print(f"  parent: از قبل ساخته ({vs._collection.count()} فرزند / {len(PARENTS)} والد)", flush=True)
        return vs, sizes
    texts, metas, ids, sizes = [], [], [], []
    for src, md in docs_md.items():
        parents, children = build_parent_child(md)
        for pid, p in enumerate(parents):
            PARENTS[(src, pid)] = p
            sizes.append(len(p))
        for j, (pid, c) in enumerate(children):
            texts.append(c)
            metas.append({"source": src, "pid": pid})
            ids.append(f"pc_{src}_{j}")
    for i in range(0, len(texts), 128):
        vs.add_texts(texts=texts[i:i + 128], metadatas=metas[i:i + 128], ids=ids[i:i + 128])
    json.dump({f"{s}#{p}": t for (s, p), t in PARENTS.items()},
              open(pmap_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"  parent: {len(texts)} فرزند نمایه شد، {len(PARENTS)} والد", flush=True)
    return vs, sizes

def chunk_stats(name, vs, sizes):
    if sizes is None:
        got = vs._collection.get(include=["documents"])
        sizes = [len(d) for d in got["documents"]]
    a = np.array(sizes)
    return {"n_chunks": int(len(a)), "mean_chars": float(a.mean()), "median_chars": float(np.median(a))}

VS, STATS = {}, {}
print("ساختِ ایندکس‌ها...", flush=True)
for name in ORDER:
    if name == "agent":
        vs, sizes = Chroma(collection_name=COLLECTIONS[name], embedding_function=emb,
                           persist_directory=config.PERSIST_DIR), None
    elif name == "parent":
        vs, sizes = build_parent_index()
    else:
        vs, sizes = build_baseline(name)
    VS[name] = vs
    STATS[name] = chunk_stats(name, vs, sizes)
print("آمارِ قطعه:", {k: v["n_chunks"] for k, v in STATS.items()}, flush=True)
