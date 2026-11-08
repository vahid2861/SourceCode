# -*- coding: utf-8 -*-
import os, sys, json, re, random, math
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import config, embed_factory, tiktoken
from langchain_chroma import Chroma

_ENC = tiktoken.get_encoding("cl100k_base")
K = config.RETRIEVER_K
emb = embed_factory.get_embeddings()

MD_DIR = os.path.join(config.BASE_DIR, "chunk_ablation", "md")
docs_md = {}
for f in sorted(os.listdir(MD_DIR)):
    if f.endswith(".md"):
        txt = open(os.path.join(MD_DIR, f), encoding="utf-8").read()
        if txt.strip():
            docs_md[f[:-3] + ".pdf"] = txt

_SENT = re.compile(r"(?<=[.؟!\n])\s+")
def sentences(text):
    text = re.sub(r"\n{2,}", "\n", text)
    return [s.strip() for s in _SENT.split(text) if s.strip()]

def split_llama_default(text, chunk_tokens=1024, overlap_tokens=200):
    sents = sentences(text)
    toks = [len(_ENC.encode(s)) for s in sents]
    chunks, cur, cur_t = [], [], 0
    i = 0
    while i < len(sents):
        if cur and cur_t + toks[i] > chunk_tokens:
            chunks.append(" ".join(cur))
            # هم‌پوشانی: جمله‌های انتهایی تا ~overlap توکن
            keep, kt = [], 0
            for s, t in zip(reversed(cur), reversed([len(_ENC.encode(x)) for x in cur])):
                if kt + t > overlap_tokens:
                    break
                keep.insert(0, s); kt += t
            cur, cur_t = keep, kt
        cur.append(sents[i]); cur_t += toks[i]
        i += 1
    if cur:
        chunks.append(" ".join(cur))
    return [c for c in chunks if c.strip()]

COLL = "CHUNK_LLAMADEF"
vs = Chroma(collection_name=COLL, embedding_function=emb, persist_directory=config.PERSIST_DIR)
if vs._collection.count() == 0:
    texts, metas, sizes = [], [], []
    for src, md in docs_md.items():
        for ch in split_llama_default(md):
            texts.append(ch); metas.append({"source": src}); sizes.append(len(ch))
    ids = [f"llamadef_{i}" for i in range(len(texts))]
    B = 128
    for i in range(0, len(texts), B):
        vs.add_texts(texts=texts[i:i+B], metadatas=metas[i:i+B], ids=ids[i:i+B])
    print(f"ایندکس ساخته شد: {len(texts)} chunk، میانگین {np.mean(sizes):.0f} نویسه", flush=True)
else:
    got = vs._collection.get(include=["documents"])
    print(f"ایندکس موجود: {len(got['documents'])} chunk، میانگین {np.mean([len(d) for d in got['documents']]):.0f} نویسه", flush=True)

# همان زیرمجموعه‌ی ۳۰۰تایی (seed یکسان با chunk_ablation)
random.seed(20260715)
data = json.load(open(os.path.join(config.BASE_DIR, "eval1000", "eval1000.json"), encoding="utf-8"))
singles = [d for d in data if d["type"] == "عادی"]
multis = [d for d in data if d["type"] == "چندپرشی"]
subset = random.sample(singles, 200) + random.sample(multis, 100)
random.shuffle(subset)

def norm_src(s):
    return os.path.basename(str(s)).strip()

hits = []
gold_answers = [d["answer"] for d in subset]
GA = np.array(emb.embed_documents(gold_answers))
cov_max = []
retrieved_texts, spans = [], []
for d in subset:
    docs = vs.similarity_search(d["question"], k=K)
    gold = {norm_src(s) for s in (d.get("sources") or [])}
    got = [norm_src((doc.metadata or {}).get("source", "")) for doc in docs]
    hits.append(1 if (gold and any(s in gold for s in got)) else 0)
    start = len(retrieved_texts)
    retrieved_texts.extend(doc.page_content for doc in docs)
    spans.append((start, len(retrieved_texts)))
RV = np.array(emb.embed_documents(retrieved_texts))
for qi, (s, e) in enumerate(spans):
    sims = np.clip(RV[s:e] @ GA[qi], 0, 1)
    cov_max.append(float(sims.max()) if sims.size else 0.0)

print(f"\nLlamaIndex-default: SourceHit@{K} = {np.mean(hits):.3f} | Cov@max = {np.mean(cov_max):.3f}")
json.dump({"src_hit": float(np.mean(hits)), "cov_max": float(np.mean(cov_max)), "n": len(subset)},
          open(r"eval1000\llama_default_baseline.json", "w", encoding="utf-8"), ensure_ascii=False)
print("✓ ذخیره شد")
