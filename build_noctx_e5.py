# -*- coding: utf-8 -*-
import os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import config, chromadb
from langchain_chroma import Chroma
import embed_factory

NOCTX = "RAG_VDB_NOCTX"
PREFIX_STARTS = ("این تکه", "این بخش", "این قسمت", "این جدول", "این متن", "این فهرست")

def strip_prefix(text):
    parts = text.split("\n\n", 1)
    if len(parts) == 2 and len(parts[0]) < 500 and parts[0].strip().startswith(PREFIX_STARTS):
        return parts[1], True
    return text, False

client = chromadb.PersistentClient(path=config.PERSIST_DIR)
src = client.get_collection(config.COLLECTION_NAME)
data = src.get(include=["documents", "metadatas"])
ids, docs, metas = data["ids"], data["documents"], data["metadatas"]
print(f"source {config.COLLECTION_NAME}: {len(ids)} chunk")

stripped, n = [], 0
for d in docs:
    t, was = strip_prefix(d)
    stripped.append(t); n += was
print(f"پیشوندِ زمینه‌ای از {n}/{len(docs)} chunk جدا شد")

if NOCTX in [c.name for c in client.list_collections()]:
    client.delete_collection(NOCTX)
emb = embed_factory.get_embeddings()
vs = Chroma(collection_name=NOCTX, embedding_function=emb, persist_directory=config.PERSIST_DIR)
B, t0 = 64, time.time()
for i in range(0, len(ids), B):
    vs.add_texts(texts=stripped[i:i+B], metadatas=metas[i:i+B], ids=ids[i:i+B])
    if (i // B) % 5 == 0:
        print(f"  {min(i+B, len(ids))}/{len(ids)} ({time.time()-t0:.0f}s)")
print(f"✓ {NOCTX}: {client.get_collection(NOCTX).count()} chunk در {time.time()-t0:.0f}s")
