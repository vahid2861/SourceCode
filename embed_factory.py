# -*- coding: utf-8 -*-
import os
import config

try:
    from langchain_core.embeddings import Embeddings as _BaseEmbeddings
except Exception:  # نسخه‌ی قدیمی‌تر
    from langchain.embeddings.base import Embeddings as _BaseEmbeddings

def _load_st(model_name):
    from sentence_transformers import SentenceTransformer
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    prev = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        m = SentenceTransformer(model_name, device=dev)
    finally:
        if prev is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev
    return m, dev

class E5Embeddings(_BaseEmbeddings):

    def __init__(self, model_name="intfloat/multilingual-e5-large", batch_size=32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._m, self.device = _load_st(model_name)

    def embed_documents(self, texts):
        vecs = self._m.encode(["passage: " + (t or "") for t in texts],
                              batch_size=self.batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]

    def embed_query(self, text):
        v = self._m.encode(["query: " + (text or "")], normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
        return v[0].tolist()

_EMB = None

def get_embeddings():
    global _EMB
    if _EMB is None:
        backend = getattr(config, "EMBED_BACKEND", "openai")
        if backend == "e5":
            _EMB = E5Embeddings(getattr(config, "EMBED_MODEL_E5", "intfloat/multilingual-e5-large"))
        else:
            from langchain_openai import OpenAIEmbeddings
            _EMB = OpenAIEmbeddings(model=config.EMBED_MODEL)
    return _EMB
