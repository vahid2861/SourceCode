# -*- coding: utf-8 -*-
import os, sys, json
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
def tok(s):
    return len(enc.encode(s or ""))

P_4O_IN, P_4O_OUT = 2.50, 10.00        # $/M
P_MINI_IN, P_MINI_OUT = 0.15, 0.60

rows = {}

MD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chunk_ablation", "md")
doc_toks = {}
for f in os.listdir(MD):
    if f.endswith(".md"):
        doc_toks[f[:-3] + ".pdf"] = tok(open(os.path.join(MD, f), encoding="utf-8").read())
corpus = sum(doc_toks.values())
import re, math
src = open("chunk_agent.py", encoding="utf-8").read()
m = re.search(r"_SYSTEM = \((.*?)\n\)\n", src, re.S)
sys_tok = tok("".join(re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))))
n_win = sum(max(1, math.ceil(t * 3.2 / 16000)) for t in doc_toks.values())  # ~3.2 char/token فارسی
chunk_in = corpus + n_win * sys_tok
chunk_out = int(corpus * 1.15)
rows["chunk_agent"] = ("gpt-4o", chunk_in, chunk_out,
                       chunk_in / 1e6 * P_4O_IN + chunk_out / 1e6 * P_4O_OUT, "یک‌باره")

import config, embed_factory
from langchain_chroma import Chroma
emb = embed_factory.get_embeddings()
vs = Chroma(collection_name="RAG_VDB_NOCTX", embedding_function=emb, persist_directory=config.PERSIST_DIR)
got = vs._collection.get(include=["documents", "metadatas"])
chunks = got["documents"]
metas = got["metadatas"]
n_chunks = len(chunks)
chunk_toks = [tok(c) for c in chunks]
per_src = {}
for c_t, md_ in zip(chunk_toks, metas):
    s = os.path.basename(str((md_ or {}).get("source", "")))
    per_src.setdefault(s, []).append(c_t)
print(f"chunks: {n_chunks} | sources: {len(per_src)}")

CR_PROMPT_OVR = 90
cr_in = 0
for s, lst in per_src.items():
    d_t = doc_toks.get(s, int(sum(lst) * 1.0))
    cr_in += len(lst) * (d_t + CR_PROMPT_OVR) + sum(lst)
cr_out = n_chunks * 35
rows["contextual"] = ("gpt-4o-mini", cr_in, cr_out,
                      cr_in / 1e6 * P_MINI_IN + cr_out / 1e6 * P_MINI_OUT, "یک‌باره")

ksrc = open("kg.py", encoding="utf-8").read()
mk = re.search(r"_EXTRACT_PROMPT = \((.*?)\n\)\n", ksrc, re.S)
kg_prompt_tok = tok("".join(re.findall(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"",
                                       mk.group(1))[0][1] or ""))
# ساده‌تر: طول تقریبی پرامپت استخراج
kg_prompt_tok = 750
kg_in = sum(kg_prompt_tok + min(ct, 1200) for ct in chunk_toks)
kg_out = n_chunks * 70
rows["kg_extract"] = ("gpt-4o-mini", kg_in, kg_out,
                      kg_in / 1e6 * P_MINI_IN + kg_out / 1e6 * P_MINI_OUT, "یک‌باره")

gen_in = gen_out = ent_in = ent_out = 0
n_fb = 0
SYS_TOK = 210  # پرامپت سیستم تولید
with open(r"eval1000\eval1000_answers.jsonl", encoding="utf-8") as fp:
    for line in fp:
        r = json.loads(line)
        q_t = tok(r["question"])
        gen_in += SYS_TOK + tok(r.get("context", "")) + q_t
        gen_out += tok(r.get("answer", ""))
        ent_in += 60 + q_t
        ent_out += 18
        if r.get("fallback"):
            n_fb += 1
topic_in = n_fb * 95
topic_out = n_fb * 10
rows["entity"] = ("gpt-4o-mini", ent_in, ent_out,
                  ent_in / 1e6 * P_MINI_IN + ent_out / 1e6 * P_MINI_OUT, "هر پرسش")
rows["generate"] = ("gpt-4o-mini", gen_in, gen_out,
                    gen_in / 1e6 * P_MINI_IN + gen_out / 1e6 * P_MINI_OUT, "هر پرسش")
rows["topic"] = ("gpt-4o-mini", topic_in, topic_out,
                 topic_in / 1e6 * P_MINI_IN + topic_out / 1e6 * P_MINI_OUT, f"فقط بی‌پاسخ‌ها ({n_fb})")

print("\n=== هزینه ===")
tot_once = tot_per = 0.0
for k, (model, i, o, c, kind) in rows.items():
    print(f"{k:12s} {model:12s} in={i:>10,} out={o:>9,} ${c:7.3f}  ({kind})")
    if kind == "یک‌باره":
        tot_once += c
    else:
        tot_per += c
print(f"\nیک‌باره (ingestion): ${tot_once:.2f}")
print(f"به‌ازای ۱۰۰۰ پرسش: ${tot_per:.2f}  (هر پرسش ~${tot_per/1000*100:.3f} سنت)")
json.dump({k: {"model": v[0], "in": v[1], "out": v[2], "usd": round(v[3], 4), "kind": v[4]}
           for k, v in rows.items()},
          open(r"eval1000\cost_table.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("✓ cost_table.json")
