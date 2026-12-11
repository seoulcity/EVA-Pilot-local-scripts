"""Example pool from GoEmotions (the data behind the LEC 'epistemic emotion' set of Liu et al., 2025, IEEE TLT).

Single-label comments whose label maps to one of our six labels, with the authors' mapping (emotion_labels.md in
AGKA_raw_dataset.zip): surprise->Surprise, curiosity->Curiosity, confusion->Confusion, joy->Enjoyment,
nervousness->Anxiety, neutral->NULL. All emotion comments are kept; 3,000 neutral comments are drawn at random (seed 1).
Each comment is embedded with EmbeddingGemma 2 (classification prefix, the setting that matched labels best for our clips),
served by llama-server --embedding on 127.0.0.1:8095.
Writes output/goemo_pool/pool.json: [{id, text, label, emb}].
"""
import csv
import json
import os
import pathlib
import random
import urllib.request

HERE = pathlib.Path(__file__).resolve().parents[1]
SRC = HERE / "output/external/LLM-AGKA/goemotion"
OUT = HERE / "output/goemo_pool"
OUT.mkdir(parents=True, exist_ok=True)
PREFIX = "task: classification | query: "
MAP = {"surprise": "Surprise", "curiosity": "Curiosity", "confusion": "Confusion", "joy": "Enjoyment", "nervousness": "Anxiety", "neutral": "NULL"}
N_NEUTRAL = 3000

E = open(SRC / "emotions.txt").read().split()
rows = []
for split in ("train", "dev", "test"):
    for text, ids, cid in csv.reader(open(SRC / f"{split}.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE):
        ids = ids.split(",")
        if len(ids) == 1 and E[int(ids[0])] in MAP and len(text.split()) >= 3:
            rows.append({"id": cid, "text": text, "label": MAP[E[int(ids[0])]]})
random.seed(1)
neutral = [r for r in rows if r["label"] == "NULL"]
pool = [r for r in rows if r["label"] != "NULL"] + random.sample(neutral, N_NEUTRAL)


def embed(texts):
    req = urllib.request.Request(os.environ.get("EMBED_URL", "http://127.0.0.1:8095/v1/embeddings"), json.dumps({"input": [PREFIX + t for t in texts]}).encode(),
                                 {"Content-Type": "application/json"})
    return [d["embedding"] for d in sorted(json.load(urllib.request.urlopen(req, timeout=600))["data"], key=lambda d: d["index"])]


for k in range(0, len(pool), 64):
    for r, e in zip(pool[k:k + 64], embed([r["text"] for r in pool[k:k + 64]])):
        r["emb"] = [round(x, 5) for x in e]
    if k % 1024 == 0:
        print(k, "/", len(pool), flush=True)
json.dump(pool, open(OUT / "pool.json", "w"))
from collections import Counter
print("pool:", len(pool), dict(Counter(r["label"] for r in pool)))
