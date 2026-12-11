"""Do embedding neighbours share the coders' label more often than the TF-IDF neighbours used in the prompts?

No LLM is run. For each test clip it finds the most similar clips in the example pool (91 clips with WER <= 30%) with
  - TF-IDF (uni+bigram cosine; the method of v3_test.neighbours, which picked the prompt examples)
  - EmbeddingGemma 2 (llama-server --embedding on 127.0.0.1:8095, Q8_0)
and compares the human labels of those neighbours with the clip's own label.
The same pool rules as v3_test.neighbours apply: the clip itself and clips with > 10% shared 6-grams are excluded.
Clips coded Frustration (2) are not used as targets; they stay in the pool.
Reads data/. Writes output/embedding_neighbors/.
"""
import collections
import json
import math
import os
import pathlib
import random
import re
import sys
import urllib.request

sys.dont_write_bytecode = True
REPO = pathlib.Path(__file__).resolve().parents[1]   # repository root: data/, output/, prompts/
sys.path[:0] = [str(REPO), str(REPO / "shared")]
import local_env  # noqa: E402,F401  (settings from .env)
import v3_test as V  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "output/embedding_neighbors"
OUT.mkdir(parents=True, exist_ok=True)
random.seed(1)
base = {c["id"]: c for c in map(json.loads, open(REPO / "data/clips_trimmed.jsonl"))}
hi = {c["id"]: c for c in map(json.loads, open(REPO / "data/clips_trimmed_hi.jsonl"))}
ALL = {**base, **hi}
lab = lambda c: c["emotions"][0] if c["emotions"] else "NULL"
clean = lambda t: re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", " ", t)).strip()   # drop [time] and [anonymized] tags, as TF-IDF does


def pool_for(i):
    """Candidates for target i: pool clips that are not i and share <= 10% of their 6-grams (v3_test rule)."""
    C = base if i in base else {**base, i: hi[i]}
    G = {k: V.grams(c["text"]) for k, c in C.items()}
    return C, [j for j in base if j != i and not (G[i] and G[j] and len(G[i] & G[j]) / min(len(G[i]), len(G[j])) > 0.1)]


def tfidf_sims(i, C, ok):
    docs = {k: (lambda w: w + [a + "_" + b for a, b in zip(w, w[1:])])(V.tokens(c["text"])) for k, c in C.items()}
    df = collections.Counter(t for d in docs.values() for t in set(d)); n = len(docs); vec = {}
    for k, d in docs.items():
        v = {t: (1 + math.log(f)) * math.log((1 + n) / (1 + df[t])) for t, f in collections.Counter(d).items()}
        nm = math.sqrt(sum(x * x for x in v.values())) or 1; vec[k] = {t: x / nm for t, x in v.items()}
    return {j: sum(x * vec[j].get(t, 0) for t, x in vec[i].items()) for j in ok}


def embed(prefix):
    f = OUT / f"emb_{re.sub('[^a-z]+', '_', prefix)}.json"
    if f.exists():
        return {int(k): v for k, v in json.load(open(f)).items()}
    E = {}
    for i, c in ALL.items():
        req = urllib.request.Request(os.environ.get("EMBED_URL", "http://127.0.0.1:8095/v1/embeddings"), json.dumps({"input": prefix + clean(c["text"])}).encode(),
                                     {"Content-Type": "application/json"})
        E[i] = json.load(urllib.request.urlopen(req, timeout=600))["data"][0]["embedding"]
    json.dump(E, open(f, "w"))
    return E


def picks(sim, ok):
    """3 most similar emotion clips + 3 most similar null clips, as in v3_test.neighbours."""
    return [j for l in ("EMOTION", "NULL") for j in sorted((j for j in ok if base[j]["label"] == l), key=lambda j: -sim[j])[:3]]


methods = {"TF-IDF (used in the prompts)": None,
           "EmbeddingGemma 2, 'sentence similarity' prefix": embed("task: sentence similarity | query: "),
           "EmbeddingGemma 2, 'classification' prefix": embed("task: classification | query: "),
           "EmbeddingGemma 2, no prefix": embed("")}

NB = V.neighbours(base)   # the examples the prompts actually used, for a consistency check
targets = [i for i in ALL if "Frustration" not in ALL[i]["emotions"]]
res = {m: collections.defaultdict(list) for m in methods}
rand = collections.defaultdict(list)
for i in targets:
    C, ok = pool_for(i)
    g, ge = lab(ALL[i]), ALL[i]["label"]
    # chance: a random candidate shares the target's label / emotion-or-none with this probability
    rand["same_label"].append(sum(lab(base[j]) == g for j in ok) / len(ok)); rand["same_emo_none"].append(sum(base[j]["label"] == ge for j in ok) / len(ok))
    for m, E in methods.items():
        sim = tfidf_sims(i, C, ok) if E is None else {j: sum(a * b for a, b in zip(E[i], E[j])) for j in ok}
        if E is None and i in base:
            assert sorted(picks(sim, ok), key=lambda j: sim[j]) == NB[i], "TF-IDF picks differ from the prompt examples"
        rank = sorted(ok, key=lambda j: -sim[j])
        top, top5 = rank[0], rank[:5]
        r = res[m]; r["id"].append(i); r["set"].append("wer<=30" if i in base else "wer>30")
        r["nn_same_label"].append(lab(base[top]) == g); r["nn_same_emo_none"].append(base[top]["label"] == ge)
        vote = collections.Counter(lab(base[j]) for j in top5).most_common(1)[0][0]
        r["vote5_same_label"].append(vote == g)
        p6 = picks(sim, ok)
        if ge == "EMOTION":   # among the 3 emotion examples, how many show the same emotion as the target
            em = [j for j in p6 if base[j]["label"] == "EMOTION"]
            r["emo_examples_same_type"].append(sum(lab(base[j]) == g for j in em) / 3)
            r["emo_examples_any_same_type"].append(any(lab(base[j]) == g for j in em))
            pe = [j for j in ok if base[j]["label"] == "EMOTION"]
            rand["emo_examples_same_type"].append(sum(lab(base[j]) == g for j in pe) / len(pe))
        r["nn_top"].append(top)


def pct(xs):
    return f"{sum(xs)}/{len(xs)} ({sum(xs) / len(xs):.0%})"


def pair_stats(a, b):
    return f"embedding better on {sum(x and not y for x, y in zip(a, b))}, TF-IDF better on {sum(y and not x for x, y in zip(a, b))}"


TF = "TF-IDF (used in the prompts)"
emo_targets = [i for i in targets if ALL[i]["label"] == "EMOTION"]   # order of the emo_examples_* lists
rows = {}
for setname, mask in (("91 clips (WER<=30%)", lambda s: s == "wer<=30"), ("all 109", lambda s: True)):
    print(f"\n=== {setname}")
    idx = [k for k, s in enumerate(res[TF]["set"]) if mask(s)]
    eidx = [q for q, i in enumerate(emo_targets) if mask("wer<=30" if i in base else "wer>30")]
    n = len(idx)
    print(f"targets: {n} | chance that a random candidate has the same label: {sum(rand['same_label'][k] for k in idx) / n:.0%}, "
          f"same emotion-or-none: {sum(rand['same_emo_none'][k] for k in idx) / n:.0%}")
    for m in methods:
        r = res[m]
        line = {"nearest same label": pct([r["nn_same_label"][k] for k in idx]),
                "nearest same emotion-or-none": pct([r["nn_same_emo_none"][k] for k in idx]),
                "5-nearest vote = label": pct([r["vote5_same_label"][k] for k in idx]),
                "emotion targets: share of 3 emotion examples with the same emotion":
                    f"{sum(r['emo_examples_same_type'][q] for q in eidx) / len(eidx):.0%} (n={len(eidx)}; random {sum(rand['emo_examples_same_type'][q] for q in eidx) / len(eidx):.0%})",
                "emotion targets: at least one of 3 emotion examples has the same emotion": pct([r["emo_examples_any_same_type"][q] for q in eidx])}
        rows.setdefault(setname, {})[m] = line
        print(f"\n{m}")
        for k, v in line.items():
            print(f"   {k}: {v}")
        if m != TF:
            print("   paired vs TF-IDF, nearest same label:", pair_stats([r["nn_same_label"][k] for k in idx], [res[TF]["nn_same_label"][k] for k in idx]))
json.dump(rows, open(OUT / "summary.json", "w"), indent=1, ensure_ascii=False)
json.dump({m: {k: v for k, v in r.items()} for m, r in res.items()}, open(OUT / "per_clip.json", "w"))
