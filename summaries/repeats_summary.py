"""TF-IDF examples against random examples over repeated runs (up to 5 each), for each model.

Runs (repeat 1 = the existing runs; 2-5 from nightly_repeats.sh / run_condition.sh):
  tfidf : output/oss_emotion_test, output/oss_tfidf_r2..r5 ; results/gemma_rerun_all111.json, output/gemma_tfidf_r2..r5
  random: output/oss_random (seed 1), output/oss_random_s2..s5 ; output/gemma_random, output/gemma_random_s2..s5
Scoring as in random_summary.py (Frustration clips left out). Only clips answered in every available run of both
conditions are used, so partial runs can be read. For each condition: each run's measures, then mean and range.
Stability: clips whose answer differs from repeat 1. Test: bootstrap over clips (5,000) of the difference in mean kappa
(random runs' mean minus TF-IDF runs' mean).
Writes output/repeats_compare/summary.json
"""
import json, pathlib, random, statistics as st
from random_summary import load, gold, kappa, macro_f1, measures

HERE = pathlib.Path(__file__).resolve().parents[1]; O = HERE / "output"
GEMMA1 = HERE / "results/gemma_rerun_all111.json"
RUNS = {"gpt-oss-120b": {"tfidf": [O / "oss_emotion_test/all111.json"] + [O / f"oss_tfidf_r{n}/all111.json" for n in range(2, 6)],
                         "random": [O / "oss_random/all111.json"] + [O / f"oss_random_s{n}/all111.json" for n in range(2, 6)]},
        "Gemma 4 26B": {"tfidf": [GEMMA1] + [O / f"gemma_tfidf_r{n}/all111.json" for n in range(2, 6)],
                        "random": [O / "gemma_random/all111.json"] + [O / f"gemma_random_s{n}/all111.json" for n in range(2, 6)]}}
B = 5000; random.seed(1)
NUM = ["label_same", "label_kappa", "macro_f1", "emotion_or_none_same", "emotion_or_none_kappa"]

def mk(g, preds, binary):
    f = (lambda xs: [x != "NULL" for x in xs]) if binary else (lambda xs: xs)
    return f(g), [f(p) for p in preds]

res = {}
for model, conds in RUNS.items():
    runs = {c: [d for d in (load(p) for p in ps) if d] for c, ps in conds.items()}
    for s in ("wer<=30", "wer>30"):
        allruns = runs["tfidf"] + runs["random"]
        keys = sorted((k for k in allruns[0] if k[0] == s and gold(allruns[0][k]) != "Frustration" and all(k in r for r in allruns)),
                      key=lambda k: int(k[1]))
        if not keys: continue
        g = [gold(allruns[0][k]) for k in keys]; out = {"clips": len(keys)}
        P = {c: [[r[k]["pred_type"] for k in keys] for r in runs[c]] for c in runs}
        for c, preds in P.items():
            per = [measures(g, p) for p in preds]
            out[c] = {"runs": len(preds), "per_run": per,
                      "mean": {m: round(st.mean(x[m] for x in per), 2) for m in NUM},
                      "range": {m: [min(x[m] for x in per), max(x[m] for x in per)] for m in NUM},
                      "clips differing from repeat 1": [sum(a != b for a, b in zip(preds[0], p)) for p in preds[1:]]}
        for name, binary in (("label", False), ("emotion_or_none", True)):
            G, T = mk(g, P["tfidf"], binary); _, R = mk(g, P["random"], binary); n = len(g); d = []
            for _ in range(B):
                idx = [random.randrange(n) for _ in range(n)]; gg = [G[i] for i in idx]
                d.append(st.mean(kappa(gg, [p[i] for i in idx]) for p in R) - st.mean(kappa(gg, [p[i] for i in idx]) for p in T))
            d.sort()
            out[f"{name} mean kappa difference (random - tfidf), 95% CI"] = [round(d[int(.025 * B)], 2), round(d[int(.975 * B)], 2)]
        res[f"{model} | {s}"] = out
(O / "repeats_compare").mkdir(parents=True, exist_ok=True)
json.dump(res, open(O / "repeats_compare/summary.json", "w"), indent=1)
for k, v in res.items():
    print(f"\n== {k}  (clips: {v['clips']})")
    for c in ("tfidf", "random"):
        print(f"  {c:6} runs={v[c]['runs']} mean {v[c]['mean']}\n         range {v[c]['range']}  differing from repeat 1: {v[c]['clips differing from repeat 1']}")
    for kk in [x for x in v if "CI" in x]: print(f"  {kk}: {v[kk]}")
