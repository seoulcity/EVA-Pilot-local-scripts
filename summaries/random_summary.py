"""TF-IDF examples (baseline) against random examples (one coded clip per label), for each model.

Reads   output/oss_emotion_test/all111.json        gpt-oss-120b, TF-IDF examples (baseline)
        results/gemma_rerun_all111.json   Gemma 4 26B, TF-IDF examples (baseline)
        output/oss_random/all111.json, output/gemma_random/all111.json   random examples (run_random.sh)
Writes  output/random_compare/summary.json, clips.csv
Scoring as in baseline_summary.py: gold label = first human emotion or NULL; the clips coded Frustration are
left out (1 at WER <= 30%, 1 above). Only clips answered in both runs are compared, so a partial run can be read.
Paired tests on the same clips: exact McNemar test on per-clip correctness, and a bootstrap interval
(5,000 resamples of clips) for the kappa difference (random minus TF-IDF).
"""
import csv
import json
import math
import pathlib
import random

HERE = pathlib.Path(__file__).resolve().parents[1]
OUT = HERE / "output/random_compare"
RUNS = {"gpt-oss-120b": (HERE / "output/oss_emotion_test/all111.json", HERE / "output/oss_random/all111.json"),
        "Gemma 4 26B": (HERE / "results/gemma_rerun_all111.json",
                        HERE / "output/gemma_random/all111.json")}
LABELS = ["Curiosity", "Surprise", "Confusion", "Anxiety", "Enjoyment", "NULL"]
B = 5000
random.seed(1)


def load(p):
    if not p.exists():
        return {}
    return {(r["set"], str(r["id"])): r for r in json.load(open(p))["rows"] if r["pred_type"] != "ERROR"}


def gold(r): return r["emotions"][0] if r["emotions"] else "NULL"


def kappa(g, p):
    n = len(g); po = sum(a == b for a, b in zip(g, p)) / n
    pe = sum((g.count(l) / n) * (p.count(l) / n) for l in set(g) | set(p))
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


def macro_f1(g, p):
    f = []
    for l in LABELS:
        tp = sum(a == l and b == l for a, b in zip(g, p)); fp = sum(a != l and b == l for a, b in zip(g, p))
        fn = sum(a == l and b != l for a, b in zip(g, p))
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f) / len(f)


def mcnemar(a, b):  # exact two-sided, on discordant pairs
    x = sum(p and not q for p, q in zip(a, b)); y = sum(q and not p for p, q in zip(a, b)); n = x + y
    if n == 0:
        return x, y, 1.0
    k = min(x, y)
    return x, y, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def measures(g, p):
    ge, pe = [x != "NULL" for x in g], [x != "NULL" for x in p]
    return {"label_same": sum(a == b for a, b in zip(g, p)), "label_kappa": round(kappa(g, p), 2),
            "macro_f1": round(macro_f1(g, p), 2),
            "emotion_or_none_same": sum(a == b for a, b in zip(ge, pe)), "emotion_or_none_kappa": round(kappa(ge, pe), 2),
            "emotions_found": f"{sum(a and b for a, b in zip(ge, pe))}/{sum(ge)}",
            "false_alarms": f"{sum(b and not a for a, b in zip(ge, pe))}/{len(ge) - sum(ge)}"}


def boot_diff(g, p1, p2, binary):
    f = (lambda xs: [x != "NULL" for x in xs]) if binary else (lambda xs: xs)
    G, P1, P2 = f(g), f(p1), f(p2); n = len(g); d = []
    for _ in range(B):
        idx = [random.randrange(n) for _ in range(n)]
        gg = [G[i] for i in idx]
        d.append(kappa(gg, [P2[i] for i in idx]) - kappa(gg, [P1[i] for i in idx]))
    d.sort()
    return [round(d[int(.025 * B)], 2), round(d[int(.975 * B)], 2)]


if __name__ == "__main__":
    res, rows_out = {}, []
    for model, (pt, pr) in RUNS.items():
        T, R = load(pt), load(pr)
        for s in ("wer<=30", "wer>30"):
            keys = sorted((k for k in T if k[0] == s and k in R and gold(T[k]) != "Frustration"), key=lambda k: int(k[1]))
            if not keys:
                continue
            g = [gold(T[k]) for k in keys]; p1 = [T[k]["pred_type"] for k in keys]; p2 = [R[k]["pred_type"] for k in keys]
            c1 = [a == b for a, b in zip(g, p1)]; c2 = [a == b for a, b in zip(g, p2)]
            e1 = [(a != "NULL") == (b != "NULL") for a, b in zip(g, p1)]; e2 = [(a != "NULL") == (b != "NULL") for a, b in zip(g, p2)]
            res[f"{model} | {s}"] = {
                "clips": len(keys), "tfidf": measures(g, p1), "random": measures(g, p2),
                "label: right only with tfidf / only with random, McNemar p": mcnemar(c1, c2),
                "emotion_or_none: right only with tfidf / only with random, McNemar p": mcnemar(e1, e2),
                "label kappa difference (random - tfidf), 95% CI": boot_diff(g, p1, p2, False),
                "emotion_or_none kappa difference (random - tfidf), 95% CI": boot_diff(g, p1, p2, True)}
            for k, a, b, c in zip(keys, g, p1, p2):
                rows_out.append({"model": model, "set": s, "clip_id": k[1], "human_code": a, "tfidf_answer": b, "random_answer": c,
                                 "random_examples": " ".join(map(str, R[k]["examples"]))})
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "summary.json", "w"), indent=1)
    with open(OUT / "clips.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]) if rows_out else ["model"]); w.writeheader(); w.writerows(rows_out)
    for k, v in res.items():
        print(f"\n== {k}  (clips: {v['clips']})")
        for name in ("tfidf", "random"):
            print(f"  {name:6} {v[name]}")
        for kk in list(v)[3:]:
            print(f"  {kk}: {v[kk]}")
