"""Numbers behind the slide "Result 3: How Precise Are These Results?" (gpt-oss-120b, first prompt).

Reads:   output/baseline_clean/clips.csv   (written by baseline_summary.py)
Writes:  output/baseline_clean/ci_summary.json
For each set (WER <= 30%: 90 clips; WER > 30%: 19 clips) it gives Cohen's kappa with a 95% bootstrap interval
(5,000 resamples of the clips, percentile method) for: the label (6 gold labels), emotion or none, and each emotion
against all other labels. It also gives the Wilson 95% interval for the share of clips with the same answer.
Bootstrap limits can move by about 0.01 to 0.02 with another seed.
"""
import csv
import json
import math
import pathlib
import random

OUT = pathlib.Path(__file__).resolve().parents[1] / "output/baseline_clean"
EMOTIONS = ["Curiosity", "Surprise", "Confusion", "Anxiety", "Enjoyment"]
B = 5000
random.seed(1)


def kappa(g, p):
    n = len(g)
    po = sum(a == b for a, b in zip(g, p)) / n
    pe = sum((g.count(l) / n) * (p.count(l) / n) for l in set(g) | set(p))
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


def boot(g, p):
    vals = sorted(kappa([g[i] for i in idx], [p[i] for i in idx])
                  for idx in ([random.randrange(len(g)) for _ in g] for _ in range(B)))
    return [round(vals[int(.025 * B)], 2), round(vals[int(.975 * B)], 2)]


def wilson(k, n, z=1.96):
    ph = k / n
    mid, half = ph + z * z / (2 * n), z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return [round((mid - half) / (1 + z * z / n), 3), round((mid + half) / (1 + z * z / n), 3)]


rows = list(csv.DictReader(open(OUT / "clips.csv")))
res = {}
for name in ("wer<=30", "wer>30"):
    rs = [r for r in rows if r["set"] == name]
    g, p = [r["human_code"] for r in rs], [r["gpt_oss_answer"] for r in rs]
    gb, pb = [x != "NULL" for x in g], [x != "NULL" for x in p]
    same = sum(a == b for a, b in zip(gb, pb))
    s = {"n": len(rs),
         "label": {"same": sum(a == b for a, b in zip(g, p)), "kappa": round(kappa(g, p), 2), "ci95": boot(g, p)},
         "emotion_or_none": {"same": same, "share_ci95_wilson": wilson(same, len(rs)), "kappa": round(kappa(gb, pb), 2), "ci95": boot(gb, pb)},
         "one_emotion_against_the_rest": {}}
    for e in EMOTIONS:
        ge, pe = [x == e for x in g], [x == e for x in p]
        s["one_emotion_against_the_rest"][e] = {"human_clips": sum(ge), "kappa": round(kappa(ge, pe), 2), "ci95": boot(ge, pe)}
    res[name] = s
json.dump(res, open(OUT / "ci_summary.json", "w"), indent=1)
for name, s in res.items():
    print(f"\n{name}  n={s['n']}")
    print(f"  label            {s['label']}")
    print(f"  emotion or none  {s['emotion_or_none']}")
    for e, v in s["one_emotion_against_the_rest"].items():
        print(f"  {e:10} {v}")
