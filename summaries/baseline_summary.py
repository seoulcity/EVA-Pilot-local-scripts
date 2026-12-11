"""Clean summary of the first-version prompt (no v4), gpt-oss-120b and Gemma 4 26B, Frustration left out.

Reads (read-only):  output/oss_emotion_test/all111.json   gpt-oss-120b, first prompt, all 111 clips
                    results/gemma_rerun_all111.json   Gemma, same prompt, rerun on this Mac
Writes:             output/baseline_clean/clips.csv, summary.json
Frustration: only 2 clips carry it (1 in the 91), so those 2 clips are dropped. The models' own Frustration answers on other
clips stay in as wrong answers (column "Frustration"), because the model really did give them.
Rule for "same label" (as in type_test.py): the model's label equals the coders' emotion.
"""
import csv
import json
import pathlib
import random

HOME = pathlib.Path.home()
OUT = pathlib.Path(__file__).resolve().parents[1] / "output"
RUNS = {"gpt-oss": OUT / "oss_emotion_test/all111.json",
        "gemma": OUT.parent / "results/gemma_rerun_all111.json"}
GOLD = ["Curiosity", "Surprise", "Confusion", "Anxiety", "Enjoyment", "NULL"]
PRED = GOLD + ["Frustration"]
random.seed(1)

data = {k: {r["id"]: r for r in json.load(open(p))["rows"]} for k, p in RUNS.items()}
ids = [i for i, r in data["gpt-oss"].items() if "Frustration" not in r["emotions"]]
assert set(ids) == {i for i, r in data["gemma"].items() if "Frustration" not in r["emotions"]}
gold = lambda r: r["emotions"][0] if r["emotions"] else "NULL"

(OUT / "baseline_clean").mkdir(parents=True, exist_ok=True)
with open(OUT / "baseline_clean/clips.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["clip_id", "set", "whisper_wer", "human_code", "gpt_oss_answer", "gemma_answer", "gpt_oss_same_label", "gemma_same_label"])
    for i in ids:
        a, b = data["gpt-oss"][i], data["gemma"][i]
        w.writerow([i, a["set"], a["wer"], gold(a), a["pred_type"], b["pred_type"], a["pred_type"] == gold(a), b["pred_type"] == gold(b)])


def kappa(g, p, labs):
    n = len(g)
    po = sum(x == y for x, y in zip(g, p)) / n
    pe = sum((g.count(l) / n) * (p.count(l) / n) for l in labs)
    return po, pe, (po - pe) / (1 - pe) if pe < 1 else 0.0


def boot(fn, g, p, B=5000):
    vals = []
    for _ in range(B):
        idx = [random.randrange(len(g)) for _ in g]
        vals.append(fn([g[i] for i in idx], [p[i] for i in idx]))
    vals.sort()
    return round(vals[int(.025 * B)], 2), round(vals[int(.975 * B)], 2)


def prf(g, p, label):
    tp = sum(a == label and b == label for a, b in zip(g, p))
    fp = sum(a != label and b == label for a, b in zip(g, p))
    fn = sum(a == label and b != label for a, b in zip(g, p))
    pr, rc = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, 2 * pr * rc / (pr + rc) if pr + rc else 0.0


summary = {}
for setname, keep in (("91 clips (WER<=30%)", lambda r: r["set"] == "wer<=30"), ("109 clips (all, no Frustration)", lambda r: True)):
    for model, rows in data.items():
        rs = [rows[i] for i in ids if keep(rows[i])]
        g, p = [gold(r) for r in rs], [r["pred_type"] for r in rs]
        gb, pb = ["E" if x != "NULL" else "N" for x in g], ["E" if x != "NULL" else "N" for x in p]
        po, pe, k = kappa(g, p, PRED)
        po2, pe2, k2 = kappa(gb, pb, ["E", "N"])
        tp = sum(a == b == "E" for a, b in zip(gb, pb))
        s = {"n": len(rs), "label": {"agree": round(po, 3), "chance": round(pe, 3), "kappa": round(k, 2),
                                     "kappa_ci95": boot(lambda a, b: kappa(a, b, PRED)[2], g, p)},
             "emotion_or_none": {"agree": round(po2, 3), "chance": round(pe2, 3), "kappa": round(k2, 2),
                                 "kappa_ci95": boot(lambda a, b: kappa(a, b, ["E", "N"])[2], gb, pb),
                                 "found": f"{tp}/{gb.count('E')}", "false_alarms": f"{sum(a == 'N' and b == 'E' for a, b in zip(gb, pb))}/{gb.count('N')}"},
             "per_label": {}}
        for l in GOLD:
            pr, rc, f1 = prf(g, p, l)
            s["per_label"][l] = {"human": g.count(l), "model_said": p.count(l), "precision": round(pr, 2), "recall": round(rc, 2), "f1": round(f1, 2),
                                 "f1_ci95": boot(lambda a, b, l=l: prf(a, b, l)[2], g, p)}
        s["macro_f1_6_labels"] = round(sum(v["f1"] for v in s["per_label"].values()) / 6, 2)
        s["macro_f1_5_emotions"] = round(sum(s["per_label"][l]["f1"] for l in GOLD[:5]) / 5, 2)
        s["confusion_rows_human_cols_model"] = {"columns": PRED, "rows": {l: [sum(a == l and b == c for a, b in zip(g, p)) for c in PRED] for l in GOLD}}
        summary[f"{model} | {setname}"] = s
json.dump(summary, open(OUT / "baseline_clean/summary.json", "w"), indent=1, ensure_ascii=False)
print("clips kept:", len(ids))
for k, s in summary.items():
    print(f"\n{k}  n={s['n']}\n  label: {s['label']}\n  emotion/none: {s['emotion_or_none']}\n  macro F1 (6 labels) {s['macro_f1_6_labels']} | (5 emotions) {s['macro_f1_5_emotions']}")
    for l, v in s["per_label"].items():
        print(f"    {l:10} human {v['human']:2} model {v['model_said']:2}  P {v['precision']:.2f} R {v['recall']:.2f} F1 {v['f1']:.2f} {v['f1_ci95']}")
