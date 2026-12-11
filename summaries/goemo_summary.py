"""GoEmotions-example runs vs the first-version prompt, same clips (Frustration clips dropped).

Usage: python3 summaries/goemo_summary.py [oss|gemma ...]   (default: whichever runs have all 111 rows)
For each model and set (90 clips WER<=30%, all 109): binary and type agreement, kappa with bootstrap 95% CI,
found / false alarms, per-label F1, paired sign counts vs the first prompt, and how often the two new decisions disagree.
Writes output/goemo_summary/<model>.json.
"""
import json, pathlib, random, sys
H = pathlib.Path.home(); O = pathlib.Path(__file__).resolve().parents[1] / "output"
RUNS = {"oss": (O / "goemo_oss/all111.json", O / "oss_emotion_test/all111.json"),
        "gemma": (O / "goemo_gemma/all111.json", O.parent / "results/gemma_rerun_all111.json")}
LABS = ["Curiosity", "Surprise", "Confusion", "Anxiety", "Enjoyment", "NULL", "Frustration"]
(O / "goemo_summary").mkdir(exist_ok=True)

def kappa(g, p):
    n = len(g); po = sum(a == b for a, b in zip(g, p)) / n
    pe = sum(g.count(l) / n * p.count(l) / n for l in set(g) | set(p))
    return (po - pe) / (1 - pe) if pe < 1 else 0.0

def ci(g, p, B=5000):
    random.seed(1); v = []
    for _ in range(B):
        ix = [random.randrange(len(g)) for _ in g]; v.append(kappa([g[i] for i in ix], [p[i] for i in ix]))
    v.sort(); return round(v[int(.025 * B)], 2), round(v[int(.975 * B)], 2)

def f1(g, p, l):
    tp = sum(a == b == l for a, b in zip(g, p)); fp = sum(a != l and b == l for a, b in zip(g, p)); fn = sum(a == l and b != l for a, b in zip(g, p))
    return round(2 * tp / (2 * tp + fp + fn), 2) if tp else 0.0

def block(g, p):
    gb = ["E" if x != "NULL" else "N" for x in g]
    return gb

for m in sys.argv[1:] or [k for k, (c, _) in RUNS.items() if c.exists() and len(json.load(open(c))["rows"]) == 111]:
    cur, base = RUNS[m]
    C = [r for r in json.load(open(cur))["rows"] if r["gold"] != "Frustration"]
    B = {r["id"]: r for r in json.load(open(base))["rows"]}
    out = {"inconsistent_binary_vs_type (all 109)": sum((r["binary"] == "EMOTION") != (r["type"] != "NULL") for r in C),
           "inconsistent_detail": {k: sum((r["binary"], r["type"] == "NULL") == k2 for r in C) for k, k2 in
                                    (("binary EMOTION, type NULL", ("EMOTION", True)), ("binary NULL, type an emotion", ("NULL", False)))}}
    for name, keep in (("90 clips WER<=30%", lambda r: r["set"] == "wer<=30"), ("all 109", lambda r: True)):
        rs = [r for r in C if keep(r)]; g = [r["gold"] for r in rs]
        gb = ["E" if x != "NULL" else "N" for x in g]
        conds = {"first prompt": ([B[r["id"]]["pred_type"] for r in rs], ["E" if B[r["id"]]["pred_type"] != "NULL" else "N" for r in rs]),
                 "GoEmotions: type task": ([r["type"] for r in rs], ["E" if r["type"] != "NULL" else "N" for r in rs]),
                 "GoEmotions: binary task": (None, ["E" if r["binary"] == "EMOTION" else "N" for r in rs])}
        s = {"n": len(rs)}
        for c, (p, pb) in conds.items():
            d = {"emotion_or_none": {"agree": sum(a == b for a, b in zip(gb, pb)), "kappa": round(kappa(gb, pb), 2), "ci95": ci(gb, pb),
                                     "found": f"{sum(a == b == 'E' for a, b in zip(gb, pb))}/{gb.count('E')}",
                                     "false_alarms": f"{sum(a == 'N' and b == 'E' for a, b in zip(gb, pb))}/{gb.count('N')}"}}
            if p:
                d["label"] = {"agree": sum(a == b for a, b in zip(g, p)), "kappa": round(kappa(g, p), 2), "ci95": ci(g, p),
                              "f1": {l: f1(g, p, l) for l in LABS[:6]}}
                d["label"]["macro_f1_6"] = round(sum(d["label"]["f1"].values()) / 6, 2)
            s[c] = d
        bp = conds["first prompt"][0]; np_ = conds["GoEmotions: type task"][0]
        s["paired label: new right & first wrong / new wrong & first right"] = (
            sum(a == n != b for a, n, b in zip(g, np_, bp)), sum(a == b != n for a, n, b in zip(g, np_, bp)))
        out[name] = s
    json.dump(out, open(O / f"goemo_summary/{m}.json", "w"), indent=1, ensure_ascii=False)
    print(f"\n##### {m}"); print(json.dumps(out, indent=1, ensure_ascii=False))
