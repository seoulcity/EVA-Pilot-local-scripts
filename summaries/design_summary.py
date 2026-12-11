"""Design-choice comparison on the 90 scored clips (WER <= 30%, Frustration clip left out). Reads saved answers only.
Every run uses gpt-oss-120b unless its name says otherwise. Writes output/design_compare/summary.json and prints tables.
  python3 summaries/design_summary.py
"""
import json, math, pathlib, random, statistics
HERE = pathlib.Path(__file__).resolve().parents[1]
OUT = HERE / "output"
REPO = HERE
EMOS = ["Curiosity", "Confusion", "Surprise", "Anxiety", "Enjoyment"]
LABELS = EMOS + ["NULL"]

def load(path):
    p = pathlib.Path(path)
    if not p.exists():
        return None
    d = json.load(open(p)); rows = d["rows"] if isinstance(d, dict) else d
    rows = {r["id"]: r for r in rows if r.get("set", "wer<=30") == "wer<=30" and "Frustration" not in r["emotions"]}
    return rows if len(rows) == 90 and all(r["pred_type"] != "ERROR" for r in rows.values()) else None

def kappa(g, p):
    n = len(g); po = sum(a == b for a, b in zip(g, p)) / n
    pe = sum((g.count(l) / n) * (p.count(l) / n) for l in set(g) | set(p))
    return (po - pe) / (1 - pe) if pe < 1 else 0.0

def boot(fn, n, B=5000, seed=1):
    rng = random.Random(seed); v = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        v.append(fn(idx))
    v.sort(); return [round(v[int(.025 * B)], 2), round(v[int(.975 * B) - 1], 2)]

def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)

def gold(r): return r["emotions"][0] if r["emotions"] else "NULL"

def stats(rows, ids):
    g = [gold(rows[i]) for i in ids]; p = [rows[i]["pred_type"] for i in ids]
    gb = [x != "NULL" for x in g]; pb = [x != "NULL" for x in p]
    n = len(ids)
    return dict(label_same=sum(a == b for a, b in zip(g, p)), label_kappa=round(kappa(g, p), 2),
                label_kappa_ci=boot(lambda ix: kappa([g[k] for k in ix], [p[k] for k in ix]), n),
                eon_same=sum(a == b for a, b in zip(gb, pb)), eon_kappa=round(kappa(gb, pb), 2),
                eon_kappa_ci=boot(lambda ix: kappa([gb[k] for k in ix], [pb[k] for k in ix]), n),
                found=f"{sum(a and b for a, b in zip(gb, pb))}/{sum(gb)}", false_alarms=f"{sum((not a) and b for a, b in zip(gb, pb))}/{n - sum(gb)}",
                sec_median=round(statistics.median(rows[i]["sec"] for i in ids)),
                per_emotion={e: dict(kappa=round(kappa([x == e for x in g], [x == e for x in p]), 2),
                                     found=f"{sum(a == e == b for a, b in zip(g, p))}/{g.count(e)}",
                                     false_alarms=f"{sum(a != e == b for a, b in zip(g, p))}/{n - g.count(e)}") for e in EMOS})

def versus(base, other, ids):
    g = [gold(base[i]) for i in ids]; a = [base[i]["pred_type"] for i in ids]; b = [other[i]["pred_type"] for i in ids]
    ra = [x == y for x, y in zip(g, a)]; rb = [x == y for x, y in zip(g, b)]
    only_a = sum(x and not y for x, y in zip(ra, rb)); only_b = sum(y and not x for x, y in zip(ra, rb))
    n = len(ids)
    return dict(same_answer=f"{sum(x == y for x, y in zip(a, b))}/{n}", only_baseline_right=only_a, only_this_right=only_b,
                mcnemar_p=round(mcnemar(only_a, only_b), 3),
                label_kappa_diff_ci=boot(lambda ix: kappa([g[k] for k in ix], [b[k] for k in ix]) - kappa([g[k] for k in ix], [a[k] for k in ix]), n))

RUNS = [  # group, name, path
    ("baseline", "First prompt + 6 TF-IDF examples (baseline, Dec 1)", OUT / "oss_emotion_test/all111.json"),
    ("repeat", "Baseline, repeat 2", OUT / "oss_tfidf_r2/all111.json"),
    ("repeat", "Baseline, repeat 3", OUT / "oss_tfidf_r3/all111.json"),
    ("examples", "No examples", OUT / "abl_none/all111.json"),
    ("examples", "Same 11 examples for every clip", OUT / "abl_fixed/all111.json"),
    ("examples", "Random, one per label (seed 1)", OUT / "oss_random/all111.json"),
    ("examples", "Random, one per label (seed 2)", OUT / "oss_random_s2/all111.json"),
    ("examples", "Random, one per label (seed 3)", OUT / "oss_random_s3/all111.json"),
    ("examples", "Random, one per label (seed 4)", OUT / "oss_random_s4/all111.json"),
    ("instructions", "Whole coding manual, no examples", OUT / "abl_manual_none/all111.json"),
    ("instructions", "Whole coding manual + 6 TF-IDF examples", OUT / "abl_manual_tfidf/all111.json"),
    ("instructions", "Earlier instructions (v2) + 6 TF-IDF examples", OUT / "abl_v2/all111.json"),
    ("instructions", "Stricter instructions (v4) + 6 TF-IDF examples", OUT / "oss_v4/all111.json"),
    ("model", "Gemma 4 26B, baseline setup", REPO / "results/gemma_rerun_all111.json"),
]

def one_emotion(tag_fmt):
    """Yes/no runs made by curiosity_test.py: per-emotion kappa on the same 90 clips."""
    out = {}
    for e in EMOS:
        p = OUT / tag_fmt.format(e.lower()) / "results.json"
        if not p.exists(): continue
        rows = [r for r in json.load(open(p))["rows"] if r["scored"]]
        if len(rows) != 90 or any(r["pred"] == "ERROR" for r in rows): continue
        g = [r["gold"] == e.upper() for r in rows]; pr = [r["pred"] == e.upper() for r in rows]
        out[e] = dict(same=sum(a == b for a, b in zip(g, pr)), kappa=round(kappa(g, pr), 2),
                      kappa_ci=boot(lambda ix: kappa([g[k] for k in ix], [pr[k] for k in ix]), 90),
                      found=f"{sum(a and b for a, b in zip(g, pr))}/{sum(g)}", false_alarms=f"{sum((not a) and b for a, b in zip(g, pr))}/{90 - sum(g)}",
                      minutes_total=round(sum(r["sec"] for r in rows) / 60), ids={r["id"]: r["pred"] == e.upper() for r in rows})
    return out

def main():
    base = load(RUNS[0][2]); ids = sorted(base)
    res = {"clips": 90, "runs": {}, "one_emotion": {}}
    print("| Group | Run | Label same | Label kappa (95% CI) | Emotion/none same | E/N kappa (95% CI) | Found | False alarms | vs baseline: only base / only this right, McNemar p | kappa diff CI | s/clip |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for grp, name, path in RUNS:
        rows = load(path)
        if rows is None: continue
        s = stats(rows, ids); v = versus(base, rows, ids) if grp != "baseline" else None
        res["runs"][name] = {"group": grp, **s, "vs_baseline": v}
        print(f"| {grp} | {name} | {s['label_same']}/90 | {s['label_kappa']} ({s['label_kappa_ci'][0]}–{s['label_kappa_ci'][1]}) | {s['eon_same']}/90 |"
              f" {s['eon_kappa']} ({s['eon_kappa_ci'][0]}–{s['eon_kappa_ci'][1]}) | {s['found']} | {s['false_alarms']} |"
              + (f" {v['only_baseline_right']} / {v['only_this_right']}, p = {v['mcnemar_p']} | {v['label_kappa_diff_ci'][0]} to {v['label_kappa_diff_ci'][1]} |" if v else " – | – |")
              + f" {s['sec_median']} |")
    # one emotion at a time
    bg = {e: [gold(base[i]) == e for i in ids] for e in EMOS}; bp = {e: [base[i]["pred_type"] == e for i in ids] for e in EMOS}
    sets = {"gpt-oss, yes/no per emotion, six definitions": "one_{}_alldefs_oss", "Glimmer high, yes/no per emotion, six definitions": "one_{}_alldefs_glimmer",
            "gpt-oss, yes/no, target definition only": "{}_oss", "Glimmer high, yes/no, target definition only": "{}_glimmer",
            "Glimmer no reasoning, yes/no, target definition only": "{}_glimmer_turns"}
    print("\n| Emotion (coded) | Baseline: one of six labels | " + " | ".join(sets) + " |"); print("|---|---|" + "---|" * len(sets))
    one = {k: one_emotion(v) for k, v in sets.items()}
    for e in EMOS:
        bk = kappa(bg[e], bp[e]); bci = boot(lambda ix: kappa([bg[e][k] for k in ix], [bp[e][k] for k in ix]), 90)
        line = f"| {e} ({sum(bg[e])}) | {bk:.2f} ({bci[0]}–{bci[1]}); found {sum(a and b for a, b in zip(bg[e], bp[e]))}/{sum(bg[e])}, false {sum((not a) and b for a, b in zip(bg[e], bp[e]))}/{90 - sum(bg[e])} |"
        res["one_emotion"].setdefault(e, {})["baseline"] = dict(kappa=round(bk, 2), kappa_ci=bci)
        for k in sets:
            o = one[k].get(e)
            if not o: line += " – |"; continue
            pr = [o["ids"][i] for i in ids]
            ra = [a == b for a, b in zip(bg[e], bp[e])]; rb = [a == b for a, b in zip(bg[e], pr)]
            b_, c_ = sum(x and not y for x, y in zip(ra, rb)), sum(y and not x for x, y in zip(ra, rb))
            o2 = {kk: vv for kk, vv in o.items() if kk != "ids"}; o2["vs_baseline"] = dict(only_baseline_right=b_, only_this_right=c_, mcnemar_p=round(mcnemar(b_, c_), 3))
            res["one_emotion"][e][k] = o2
            line += f" {o['kappa']:.2f} ({o['kappa_ci'][0]}–{o['kappa_ci'][1]}); found {o['found']}, false {o['false_alarms']}; p = {o2['vs_baseline']['mcnemar_p']} |"
        print(line)
    (OUT / "design_compare").mkdir(exist_ok=True)
    json.dump(res, open(OUT / "design_compare/summary.json", "w"), indent=1, ensure_ascii=False)

if __name__ == "__main__":
    main()
