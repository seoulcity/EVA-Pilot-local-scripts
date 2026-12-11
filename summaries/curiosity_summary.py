"""Curiosity-only test: compares the runs on the 90 scored clips (WER <= 30%, Frustration clip left out).
Reads saved answers only; runs no model.
  A  gpt-oss-120b, baseline 6-label prompt, answers collapsed to Curiosity / not   (output/oss_emotion_test, no new run)
  A2 the same, second run of the baseline                                           (output/oss_tfidf_r2, if present)
  B  gpt-oss-120b, Curiosity-only prompt                                            (output/curiosity_oss)
  C  Muse Glimmer (high reasoning), Curiosity-only prompt                           (output/curiosity_glimmer)
  C0 Muse Glimmer, same prompt with the examples as chat turns; the model then skips its reasoning (output/curiosity_glimmer_turns)
  D  Muse Glimmer (high reasoning), baseline 6-label prompt, collapsed              (output/glimmer_baseline, if present)
Writes output/curiosity_compare/summary.json and clips.csv (no student talk in either).
"""
import csv
import json
import math
import pathlib
import random
import statistics

OUT = pathlib.Path(__file__).resolve().parents[1] / "output"
YES, NO = "CURIOSITY", "NOT_CURIOSITY"
random.seed(1)


def load_binary(tag):
    p = OUT / tag / "results.json"
    if not p.exists():
        return None
    return {r["id"]: {"pred": r["pred"], "sec": r["sec"], "usage": r["usage"], "human": r["human"]}
            for r in json.load(open(p))["rows"] if r["scored"] and r["pred"] != "ERROR"}


def load_multi(tag):
    p = OUT / tag / "all111.json"
    if not p.exists():
        return None
    return {r["id"]: {"pred": YES if r["pred_type"] == "Curiosity" else NO, "sec": r["sec"], "usage": r["usage"],
                      "human": r["emotions"][0] if r["emotions"] else "NULL", "pred_type": r["pred_type"]}
            for r in json.load(open(p))["rows"] if r["set"] == "wer<=30" and "Frustration" not in r["emotions"] and r["pred_type"] != "ERROR"}


RUNS = {"A gpt-oss, 6-label prompt (baseline)": load_multi("oss_emotion_test"),
        "A2 gpt-oss, 6-label prompt (repeat)": load_multi("oss_tfidf_r2"),
        "B gpt-oss, Curiosity-only prompt": load_binary("curiosity_oss"),
        "C Glimmer high, Curiosity-only prompt": load_binary("curiosity_glimmer"),
        "C0 Glimmer, Curiosity-only prompt, answered without reasoning": load_binary("curiosity_glimmer_turns"),
        "D Glimmer high, 6-label prompt": load_multi("glimmer_baseline")}
RUNS = {k: v for k, v in RUNS.items() if v and len(v) >= 90}   # unfinished runs are left out
ids = sorted(set.intersection(*(set(v) for v in RUNS.values())))
human = {i: next(iter(RUNS.values()))[i]["human"] for i in ids}
gold = {i: YES if human[i] == "Curiosity" else NO for i in ids}


def kappa(g, p):
    n = len(g); po = sum(a == b for a, b in zip(g, p)) / n
    pe = sum((g.count(l) / n) * (p.count(l) / n) for l in (YES, NO))
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


def boot(fn, *cols, B=5000):
    n, vals = len(cols[0]), []
    for _ in range(B):
        idx = [random.randrange(n) for _ in range(n)]
        vals.append(fn(*[[c[i] for i in idx] for c in cols]))
    vals.sort()
    return [round(vals[int(.025 * B)], 2), round(vals[int(.975 * B)], 2)]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 2), round((c + h) / d, 2)]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


g = [gold[i] for i in ids]
summary = {"n_clips": len(ids), "human_curiosity": g.count(YES), "runs": {}, "pairs": {}}
for name, run in RUNS.items():
    p = [run[i]["pred"] for i in ids]
    tp = sum(a == YES == b for a, b in zip(g, p)); fp = sum(a == NO != b for a, b in zip(g, p))
    fn = sum(a == YES != b for a, b in zip(g, p)); tn = len(ids) - tp - fp - fn
    pr, rc = (tp / (tp + fp) if tp + fp else 0.0), tp / (tp + fn)
    secs = [run[i]["sec"] for i in ids]
    think = [run[i]["usage"].get("reasoning_tokens") for i in ids]
    summary["runs"][name] = {
        "agree": f"{tp + tn}/{len(ids)}", "agree_pct": round((tp + tn) / len(ids), 3), "agree_ci95": wilson(tp + tn, len(ids)),
        "kappa": round(kappa(g, p), 2), "kappa_ci95": boot(kappa, g, p),
        "found": f"{tp}/{tp + fn}", "false_alarms": f"{fp}/{fp + tn}", "model_said_curiosity": tp + fp,
        "precision": round(pr, 2), "recall": round(rc, 2), "f1": round(2 * pr * rc / (pr + rc), 2) if pr + rc else 0.0,
        "false_alarms_by_human_code": {h: sum(human[i] == h and run[i]["pred"] == YES for i in ids) for h in sorted(set(human.values())) if h != "Curiosity"},
        "sec_per_clip_median": statistics.median(secs), "sec_per_clip_mean": round(statistics.mean(secs)), "total_min": round(sum(secs) / 60),
        "output_tokens_median": statistics.median(run[i]["usage"].get("completion_tokens") or 0 for i in ids),
        "reasoning_tokens_median": statistics.median(think) if all(t is not None for t in think) else None,
        "cut_off_answers": sum(run[i]["usage"].get("finish") == "length" for i in ids)}
names = list(RUNS)
for x in range(len(names)):
    for y in range(x + 1, len(names)):
        a, b = [RUNS[names[x]][i]["pred"] for i in ids], [RUNS[names[y]][i]["pred"] for i in ids]
        only_a = sum(p == q != r for p, q, r in zip(a, g, b)); only_b = sum(r == q != p for p, q, r in zip(a, g, b))
        summary["pairs"][f"{names[x].split()[0]} vs {names[y].split()[0]}"] = {
            "same_answer": f"{sum(p == r for p, r in zip(a, b))}/{len(ids)}", "kappa_between_models": round(kappa(a, b), 2),
            "only_first_right": only_a, "only_second_right": only_b, "mcnemar_p": round(mcnemar(only_a, only_b), 3),
            "kappa_difference_second_minus_first_ci95": boot(lambda gg, aa, bb: kappa(gg, bb) - kappa(gg, aa), g, a, b)}

(OUT / "curiosity_compare").mkdir(exist_ok=True)
json.dump(summary, open(OUT / "curiosity_compare/summary.json", "w"), indent=1, ensure_ascii=False)
with open(OUT / "curiosity_compare/clips.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["clip_id", "human_code"] + [n.split()[0] + "_answer" for n in names] + [n.split()[0] + "_sec" for n in names])
    for i in ids:
        w.writerow([i, human[i]] + [RUNS[n][i]["pred"] for n in names] + [RUNS[n][i]["sec"] for n in names])

print(f"{len(ids)} clips, human Curiosity {g.count(YES)}\n")
print("| Run | Agree | Kappa (95% CI) | Found | False alarms | P / R / F1 | s per clip (median) | Total min |")
print("|---|---|---|---|---|---|---|---|")
for n, s in summary["runs"].items():
    print(f"| {n} | {s['agree']} ({s['agree_pct']:.0%}) | {s['kappa']:.2f} ({s['kappa_ci95'][0]:.2f}–{s['kappa_ci95'][1]:.2f}) | {s['found']} | {s['false_alarms']} |"
          f" {s['precision']:.2f} / {s['recall']:.2f} / {s['f1']:.2f} | {s['sec_per_clip_median']:.0f} | {s['total_min']} |")
print()
for n, s in summary["pairs"].items():
    print(n, s)
print()
for n, s in summary["runs"].items():
    print(n, "| false alarms by human code:", s["false_alarms_by_human_code"], "| cut off:", s["cut_off_answers"], "| think tokens median:", s["reasoning_tokens_median"])
