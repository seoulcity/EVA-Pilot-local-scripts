"""Condition 13: classify the emotion directly (six emotions, boredom left out, or NULL) with the v3 prompt + similar examples.
Nothing runs without --run."""
import pathlib, sys; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / d) for d in ("", "shared")]  # repository root and shared/
import argparse, collections, concurrent.futures as cf, datetime, json, os
from common import HERE, MODEL, clips, splits, score
import v3_test as V

LABELS = [e for e in V.NAMES if e != "Boredom"] + ["NULL"]
SYSTEM = (V.CONTEXT + "\nThe epistemic emotions to code:\n" + "\n".join(f"- {k}: {v}" for k, v in V.EMO.items() if k != "Boredom") +
          "\n\nChoose the one label that best describes the clip: the main epistemic emotion the students express, or NULL if they express none. "
          "Return:\n- rationale: one entry for each part of the talk that shows an epistemic emotion. Each entry has quote (the exact words, copied "
          "from the transcript), emotion (which emotion those words show) and why (one sentence linking the words to the definition). "
          "Leave the list empty if no part shows an emotion.\n- reason: one or two sentences on the overall decision; for NULL, say what the talk is instead.\n- label.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["rationale", "reason", "label"],
          "properties": {"rationale": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["quote", "emotion", "why"],
              "properties": {"quote": {"type": "string"}, "emotion": {"type": "string", "enum": LABELS[:-1]}, "why": {"type": "string"}}}},
              "reason": {"type": "string"}, "label": {"type": "string", "enum": LABELS}}}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", action="store_true"); a = ap.parse_args()
    C, S = clips(), splits(); jobs = [(s, i) for s, ids in S["sets"].items() for i in ids]
    NB, DEMO = V.neighbours(C), V.demo_answers(C)
    def demo(j):
        d = json.loads(DEMO[j]); return json.dumps({"reason": d["reason"], "label": C[j]["emotions"][0] if C[j]["emotions"] else "NULL"}, ensure_ascii=False)
    msgs = []
    for _, i in jobs:
        m = [{"role": "system", "content": SYSTEM}]
        for j in NB[i]: assert j != i; m += [V.user(C[j]), {"role": "assistant", "content": demo(j)}]
        msgs.append(m + [V.user(C[i])])
    print("v3_type", len(msgs), "calls, about", sum(len(x["content"]) for m in msgs for x in m) // 4, "input tokens")
    if a.run:
        with cf.ThreadPoolExecutor(6) as ex: res = list(ex.map(lambda m: V.call(m, SCHEMA), msgs))
        rows = []
        for (s, i), (x, u) in zip(jobs, res):
            t = x["label"] if x else "ERROR"
            rows.append(dict(set=s, id=i, gold=C[i]["label"], emotions=C[i]["emotions"], pred="ERROR" if not x else ("NULL" if t == "NULL" else "EMOTION"),
                             pred_type=t, reason=x["reason"] if x else "", rationale=x["rationale"] if x else [], evidence=" | ".join(f'{q["emotion"]}: {q["quote"]}' for q in x["rationale"]) if x else "", usage=V.add({}, u) if x else u))
        gold_t = lambda r: r["emotions"][0] if r["emotions"] else "NULL"
        hit = lambda r: r["pred_type"] == gold_t(r) or r["pred_type"] in r["emotions"]
        n = len(rows); po = sum(hit(r) for r in rows) / n
        pe = sum((sum(gold_t(r) == l for r in rows) / n) * (sum(r["pred_type"] == l for r in rows) / n) for l in LABELS)
        cm = collections.Counter((gold_t(r), r["pred_type"]) for r in rows)
        rep = {"run": "v3_type", "model": MODEL, "overall": score(rows), "type_accuracy": po, "type_kappa": (po - pe) / (1 - pe),
               "confusion_gold_pred": {f"{g}>{p}": v for (g, p), v in cm.items()}, "rows": rows}
        json.dump(rep, open(HERE / "results" / f"{os.environ.get('EE_TAG', '')}v3_type_{datetime.datetime.now():%Y%m%d-%H%M%S}.json", "w"), indent=1, ensure_ascii=False)
        o = rep["overall"]; print(" binary accuracy", o["accuracy"], "kappa", round(o["cohen_kappa"], 3), o["confusion_gold_pred"])
        print(" type accuracy", po, "kappa", round(rep["type_kappa"], 3))
        print("gold\\pred".ljust(12) + "".join(l[:6].rjust(7) for l in LABELS))
        for g in LABELS: print(g.ljust(12) + "".join(str(cm[g, p]).rjust(7) for p in LABELS))
        emo = [r for r in rows if r["gold"] == "EMOTION" and r["pred"] == "EMOTION"]; print(" type right among detected emotions", sum(hit(r) for r in emo), len(emo))
