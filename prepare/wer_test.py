"""Best condition (single label, v3 prompt + 6 similar examples, human-coded span only) on the clips left out so far
because their Whisper word error rate is above 30%. Examples are drawn from the 91 clips with WER <= 30%.
Step 4 of the data preparation: writes data/clips_trimmed_hi.jsonl. No model is called without --run."""
import pathlib, sys; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / d) for d in ("", "shared")]  # repository root and shared/
import argparse, collections, concurrent.futures as cf, datetime, json, re
import openpyxl
from common import HERE, MODEL, SHEET, CODES_TAB, score
from private_names import EXTRA_MASK
import prepare_trimmed as P          # rewrites data/clips_trimmed.jsonl with identical content
import v3_test as V
import type_test as T

main = openpyxl.load_workbook(SHEET, data_only=True)[CODES_TAB]
s = lambda v: "" if v is None else str(v).strip()
hi = []
for c in json.load(open(HERE / "data/clips_ee.json")):
    if not (c["compared"] and c["wer"] is not None and c["wer"] > 0.30): continue
    codes = [x for x in (s(main[f"E{r}"].value) for r in c["rows"]) if x and x.upper() != "N/A"]
    t = "\n".join(x for x in (P.row_text(r) for r in c["rows"]) if x)
    for pat, rep in EXTRA_MASK: t = re.sub(pat, rep, t)
    hi.append({"id": c["row"], "setting": c["type"], "wer": round(c["wer"], 4), "emotions": codes,
               "label": "EMOTION" if codes else "NULL", "text": t, "words_trimmed": len(t.split())})
with open(HERE / "data/clips_trimmed_hi.jsonl", "w") as f:
    for c in hi: f.write(json.dumps(c, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", action="store_true"); a = ap.parse_args()
    base = {c["id"]: c for c in map(json.loads, open(HERE / "data/clips_trimmed.jsonl"))}
    print("clips", len(hi), collections.Counter(c["label"] for c in hi), "words", sorted(c["words_trimmed"] for c in hi))
    print("empty", [c["id"] for c in hi if not c["text"]], "names left", [c["id"] for c in hi if P.names.search(c["text"])])
    hi = [c for c in hi if c["text"]]
    msgs = []
    for c in hi:
        C = dict(base); C[c["id"]] = c
        nb, demo = V.neighbours(C)[c["id"]], V.demo_answers(C)
        m = [{"role": "system", "content": T.SYSTEM}]
        for j in nb:
            assert j in base
            d = json.loads(demo[j])
            m += [V.user(C[j]), {"role": "assistant", "content": json.dumps(
                {"reason": d["reason"], "label": C[j]["emotions"][0] if C[j]["emotions"] else "NULL"}, ensure_ascii=False)}]
        msgs.append(m + [V.user(c)])
    print(len(msgs), "calls, about", sum(len(x["content"]) for m in msgs for x in m) // 4, "input tokens")
    if a.run:
        with cf.ThreadPoolExecutor(6) as ex: res = list(ex.map(lambda m: V.call(m, T.SCHEMA), msgs))
        rows = []
        for c, (x, u) in zip(hi, res):
            t = x["label"] if x else "ERROR"
            rows.append(dict(set="wer>30", id=c["id"], wer=c["wer"], gold=c["label"], emotions=c["emotions"],
                             pred="ERROR" if not x else ("NULL" if t == "NULL" else "EMOTION"), pred_type=t,
                             reason=x["reason"] if x else "", rationale=x["rationale"] if x else [], usage=V.add({}, u) if x else u))
        rep = {"run": "v3_type_wer_above_30", "model": MODEL, "overall": score(rows), "rows": rows}
        json.dump(rep, open(HERE / "results" / f"trimmed_hi_v3_type_{datetime.datetime.now():%Y%m%d-%H%M%S}.json", "w"), indent=1, ensure_ascii=False)
        o = rep["overall"]; print("accuracy", o.get("accuracy"), "kappa", o.get("cohen_kappa"), o.get("confusion_gold_pred"), "errors", o.get("errors"))
