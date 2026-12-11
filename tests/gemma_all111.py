"""Reruns the local Gemma best condition on all 111 compared clips (91 with WER <= 30% and 20 with WER > 30%) in one go.
Same messages, schema and settings as gemma_test.py and the lab-computer run; answers go to a separate cache
(results/<TAG>_cache) so that nothing from an earlier run is reused. Usage: LOCAL_TAG=gemma_rerun python tests/gemma_all111.py"""
import pathlib, sys; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / d) for d in ("", "shared")]  # repository root and shared/
import datetime, json, os, time
from common import HERE, score
import v3_test as V
import type_test as T
from gemma_test import ask, MODEL

TAG = os.environ.get("LOCAL_TAG", "gemma_rerun")
base = {c["id"]: c for c in map(json.loads, open(HERE / "data/clips_trimmed.jsonl"))}
hi = {c["id"]: c for c in map(json.loads, open(HERE / "data/clips_trimmed_hi.jsonl"))}
NB, DEMO = V.neighbours(base), V.demo_answers(base)
cache = HERE / f"results/{TAG}_cache"; cache.mkdir(parents=True, exist_ok=True); rows = []
jobs = [("wer<=30", i) for i in base] + [("wer>30", i) for i in hi]
for k, (s, i) in enumerate(jobs, 1):
    C = base if i in base else {**base, i: hi[i]}; c = C[i]; f = cache / f"{i}.json"
    nb = NB[i] if i in base else V.neighbours(C)[i]
    if f.exists(): x, u, sec = json.load(open(f))
    else:
        m = [{"role": "system", "content": T.SYSTEM}]
        for j in nb:
            assert j != i and j in base
            d = json.loads(DEMO[j])
            m += [V.user(C[j]), {"role": "assistant", "content": json.dumps(
                {"reason": d["reason"], "label": C[j]["emotions"][0] if C[j]["emotions"] else "NULL"}, ensure_ascii=False)}]
        t0 = time.time()
        try: x, u = ask(m + [V.user(c)])
        except Exception as e: x, u = None, {"error": type(e).__name__}
        sec = round(time.time() - t0, 1)
        if x: json.dump([x, u, sec], open(f, "w"), ensure_ascii=False)
    t = x["label"] if x else "ERROR"
    rows.append(dict(set=s, id=i, wer=c["wer"], gold=c["label"], emotions=c["emotions"], examples=nb,
                     pred="ERROR" if not x else ("NULL" if t == "NULL" else "EMOTION"), pred_type=t,
                     reason=x["reason"] if x else "", rationale=x["rationale"] if x else [], usage=u, sec=sec))
    print(f"{k:3}/{len(jobs)} row {i:3} {sec:6.1f}s gold {c['emotions'] or 'NULL'} -> {t}", flush=True)
    json.dump({"run": f"{TAG}_all111", "model": MODEL, "rows": rows}, open(HERE / "results" / f"{TAG}_all111.json", "w"), indent=1, ensure_ascii=False)
lo = [r for r in rows if r["set"] == "wer<=30"]; h = [r for r in rows if r["set"] == "wer>30"]
print("WER<=30", score(lo).get("accuracy"), score(lo).get("confusion_gold_pred")); print("WER>30", score(h).get("accuracy"), score(h).get("confusion_gold_pred"))
print("finished", datetime.datetime.now())
