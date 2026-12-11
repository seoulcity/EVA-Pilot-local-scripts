"""Best condition (single label, v3 prompt + 6 similar examples, human-coded span only, span rationale) with a local
Gemma 4 26B-A4B (llama.cpp llama-server on 127.0.0.1:8092, chat-completions API, JSON-schema constrained).
Same messages and schema as type_test.py. Nothing leaves this computer. Answers are cached per clip."""
import pathlib, sys; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / d) for d in ("", "shared")]  # repository root and shared/
import datetime, json, sys, time, urllib.request
from common import HERE, HEADERS, splits, score
import v3_test as V
import type_test as T

import os
API = os.environ.get("GEMMA_URL", "http://127.0.0.1:8092/v1/chat/completions")
# another local model: LOCAL_MODEL=Qwen3.8-27B-UD-Q4_K_XL LOCAL_TAG=qwen python tests/gemma_test.py (separate cache and result names)
MODEL = os.environ.get("LOCAL_MODEL") or os.environ.get("GEMMA_MODEL", "gemma-4-26B-A4B-it-UD-Q4_K_XL"); TAG = os.environ.get("LOCAL_TAG", "gemma")

def ask(messages):
    body = {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": 700, "cache_prompt": True,
            "response_format": {"type": "json_schema", "json_schema": {"name": "code", "strict": True, "schema": T.SCHEMA}}}
    d = json.load(urllib.request.urlopen(urllib.request.Request(API, data=json.dumps(body).encode(), headers=HEADERS), timeout=3600))
    return json.loads(d["choices"][0]["message"]["content"]), d.get("usage", {})

if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    base = {c["id"]: c for c in map(json.loads, open(HERE / "data/clips_trimmed.jsonl"))}
    hi = {c["id"]: c for c in map(json.loads, open(HERE / "data/clips_trimmed_hi.jsonl"))}
    jobs = [(s, i) for s, ids in splits()["sets"].items() for i in ids] + [("wer>30", i) for i in hi]
    if limit: jobs = jobs[:limit]
    NB, DEMO = V.neighbours(base), V.demo_answers(base)
    cache = HERE / f"results/{TAG}_cache"; cache.mkdir(parents=True, exist_ok=True); rows = []
    for k, (s, i) in enumerate(jobs, 1):
        C = base if i in base else {**base, i: hi[i]}; c = C[i]; f = cache / f"{i}.json"
        if f.exists(): x, u, sec = json.load(open(f))
        else:
            m = [{"role": "system", "content": T.SYSTEM}]
            for j in (NB[i] if i in base else V.neighbours(C)[i]):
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
        rows.append(dict(set=s, id=i, wer=c["wer"], gold=c["label"], emotions=c["emotions"], pred="ERROR" if not x else ("NULL" if t == "NULL" else "EMOTION"),
                         pred_type=t, reason=x["reason"] if x else "", rationale=x["rationale"] if x else [], usage=u, sec=sec))
        print(f"{k:3}/{len(jobs)} row {i:3} {sec:6.1f}s gold {c['emotions'] or 'NULL'} -> {t}", flush=True)
    lo = [r for r in rows if r["set"] != "wer>30"]; h = [r for r in rows if r["set"] == "wer>30"]
    rep = {"run": f"{TAG}_v3_type", "model": MODEL, "overall_wer_le_30": score(lo), "overall_wer_gt_30": score(h) if h else None, "rows": rows}
    json.dump(rep, open(HERE / "results" / f"{TAG}_trimmed_v3_type_{datetime.datetime.now():%Y%m%d-%H%M%S}.json", "w"), indent=1, ensure_ascii=False)
    for name, o in (("WER<=30", rep["overall_wer_le_30"]), ("WER>30", rep["overall_wer_gt_30"])):
        if o: print(name, "accuracy", o.get("accuracy"), "kappa", o.get("cohen_kappa"), o.get("confusion_gold_pred"), "errors", o.get("errors"))
