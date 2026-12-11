"""Emotion test with GoEmotions examples (goemo_pool.py) instead of our own clips, as two separate decisions per clip:

  binary  EMOTION or NULL. 18 examples, 1:1: the 9 most similar emotion comments + the 9 most similar neutral comments.
  type    one of Surprise, Curiosity, Confusion, Anxiety, Enjoyment, NULL. 18 examples, 3 most similar per label.

Instructions: the first-version prompt (type_test.SYSTEM: v3 context, definitions, output format), with Frustration and
Boredom left out of the label set, plus one note saying the examples are online comments, not classroom talk.
Similarity: EmbeddingGemma 2 cosine (classification prefix) between the clip and each comment.
Same 111 clips and temperature 0 as before; answers cached per clip and task, so a rerun continues.

  uv run --with openpyxl python3 tests/goemo_fewshot_test.py                                   # gpt-oss on :8083
  PORT=8092 MODEL=gemma-4-26B-A4B-it-UD-Q4_K_XL TAG=goemo_gemma MAX_TOKENS=700 uv run ... # Gemma on :8092
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.request

sys.dont_write_bytecode = True
REPO = pathlib.Path(__file__).resolve().parents[1]   # repository root: data/, output/, prompts/
sys.path[:0] = [str(REPO), str(REPO / "shared")]
import local_env  # noqa: E402,F401  (settings from .env)
import v3_test as V  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[1]
API = os.environ.get("URL") or (f"http://127.0.0.1:{os.environ['PORT']}/v1/chat/completions" if os.environ.get("PORT") else
                                os.environ.get("OSS_URL", "http://127.0.0.1:8083/v1/chat/completions"))
MODEL = os.environ.get("MODEL") or os.environ.get("OSS_MODEL", "gpt-oss-120b-MXFP4")
HEADERS = {"Content-Type": "application/json", **({"Authorization": "Bearer " + os.environ["API_KEY"]} if os.environ.get("API_KEY") else {})}
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "3000"))
OUT = HERE / "output" / os.environ.get("TAG", "goemo_oss")
MIN_FREE_GB = 8

EMOS = ["Surprise", "Curiosity", "Confusion", "Anxiety", "Enjoyment"]
TYPE_LABELS = EMOS + ["NULL"]
DEFS = "\n".join(f"- {k}: {V.EMO[k]}" for k in EMOS)
NOTE = ("\n\nThe worked examples before the transcript are short online comments, not classroom talk, each labeled by other "
        "annotators with one label. Use them only to see what each label looks like; the definitions and rules above decide.")
SYSTEM_TYPE = (V.CONTEXT + "\nThe epistemic emotions to code:\n" + DEFS +
               "\n\nChoose the one label that best describes the clip: the main epistemic emotion the students express, or NULL if they express none. "
               "Return:\n- rationale: one entry for each part of the talk that shows an epistemic emotion. Each entry has quote (the exact words, copied "
               "from the transcript), emotion (which emotion those words show) and why (one sentence linking the words to the definition). "
               "Leave the list empty if no part shows an emotion.\n- reason: one or two sentences on the overall decision; for NULL, say what the talk is instead.\n- label." + NOTE)
SYSTEM_BINARY = (V.CONTEXT + "\nThe epistemic emotions to code:\n" + DEFS +
                 "\n\nDecide whether the students express any of these epistemic emotions. Return:\n- reason: one or two sentences; "
                 "for NULL, say what the talk is instead.\n- label: EMOTION if they express at least one, otherwise NULL." + NOTE)
SCHEMA_TYPE = {"type": "object", "additionalProperties": False, "required": ["rationale", "reason", "label"],
               "properties": {"rationale": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["quote", "emotion", "why"],
                   "properties": {"quote": {"type": "string"}, "emotion": {"type": "string", "enum": EMOS}, "why": {"type": "string"}}}},
                   "reason": {"type": "string"}, "label": {"type": "string", "enum": TYPE_LABELS}}}
SCHEMA_BINARY = {"type": "object", "additionalProperties": False, "required": ["reason", "label"],
                 "properties": {"reason": {"type": "string"}, "label": {"type": "string", "enum": ["EMOTION", "NULL"]}}}

base = {c["id"]: c for c in map(json.loads, open(REPO / "data/clips_trimmed.jsonl"))}
hi = {c["id"]: c for c in map(json.loads, open(REPO / "data/clips_trimmed_hi.jsonl"))}
JOBS = [("wer<=30", i) for i in base] + [("wer>30", i) for i in hi]
CLIP_EMB = {int(k): v for k, v in json.load(open(HERE / "output/embedding_neighbors/emb_task_classification_query_.json")).items()}
POOL = json.load(open(HERE / "output/goemo_pool/pool.json"))


def examples(i):
    e = CLIP_EMB[i]
    sim = [sum(a * b for a, b in zip(e, p["emb"])) for p in POOL]
    by = lambda keep, n: sorted((k for k, p in enumerate(POOL) if keep(p)), key=lambda k: -sim[k])[:n]
    typ = [k for l in TYPE_LABELS for k in by(lambda p, l=l: p["label"] == l, 3)]
    binary = by(lambda p: p["label"] != "NULL", 9) + by(lambda p: p["label"] == "NULL", 9)
    asc = lambda ks: sorted(ks, key=lambda k: sim[k])   # most similar example last, as in v3_test
    return asc(typ), asc(binary)


def messages(system, ex, answer, clip):
    m = [{"role": "system", "content": system}]
    for k in ex:
        m += [{"role": "user", "content": "Example comment:\n" + POOL[k]["text"]},
              {"role": "assistant", "content": json.dumps({"label": answer(POOL[k]["label"])})}]
    return m + [{"role": "user", "content": "Transcript:\n" + clip["text"]}]


def available_gb():
    pages = 0
    if not shutil.which("vm_stat"):      # not macOS: no RAM check
        return 999.0
    for line in subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.splitlines():
        if line.startswith(("Pages free", "Pages inactive", "Pages speculative")):
            pages += int(line.split()[-1].rstrip("."))
    return pages * 4096 / 2**30


def ask(m, schema):
    body = {"model": MODEL, "messages": m, "temperature": 0, "max_tokens": MAX_TOKENS, "cache_prompt": True,
            "response_format": {"type": "json_schema", "json_schema": {"name": "code", "strict": True, "schema": schema}}}
    d = json.load(urllib.request.urlopen(urllib.request.Request(API, json.dumps(body).encode(), HEADERS), timeout=3600))
    c = d["choices"][0]
    return json.loads(c["message"]["content"]), {**d.get("usage", {}), "finish": c["finish_reason"], "reasoning": c["message"].get("reasoning_content")}


def run(task, i, m, schema):
    f = OUT / "cache" / f"{task}_{i}.json"
    if f.exists():
        return json.load(open(f)), True
    while available_gb() < MIN_FREE_GB:
        print(f"paused: only {available_gb():.0f} GB RAM available", flush=True); time.sleep(60)
    t0 = time.time()
    try:
        x, u = ask(m, schema)
    except Exception as e:
        return [None, {"error": f"{type(e).__name__}: {e}"}, round(time.time() - t0, 1)], False
    r = [x, u, round(time.time() - t0, 1)]
    json.dump(r, open(f, "w"), ensure_ascii=False)
    return r, False


def main():
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    shutil.which("caffeinate") and subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())])   # macOS: stay awake
    rows, start, batch_start, new = [], time.time(), time.time(), 0
    for k, (s, i) in enumerate(JOBS, 1):
        c = base.get(i) or hi[i]
        ex_t, ex_b = examples(i)
        (xb, ub, sb), cb = run("binary", i, messages(SYSTEM_BINARY, ex_b, lambda l: "NULL" if l == "NULL" else "EMOTION", c), SCHEMA_BINARY)
        (xt, ut, st), ct = run("type", i, messages(SYSTEM_TYPE, ex_t, lambda l: l, c), SCHEMA_TYPE)
        new += (not cb) + (not ct)
        gold = c["emotions"][0] if c["emotions"] else "NULL"
        rows.append(dict(set=s, id=i, wer=c["wer"], gold=gold, emotions=c["emotions"],
                         binary=xb["label"] if xb else "ERROR", binary_reason=xb["reason"] if xb else ub.get("error"),
                         type=xt["label"] if xt else "ERROR", type_reason=xt["reason"] if xt else ut.get("error"),
                         rationale=xt["rationale"] if xt else [], examples_binary=[POOL[q]["id"] for q in ex_b],
                         examples_type=[POOL[q]["id"] for q in ex_t], sec_binary=sb, sec_type=st))
        print(f"{time.strftime('%H:%M')} {k:3}/{len(JOBS)} row {i:3} gold {gold:9} | binary {rows[-1]['binary']:7} {sb:6.1f}s"
              f" | type {rows[-1]['type']:9} {st:6.1f}s | RAM free {available_gb():.0f} GB", flush=True)
        json.dump({"model": MODEL, "max_tokens": MAX_TOKENS, "rows": rows}, open(OUT / "all111.json", "w"), indent=1, ensure_ascii=False)
        if k % 10 == 0 or k == len(JOBS):
            now = time.time(); per = (now - start) / max(new, 1) * 2
            left = sum(not (OUT / "cache" / f"type_{j}.json").exists() for _, j in JOBS[k:])
            ev = [r for r in rows if r["set"] == "wer<=30" and r["gold"] != "Frustration"]
            bin_ok = sum((r["binary"] == "EMOTION") == (r["gold"] != "NULL") for r in ev)
            typ_ok = sum(r["type"] == r["gold"] for r in ev)
            print(f"BATCH {k}/{len(JOBS)} at {time.strftime('%H:%M')} | this batch {(now - batch_start) / 60:.1f} min | ~{per:.0f} s per clip"
                  f" | about {per * left / 60:.0f} min left (ends ~{time.strftime('%H:%M', time.localtime(now + per * left))})"
                  f" | WER<=30 no Frustration so far: emotion-or-none {bin_ok}/{len(ev)}, label {typ_ok}/{len(ev)}", flush=True)
            batch_start = now
    print("RUN_FINISHED", time.strftime("%Y-%m-%d %H:%M"))


if __name__ == "__main__":
    main()
