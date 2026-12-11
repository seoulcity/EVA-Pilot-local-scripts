"""Emotion test on all 111 clips with the local gpt-oss-120b (llama-server on 127.0.0.1:8083).
Same clips, messages, schema and temperature as gemma_all111.py.
Answers are cached per clip, so running it again continues where it stopped. Nothing leaves this computer.

  uv run --with openpyxl python3 tests/oss_emotion_test.py          # run (or resume)
  uv run --with openpyxl python3 tests/oss_emotion_test.py --sizes  # only show prompt sizes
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
from common import score, emotions  # noqa: E402
import type_test as T  # noqa: E402
import v3_test as V  # noqa: E402

# Settings by environment variable, so the same script runs other models and prompts:
#   EE_PROMPT=v4                     v3 system message + prompt_v4_addendum.txt, and a "check" object in the answer
#   PORT=8092 MODEL=... TAG=...    another local server; TAG names the output folder output/<TAG>
#   EE_EXAMPLES=random [EE_SEED=1]   examples chosen at random instead of by TF-IDF similarity:
#                                    one clip for each label (five emotions and NULL), with the same exclusions
# Conditions added 2026-12-11 to show what each design choice of the baseline changes (same clips, answer format, settings):
#   EE_EXAMPLES=none                 no examples: instructions, then the clip
#   EE_EXAMPLES=fixed                the same 11 coded clips for every clip (data/splits.json "fewshot": 6 emotion, 5 no emotion;
#                                    a clip that is one of the 11 gets the other 10)
#   EE_PROMPT=v2                     the earlier instructions (prompt_v2_context.txt, prompt_v2_emotions.json): no decision rules
#   EE_PROMPT=manual                 the team's whole coding manual (data/manual_masked.txt, names masked) in place of the
#                                    rewritten instructions; needs a server context of about 20,000 tokens (see run_ablation.sh)
#   EE_PROMPT=summary                a summary of the coding manual written for this test (prompt_manual_summary.txt, 776 words):
#                                    the manual's definitions and observation notes, without its clip examples
#   EE_SET=low                       only the 91 clips with WER <= 30% (the main test); default is all 111
PROMPT = os.environ.get("EE_PROMPT", "v3")
# Endpoint: URL (whole address), or PORT (a server on this computer), or OSS_URL from .env. Any OpenAI-compatible chat-completions server.
API = os.environ.get("URL") or (f"http://127.0.0.1:{os.environ['PORT']}/v1/chat/completions" if os.environ.get("PORT") else
                                os.environ.get("OSS_URL", "http://127.0.0.1:8083/v1/chat/completions"))
MODEL = os.environ.get("MODEL") or os.environ.get("OSS_MODEL", "gpt-oss-120b-MXFP4")
HEADERS = {"Content-Type": "application/json", **({"Authorization": "Bearer " + os.environ["API_KEY"]} if os.environ.get("API_KEY") else {})}
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "3000"))   # Gemma used 700; gpt-oss reasons before it answers
MIN_FREE_GB = 8     # pause while less RAM than this is available
HERE = pathlib.Path(__file__).resolve().parents[1]
OUT = HERE / "output" / os.environ.get("TAG", "oss_emotion_test")
CACHE = OUT / "cache"

base = {c["id"]: c for c in map(json.loads, open(REPO / "data/clips_trimmed.jsonl"))}
hi = {c["id"]: c for c in map(json.loads, open(REPO / "data/clips_trimmed_hi.jsonl"))}
NB, DEMO = V.neighbours(base), V.demo_answers(base)
EXAMPLES = os.environ.get("EE_EXAMPLES", "tfidf")
SEED = os.environ.get("EE_SEED", "1")
RANDOM_LABELS = ["Curiosity", "Surprise", "Confusion", "Anxiety", "Enjoyment", "NULL"]


def random_examples(i, C):
    """One clip per label, drawn at random (seeded by EE_SEED and the clip id) from the coded clips.
    Same exclusions as the TF-IDF selection: never the clip itself, nor a clip sharing more than 10%
    of its six-word sequences with it. Order of the six examples is shuffled with the same seed."""
    import random
    rng = random.Random(f"{SEED}-{i}")
    g = V.grams(C[i]["text"])
    ok = [j for j in base if j != i and not (g and V.grams(base[j]["text"]) and
          len(g & V.grams(base[j]["text"])) / min(len(g), len(V.grams(base[j]["text"]))) > 0.1)]
    lab = lambda j: base[j]["emotions"][0] if base[j]["emotions"] else "NULL"
    pick = [rng.choice(sorted(j for j in ok if lab(j) == L)) for L in RANDOM_LABELS]
    rng.shuffle(pick)
    return pick
FIXED = json.load(open(REPO / "data/splits.json"))["fewshot"]
assert EXAMPLES in ("tfidf", "random", "none", "fixed") and all(j in base for j in FIXED)
JOBS = [("wer<=30", i) for i in base] + ([] if os.environ.get("EE_SET") == "low" else [("wer>30", i) for i in hi])

SYSTEM, SCHEMA = T.SYSTEM, T.SCHEMA
if PROMPT == "v4":
    SYSTEM = T.SYSTEM + "\n\n" + (HERE / "prompts/prompt_v4_addendum.txt").read_text().strip()
    check = {"type": "object", "additionalProperties": False, "required": ["feeling_marker", "epistemic_object", "routine_talk"],
             "properties": {k: {"type": "boolean"} for k in ("feeling_marker", "epistemic_object", "routine_talk")}}
    SCHEMA = {**T.SCHEMA, "required": ["rationale", "check", "reason", "label"],
              "properties": {"rationale": T.SCHEMA["properties"]["rationale"], "check": check,
                             "reason": T.SCHEMA["properties"]["reason"], "label": T.SCHEMA["properties"]["label"]}}
TASK = T.SYSTEM[T.SYSTEM.index("\n\nChoose the one label"):]     # the task and answer format, the same in every prompt
if PROMPT == "v2":
    emo = emotions("v2")
    SYSTEM = ((REPO / "prompts/prompt_v2_context.txt").read_text() + "\nThe epistemic emotions to code:\n" +
              "\n".join(f"- {k}: {v}" for k, v in emo.items() if k != "Boredom") + TASK)
if PROMPT == "manual":
    SYSTEM = ("You code short clips of high school students for the project described in the coding manual below. Use the manual to decide.\n"
              "The input is an automatic speech-to-text transcript. It has no speaker names, may contain recognition errors, and you cannot "
              "see or hear the students, so judge from the words (the manual's coders also used video). Bracketed words such as [Student] "
              "or [Street] are anonymized names. Boredom is not coded in this test." + TASK +
              "\n\n=== CODING MANUAL ===\n" + (REPO / "data/manual_masked.txt").read_text())
if PROMPT == "summary":
    head, body = (HERE / "prompts/prompt_manual_summary.txt").read_text().strip().split("\n\n=== SUMMARY OF THE CODING MANUAL ===\n")
    SYSTEM = head + TASK + "\n\n=== SUMMARY OF THE CODING MANUAL ===\n" + body
assert PROMPT in ("v3", "v4", "v2", "manual", "summary")



def build(i):
    C = base if i in base else {**base, i: hi[i]}
    if EXAMPLES == "random":
        nb = random_examples(i, C)
    elif EXAMPLES == "none":
        nb = []
    elif EXAMPLES == "fixed":
        nb = [j for j in FIXED if j != i]
    else:
        nb = NB[i] if i in base else V.neighbours(C)[i]
    m = [{"role": "system", "content": SYSTEM}]
    for j in nb:
        assert j != i and j in base
        d = json.loads(DEMO[j])
        m += [V.user(C[j]), {"role": "assistant", "content": json.dumps(
            {"reason": d["reason"], "label": C[j]["emotions"][0] if C[j]["emotions"] else "NULL"}, ensure_ascii=False)}]
    return C[i], nb, m + [V.user(C[i])]


def available_gb():
    pages = 0
    if not shutil.which("vm_stat"):      # not macOS: no RAM check
        return 999.0
    for line in subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.splitlines():
        if line.startswith(("Pages free", "Pages inactive", "Pages speculative")):
            pages += int(line.split()[-1].rstrip("."))
    return pages * 4096 / 2**30


def ask(messages):
    body = {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": MAX_TOKENS, "cache_prompt": True,
            "response_format": {"type": "json_schema", "json_schema": {"name": "code", "strict": True, "schema": SCHEMA}}}
    req = urllib.request.Request(API, json.dumps(body).encode(), HEADERS)
    d = json.load(urllib.request.urlopen(req, timeout=3600))
    choice = d["choices"][0]
    x = json.loads(choice["message"]["content"])
    return x, {**d.get("usage", {}), "finish": choice["finish_reason"],
               "reasoning": choice["message"].get("reasoning_content")}


def gold_type(r):
    return r["emotions"][0] if r["emotions"] else "NULL"


def summary(rows):
    for name, rs in (("WER<=30", [r for r in rows if r["set"] == "wer<=30"]),
                     ("WER>30", [r for r in rows if r["set"] == "wer>30"]), ("all", rows)):
        ok = [r for r in rs if r["pred"] != "ERROR"]
        if not ok:
            continue
        n = len(ok)
        hit = sum(r["pred_type"] == gold_type(r) or r["pred_type"] in r["emotions"] for r in ok)
        po = hit / n
        pe = sum((sum(gold_type(r) == lab for r in ok) / n) * (sum(r["pred_type"] == lab for r in ok) / n) for lab in T.LABELS)
        s = score(rs)
        print(f"{name:8} n={n} errors={len(rs) - n} | same label {hit}/{n} ({po:.0%}, kappa {(po - pe) / (1 - pe):.2f})"
              f" | emotion-or-none {s['accuracy']:.0%} (kappa {s['cohen_kappa']:.2f}) {s['confusion_gold_pred']}")


def main():
    if "--sizes" in sys.argv:
        sizes = sorted((sum(len(x["content"]) for x in build(i)[2]), i) for _, i in JOBS)
        print(len(JOBS), "clips; prompt characters min/median/max:", sizes[0][0], sizes[len(sizes) // 2][0], sizes[-1])
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    shutil.which("caffeinate") and subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())])   # macOS: stay awake
    rows = []
    start = batch_start = time.time()
    new = 0   # clips actually run now (cached ones do not count towards timing)
    for k, (s, i) in enumerate(JOBS, 1):
        c, nb, messages = build(i)
        f = CACHE / f"{i}.json"
        cached = f.exists()
        if cached:
            x, u, sec = json.load(open(f))
        else:
            while available_gb() < MIN_FREE_GB:
                print(f"paused: only {available_gb():.0f} GB RAM available", flush=True)
                time.sleep(60)
            t0 = time.time()
            try:
                x, u = ask(messages)
            except Exception as e:
                x, u = None, {"error": f"{type(e).__name__}: {e}"}
            sec = round(time.time() - t0, 1)
            if x:
                json.dump([x, u, sec], open(f, "w"), ensure_ascii=False)
        t = x["label"] if x else "ERROR"
        rows.append(dict(set=s, id=i, wer=c["wer"], gold=c["label"], emotions=c["emotions"], examples=nb,
                         pred="ERROR" if not x else ("NULL" if t == "NULL" else "EMOTION"), pred_type=t,
                         reason=x["reason"] if x else "", rationale=x["rationale"] if x else [],
                         check=x.get("check") if x else None, usage=u, sec=sec))
        print(f"{time.strftime('%H:%M')} {k:3}/{len(JOBS)} row {i:3} {sec:6.1f}s gold {c['emotions'] or 'NULL'} -> {t}"
              f" | RAM free {available_gb():.0f} GB" + ("" if x else f" | {u['error']}"), flush=True)
        json.dump({"run": OUT.name, "model": MODEL, "prompt": PROMPT, "examples": EXAMPLES, "seed": SEED,
                   "max_tokens": MAX_TOKENS, "rows": rows},
                  open(OUT / "all111.json", "w"), indent=1, ensure_ascii=False)
        new += not cached
        if k % 10 == 0 or k == len(JOBS):
            now = time.time()
            per = (now - start) / new if new else 0
            left = sum(not (CACHE / f"{j}.json").exists() for _, j in JOBS[k:])
            print(f"BATCH {k}/{len(JOBS)} at {time.strftime('%H:%M')} | this batch {(now - batch_start) / 60:.1f} min"
                  f" | average {per:.0f} s per clip | about {per * left / 60:.0f} min left"
                  f" (ends ~{time.strftime('%H:%M', time.localtime(now + per * left))})", flush=True)
            summary(rows)
            batch_start = now
    summary(rows)
    print("RUN_FINISHED", time.strftime("%Y-%m-%d %H:%M"))


if __name__ == "__main__":
    main()
