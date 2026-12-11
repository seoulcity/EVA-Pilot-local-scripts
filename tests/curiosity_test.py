"""One-emotion test: does the clip show epistemic CURIOSITY or not? (added 2026-12-10)
Same 91 clips (WER <= 30%), v3 context, TF-IDF examples and temperature 0 as the baseline (oss_emotion_test.py),
but the model looks for one emotion only and answers CURIOSITY or NOT_CURIOSITY.
Examples per clip: the 3 most similar Curiosity clips and the 3 most similar other clips (another emotion or none),
never the clip itself nor a clip sharing more than 10% of its six-word sequences with it. Most similar example last.
Answers are cached per clip, so running it again continues where it stopped. Nothing leaves lab-owned computers:
gpt-oss runs on this iMac; Muse Glimmer runs on Joseph's MacBook Pro, reached through the SSH tunnel on localhost:1235.

  TAG=curiosity_oss     uv run --with openpyxl python3 -u tests/curiosity_test.py
  TAG=curiosity_glimmer URL=http://127.0.0.1:1235/v1/chat/completions MODEL=meta/muse-glimmer \
      REASONING=high MAX_TOKENS=12000 FLAT=1 uv run --with openpyxl python3 -u tests/curiosity_test.py
  TARGET=Confusion DEFS=all ...   one emotion at a time, with the six definitions of the baseline prompt in the instructions
      (added 2026-12-10; output/one_<emotion>_alldefs_oss/). Default: TARGET=Curiosity DEFS=one (only the target's definition).
  add LIMIT=5 for a trial on the first clips; --sizes only shows prompt sizes.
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

TARGET = os.environ.get("TARGET", "Curiosity")     # the one emotion to look for: Curiosity | Surprise | Confusion | Anxiety | Enjoyment
DEFS = os.environ.get("DEFS", "one")               # one: only the target's definition | all: the six definitions of the baseline prompt
SIX = ["Surprise", "Curiosity", "Confusion", "Anxiety", "Enjoyment", "Frustration"]   # same list and order as the baseline prompt
assert TARGET in SIX and DEFS in ("one", "all")
YES, NO = TARGET.upper(), "NOT_" + TARGET.upper()
URL = os.environ.get("URL") or os.environ.get("OSS_URL", "http://127.0.0.1:8083/v1/chat/completions")
MODEL = os.environ.get("MODEL") or os.environ.get("OSS_MODEL", "gptoss")
HEADERS = {"Content-Type": "application/json", **({"Authorization": "Bearer " + os.environ["API_KEY"]} if os.environ.get("API_KEY") else {})}
REASONING = os.environ.get("REASONING", "")          # Muse Glimmer: low | medium | high | xhigh (set in the system prompt)
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "3000"))
LIMIT = int(os.environ.get("LIMIT", "0"))
FLAT = os.environ.get("FLAT", "") == "1"   # examples written into one user message instead of earlier chat turns (see build)
HERE = pathlib.Path(__file__).resolve().parents[1]
OUT = HERE / "output" / os.environ.get("TAG", "curiosity_oss" if (TARGET, DEFS) == ("Curiosity", "one") else f"one_{TARGET.lower()}_{DEFS}defs_oss")
CACHE = OUT / "cache"

base = {c["id"]: c for c in map(json.loads, open(REPO / "data/clips_trimmed.jsonl"))}
gold = lambda c: YES if TARGET in c["emotions"] else NO
# V.neighbours picks 3 "EMOTION" and 3 "NULL" clips; relabel so that it picks 3 Curiosity and 3 other clips.
NB = V.neighbours({i: {**c, "label": "EMOTION" if gold(c) == YES else "NULL"} for i, c in base.items()})
DEMO = V.demo_answers(base)

OTHERS = ", ".join(e.lower() for e in SIX if e != TARGET)
if DEFS == "all":   # same definitions block as the baseline prompt, then the one-emotion question
    HEAD = ("\nThe epistemic emotions to code:\n" + "\n".join(f"- {e}: {V.EMO[e]}" for e in SIX) +
            f"\n\nIn this pass, look for one emotion only: epistemic {TARGET.lower()}. The other definitions are given so that you can "
            f"tell {TARGET.lower()} apart from them.\n\n")
else:
    HEAD = f"\nIn this pass, look for one emotion only: epistemic {TARGET.lower()}.\n- {TARGET}: {V.EMO[TARGET]}\n\n"
SYSTEM = (V.CONTEXT + HEAD +
          f"Decide whether the students express epistemic {TARGET.lower()} in this clip. Answer {YES} if they do. Answer {NO} if they "
          f"express no epistemic emotion, or only a different one ({OTHERS}). "
          f"Return:\n- rationale: one entry for each part of the talk that shows epistemic {TARGET.lower()}. Each entry has quote (the exact "
          "words, copied from the transcript) and why (one sentence linking the words to the definition). Leave the list empty if no part "
          f"shows it.\n- reason: one or two sentences on the overall decision; for {NO}, say what the talk is instead.\n- label.")
if REASONING:
    SYSTEM = f"Reasoning strength: {REASONING}.\n\n" + SYSTEM
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["rationale", "reason", "label"],
          "properties": {"rationale": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["quote", "why"],
                                                                  "properties": {"quote": {"type": "string"}, "why": {"type": "string"}}}},
                         "reason": {"type": "string"}, "label": {"type": "string", "enum": [YES, NO]}}}


def demo(j):
    c, r = base[j], json.loads(DEMO[j])["reason"]
    if c["emotions"] and gold(c) == NO:
        r += f" The coders coded this clip as {c['emotions'][0].lower()}, not {TARGET.lower()}."
    return json.dumps({"reason": r, "label": gold(c)}, ensure_ascii=False)


def build(i):
    m = [{"role": "system", "content": SYSTEM}]
    for j in NB[i]:
        assert j != i
        m += [V.user(base[j]), {"role": "assistant", "content": demo(j)}]
    m += [V.user(base[i])]
    if FLAT:
        # Muse Glimmer skips its reasoning step when the examples come as earlier assistant turns that hold only an answer
        # (trial of 2026-12-10: no reasoning on 4 of 5 clips). Same texts and answers, folded into one user message.
        txt = "# Examples coded by the research team\n"
        for n, k in enumerate(range(1, len(m) - 1, 2), 1):
            txt += f"\nExample {n}\n{m[k]['content']}\nAnswer: {m[k + 1]['content']}\n"
        m = [m[0], {"role": "user", "content": txt + "\n# Clip to code\n" + m[-1]["content"]}]
    return m


def ask(messages):
    body = {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": MAX_TOKENS,
            "response_format": {"type": "json_schema", "json_schema": {"name": "code", "strict": True, "schema": SCHEMA}}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), HEADERS)
    d = json.load(urllib.request.urlopen(req, timeout=3600))
    ch = d["choices"][0]
    x = json.loads(ch["message"]["content"])
    assert x["label"] in (YES, NO)
    u = d.get("usage", {})
    reasoning = ch["message"].get("reasoning_content") or ""
    return x, {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
               "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
               "reasoning_chars": len(reasoning), "finish": ch.get("finish_reason"), "reasoning": reasoning}


def kappa(rows):
    n = len(rows)
    if not n:
        return 0.0
    po = sum(r["gold"] == r["pred"] for r in rows) / n
    pe = sum((sum(r["gold"] == l for r in rows) / n) * (sum(r["pred"] == l for r in rows) / n) for l in (YES, NO))
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


def summary(rows):
    ok = [r for r in rows if r["pred"] != "ERROR" and r["scored"]]
    tp = sum(r["gold"] == YES == r["pred"] for r in ok); fn = sum(r["gold"] == YES != r["pred"] for r in ok)
    fp = sum(r["gold"] == NO != r["pred"] for r in ok); tn = sum(r["gold"] == NO == r["pred"] for r in ok)
    print(f"  scored {len(ok)} (errors {sum(r['pred'] == 'ERROR' for r in rows)}) | agree {tp + tn}/{len(ok)} | kappa {kappa(ok):.2f}"
          f" | found {tp}/{tp + fn} {TARGET.lower()} | false alarms {fp}/{fp + tn}", flush=True)


def main():
    jobs = list(base)[:LIMIT] if LIMIT else list(base)
    if "--sizes" in sys.argv:
        s = sorted(sum(len(x["content"]) for x in build(i)) for i in jobs)
        print(len(jobs), "clips; prompt characters min/median/max:", s[0], s[len(s) // 2], s[-1],
              f"| human {TARGET}:", sum(gold(base[i]) == YES for i in jobs))
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    shutil.which("caffeinate") and subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())])   # macOS: stay awake
    print(f"RUN_STARTED {time.strftime('%Y-%m-%d %H:%M:%S')} tag={OUT.name} model={MODEL} reasoning={REASONING or 'server default'}"
          f" max_tokens={MAX_TOKENS} clips={len(jobs)}", flush=True)
    rows, start, batch_start, new = [], time.time(), time.time(), 0
    for k, i in enumerate(jobs, 1):
        c, f = base[i], CACHE / f"{i}.json"
        cached = f.exists()
        if cached:
            x, u, sec = json.load(open(f))
        else:
            t0 = time.time()
            x, u = None, {}
            for attempt in range(3):      # the tunnel or the laptop may drop for a moment
                try:
                    x, u = ask(build(i)); break
                except Exception as e:
                    u = {"error": f"{type(e).__name__}: {e}"[:200]}
                    time.sleep(30)
            sec = round(time.time() - t0, 1)
            if x:
                json.dump([x, u, sec], open(f, "w"), ensure_ascii=False)
        pred = x["label"] if x else "ERROR"
        rows.append(dict(id=i, wer=c["wer"], human=c["emotions"][0] if c["emotions"] else "NULL", gold=gold(c), pred=pred,
                         scored="Frustration" not in c["emotions"], examples=NB[i], reason=x["reason"] if x else "",
                         rationale=x["rationale"] if x else [], usage={k2: v for k2, v in u.items() if k2 != "reasoning"}, sec=sec))
        print(f"{time.strftime('%H:%M:%S')} {k:3}/{len(jobs)} row {i:3} {sec:6.1f}s{' (cached)' if cached else ''}"
              f" tokens in/out/think {u.get('prompt_tokens')}/{u.get('completion_tokens')}/{u.get('reasoning_tokens')}"
              f" | human {rows[-1]['human']:10} -> {pred}" + ("" if x else f" | {u.get('error')}"), flush=True)
        json.dump({"run": OUT.name, "model": MODEL, "reasoning": REASONING, "max_tokens": MAX_TOKENS, "flat_examples": FLAT, "target": TARGET, "defs": DEFS, "rows": rows},
                  open(OUT / "results.json", "w"), indent=1, ensure_ascii=False)
        new += not cached
        if k % 10 == 0 or k == len(jobs):
            now = time.time()
            per = (now - start) / new if new else 0
            left = sum(not (CACHE / f"{j}.json").exists() for j in jobs[k:])
            print(f"BATCH {k}/{len(jobs)} at {time.strftime('%H:%M')} | this batch {(now - batch_start) / 60:.1f} min"
                  f" | average {per:.0f} s per clip | about {per * left / 60:.0f} min left"
                  f" (ends ~{time.strftime('%H:%M', time.localtime(now + per * left))})", flush=True)
            summary(rows)
            batch_start = now
    print(f"RUN_FINISHED {time.strftime('%Y-%m-%d %H:%M:%S')} | total {(time.time() - start) / 60:.1f} min for {new} new clips", flush=True)


if __name__ == "__main__":
    main()
