"""Shared code: loading, the call to the local model, scoring. Nothing leaves this computer; nothing runs without --run."""
import argparse, concurrent.futures as cf, datetime, json, os, pathlib, sys, threading, urllib.request
import local_env  # noqa: F401  (settings from .env)

HERE = pathlib.Path(__file__).resolve().parents[1]     # the repository root
API = os.environ.get("GEMMA_URL", "http://127.0.0.1:8092/v1/chat/completions")   # llama.cpp llama-server started by servers/local_llm/start.sh
SHEET = HERE / os.environ.get("EE_SHEET", "data/ee_sheet.xlsx")                  # the EE coding workbook (not in git)
CODES_TAB = os.environ.get("EE_CODES_TAB", "AI transcriptions comp_Joseph")      # tab with the codes and the compared transcripts
DEID_TAB = os.environ.get("EE_DEID_TAB", "De-identified transcripts")            # tab with the de-identified transcripts
HEADERS = {"Content-Type": "application/json", **({"Authorization": "Bearer " + os.environ["API_KEY"]} if os.environ.get("API_KEY") else {})}
MODEL = os.environ.get("LOCAL_MODEL") or os.environ.get("GEMMA_MODEL", "gemma-4-26B-A4B-it-UD-Q4_K_XL")   # name written into the result files
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["label"],
          "properties": {"label": {"type": "string", "enum": ["EMOTION", "NULL"]}}}

def emotions(version):
    """Emotion definitions of prompt v2 or v3. The files used in our runs (prompts/prompt_<version>_emotions.json) quote short student
    wording as examples, so they travel with the data and are not in git. Without them, the public copy is used, in which
    those examples are removed; prompts then differ from the reported runs."""
    f = HERE / f"prompts/prompt_{version}_emotions.json"
    if not f.exists():
        f = HERE / f"prompts/prompt_{version}_emotions.public.json"
        print(f"note: prompt_{version}_emotions.json not found; using {f.name} (example wording removed)", file=sys.stderr)
    return json.load(open(f))

def clips():
    return {c["id"]: c for c in map(json.loads, open(HERE / os.environ.get("EE_CLIPS", "data/clips.jsonl")))}

def splits():
    return json.load(open(HERE / "data/splits.json"))

def as_user(clip):
    return {"role": "user", "content": "Transcript:\n" + clip["text"]}

_ONE = threading.Lock()   # the server answers one request at a time

def local_call(messages, schema, max_tokens=1000):
    """One schema-constrained answer from the local server: (answer, usage). Raises if the server fails."""
    body = {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": max_tokens, "cache_prompt": True,
            "response_format": {"type": "json_schema", "json_schema": {"name": "code", "strict": True, "schema": schema}}}
    req = urllib.request.Request(API, data=json.dumps(body).encode(), headers=HEADERS)
    with _ONE: d = json.load(urllib.request.urlopen(req, timeout=3600))
    u = d.get("usage", {})
    return json.loads(d["choices"][0]["message"]["content"]), {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}

def call(messages):
    try:
        a, u = local_call(messages, SCHEMA); return a["label"], u, MODEL
    except Exception as e:
        return "ERROR", {"error": type(e).__name__}, MODEL

def score(rows):
    ok = [r for r in rows if r["pred"] != "ERROR"]
    n = len(ok)
    if not n: return {"n": 0, "errors": len(rows)}
    m = {(g, p): sum(r["gold"] == g and r["pred"] == p for r in ok) for g in ("EMOTION", "NULL") for p in ("EMOTION", "NULL")}
    out = {"n": n, "errors": len(rows) - n, "accuracy": (m["EMOTION", "EMOTION"] + m["NULL", "NULL"]) / n,
           "majority_baseline": max(sum(r["gold"] == c for r in ok) for c in ("EMOTION", "NULL")) / n}
    f1s = []
    for c, o in (("EMOTION", "NULL"), ("NULL", "EMOTION")):
        tp, fp, fn = m[c, c], m[o, c], m[c, o]
        p, r = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out[c] = {"precision": p, "recall": r, "f1": f}; f1s.append(f)
    out["macro_f1"] = sum(f1s) / 2
    pe = sum(sum(r["gold"] == c for r in ok) * sum(r["pred"] == c for r in ok) for c in ("EMOTION", "NULL")) / n ** 2
    out["cohen_kappa"] = (out["accuracy"] - pe) / (1 - pe) if pe < 1 else 0.0
    out["confusion_gold_pred"] = {f"{g}>{p}": v for (g, p), v in m.items()}
    return out

def run(name, build_messages):
    ap = argparse.ArgumentParser(description=f"{name} EMOTION/NULL test with {MODEL}")
    ap.add_argument("--sets", nargs="*", help="e.g. set1 set2 (default: all 8)")
    ap.add_argument("--run", action="store_true", help="run the clips through the local model (default: dry run)")
    a = ap.parse_args()
    C, S = clips(), splits()
    names = a.sets or list(S["sets"])
    jobs = [(s, i) for s in names for i in S["sets"][s]]
    assert not {i for _, i in jobs} & set(S["fewshot"]), "few-shot example found in test set"
    msgs = {i: build_messages(C, S, C[i]) for _, i in jobs}
    chars = sum(len(m["content"]) for v in msgs.values() for m in v)
    print(f"{name}: {len(jobs)} clips in {len(names)} sets, about {chars // 4:,} input tokens")
    if not a.run:
        print("\nDRY RUN: nothing was run. Prompt for the first clip:\n")
        for m in msgs[jobs[0][1]]: print(f"--- {m['role']}\n{m['content'][:600]}")
        print("\nAdd --run to run.")
        return
    with cf.ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda j: call(msgs[j[1]]), jobs))
    rows = [{"set": s, "id": i, "gold": C[i]["label"], "emotions": C[i]["emotions"], "pred": p, "usage": u, "model": m}
            for (s, i), (p, u, m) in zip(jobs, res)]
    report = {"run": name, "model": MODEL, "overall": score(rows),
              "by_set": {s: score([r for r in rows if r["set"] == s]) for s in names}, "rows": rows}
    path = HERE / "results" / f"{name}_{datetime.datetime.now():%Y%m%d-%H%M%S}.json"
    json.dump(report, open(path, "w"), indent=1)
    print(json.dumps(report["overall"], indent=1))
    for s, v in report["by_set"].items(): print(s, f"accuracy {v.get('accuracy', 0):.2f}", f"errors {v['errors']}")
    print("saved", path)
