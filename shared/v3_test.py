"""Prompt v3 = v2 plus decision rules and wording from the theory papers in three conditions:
  v2_single       one call, model lists the emotions it finds
  v2_per_emotion  one call per emotion (7 per clip); EMOTION if any is present
  v2_retrieval    v2_single plus 6 examples most similar to the clip (3 emotion, 3 null), each with the human rationale,
                  drawn from all other clips (leave-one-out; clips that overlap the target are excluded)
Nothing runs without --run."""
import pathlib, sys; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / d) for d in ("", "shared")]  # repository root and shared/
import argparse, collections, concurrent.futures as cf, datetime, json, math, re, time
import openpyxl
from common import HERE, MODEL, SHEET, CODES_TAB, local_call, clips, splits, score, emotions
from private_names import EXTRA_MASK, RESEARCHER

EMO = emotions("v3"); NAMES = list(EMO)
CONTEXT = (HERE / "prompts/prompt_v3_context.txt").read_text()
SINGLE = (CONTEXT + "\nThe seven epistemic emotions:\n" + "\n".join(f"- {k}: {v}" for k, v in EMO.items()) +
          "\n\nGo through the seven emotions one at a time. Return: reason (one or two sentences), emotions (every emotion that is evident; "
          "empty if none), evidence (exact words copied from the transcript for the emotions you list; empty if none), and label "
          "(EMOTION if the list is not empty, otherwise NULL).")
S_SINGLE = {"type": "object", "additionalProperties": False, "required": ["reason", "emotions", "evidence", "label"],
            "properties": {"reason": {"type": "string"}, "emotions": {"type": "array", "items": {"type": "string", "enum": NAMES}},
                           "evidence": {"type": "string"}, "label": {"type": "string", "enum": ["EMOTION", "NULL"]}}}
S_ONE = {"type": "object", "additionalProperties": False, "required": ["evidence", "present"],
         "properties": {"evidence": {"type": "string"}, "present": {"type": "boolean"}}}

def one_emotion(name):
    return (CONTEXT + f"\nIn this pass, look for one emotion only: epistemic {name.lower()}.\n{name}: {EMO[name]}\n\n"
            f"Return: evidence (exact words copied from the transcript that show epistemic {name.lower()}; empty if none) and present (true or false).")

user = lambda c: {"role": "user", "content": "Transcript:\n" + c["text"]}

def tokens(t): return re.findall(r"[a-z0-9']+", re.sub(r"\[[^\]]*\]", " ", t.lower()))
def grams(t):
    w = re.findall(r"[a-z]+", re.sub(r"\[[^\]]*\]", " ", t.lower())); return set(zip(*[w[i:] for i in range(6)]))

def neighbours(C):
    """TF-IDF cosine over unigrams and bigrams, computed locally."""
    docs = {i: (lambda w: w + [a + "_" + b for a, b in zip(w, w[1:])])(tokens(c["text"])) for i, c in C.items()}
    df = collections.Counter(t for d in docs.values() for t in set(d)); n = len(docs)
    vec = {}
    for i, d in docs.items():
        v = {t: (1 + math.log(f)) * math.log((1 + n) / (1 + df[t])) for t, f in collections.Counter(d).items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1; vec[i] = {t: x / norm for t, x in v.items()}
    G = {i: grams(c["text"]) for i, c in C.items()}
    out = {}
    for i in C:
        ok = [j for j in C if j != i and not (G[i] and G[j] and len(G[i] & G[j]) / min(len(G[i]), len(G[j])) > 0.1)]
        sim = {j: sum(x * vec[j].get(t, 0) for t, x in vec[i].items()) for j in ok}
        pick = [j for lab in ("EMOTION", "NULL") for j in sorted((j for j in ok if C[j]["label"] == lab), key=lambda j: -sim[j])[:3]]
        out[i] = sorted(pick, key=lambda j: sim[j])   # most similar example last
    return out

def demo_answers(C):
    ws = openpyxl.load_workbook(SHEET, data_only=True)[CODES_TAB]
    meta = {c["row"]: c["rows"] for c in json.load(open(HERE / "data/clips_ee.json"))}
    cell = lambda col, i: [str(ws[f"{col}{r}"].value or "").strip() for r in meta[i]]
    out = {}
    for i, c in C.items():
        if c["label"] == "EMOTION":
            r = " ".join(x for x in cell("G", i) if x and x != "N/A")
            r = re.sub(rf"\b{RESEARCHER}\b", "the researcher", r)
            for pat, rep in EXTRA_MASK: r = re.sub(pat, rep, r)
        else:
            ep = sorted({x for x in cell("H", i) if x})
            r = ("The students were engaged in an epistemic practice (" + "; ".join(ep) + ") but expressed no epistemic emotion.") if ep \
                else "The coders found no expressed epistemic emotion in this clip."
        out[i] = json.dumps({"reason": r, "emotions": c["emotions"], "label": c["label"]}, ensure_ascii=False)
    return out

def call(messages, schema):
    try: return local_call(messages, schema)
    except Exception as e: return None, {"error": type(e).__name__}

def add(u, v):
    for k in ("input_tokens", "output_tokens"): u[k] = u.get(k, 0) + v.get(k, 0)
    for k in ("cached_tokens", "cache_write_tokens"): u[k] = u.get(k, 0) + v.get("input_tokens_details", {}).get(k, 0)
    return u

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("names", nargs="+"); ap.add_argument("--run", action="store_true"); a = ap.parse_args()
    C, S = clips(), splits(); jobs = [(s, i) for s, ids in S["sets"].items() for i in ids]
    NB, DEMO = neighbours(C), demo_answers(C)
    for name in a.names:
        if name == "v3_per_emotion": plan = {i: [([{"role": "system", "content": one_emotion(e)}, user(C[i])], S_ONE) for e in NAMES] for _, i in jobs}
        elif name == "v3_single": plan = {i: [([{"role": "system", "content": SINGLE}, user(C[i])], S_SINGLE)] for _, i in jobs}
        else:
            plan = {}
            for _, i in jobs:
                m = [{"role": "system", "content": SINGLE}]
                for j in NB[i]: assert j != i; m += [user(C[j]), {"role": "assistant", "content": DEMO[j]}]
                plan[i] = [(m + [user(C[i])], S_SINGLE)]
        flat = [(i, k, m, s) for i, v in plan.items() for k, (m, s) in enumerate(v)]
        print(name, len(flat), "calls, about", sum(len(x["content"]) for _, _, m, _ in flat for x in m) // 4, "input tokens")
        if not a.run: continue
        with cf.ThreadPoolExecutor(6) as ex: res = list(ex.map(lambda f: call(f[2], f[3]), flat))
        by = collections.defaultdict(dict)
        for (i, k, _, _), r in zip(flat, res): by[i][k] = r
        rows = []
        for s, i in jobs:
            usage, ans = {}, [by[i][k][0] for k in sorted(by[i])]
            for k in by[i]: add(usage, by[i][k][1])
            if any(x is None for x in ans): pred, emos, ev, why = "ERROR", [], "", ""
            elif name == "v3_per_emotion":
                emos = [e for e, x in zip(NAMES, ans) if x["present"]]; pred = "EMOTION" if emos else "NULL"
                ev = " | ".join(f"{e}: {x['evidence']}" for e, x in zip(NAMES, ans) if x["present"]); why = ""
            else:
                x = ans[0]; emos, ev, why = x["emotions"], x["evidence"], x["reason"]; pred = "EMOTION" if emos else "NULL"
            rows.append(dict(set=s, id=i, gold=C[i]["label"], emotions=C[i]["emotions"], pred=pred, pred_emotions=emos, reason=why, evidence=ev,
                             usage=usage, demos=NB[i] if name == "v3_retrieval" else []))
        rep = {"run": name, "model": MODEL, "overall": score(rows), "rows": rows}
        json.dump(rep, open(HERE / "results" / f"{name}_{datetime.datetime.now():%Y%m%d-%H%M%S}.json", "w"), indent=1, ensure_ascii=False)
        o = rep["overall"]; print(" accuracy", round(o["accuracy"], 4), "kappa", round(o["cohen_kappa"], 3), "errors", o["errors"], o["confusion_gold_pred"])
