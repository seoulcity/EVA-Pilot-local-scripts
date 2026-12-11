"""Step 2 of the data preparation: data/clips.jsonl and data/splits.json from the EE coding workbook and data/clips_ee.json
(step 1: prepare_clips_meta.py). Sends nothing anywhere. Run it from the repository root: python prepare/prepare_data.py"""
import pathlib, sys; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / d) for d in ("", "shared")]  # repository root and shared/
import collections, json, random, re
import openpyxl

from common import SHEET as SNAPSHOT, CODES_TAB, DEID_TAB
CLIPS_META = "data/clips_ee.json"      # clip grouping and WER from the transcript review
SEED, N_SETS, SET_SIZE = 2026, 8, 10
POOL_QUOTA = {"EMOTION": 6, "NULL": 5}        # few-shot examples (91 - 8*10 = 11)
POOL_EMOTIONS = ["Curiosity", "Curiosity", "Surprise", "Confusion", "Anxiety", "Enjoyment"]
from private_names import EXTRA_MASK

def s(v): return "" if v is None else str(v).strip()

def clean(text):
    text = re.sub(r"\[\d\d:\d\d:\d\d\]\s*", "", text)
    for pat, rep in EXTRA_MASK: text = re.sub(pat, rep, text)
    return text.strip()

def grams(text):
    w = re.findall(r"[a-z]+", re.sub(r"\[[^\]]*\]", " ", text.lower()))
    return set(zip(*[w[i:] for i in range(6)]))

wb = openpyxl.load_workbook(SNAPSHOT, data_only=True)
main = wb[CODES_TAB]
deid = {int(r[0].value): s(r[4].value) for r in list(wb[DEID_TAB].iter_rows())[1:] if r[0].value}

clips = []
for c in json.load(open(CLIPS_META)):
    if not (c["compared"] and c["wer"] is not None and c["wer"] <= 0.30): continue
    codes = [x for x in (s(main[f"E{r}"].value) for r in c["rows"]) if x and x.upper() != "N/A"]
    clips.append({"id": c["row"], "setting": c["type"], "wer": round(c["wer"], 4), "emotions": codes,
                  "label": "EMOTION" if codes else "NULL",
                  "text": clean("\n".join(deid[r] for r in c["rows"] if deid.get(r)))})
assert all(c["text"] for c in clips)

# clips whose transcripts overlap (shared 6-word runs) stay on the same side of the split
G = {c["id"]: grams(c["text"]) for c in clips}
related = {i: {j for j in G if j != i and G[i] and G[j] and len(G[i] & G[j]) / min(len(G[i]), len(G[j])) > 0.1} for i in G}

rng = random.Random(SEED)
order = sorted(clips, key=lambda c: c["id"]); rng.shuffle(order)
pool = []
free = [c for c in order if not related[c["id"]] and len(c["text"].split()) <= 150]
for emo in POOL_EMOTIONS:
    pool.append(next(c for c in free if c["emotions"] == [emo] and c not in pool))
for c in free:
    if c["label"] == "NULL" and sum(p["label"] == "NULL" for p in pool) < POOL_QUOTA["NULL"]: pool.append(c)
rng.shuffle(pool)

rest = [c for c in order if c not in pool]
assert len(rest) == N_SETS * SET_SIZE, len(rest)
n_emo = sum(c["label"] == "EMOTION" for c in rest)
quota = [n_emo // N_SETS + (i < n_emo % N_SETS) for i in range(N_SETS)]
emo = sorted((c for c in rest if c["label"] == "EMOTION"), key=lambda c: c["emotions"])  # spreads types
nul = [c for c in rest if c["label"] == "NULL"]
sets = [[] for _ in range(N_SETS)]
for c in emo:
    open_sets = [i for i in range(N_SETS) if len(sets[i]) < quota[i]]
    sets[min(open_sets, key=lambda i: (len(sets[i]), i))].append(c)
for i in range(N_SETS):
    while len(sets[i]) < SET_SIZE: sets[i].append(nul.pop())
for x in sets: rng.shuffle(x)

with open("data/clips.jsonl", "w") as f:
    for c in sorted(clips, key=lambda c: c["id"]): f.write(json.dumps(c, ensure_ascii=False) + "\n")
json.dump({"seed": SEED, "fewshot": [c["id"] for c in pool],
           "sets": {f"set{i+1}": [c["id"] for c in x] for i, x in enumerate(sets)}},
          open("data/splits.json", "w"), indent=1)

ids = [i for x in sets for i in (c["id"] for c in x)]
assert len(ids) == len(set(ids)) == 80 and not set(ids) & {c["id"] for c in pool}
assert not any(related[p["id"]] for p in pool)
print("clips", len(clips), collections.Counter(c["label"] for c in clips))
print("fewshot", len(pool), collections.Counter(p["emotions"][0] if p["emotions"] else "NULL" for p in pool))
for i, x in enumerate(sets):
    print(f"set{i+1}", dict(collections.Counter(c["emotions"][0] if c["emotions"] else "NULL" for c in x)))
