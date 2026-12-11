"""Step 3 of the data preparation. data/clips_trimmed.jsonl: Whisper text limited to the span the human transcript covers.
In column Q of the EE sheet, grey text lies outside that span; blue, green and red text lies inside it.
Names are masked by aligning the kept words with the de-identified Whisper text."""
import pathlib, sys; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / d) for d in ("", "shared")]  # repository root and shared/
import difflib, json, re
import openpyxl
from openpyxl.cell.rich_text import CellRichText
from private_names import EXTRA_MASK, CHECK_NAMES
from common import SHEET, CODES_TAB, DEID_TAB

GREY = "FF8C8C8C"; TS = re.compile(r"\[\d\d:\d\d:\d\d\]")
wb = openpyxl.load_workbook(SHEET, rich_text=True)
ws = wb[CODES_TAB]
deid = {int(r[0].value): str(r[4].value or "") for r in list(wb[DEID_TAB].iter_rows())[1:] if r[0].value}
meta = {c["row"]: c["rows"] for c in json.load(open("data/clips_ee.json"))}

def row_text(r):
    v = ws[f"Q{r}"].value
    if not isinstance(v, CellRichText): return ""
    orig = []                                            # (word, inside human span?)
    for x in v:
        text = x.text if hasattr(x, "text") else str(x)
        f = getattr(x, "font", None); col = f.color.rgb if f is not None and f.color is not None and f.color.type == "rgb" else None
        orig += [(w, col != GREY) for w in TS.sub(" ", text).split()]
    d = TS.sub(" ", deid.get(r, "")).split()
    sm = difflib.SequenceMatcher(None, [w for w, _ in orig], d, autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal": out += [d[j1 + k] for k in range(i2 - i1) if orig[i1 + k][1]]
        elif op == "replace" and any(k for _, k in orig[i1:i2]): out += d[j1:j2]      # a masked name inside the span
    return " ".join(out)

clips = []
for c in map(json.loads, open("data/clips.jsonl")):
    t = "\n".join(x for x in (row_text(r) for r in meta[c["id"]]) if x)
    for pat, rep in EXTRA_MASK: t = re.sub(pat, rep, t)
    clips.append(dict(c, text=t, words_full=len(c["text"].split()), words_trimmed=len(t.split())))
with open("data/clips_trimmed.jsonl", "w") as f:
    for c in clips: f.write(json.dumps(c, ensure_ascii=False) + "\n")
a = sum(c["words_full"] for c in clips); b = sum(c["words_trimmed"] for c in clips)
L = sorted(c["words_trimmed"] for c in clips)
print("words", a, "->", b, f"({b / a:.0%})", "min/median/max", L[0], L[len(L) // 2], L[-1], "empty", sum(not c["text"] for c in clips))
names = re.compile(CHECK_NAMES, re.I)
print("names left", [c["id"] for c in clips if names.search(c["text"])])
