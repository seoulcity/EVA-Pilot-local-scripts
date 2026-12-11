"""Step 1 of the data preparation: data/clips_ee.json from the EE coding workbook. Sends nothing anywhere.

One entry per coded clip (one row of the coding tab, plus the rows below it that only continue its transcript):
  row, rows   first sheet row of the clip and all its rows
  type        recording setting (column K): ONLINE, GROUP, FIELD or WHOLE
  ee, ep      epistemic emotion codes (column E) and epistemic practice codes (column H)
  compared    True if the Whisper transcript was compared with a human transcript (column R holds word counts)
  N, wer      human words in the compared passage, and the word error rate of Whisper against them:
              (different + only human) / (same + different + only human), from column R "same / different / only human / only AI"
  U           "Critical difference?" (column U)

  python prepare/prepare_clips_meta.py
"""
import pathlib, sys; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / d) for d in ("", "shared")]  # repository root and shared/
import json, re
import openpyxl
from common import HERE, SHEET, CODES_TAB, DEID_TAB

s = lambda v: "" if v is None else str(v).strip()
wb = openpyxl.load_workbook(SHEET, data_only=True)
ws = wb[CODES_TAB]
deid = {int(r[0].value) for r in list(wb[DEID_TAB].iter_rows())[1:] if r[0].value}
FIRST = 5                                                    # rows 1-4 are headers
last = max(r for r in range(FIRST, ws.max_row + 1) if s(ws[f"W{r}"].value) or r in deid)
clips = []
for r in range(FIRST, last + 1):
    if s(ws[f"W{r}"].value):                                 # a reviewed clip starts here
        clips.append({"row": r, "rows": [r]})
    elif clips and r in deid and not s(ws[f"A{r}"].value):   # transcript continues on the next row
        clips[-1]["rows"].append(r)
for c in clips:
    r = c["row"]
    codes = lambda col: [x for x in (s(ws[f"{col}{q}"].value) for q in c["rows"]) if x and x.upper() != "N/A"]
    m = re.fullmatch(r"(\d+) / (\d+) / (\d+) / (\d+)", s(ws[f"R{r}"].value))
    same, diff, only_h, _ = map(int, m.groups()) if m else (0, 0, 0, 0)
    n = same + diff + only_h
    c.update(type=s(ws[f"K{r}"].value), ee=codes("E"), ep=codes("H"), compared=bool(m),
             wer=(diff + only_h) / n if m and n else None, U=s(ws[f"U{r}"].value) or None, N=n)
(HERE / "data").mkdir(exist_ok=True)
json.dump(clips, open(HERE / "data/clips_ee.json", "w"), indent=1)
done = [c for c in clips if c["compared"]]
print("clips", len(clips), "| compared with a human transcript", len(done),
      "| WER <= 30%", sum(c["wer"] <= 0.30 for c in done), "| WER > 30%", sum(c["wer"] > 0.30 for c in done))
