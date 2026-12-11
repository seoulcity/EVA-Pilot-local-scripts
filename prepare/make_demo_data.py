"""Writes a MADE-UP workbook in the same layout as the EE coding workbook, so that every script can be tried
without real data: data/ee_sheet.xlsx with the two tabs the scripts read. All text is generated from word lists
below; no sentence comes from a recording. The numbers of clips mirror the real set (130 clips: 91 with
WER <= 30%, 20 above, 19 without a human transcript), because prepare_data.py expects 91 clips.

  python prepare/make_demo_data.py          # refuses to overwrite an existing data/ee_sheet.xlsx

Columns of the coding tab that the scripts read (rows 1-4 are headers, one clip per row from row 5):
  A school year | E emotion code | G coder's reasoning | H epistemic practice | K recording setting
  Q Whisper transcript as rich text: grey words lie outside the passage the human transcript covers
  R "same / different / only human / only AI" word counts | U critical difference? | W reviewer
De-identified tab: Row | human original | human de-identified | Whisper original | Whisper de-identified
"""
import pathlib, sys; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / d) for d in ("", "shared")]  # repository root and shared/
import pathlib
import random
import shutil
import sys

import openpyxl
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont

from common import HERE, SHEET, CODES_TAB, DEID_TAB

if SHEET.exists():
    sys.exit(f"{SHEET} exists; not overwritten")
rng = random.Random(7)
SUBJ = ["we", "they", "you", "I", "the group", "our team", "everybody", "someone", "the teacher", "the other table"]
VERB = ["measured", "counted", "plotted", "compared", "wrote down", "checked", "looked at", "sorted", "mapped", "recorded",
        "added up", "labeled", "sampled", "graphed", "collected", "tested", "marked", "listed", "averaged", "drew"]
ADJ = ["second", "blue", "last", "biggest", "smallest", "north", "empty", "same", "new", "missing", "first", "left", "upper",
       "noisy", "sunny", "shaded", "wet", "dry", "busy", "quiet"]
NOUN = ["sensor", "graph", "table", "column", "street", "tree", "sample", "number", "map", "block", "sidewalk", "reading",
        "bar chart", "data sheet", "thermometer", "corner", "bench", "bus stop", "parking lot", "garden", "survey", "photo",
        "worksheet", "laptop", "marker", "legend", "axis", "average", "outlier", "pattern"]
PREP = ["next to", "before", "after", "under", "near", "across from", "behind", "on top of", "instead of", "together with"]
CUE = {"Curiosity": ["I wonder why that is", "what would happen if we moved it", "how come it changes", "why is it like that though"],
       "Surprise": ["wait what", "oh wow I did not expect that", "whoa that is way higher", "no way really"],
       "Confusion": ["I do not get it", "that makes no sense to me", "wait I am lost", "which one is it then"],
       "Anxiety": ["I am worried we got it wrong", "what if it is all wrong", "I am nervous about this part", "are we going to finish"],
       "Enjoyment": ["this is actually fun", "I love this part", "ha that is so cool", "yes we got it"],
       "Frustration": ["ugh this keeps breaking", "I give up on this thing"]}
REASON = {e: f"Made-up coder note: the students show {e.lower()} about the data." for e in CUE}
PRACTICE = ["Collaborative Sense-Making", "Generating and Sampling Data", "Metacognitive Reasoning around Procedures", ""]


def sentence():
    return f"{rng.choice(SUBJ)} {rng.choice(VERB)} the {rng.choice(ADJ)} {rng.choice(NOUN)} {rng.choice(PREP)} the {rng.choice(ADJ)} {rng.choice(NOUN)}"


def talk(emotion, n):
    s = [sentence() for _ in range(n)]
    if emotion:
        s.insert(rng.randrange(len(s) + 1), rng.choice(CUE[emotion]))
    return " ".join(s).split()


def plan(counts):
    out = [e for e, k in counts.items() for _ in range(k)]
    rng.shuffle(out)
    return out


LOW = plan({"Curiosity": 21, "Surprise": 8, "Confusion": 7, "Anxiety": 7, "Enjoyment": 7, "Frustration": 1, "": 40})
HIGH = plan({"Curiosity": 4, "Surprise": 2, "Confusion": 2, "Enjoyment": 2, "Frustration": 1, "": 9})
NONE = plan({"Curiosity": 9, "Boredom": 2, "": 8})
clips = [("low", e) for e in LOW] + [("high", e) for e in HIGH] + [("none", e) for e in NONE]
rng.shuffle(clips)

wb = openpyxl.Workbook()
ws = wb.active
ws.title = CODES_TAB
ws["A1"], ws["K1"] = "Video clips for further analysis (MADE-UP DEMO DATA)", "AI transcription review"
for col, name in zip("ABEFGHI", ["Implementation School Year", "Teacher name", "Epistemic Emotion (Team 1 Codes)", "Unit of Analysis",
                                  "Epistemic Emotions & Reasoning", "Epistemic Practice", "Epistemic Practices & Reasoning"]):
    ws[f"{col}2"] = name
ws["E3"], ws["H3"] = "Code 1", "Code 1"
for col, name in zip("KPQRSTUVW", ["Type (recording setting)", "Human transcript – compared, colored", "Whisper transcript – compared, colored",
                                    "Words: same / different / only human / only Audio-AI", "Human words matched in marked passage",
                                    "Comparison result", "Critical difference?", "Differences / notes", "Reviewer"]):
    ws[f"{col}4"] = name
de = wb.create_sheet(DEID_TAB)
de.append(["Row", "Human transcript – original", "Human transcript – de-identified", "Whisper transcript – original", "Whisper transcript – de-identified"])
GREY, BLUE = InlineFont(color="FF8C8C8C"), InlineFont(color="FF1F4E9D")
for r, (kind, emotion) in enumerate(clips, 5):
    ws[f"A{r}"], ws[f"B{r}"], ws[f"W{r}"] = "2021-2022", "[Teacher]", "Demo"
    ws[f"K{r}"] = rng.choice(["ONLINE", "GROUP", "FIELD", "WHOLE"])
    ws[f"E{r}"] = emotion or None
    ws[f"G{r}"] = REASON.get(emotion, "N/A")
    ws[f"H{r}"] = rng.choice(PRACTICE) or None
    if kind == "none":
        ws[f"R{r}"] = "not compared (not transcribed: description only)"
        continue
    before, inside, after = talk("", 1), talk(emotion if emotion in CUE else "", rng.randint(2, 9)), talk("", 1)
    ws[f"Q{r}"] = CellRichText(TextBlock(GREY, "[00:00:02] " + " ".join(before) + " "), TextBlock(BLUE, " ".join(inside) + " "),
                               TextBlock(GREY, "[00:00:25] " + " ".join(after)))
    n = len(inside)
    wrong = round(n * (rng.uniform(0.0, 0.28) if kind == "low" else rng.uniform(0.35, 0.7)))
    ws[f"R{r}"] = f"{n - wrong} / {wrong} / 0 / {rng.randint(0, 3)}"
    ws[f"U{r}"] = "No"
    whisper = "[00:00:02] " + " ".join(before + inside) + " [00:00:25] " + " ".join(after)
    de.append([r, " ".join(inside), " ".join(inside), whisper, whisper])
SHEET.parent.mkdir(exist_ok=True)
wb.save(SHEET)
print("wrote", SHEET, "with", len(clips), "made-up clips")
names = pathlib.Path(HERE / "private_names.py")
if not names.exists():
    shutil.copy(HERE / "private_names.example.py", names)
    print("wrote private_names.py from private_names.example.py (placeholders)")
