"""data/manual.txt -> data/manual_masked.txt: names and source-video file names removed, everything else kept."""
import re
t = open("data/manual.txt").read()
t = re.sub(r"\[[^\[\]]*(?:\[[^\]]*\])?[^\[\]]*(?:class recording|online class|\.mp4|\.MP4|frontofclass|Whole Class|data collection audio)[^\[\]]*\]", "[source video]", t)
t = re.sub(r"(Data from\s*)(?!\[source video\])[^\n()]*?\.(?:mp4|MP4)\s*\]?", r"\1[source video]", t)
t = re.sub(r"[^\n()\[\]]*\.(?:mp4|MP4)", " [source video]", t)
from private_names import MANUAL_NAMES as names
t = re.sub(r"\b(?:%s)\b" % names, "[Name]", t)
from private_names import MANUAL_LINE_NAMES
t = re.sub(r"(?m)^(?:%s)$" % MANUAL_LINE_NAMES, "[Name]", t)
open("data/manual_masked.txt", "w").write(t)
