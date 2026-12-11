"""Names of participants and places, used for masking and for checking that none is left in the model input.
Copy this file to private_names.py and fill it in. private_names.py is PRIVATE: it is not under version control;
move it together with the data over a secure channel. The entries below are made-up placeholders."""
# (pattern, replacement) pairs applied to every transcript and coder note on top of the de-identified tab
EXTRA_MASK = [(r"\bExample Street\b", "[Street]"), (r"\bExampleStore\b", "[Store]"), (r"\bAlex\b", "[Name]")]
# names to remove from the coding manual (mask_manual.py): anywhere in the text / only when alone on a line
MANUAL_NAMES = "Alex|Jordan|Quinn"
MANUAL_LINE_NAMES = "Robin"
# one regular expression; prepare_trimmed.py and wer_test.py list every clip whose text still matches it
CHECK_NAMES = r"\b(Alex|Jordan|Quinn|Robin)\b"
# the researcher's first name as it appears in coder notes; replaced by "the researcher"
RESEARCHER = "Morgan"
