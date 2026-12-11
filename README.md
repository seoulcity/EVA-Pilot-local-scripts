# EVA Pilot: local scripts for epistemic-emotion coding with language models

These scripts test whether a language model codes epistemic emotions in short classroom clips the way human coders did.
The clips come from the ELEVATE project. The model reads the Whisper transcript of a clip and answers with one label:
Curiosity, Surprise, Confusion, Anxiety, Enjoyment, Frustration, or NULL (no epistemic emotion). The scripts then compare
the answers with the human codes (agreement, Cohen's kappa, bootstrap intervals).

All models were run on lab-owned computers through an OpenAI-compatible chat-completions server (llama.cpp).
You set the server address in `.env`, so any server with the same API works.

## Folder structure

```
.
├── README.md, LICENSE, requirements.txt
├── .env.example                 settings template: copy to .env
├── private_names.example.py     name-list template: copy to private_names.py
├── prepare/                     1. build the clip files from the workbook
├── tests/                       2. send clips to a model and save its answers
├── summaries/                   3. compare saved answers with the human codes
├── prompts/                     instructions given to the model
├── shared/                      modules the other scripts import
├── run/                         shell scripts that chain tests the way we ran them
├── servers/                     download and serve local models; mock server
└── extras/                      recording-to-transcript pipeline, not part of the emotion test
```

The work goes in three steps: `prepare/` then `tests/` then `summaries/`. Run every script from the repository root,
for example `python tests/oss_emotion_test.py`. The scripts create these folders at the root. None of them is in git:

| Folder | Content |
|---|---|
| `data/` | the workbook and the clip files built from it |
| `output/` | answers and summaries of the tests, one folder per run (`output/<TAG>/`) |
| `results/` | answers of the second model's baseline run |

## What is not in this repository

No student data is here, and none may be added. The following files are private. They are listed in `.gitignore` and
travel separately over a secure channel:

| File | Content |
|---|---|
| `data/ee_sheet.xlsx` | The EE coding workbook, downloaded as .xlsx. The scripts read two tabs: the coding tab (codes, coder notes, compared transcripts) and the last tab, "De-identified transcripts". |
| `private_names.py` | Names used for extra masking and for the left-over-name check. Template: `private_names.example.py`. |
| `prompts/prompt_v2_emotions.json`, `prompts/prompt_v3_emotions.json` | The emotion definitions used in our runs. They quote short student wording as examples. The copies in git (`*.public.json`) have those examples removed. |
| `data/manual.txt` | Text of the team's coding manual. Only the `EE_PROMPT=manual` condition needs it. |

Model answers (`output/`, `results/`) quote student talk and stay out of git as well.

Send student data only to a model server that your data agreement allows.

## Try it without real data

`prepare/make_demo_data.py` writes a made-up workbook in the same layout as the real one (130 clips built from word lists).
`servers/mock_server.py` stands in for a model and gives random answers that fit the answer format. Together they let you run
every step. The agreement numbers are chance level by construction.

```bash
pip install -r requirements.txt
cp .env.example .env
python prepare/make_demo_data.py          # data/ee_sheet.xlsx and private_names.py (placeholders)
python prepare/prepare_clips_meta.py      # data/clips_ee.json
python prepare/prepare_data.py            # data/clips.jsonl, data/splits.json
python prepare/prepare_trimmed.py         # data/clips_trimmed.jsonl
python prepare/wer_test.py                # data/clips_trimmed_hi.jsonl (calls no model without --run)
python servers/mock_server.py &           # stand-in model on port 8083
python tests/oss_emotion_test.py          # the baseline run: output/oss_emotion_test/all111.json
GEMMA_URL=http://127.0.0.1:8083/v1/chat/completions python tests/gemma_all111.py   # second model, here the same stand-in
python summaries/baseline_summary.py      # agreement with the human codes
```

## Run it with the real data

1. Put the workbook at `data/ee_sheet.xlsx` (or set `EE_SHEET` in `.env`), `private_names.py` at the root, and the two
   `prompt_v*_emotions.json` files in `prompts/`.
2. Copy `.env.example` to `.env` and set the model addresses and names.
3. Run the four preparation steps above (`prepare/prepare_clips_meta.py` to `prepare/wer_test.py`). They send nothing anywhere.
   `prepare_trimmed.py` and `wer_test.py` print "names left": the clips whose text still matches a name. It should be empty.
4. Run a test, for example `python tests/oss_emotion_test.py`. Answers are cached per clip, so a stopped run continues
   where it stopped. `--sizes` shows the prompt sizes and calls no model.
5. Run a summary script, for example `python summaries/baseline_summary.py` and then `python summaries/ci_summary.py`.

The preparation steps reproduce our data files exactly from the workbook snapshot of 2026-11-26:
130 coded clips, 111 with a human transcript, 91 with a Whisper word error rate (WER) of 30% or less, 20 above.

### What the scripts read in the workbook

Coding tab (default name `AI transcriptions comp_Joseph`; rows 1 to 4 are headers, one clip per row from row 5):

| Column | Content | Used for |
|---|---|---|
| E | Epistemic emotion code | the human label |
| G | Coder's reasoning | the reason shown with an example clip |
| H | Epistemic practice code | the reason shown with a no-emotion example |
| K | Recording setting | kept as `setting` |
| Q | Whisper transcript, colored. Grey words lie outside the passage that the human transcript covers. | keeping only the human-coded passage |
| R | Word counts "same / different / only human / only AI" | WER = (different + only human) / (same + different + only human) |
| W | Reviewer | marks a row as a clip |

Last tab (default name `De-identified transcripts`): `Row`, human transcript original and de-identified, Whisper transcript
original and de-identified. The model input is built from the de-identified Whisper text only.

## Settings (`.env`)

| Setting | Meaning | Default |
|---|---|---|
| `EE_SHEET`, `EE_CODES_TAB`, `EE_DEID_TAB` | Workbook path and the names of the two tabs | `data/ee_sheet.xlsx`, `AI transcriptions comp_Joseph`, `De-identified transcripts` |
| `OSS_URL`, `OSS_MODEL` | Main model (we used gpt-oss-120b) | `http://127.0.0.1:8083/v1/chat/completions`, `gpt-oss-120b-MXFP4` |
| `GEMMA_URL`, `GEMMA_MODEL` | Second model (Gemma 4 26B, thinking off) | port 8092 |
| `GLIMMER_URL`, `GLIMMER_MODEL` | Muse Glimmer, used in the one-emotion tests | port 1235 |
| `EMBED_URL` | Embedding server for `embedding_neighbors.py` and `goemo_*.py` | port 8095 |
| `API_KEY` | Sent as `Authorization: Bearer ...` if set | not set |
| `PY` | Python command used by the `.sh` scripts | `python3` |
| `MODELS_DIR`, `LLAMA_SERVER` | Model folder and llama.cpp server binary for the server scripts | see `run/env.sh` |

A value set on the command line wins over `.env`, for example `URL=... MODEL=... TAG=my_run python tests/oss_emotion_test.py`.
Requests use `temperature 0` and a JSON schema (`response_format`), plus llama.cpp's `cache_prompt`. A server that
rejects unknown fields needs that field removed.

## Scripts

### `prepare/`: data preparation (run in this order)

| Script | What it does | Writes |
|---|---|---|
| `prepare_clips_meta.py` | Groups sheet rows into clips and computes each clip's WER | `data/clips_ee.json` |
| `prepare_data.py` | Builds the 91 clips with WER of 30% or less, 11 fixed example clips and 8 sets of 10 | `data/clips.jsonl`, `data/splits.json` |
| `prepare_trimmed.py` | Keeps only the passage of the Whisper text that the human transcript covers | `data/clips_trimmed.jsonl` |
| `wer_test.py` | Builds the 20 clips with WER above 30% (`--run` also tests them with the second model) | `data/clips_trimmed_hi.jsonl` |
| `mask_manual.py` | Removes names and video file names from the coding manual | `data/manual_masked.txt` |
| `make_demo_data.py` | Writes the made-up workbook | `data/ee_sheet.xlsx` |

### `shared/` and `prompts/`

| File | Content |
|---|---|
| `common.py` | Settings, loading, the model call of the earlier scripts, scoring |
| `v3_test.py` | Prompt v3, the TF-IDF choice of example clips (`neighbours`), the example answers (`demo_answers`) |
| `type_test.py` | The baseline instructions and answer format (one label per clip) |
| `local_env.py` | Reads `.env` for the Python scripts (`run/env.sh` does the same for the shell scripts) |
| `prompt_v3_context.txt`, `prompt_v3_emotions.public.json` | Baseline prompt: context and decision rules, emotion definitions |
| `prompt_v2_context.txt`, `prompt_v2_emotions.public.json` | Earlier prompt, without decision rules |
| `prompt_v4_addendum.txt` | Extra three-part check added to the baseline prompt (v4) |
| `prompt_manual_summary.txt` | A summary of the coding manual, used as instructions |

### `tests/`: each calls a model and caches answers per clip

| Script | What it tests | Output |
|---|---|---|
| `oss_emotion_test.py` | The main test: one label per clip, all 111 clips. Baseline = prompt v3, 6 example clips chosen by TF-IDF similarity, temperature 0. Options by environment variable: `EE_PROMPT=v4/v2/manual/summary`, `EE_EXAMPLES=random/none/fixed`, `EE_SEED`, `EE_SET=low` (91 clips), `TAG`, `URL` or `PORT`, `MODEL`, `MAX_TOKENS`. | `output/<TAG>/all111.json` |
| `curiosity_test.py` | One emotion at a time, yes or no. `TARGET=Curiosity/Surprise/Confusion/Anxiety/Enjoyment`, `DEFS=one/all`, `REASONING`, `FLAT=1` (examples in one user message), `LIMIT`. | `output/<TAG>/results.json` |
| `gemma_test.py`, `gemma_all111.py` | The same baseline with the second model. `gemma_all111.py` writes the file the summaries read. | `results/<LOCAL_TAG>_all111.json` |
| `goemo_fewshot_test.py` | Examples from GoEmotions comments instead of our clips. Needs `goemo_pool.py` and `embedding_neighbors.py` first. | `output/<TAG>/all111.json` |
| `goemo_pool.py` | Builds the GoEmotions example pool with embeddings. Needs the LEC data of Liu et al. (2025) in `output/external/LLM-AGKA/goemotion/`. | `output/goemo_pool/pool.json` |
| `embedding_neighbors.py` | Calls the embedding server, no language model. Compares TF-IDF neighbours with embedding neighbours. | `output/embedding_neighbors/` |

### `summaries/`: read saved answers, call no model

| Script | Compares | Needs |
|---|---|---|
| `baseline_summary.py` | Baseline of both models: agreement, kappa, confusion table, per-label scores | `output/oss_emotion_test`, `results/gemma_rerun_all111.json` |
| `ci_summary.py` | 95% intervals for the baseline | `baseline_summary.py` |
| `random_summary.py` | TF-IDF examples against random examples | `run_random.sh` |
| `repeats_summary.py` | Repeated runs of both example conditions | `run_random.sh` and `run_condition.sh` |
| `goemo_summary.py` | GoEmotions examples against the baseline | `run_goemo.sh` |
| `curiosity_summary.py` | Curiosity-only prompt against the baseline, both models | `curiosity_test.py` runs |
| `design_summary.py` | Each design choice against the baseline: examples, instructions, one-emotion format | `run_ablation.sh`, `run_one_emotion*.sh` |

Clips coded Frustration (one in each WER set) are run but left out of scoring, so the main set has 90 scored clips.

### `run/` and `servers/`: shell scripts (zsh)

The scripts in `run/` chain the Python scripts the way we ran them on our lab iMac. Call them from anywhere, for example `run/run_v4.sh`. Parts of them are specific to that computer
(macOS `launchctl`, `vm_stat`, `caffeinate`, the always-on gpt-oss service). Read them before use, or run the Python
scripts directly.

| Script | Runs |
|---|---|
| `run_v4.sh` | v4 prompt, both models |
| `run_random.sh` | Random examples, both models |
| `run_condition.sh tfidf N`, `run_condition.sh random N` | One repeat of an example condition, both models |
| `nightly_repeats.sh` | Takes the next line of `output/nightly/queue.txt` and runs it with `run_condition.sh` |
| `run_goemo.sh` | GoEmotions examples, both models |
| `run_ablation.sh` | Whole manual, manual summary, no examples, fixed examples, v2 prompt. Starts the main model with a 20,480-token context for the manual. |
| `run_one_emotion.sh`, `run_one_emotion_glimmer.sh` | The five one-emotion tests with the main model and with Muse Glimmer |
| `servers/serve_models.sh`, `servers/download_models.sh` | Download the GGUF models and serve them with llama.cpp |
| `servers/local_llm/setup.sh`, `servers/local_llm/start.sh` | Build llama.cpp, download the second model and serve it on port 8092 |
| `servers/mock_server.py` | The stand-in model for trying the scripts |

### `extras/`: not part of the emotion test

`extras/pipeline.py` cuts a recording into 30-second chunks and transcribes them with Whisper on the same computer. It needs
`imageio-ffmpeg` and `faster-whisper` (and `speechbrain`, `scikit-learn`, `soundfile`, `torch` for the optional speaker step).

## Result files

`output/<TAG>/all111.json` holds one row per clip: `id`, `set` (`wer<=30` or `wer>30`), `wer`, `emotions` (human codes),
`pred_type` (the model's label), `reason`, `rationale` (quotes), `examples` (ids of the example clips), `usage`, `sec`.
These files quote student talk. Keep them with the data.

## License

MIT, see `LICENSE`. The license covers the code in this repository. It gives no right to the ELEVATE data.
