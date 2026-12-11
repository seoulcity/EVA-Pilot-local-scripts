"""mp4 -> 30s chunks (3s overlap) -> audio + frames every 5s -> diarized transcript, all on this computer.

Usage:
  python extras/pipeline.py setup                   # one time: download the speech models into models/
  python extras/pipeline.py prepare [--limit N]     # split, extract audio, extract frames, write manifest
  python extras/pipeline.py transcribe [--limit N]  # Whisper per chunk (cached), write transcripts (no speaker labels)
  python extras/pipeline.py speakers                # optional, experimental: add speaker labels to the transcripts
  python extras/pipeline.py all [--limit N]
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]     # repository root: the mp4, output/, models/

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
CHUNK_SEC = 30
OVERLAP_SEC = 3
STRIDE_SEC = CHUNK_SEC - OVERLAP_SEC
FRAME_EVERY_SEC = 5
OUT = ROOT / "output"
MODELS = ROOT / "models"
WHISPER = "large-v3-turbo"                      # faster-whisper (CTranslate2), CPU, 8-bit
SPEAKER = "speechbrain/spkrec-ecapa-voxceleb"   # speaker embeddings, clustered per chunk
SPEAKER_DISTANCE = 0.7                          # cosine distance above which two segments are different speakers


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"ffmpeg failed: {' '.join(map(str, cmd))}\n{r.stderr[-1500:]}")
    return r.stderr


def find_video():
    vids = sorted(ROOT.glob("*.mp4"))
    if not vids:
        sys.exit("no mp4 in project root")
    return vids[0]


def duration(path):
    err = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err).groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def prepare(limit):
    video = find_video()
    total = duration(video)
    starts = []
    t = 0.0
    while t < total - OVERLAP_SEC:  # a tail shorter than the overlap is already covered
        starts.append(t)
        t += STRIDE_SEC
    if limit:
        starts = starts[:limit]

    for d in ("video", "audio", "frames"):
        (OUT / d).mkdir(parents=True, exist_ok=True)

    manifest = {"source": video.name, "duration": total, "chunk_sec": CHUNK_SEC,
                "overlap_sec": OVERLAP_SEC, "chunks": []}
    for i, start in enumerate(starts):
        length = min(CHUNK_SEC, total - start)
        cid = f"chunk_{i:04d}"
        vpath, apath = OUT / "video" / f"{cid}.mp4", OUT / "audio" / f"{cid}.wav"
        print(f"[{i + 1}/{len(starts)}] {cid} start={start:.0f}s len={length:.1f}s", flush=True)

        # re-encode (not stream copy) so cuts are frame-accurate rather than keyframe-aligned
        run([FFMPEG, "-y", "-ss", str(start), "-i", str(video), "-t", str(length),
             "-vf", "scale=-2:720", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
             "-c:a", "aac", str(vpath)])
        run([FFMPEG, "-y", "-i", str(vpath), "-vn", "-ac", "1", "-ar", "16000", str(apath)])

        frames = []
        k = 0
        while k * FRAME_EVERY_SEC < length:
            off = k * FRAME_EVERY_SEC
            fpath = OUT / "frames" / f"{cid}_t{off:02d}.jpg"
            run([FFMPEG, "-y", "-ss", str(off), "-i", str(vpath), "-frames:v", "1", "-q:v", "2", str(fpath)])
            frames.append({"offset_sec": off, "abs_sec": start + off, "path": str(fpath.relative_to(ROOT))})
            k += 1

        manifest["chunks"].append({
            "id": cid, "start_sec": start, "end_sec": start + length,
            "video": str(vpath.relative_to(ROOT)), "audio": str(apath.relative_to(ROOT)),
            "frames": frames,
        })
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"manifest: {OUT / 'manifest.json'}")


# Whisper (CTranslate2) and the speaker model (PyTorch) each bring their own OpenMP runtime and cannot share a
# process on this computer, so speaker labeling is a separate step: python extras/pipeline.py speakers
def offline(download):
    if not download:
        os.environ["HF_HUB_OFFLINE"] = "1"   # models come from models/ only; no network use while transcribing
    os.environ.setdefault("HF_HOME", str(MODELS / "hf"))


def load_whisper(download=False):
    offline(download)
    from faster_whisper import WhisperModel
    return WhisperModel(WHISPER, device="cpu", compute_type="int8", download_root=str(MODELS / "whisper"),
                        local_files_only=not download)


def load_speaker(download=False):
    offline(download)
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(source=SPEAKER, savedir=str(MODELS / "spkrec-ecapa-voxceleb"),
                                          run_opts={"device": "cpu"})


def speaker_step(*args):
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "speakers", *args])
    if r.returncode != 0:
        sys.exit("speaker step failed")


def label_speakers(speaker, wav_path, segments):
    """SPEAKER_00, SPEAKER_01, ... per segment: one voice embedding per segment, clustered by cosine distance."""
    import numpy as np
    import soundfile as sf
    import torch
    from sklearn.cluster import AgglomerativeClustering

    audio, sr = sf.read(str(wav_path), dtype="float32")
    emb = {}
    for i, seg in enumerate(segments):
        piece = audio[int(seg["start"] * sr):int(seg["end"] * sr)]
        if len(piece) >= sr // 2:   # under half a second is too short for a stable embedding
            with torch.no_grad():
                emb[i] = speaker.encode_batch(torch.from_numpy(piece)[None]).squeeze().numpy()
    labels = {}
    if len(emb) == 1:
        labels = {next(iter(emb)): 0}
    elif emb:
        ids = sorted(emb)
        found = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                        distance_threshold=SPEAKER_DISTANCE).fit_predict(np.stack([emb[i] for i in ids]))
        order = {}   # number speakers in order of first appearance
        for i, c in zip(ids, found):
            labels[i] = order.setdefault(c, len(order))
    for i in range(len(segments)):   # a segment too short to embed takes the label of the nearest labeled one
        if i not in labels:
            near = min(labels, key=lambda j: abs(j - i)) if labels else None
            labels[i] = labels[near] if near is not None else 0
    return [f"SPEAKER_{labels[i]:02d}" for i in range(len(segments))]


def speakers(download):
    """Optional and experimental: adds SPEAKER_nn labels to the finished transcripts, then rebuilds the merged file.
    On short, noisy classroom segments the voice embeddings do not separate speakers reliably; check before use."""
    speaker = load_speaker(download)
    if not (OUT / "manifest.json").exists():
        return
    manifest = json.loads((OUT / "manifest.json").read_text())
    done = []
    for c in manifest["chunks"]:
        raw_path = OUT / "transcripts" / f"{c['id']}.json"
        if not raw_path.exists():
            continue
        result = json.loads(raw_path.read_text())
        segments = result["segments"]
        for seg, who in zip(segments, label_speakers(speaker, ROOT / c["audio"], segments)):
            seg["speaker"] = who
            for w in seg["words"]:
                w["speaker"] = who
        result["num_speakers"] = len({s["speaker"] for s in segments})
        raw_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        done.append(c)
        print(f"{c['id']}: {result['num_speakers']} speaker label(s)", flush=True)
    merge(done)
    print("note: speaker labels are per-chunk (SPEAKER_00 in chunk A != SPEAKER_00 in chunk B)")


def transcribe(limit):
    manifest = json.loads((OUT / "manifest.json").read_text())
    (OUT / "transcripts").mkdir(exist_ok=True)
    chunks = manifest["chunks"][:limit] if limit else manifest["chunks"]
    whisper = None
    for c in chunks:
        raw_path = OUT / "transcripts" / f"{c['id']}.json"
        if raw_path.exists():
            print(f"{c['id']}: cached")
            continue
        if whisper is None:
            whisper = load_whisper()
        print(f"{c['id']}: transcribing", flush=True)
        found, info = whisper.transcribe(str(ROOT / c["audio"]), language="en", word_timestamps=True)
        segments = [{"start": s.start, "end": s.end, "duration": s.end - s.start, "text": s.text.strip(),
                     "avg_logprob": s.avg_logprob, "speaker": None,
                     "words": [{"start": w.start, "end": w.end, "word": w.word, "probability": w.probability}
                               for w in (s.words or [])]} for s in found]
        raw_path.write_text(json.dumps({"language": info.language, "num_speakers": None, "segments": segments},
                                       indent=2, ensure_ascii=False))
    merge(chunks)


def merge(chunks):
    # merged, absolute-time view linking each segment back to its chunk and frames
    merged = []
    for c in chunks:
        raw = json.loads((OUT / "transcripts" / f"{c['id']}.json").read_text())
        for seg in raw.get("segments", []):
            merged.append({
                "chunk": c["id"],
                "speaker": seg.get("speaker"),
                "abs_start": c["start_sec"] + seg["start"],
                "abs_end": c["start_sec"] + seg["end"],
                "text": seg.get("text", "").strip(),
            })
    merged.sort(key=lambda s: s["abs_start"])
    (OUT / "transcript_merged.json").write_text(json.dumps(merged, indent=2, ensure_ascii=False))
    print(f"merged: {len(merged)} segments -> {OUT / 'transcript_merged.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["setup", "prepare", "transcribe", "speakers", "all"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--download", action="store_true", help="speakers: fetch the speaker model first")
    a = ap.parse_args()
    if a.stage == "setup":
        load_whisper(download=True)
        speaker_step("--download")
        print(f"models ready in {MODELS}")
    if a.stage == "speakers":
        speakers(a.download)
    if a.stage in ("prepare", "all"):
        prepare(a.limit)
    if a.stage in ("transcribe", "all"):
        transcribe(a.limit)
