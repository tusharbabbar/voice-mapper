#!/usr/bin/env python3
"""
Extract training clips of your voice from videos -> LJSpeech dataset.

For each video:  audio out (ffmpeg) -> optional music removal (UVR Kim_Vocal_2)
-> transcription with word timestamps (faster-whisper) -> cut at pauses into 2-12 s clips
-> drop shaky clips (low-confidence words, odd speaking rate, cut-off takes)
-> 22,050 Hz mono 16-bit wavs + metadata.csv rows appended to the dataset.

Re-running is safe: videos already processed are skipped (processed.json).

Setup (once):
    brew install ffmpeg
    python3 -m venv ~/voice-venv && source ~/voice-venv/bin/activate
    pip install faster-whisper soundfile numpy librosa num2words
    pip install "audio-separator[cpu]"        # only needed for --separate

Usage:
    python extract_voice.py ~/path/to/videos
    python extract_voice.py ~/path/to/videos --separate        # videos with music / SFX
    python extract_voice.py ~/path/to/videos --dry-run         # report only, write nothing
"""
import argparse, csv, difflib, json, os, re, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".m4a", ".wav", ".mp3", ".aac"}
SR_OUT = 22050


# ---------- text ----------
def normalize(text: str) -> str:
    """Spoken form for the 3rd metadata column: digits -> words, symbols spelled out."""
    from num2words import num2words

    def num(m):
        s = m.group(0)
        if s.endswith("%"):
            v = s[:-1].replace(",", "")
            return num2words(float(v) if "." in v else int(v)) + " percent"
        suf = re.search(r"(st|nd|rd|th)$", s)
        n = s[: suf.start()] if suf else s
        n = n.replace(",", "")
        if re.fullmatch(r"(19|20)\d\d", n) and not suf:
            return num2words(int(n), to="year")
        if "." in n:
            return num2words(float(n))
        return num2words(int(n), to="ordinal" if suf else "cardinal")

    t = re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?(%|st|nd|rd|th)?", num, text)
    t = t.replace("&", " and ").replace("-", " ").replace(" thousand,", " thousand")
    return re.sub(r"\s+", " ", t).strip()


# ---------- audio ----------
def extract_audio(video: Path, out_wav: Path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn",
                    "-ac", "1", "-ar", "44100", "-af", "highpass=f=70", str(out_wav)], check=True)


def separate_vocals(wav: Path, workdir: Path, model_dir: Path) -> Path:
    from audio_separator.separator import Separator
    sep = Separator(model_file_dir=str(model_dir), output_dir=str(workdir), output_single_stem="Vocals")
    sep.load_model("Kim_Vocal_2.onnx")        # downloaded on first use
    out = sep.separate(str(wav))[0]
    return workdir / Path(out).name


def write_clip(x, sr, start, end, path: Path):
    import librosa
    seg = x[int(start * sr): int(end * sr)].astype(np.float32)
    seg = librosa.resample(seg, orig_sr=sr, target_sr=SR_OUT)
    fade = int(0.01 * SR_OUT)
    seg[:fade] *= np.linspace(0, 1, fade); seg[-fade:] *= np.linspace(1, 0, fade)
    rms = np.sqrt(np.mean(seg ** 2)) + 1e-9
    seg *= 10 ** (-20 / 20) / rms                 # all clips at about -20 dBFS RMS
    seg *= min(1.0, 0.89 / (np.abs(seg).max() + 1e-9))   # peak <= -1 dBFS
    sf.write(str(path), seg, SR_OUT, subtype="PCM_16")


# ---------- transcription ----------
def transcribe(model, wav: Path, language: str):
    segs, _ = model.transcribe(str(wav), language=language, word_timestamps=True,
                               vad_filter=True, vad_parameters={"min_silence_duration_ms": 250},
                               condition_on_previous_text=False, beam_size=5)
    words = []
    for s in segs:
        for w in (s.words or []):
            words.append({"w": w.word.strip(), "s": w.start, "e": w.end, "p": w.probability})
    return [w for w in words if w["w"]]


# ---------- segmentation ----------
def make_clips(words, a):
    """Group words into clips, cutting at pauses. Prefer sentence ends, never cut mid-word."""
    clips, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        gap = (nxt["s"] - w["e"]) if nxt else 9.0
        dur = cur[-1]["e"] - cur[0]["s"]
        sentence_end = w["w"][-1:] in ".?!"
        cut = (gap >= a.max_pause                                   # long pause: always cut
               or (dur >= a.min_len and gap >= a.min_pause and (sentence_end or dur >= a.max_len * 0.7))
               or (nxt and nxt["e"] - cur[0]["s"] > a.max_len and gap >= 0.12))
        if cut or nxt is None:
            clips.append(cur); cur = []
    return clips


def judge(clip, a):
    """Return (ok, reason)."""
    text = " ".join(w["w"] for w in clip)
    dur = clip[-1]["e"] - clip[0]["s"]
    n = len(clip)
    probs = [w["p"] for w in clip]
    if dur < a.min_len: return False, "too short"
    if dur > a.max_len + 3: return False, "too long (no pause to cut at)"
    if min(probs) < a.min_word_prob: return False, f"unclear word ({min(probs):.2f})"
    if np.mean(probs) < a.min_mean_prob: return False, f"low confidence ({np.mean(probs):.2f})"
    rate = n / dur
    if not 1.3 <= rate <= 4.5: return False, f"odd speaking rate ({rate:.1f} w/s)"
    if re.search(r"\b(um+|uh+|erm|hmm)\b", text.lower()): return False, "filler"
    if text[-1:] in ",-" or text.endswith("..."): return False, "cut-off / unfinished"
    return True, ""


def drop_retakes(kept):
    """Same line said twice -> keep the later take (usually the good one)."""
    out = []
    for i, c in enumerate(kept):
        t = c["text"].lower()
        later = any(difflib.SequenceMatcher(None, t, d["text"].lower()).ratio() > 0.8 for d in kept[i + 1:i + 6])
        if not later: out.append(c)
    return out


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", type=Path, help="folder of videos (searched recursively) or a single file")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent,
                    help="dataset folder (default: the voice_dataset folder this script sits in)")
    ap.add_argument("--separate", action="store_true", help="remove music/SFX first (for edited videos)")
    ap.add_argument("--model", default="large-v3", help="whisper model: large-v3 (best), medium.en, small.en")
    ap.add_argument("--language", default="en")
    ap.add_argument("--keep-retakes", action="store_true", help="keep every take of a repeated line")
    ap.add_argument("--min-len", type=float, default=2.0)
    ap.add_argument("--max-len", type=float, default=12.0)
    ap.add_argument("--min-pause", type=float, default=0.25)
    ap.add_argument("--max-pause", type=float, default=0.8)
    ap.add_argument("--min-word-prob", type=float, default=0.35)
    ap.add_argument("--min-mean-prob", type=float, default=0.75)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    from faster_whisper import WhisperModel
    out = a.out; wavs = out / "wavs"; wavs.mkdir(parents=True, exist_ok=True)
    meta, detail, done_f = out / "metadata.csv", out / "clips_detail.csv", out / "processed.json"
    done = json.loads(done_f.read_text()) if done_f.exists() else {}
    existing = [p.stem for p in wavs.glob("sf_*.wav")]
    next_id = max([int(s[3:]) for s in existing] + [0]) + 1

    vids = [a.videos] if a.videos.is_file() else sorted(
        p for p in a.videos.rglob("*") if p.suffix.lower() in VIDEO_EXT and not p.name.startswith("."))
    vids = [v for v in vids if str(v.resolve()) not in done]
    if not vids:
        print("Nothing new to process."); return
    print(f"{len(vids)} new file(s). Loading whisper '{a.model}' (first run downloads it)...")
    model = WhisperModel(a.model, device="auto", compute_type="int8")

    new_detail = not detail.exists()
    with tempfile.TemporaryDirectory() as tmp, \
         open(meta, "a") as mf, open(detail, "a", newline="") as df:
        dw = csv.writer(df)
        if new_detail:
            dw.writerow(["id", "text", "normalized_text", "source_video", "start_s", "end_s", "duration_s"])
        tmp = Path(tmp)
        for v in vids:
            print(f"\n== {v.name}")
            wav = tmp / "audio.wav"
            try:
                extract_audio(v, wav)
            except subprocess.CalledProcessError:
                print("   no audio track, skipped"); continue
            src = separate_vocals(wav, tmp, out / ".models") if a.separate else wav
            x, sr = sf.read(str(src))
            if x.ndim > 1: x = x.mean(1)
            words = transcribe(model, src, a.language)
            kept, dropped = [], {}
            for c in make_clips(words, a):
                ok, why = judge(c, a)
                text = " ".join(w["w"] for w in c)
                if ok:
                    kept.append({"text": text, "s": max(0, c[0]["s"] - 0.15), "e": min(len(x) / sr, c[-1]["e"] + 0.2)})
                else:
                    dropped[why.split(" (")[0]] = dropped.get(why.split(" (")[0], 0) + 1
            if not a.keep_retakes:
                before = len(kept); kept = drop_retakes(kept)
                if before - len(kept): dropped["earlier take of a repeated line"] = before - len(kept)
            mins = sum(c["e"] - c["s"] for c in kept) / 60
            print(f"   kept {len(kept)} clips ({mins:.1f} min); dropped: {dropped or 'none'}")
            if a.dry_run:
                for c in kept[:5]: print("   +", c["text"])
                continue
            for c in kept:
                cid = f"sf_{next_id:04d}"; next_id += 1
                write_clip(x, sr, c["s"], c["e"], wavs / f"{cid}.wav")
                norm = normalize(c["text"])
                mf.write(f"{cid}|{c['text']}|{norm}\n")
                dw.writerow([cid, c["text"], norm, v.name, f"{c['s']:.2f}", f"{c['e']:.2f}", f"{c['e'] - c['s']:.2f}"])
            mf.flush(); df.flush()
            done[str(v.resolve())] = {"clips": len(kept)}
            done_f.write_text(json.dumps(done, indent=1))

    total = sum(sf.info(str(p)).duration for p in wavs.glob("sf_*.wav")) / 60
    print(f"\nDataset now: {len(list(wavs.glob('sf_*.wav')))} clips, {total:.1f} min -> {out}")


if __name__ == "__main__":
    sys.exit(main())
