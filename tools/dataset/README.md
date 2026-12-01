# Dataset pipeline

These scripts turn raw recordings (phone videos, teleprompter takes, finished reels) into the LJSpeech dataset the training uses: `wavs/` plus `metadata.csv`.

## Setup
```bash
pip install sherpa-onnx soundfile librosa num2words "audio-separator[cpu]" onnxruntime
./download_models.sh                                   # ASR, VAD, speaker and vocal-separation models
python make_ref.py ~/Movies/Systems__first/voice_dataset/wavs   # your voice fingerprint (stays local)
```

## Run
```bash
# 1. audio out of each video
for f in /path/to/videos/*; do ffmpeg -v error -i "$f" -vn -ac 1 -ar 44100 "audio/$(basename "${f%.*}").flac"; done
# 2. clips + transcripts
python runall.py audio/ ds_new
```

## What each clip goes through
1. **Music removal:** recordings with a low dynamic range (music or steady noise under the voice) are cleaned with UVR Kim_Vocal_2 first.
2. **Cutting:** Silero VAD finds speech, Parakeet word timestamps place the cuts at pauses, and clips come out at 2–12 s.
3. **Transcripts:** each clip is transcribed by Parakeet-TDT and by Whisper small.en. It's kept only if they agree (≥90% of words after spelling out numbers).
4. **Voice check:** speaker similarity to `ref.npy` must be at least 0.5. Same voice in a different room scores around 0.55–0.8; another person scores below 0.4.
5. **Other filters:** clips with filler words, an odd speaking rate or noise are dropped, and so are earlier takes of a line repeated in the same recording.

`aggregate.py` is the one-off script that merged the November 2026 runs into the final dataset. It's kept for reference, and its folder names are specific to that run.

`extract_voice_simple.py` is a simpler single-model version (faster-whisper, word confidence) that runs anywhere.
