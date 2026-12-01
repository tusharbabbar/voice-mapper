---
name: my-voice-tts
description: Turn text or a Systems__first reel script into speech in Tushar's own voice using the fine-tuned voice-mapper model. Use for voiceovers, "say this in my voice", "make the VO".
---

# Text to speech in Tushar's voice

Uses the exported model in `models/tushar/` and `scripts/speak.py` from this repo.

## Before generating

- **Model:** `models/tushar/` must contain `model.pt`, `vocab.txt`, `vocos/config.yaml`, `vocos/pytorch_model.bin`, `ref.wav` and `ref.txt`.
  - If it's missing, the model hasn't been trained or downloaded yet. Training runs on Colab; see `colab/voice_mapper_colab.ipynb`. The finished model is at `My Drive/voice-mapper/output/tushar.tar.gz`; unpack it with `tar -xzf tushar.tar.gz -C models`.
  - Don't try to train locally: the Mac has no NVIDIA GPU.
- **Environment:** `~/f5-venv`. If it doesn't exist, create it:
  ```bash
  python3 -m venv ~/f5-venv && ~/f5-venv/bin/pip install f5-tts num2words
  ```

## 1. Turn the input into plain spoken text

- **For a Systems__first script**, keep only what is spoken:
  - Take the `audio:` lines, or the "Spoken script only" section if the doc has one.
  - Drop timestamps like `(0:12)`, `[VISUAL: ...]` blocks, captions and tags.
  - Remove markdown emphasis.
  - Pause marks: `///` becomes a full stop and `//` a comma, unless punctuation is already there.
- **Keep the wording exactly** as written.
- **Numbers can stay as digits.** `speak.py` spells them out the way the training text was written.
- **Unusual names or acronyms:** ask once how Tushar says them, then write them phonetically ("Q K V", "Word to Vec").
- **Save and show:** write the result to `out/<name>.txt` and show it to Tushar before generating.

## 2. Generate

```bash
~/f5-venv/bin/python scripts/speak.py -f out/<name>.txt -o ~/Movies/Systems__first/voiceovers/<name>.wav
```
This uses the Mac's GPU, through PyTorch's Metal backend (MPS).

**Options:**
- `--speed 0.9` or `--speed 1.1` for slower or faster speech.
- `--seed N` repeats the same take. The seed of every run is printed, so note it.
- `--ref <clip.wav> --ref-text "<exact words>"` changes the delivery. Pick a clean 5–10 s clip from `~/Movies/Systems__first/voice_dataset/wavs/`; its exact words are in `metadata.csv`, column 2.
- `--steps 16` for a quick draft; the default of 32 is for the final.

## 3. Deliver

- Give the file's path and the seed, and offer one alternative take (a different seed or reference clip).
- You can't hear the audio, so ask Tushar to listen rather than describing it.
- If the voiceover goes into a published reel, remind him once that the AI label applies.
- The base model's licence is non-commercial (CC-BY-NC). Mention it if he asks about monetised use.
