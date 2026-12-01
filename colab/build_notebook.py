"""Builds colab/voice_mapper_colab.ipynb from the cells below. Run: python colab/build_notebook.py"""
import json
from pathlib import Path

CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))


md(r"""
# voice-mapper: fine-tune F5-TTS on your voice (free, on Google Colab)

**Before running:**
1. **GPU:** Runtime → Change runtime type → **T4 GPU** → Save.
2. **Dataset:** in Google Drive, make a folder `voice-mapper` and upload `voice_dataset_kaggle.zip` into it, so it sits at `My Drive/voice-mapper/voice_dataset_kaggle.zip`.

Then **Runtime → Run all**, and click **Allow** when Colab asks for Drive access.

**Where things go:**
- Everything is saved to `My Drive/voice-mapper/`: checkpoints, `samples/`, `train.log` and the final `tushar.tar.gz`.
- If Colab disconnects, run all again and training resumes from the last checkpoint.
- Keep this tab open while it trains.
""")

code(r"""
# ---- Settings ----
VOICE_NAME       = "tushar"
REF_ID           = "sf_0327"   # dataset clip used as the default reference voice ("" = first clean 5-10 s clip)
DRIVE_DIR        = "/content/drive/MyDrive/voice-mapper"
DATASET_ZIP      = f"{DRIVE_DIR}/voice_dataset_kaggle.zip"
EPOCHS           = 60          # passes over the data; also stops at TIME_LIMIT_HOURS
BATCH_FRAMES     = 3200        # audio frames per batch (~94 per second of audio); lower if out of memory
LEARNING_RATE    = 1e-5
WARMUP_UPDATES   = 500
SAVE_EVERY       = 500         # audio sample every N updates
LAST_EVERY       = 500         # save the resumable checkpoint (model_last.pt, ~5 GB on Drive) every N updates
TIME_LIMIT_HOURS = 11          # stop before Colab's ~12 h session cap and export
F5_COMMIT        = "600e5fdfbf319f84735557aca80a7aaf60d487e6"

import os, time
T0 = time.time()
F5_DIR = "/content/F5-TTS"
""")

code(r"""
# ---- Connect Google Drive and check the GPU ----
from google.colab import drive
drive.mount("/content/drive")
import torch
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> T4 GPU, then Run all again."
print("GPU:", torch.cuda.get_device_name(0))
assert os.path.exists(DATASET_ZIP), f"Upload voice_dataset_kaggle.zip to {DATASET_ZIP} in Google Drive first."
WORK = f"{DRIVE_DIR}/output"; os.makedirs(WORK, exist_ok=True)
""")

code(r"""
# ---- Unpack the dataset ----
import subprocess, sys, glob
from pathlib import Path
def sh(cmd):
    print("$", cmd); subprocess.run(cmd, shell=True, check=True)
if not glob.glob("/content/data/**/metadata.csv", recursive=True):
    sh(f"mkdir -p /content/data && unzip -q -o '{DATASET_ZIP}' -d /content/data")
DATASET_DIR = Path(sorted(glob.glob("/content/data/**/metadata.csv", recursive=True), key=len)[0]).parent
print("Dataset:", DATASET_DIR, sum(1 for l in open(DATASET_DIR / "metadata.csv") if "|" in l), "clips")
""")

code(r"""
# ---- Install F5-TTS (pinned); keep checkpoints on Drive so a disconnect can resume ----
if not os.path.isdir(f"{F5_DIR}/.git"):
    sh(f"git clone -q https://github.com/SWivid/F5-TTS {F5_DIR}")
sh(f"git -C {F5_DIR} checkout -q {F5_COMMIT}")
sh(f"{sys.executable} -m pip install -q -e {F5_DIR}")
CKPT_DRIVE = f"{DRIVE_DIR}/ckpts/{VOICE_NAME}"; os.makedirs(CKPT_DRIVE, exist_ok=True)
os.makedirs(f"{F5_DIR}/ckpts", exist_ok=True)
CKPT_DIR = f"{F5_DIR}/ckpts/{VOICE_NAME}"
if not os.path.islink(CKPT_DIR):
    sh(f"rm -rf {CKPT_DIR} && ln -s '{CKPT_DRIVE}' {CKPT_DIR}")
print("checkpoints on Drive:", sorted(os.listdir(CKPT_DRIVE)))
""")

code(r"""
# ---- Prepare the data (F5-TTS CSV -> arrow) ----
import csv, wave
def secs(p):
    with wave.open(str(p)) as w: return w.getnframes() / w.getframerate()
rows, total = [], 0.0
for line in open(DATASET_DIR / "metadata.csv", encoding="utf-8"):
    parts = line.rstrip("\n").split("|")
    if len(parts) < 2: continue
    cid, text = parts[0].strip(), (parts[2] if len(parts) > 2 else parts[1]).strip()   # normalized text
    wav = DATASET_DIR / "wavs" / f"{cid}.wav"
    if not text or not wav.exists(): continue
    s = secs(wav)
    if 1.0 <= s <= 30.0:
        rows.append((str(wav), text.replace("|", " "))); total += s
os.makedirs("/content/prep", exist_ok=True)
CSV_PATH = f"/content/prep/{VOICE_NAME}.csv"
with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter="|", quoting=csv.QUOTE_NONE, escapechar="\\")
    w.writerow(["audio_file", "text"]); w.writerows(rows)
print(f"{len(rows)} clips, {total/60:.1f} min")
PREP_DIR = f"{F5_DIR}/data/{VOICE_NAME}_pinyin"
sh(f"{sys.executable} {F5_DIR}/src/f5_tts/train/datasets/prepare_csv_wavs.py {CSV_PATH} {PREP_DIR}")
""")

code(r"""
# ---- Fine-tune (stops itself at TIME_LIMIT_HOURS) ----
import signal
LOG = f"{WORK}/train.log"
launch = "accelerate launch --mixed_precision fp16 --num_processes 1"
cmd = (f"cd {F5_DIR} && {launch} src/f5_tts/train/finetune_cli.py --exp_name F5TTS_v1_Base --finetune "
       f"--dataset_name {VOICE_NAME} --tokenizer pinyin --learning_rate {LEARNING_RATE} "
       f"--batch_size_type frame --batch_size_per_gpu {BATCH_FRAMES} --max_samples 64 --epochs {EPOCHS} "
       f"--num_warmup_updates {WARMUP_UPDATES} --save_per_updates {SAVE_EVERY} --last_per_updates {LAST_EVERY} "
       f"--keep_last_n_checkpoints 0 --log_samples")
print(cmd)
deadline = T0 + TIME_LIMIT_HOURS * 3600
with open(LOG, "a") as log:
    proc = subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    last_print = 0
    while proc.poll() is None:
        time.sleep(30)
        if time.time() - last_print > 600:          # progress every 10 min
            last_print = time.time()
            tail = open(LOG, errors="ignore").read()[-400:].replace("\r", "\n").strip().splitlines()
            print(f"[{(time.time()-T0)/3600:.1f} h] {tail[-1][:200] if tail else ''}", flush=True)
        if time.time() > deadline:
            print("Time limit reached; stopping training (latest model_last.pt will be exported).")
            os.killpg(proc.pid, signal.SIGINT); time.sleep(60)
            if proc.poll() is None: os.killpg(proc.pid, signal.SIGKILL)
            break
print("training exit code:", proc.returncode)
print(open(LOG, errors="ignore").read()[-1500:])
""")

code(r"""
# ---- Copy audio samples to Output ----
import shutil
os.makedirs(f"{WORK}/samples", exist_ok=True)
for f in sorted(glob.glob(f"{CKPT_DIR}/samples/*.wav")):
    shutil.copy(f, f"{WORK}/samples/")
print(sorted(os.listdir(f"{WORK}/samples"))[-6:])
print("checkpoints:", sorted(os.listdir(CKPT_DIR)))
""")

code(r"""
# ---- Export a self-contained model folder -> Output/<VOICE_NAME>.tar.gz ----
# Uses the "online" weights: F5-TTS's EMA copy (beta 0.9999, every 10 steps) is still mostly the base
# model after a short fine-tune, and the training samples above were made with the online weights.
from huggingface_hub import hf_hub_download
EXPORT_CKPT = "model_last.pt"          # or e.g. "model_2000.pt" after listening to samples/
OUT = f"/content/export/{VOICE_NAME}"
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(f"{OUT}/vocos")
ck = torch.load(f"{CKPT_DIR}/{EXPORT_CKPT}", map_location="cpu", weights_only=True)
sd = {"ema_model." + k: (v.half() if torch.is_floating_point(v) else v) for k, v in ck["model_state_dict"].items()}
torch.save({"ema_model_state_dict": sd}, f"{OUT}/model.pt"); del ck, sd
print("exported update", torch.load(f"{CKPT_DIR}/{EXPORT_CKPT}", map_location="cpu", weights_only=True).get("update"))
shutil.copy(f"{PREP_DIR}/vocab.txt", f"{OUT}/vocab.txt")
for f in ("config.yaml", "pytorch_model.bin"):
    shutil.copy(hf_hub_download("charactr/vocos-mel-24khz", f), f"{OUT}/vocos/{f}")
meta = [l.rstrip("\n").split("|") for l in open(DATASET_DIR / "metadata.csv", encoding="utf-8") if "|" in l]
pick = next((r for r in meta if r[0] == REF_ID), None) if REF_ID else None
if pick is None:
    pick = next(r for r in meta if 5 <= secs(DATASET_DIR / "wavs" / f"{r[0]}.wav") <= 10 and r[1].strip()[-1:] in ".?!")
shutil.copy(DATASET_DIR / "wavs" / f"{pick[0]}.wav", f"{OUT}/ref.wav")
open(f"{OUT}/ref.txt", "w").write(pick[1].strip() + "\n")
sh(f"tar -czf {WORK}/{VOICE_NAME}.tar.gz -C /content/export {VOICE_NAME}")
print(f"Done in {(time.time()-T0)/3600:.1f} h -> Output: {VOICE_NAME}.tar.gz, samples/, train.log")
""")

md(r"""
## Next
1. **Listen:** in Google Drive, open `voice-mapper/output/samples/` and play `update_*_gen.wav` (the model) next to `update_*_ref.wav` (the real clip).
2. **Download** `voice-mapper/output/tushar.tar.gz` and unpack it into `voice-mapper/models/` on your Mac.
3. **Generate:** `python scripts/speak.py "Hello" -o out/hello.wav`.

When you're happy with the model, delete `voice-mapper/ckpts/` in Drive to free about 7 GB.
""")
nb = {
    "cells": [
        ({"cell_type": "markdown", "metadata": {}, "source": s} if t == "markdown" else
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
        for t, s in CELLS
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU", "colab": {"gpuType": "T4"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}
out = Path(__file__).with_name("voice_mapper_colab.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
