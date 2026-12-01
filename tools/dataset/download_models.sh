#!/usr/bin/env bash
# Models used by the dataset pipeline (all from GitHub releases). ~1 GB.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p models; cd models
R=https://github.com/k2-fsa/sherpa-onnx/releases/download
for f in sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8 sherpa-onnx-whisper-small.en; do
  [ -d "$f" ] || { curl -sL "$R/asr-models/$f.tar.bz2" | tar xj; }
done
[ -f silero_vad.onnx ] || curl -sL -o silero_vad.onnx "$R/asr-models/silero_vad.onnx"
[ -f spk_en.onnx ] || curl -sL -o spk_en.onnx "$R/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx"
[ -f Kim_Vocal_2.onnx ] || curl -sL -o Kim_Vocal_2.onnx https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx
echo "Models ready in $(pwd). Also needed: ref.npy (your voice fingerprint) - see README."
