"""Build your voice fingerprint (ref.npy) from clean clips of you, used to drop other speakers.
Usage: python make_ref.py ~/Movies/Systems__first/voice_dataset/wavs  [--n 25]"""
import sys, os, glob, argparse, numpy as np, soundfile as sf, librosa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pipe
ap = argparse.ArgumentParser(); ap.add_argument("wavs"); ap.add_argument("--n", type=int, default=25); a = ap.parse_args()
es = []
for f in sorted(glob.glob(os.path.join(os.path.expanduser(a.wavs), "*.wav")))[: a.n]:
    x, sr = sf.read(f); x = x.mean(1) if x.ndim > 1 else x
    es.append(pipe.emb(librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=16000)))
ref = np.mean(es, 0); ref /= np.linalg.norm(ref)
np.save(os.path.join(pipe.M, "ref.npy"), ref); print(f"ref.npy from {len(es)} clips -> {pipe.M}")
