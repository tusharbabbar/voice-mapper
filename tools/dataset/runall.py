import sys, os, glob, json, numpy as np, soundfile as sf, subprocess
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import build2, pipe
# usage: python runall.py <folder of audio files (.flac/.wav)> <out dir>
RAW=sys.argv[1]; OUT=sys.argv[2] if len(sys.argv)>2 else 'ds_new'; SEP=os.path.join(OUT,'_separated')
os.makedirs(SEP,exist_ok=True); os.makedirs(OUT,exist_ok=True)
def drange(f):
    x,sr=sf.read(f); x=x if x.ndim==1 else x.mean(1); hop=sr//50; n=len(x)//hop
    db=20*np.log10(np.sqrt((x[:n*hop].reshape(n,hop)**2).mean(1)+1e-12)); return np.percentile(db,90)-np.percentile(db,10)
done=set(json.loads(l)["source"] for l in open(f"{OUT}/log.jsonl")) if os.path.exists(f"{OUT}/log.jsonl") else set()
n=max([int(os.path.basename(p)[3:7]) for p in glob.glob(f"{OUT}/wavs/*.wav")]+[0])+1
files=sorted(glob.glob(f"{RAW}/*.flac")+glob.glob(f"{RAW}/*.wav"),key=os.path.getsize)
sep=None
for f in files:
    name=os.path.basename(f)
    if name in done: continue
    src=f; r=drange(f); used_sep=False
    if r<26:
        if sep is None:
            from audio_separator.separator import Separator
            sep=Separator(model_file_dir=pipe.M,output_dir=SEP,output_single_stem="Vocals",log_level=40)
            sep.load_model("Kim_Vocal_2.onnx")
        src=os.path.join(SEP,sep.separate(f)[0]); used_sep=True
    import io, contextlib
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf): n=build2.run(src,name,OUT,n)
    res=json.loads(buf.getvalue().strip().splitlines()[-1]); res["separated"]=used_sep; res["range"]=round(r,1)
    open(f"{OUT}/log.jsonl","a").write(json.dumps(res)+"\n"); print(json.dumps(res),flush=True)
print("ALL DONE",flush=True)
