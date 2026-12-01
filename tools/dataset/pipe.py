"""Raw audio -> clips. Usage: pipe.py in.wav name outdir [--ref ref.npy]"""
import sys, json, re, difflib, numpy as np, soundfile as sf, librosa, sherpa_onnx as so
import os
M=os.environ.get("VM_MODELS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
P=f"{M}/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/"; Wd=f"{M}/sherpa-onnx-whisper-small.en/"
_par=_wh=_spk=_vad=None
def par():
    global _par
    if _par is None: _par=so.OfflineRecognizer.from_transducer(encoder=P+"encoder.int8.onnx",decoder=P+"decoder.int8.onnx",joiner=P+"joiner.int8.onnx",tokens=P+"tokens.txt",model_type="nemo_transducer",num_threads=2)
    return _par
def wh():
    global _wh
    if _wh is None: _wh=so.OfflineRecognizer.from_whisper(encoder=Wd+"small.en-encoder.int8.onnx",decoder=Wd+"small.en-decoder.int8.onnx",tokens=Wd+"small.en-tokens.txt",num_threads=2)
    return _wh
def spk():
    global _spk
    if _spk is None: _spk=so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=f"{M}/spk_en.onnx",num_threads=2))
    return _spk
def rec(r,y):
    s=r.create_stream(); s.accept_waveform(16000,y); r.decode_stream(s); return s.result
def emb(y):
    e=spk(); s=e.create_stream(); s.accept_waveform(16000,y); s.input_finished(); v=np.array(e.compute(s)); return v/np.linalg.norm(v)
def vad_segments(y16):
    cfg=so.VadModelConfig(); cfg.silero_vad.model=f"{M}/silero_vad.onnx"; cfg.silero_vad.min_silence_duration=0.3
    cfg.silero_vad.min_speech_duration=0.3; cfg.silero_vad.max_speech_duration=14; cfg.sample_rate=16000
    v=so.VoiceActivityDetector(cfg,buffer_size_in_seconds=600); out=[]
    w=cfg.silero_vad.window_size
    for i in range(0,len(y16),w):
        v.accept_waveform(y16[i:i+w])
        while not v.empty(): out.append((v.front.start/16000, v.front.start/16000+len(v.front.samples)/16000)); v.pop()
    v.flush()
    while not v.empty(): out.append((v.front.start/16000, v.front.start/16000+len(v.front.samples)/16000)); v.pop()
    return out
def merge(segs,minl=2.0,maxl=12.0,maxgap=0.7):
    out=[]
    for a,b in segs:
        if out and b-out[-1][0]<=maxl and a-out[-1][1]<=maxgap and (out[-1][1]-out[-1][0]<minl or b-a<minl):
            out[-1]=(out[-1][0],b)
        else: out.append((a,b))
    return out
def words(t): return re.sub(r"[^a-z0-9' ]"," ",t.lower()).split()
NUM={'0':'zero'}
def agree(a,b):
    A,B=words(a),words(b)
    if not A or not B: return 0
    return difflib.SequenceMatcher(None,A,B,autojunk=False).ratio()
def process(path,ref=None):
    x,sr=sf.read(path); x=x.mean(1) if x.ndim>1 else x
    y16=librosa.resample(x.astype(np.float32),orig_sr=sr,target_sr=16000)
    res=[]
    for a,b in merge(vad_segments(y16)):
        a=max(0,a-0.1); b=min(len(y16)/16000,b+0.15); seg=y16[int(a*16000):int(b*16000)]
        if b-a<1.5: continue
        r1=rec(par(),seg); t1=r1.text.strip()
        t2=rec(wh(),seg).text.strip()
        sim=float(emb(seg)@ref) if ref is not None else None
        res.append(dict(s=round(a,2),e=round(b,2),text=t1,whisper=t2,agree=round(agree(t1,t2),2),spk=None if sim is None else round(sim,2)))
    return res,x,sr
if __name__=="__main__":
    ref=np.load(sys.argv[2]) if len(sys.argv)>2 else None
    r,_,_=process(sys.argv[1],ref)
    for c in r: print(c)
