"""build2.py <audio> <source_name> <outdir> [--start N]  -> appends clips + rows (jsonl)"""
import sys, json, re, difflib, os, numpy as np, soundfile as sf, librosa
sys.path.insert(0, os.path.dirname(__file__))
import pipe
from ev import normalize
SPK_THR=0.50; AGREE_THR=0.90; MINL,MAXL=2.0,12.0
def cmpw(t): return re.sub(r"[^a-z0-9' ]"," ",normalize(t).lower()).replace("'","").split()
def agree(a,b):
    A,B=cmpw(a),cmpw(b)
    return difflib.SequenceMatcher(None,A,B,autojunk=False).ratio() if A and B else 0
def words_from(r,off):
    W=[]
    for tok,t,d in zip(r.tokens,r.timestamps,r.durations):
        if tok.startswith(" ") or not W: W.append({"w":tok.strip(),"s":off+t,"e":off+t+d})
        else: W[-1]["w"]+=tok; W[-1]["e"]=off+t+d
    return [w for w in W if w["w"]]
def clips_from(W):
    """Cut at pauses; when a clip would pass MAXL, split it at its best gap (sentence end preferred)."""
    out=[]; i=0; n=len(W)
    while i<n:
        j=i
        while j+1<n and W[j+1]["e"]-W[i]["s"]<=MAXL and (W[j+1]["s"]-W[j]["e"])<0.8:
            j+=1
            if W[j]["w"][-1:] in ".?!" and W[j]["e"]-W[i]["s"]>=MINL*2 and j+1<n and W[j+1]["s"]-W[j]["e"]>=0.25: break
        if j+1<n and W[j+1]["e"]-W[i]["s"]>MAXL and (W[j+1]["s"]-W[j]["e"])<0.8:
            # pick best split in window
            best=None
            for k in range(i,j+1):
                if W[k]["e"]-W[i]["s"]<MINL: continue
                g=(W[k+1]["s"]-W[k]["e"]) if k+1<n else 9
                score=g+(0.5 if W[k]["w"][-1:] in ".?!" else 0)+(0.15 if W[k]["w"][-1:] in ",;:" else 0)
                if best is None or score>best[0]: best=(score,k)
            if best: j=best[1]
        g=(W[j+1]["s"]-W[j]["e"]) if j+1<n else 9
        out.append((W[i:j+1],g)); i=j+1
    return out
def run(path,src,outdir,start_id):
    ref=np.load(os.environ.get("VM_REF_EMB", os.path.join(pipe.M,"ref.npy")))
    x,sr=sf.read(path); x=x.mean(1) if x.ndim>1 else x; x=x.astype(np.float32)
    y16=librosa.resample(x,orig_sr=sr,target_sr=16000); L=len(y16)/16000
    W=[]
    for a,b in pipe.vad_segments(y16):
        a=max(0,a-0.2); b=min(L,b+0.2)
        W+=words_from(pipe.rec(pipe.par(),y16[int(a*16000):int(b*16000)]),a)
    W.sort(key=lambda w:w["s"])
    cand=[]; stats={}
    groups=clips_from(W)
    for k,(c,gap) in enumerate(groups):
        prev_end=groups[k-1][0][-1]["e"] if k else 0
        s=max(prev_end+0.02,c[0]["s"]-0.15); e=min(L,c[-1]["e"]+min(0.25,gap/2))
        d=e-s
        if d<MINL or d>MAXL+2: stats["length"]=stats.get("length",0)+1; continue
        seg=y16[int(s*16000):int(e*16000)]
        t=pipe.rec(pipe.par(),seg).text.strip(); tw=pipe.rec(pipe.wh(),seg).text.strip()
        ag=agree(t,tw); sim=float(pipe.emb(seg)@ref)
        why=None
        if sim<SPK_THR: why="other speaker"
        elif ag<AGREE_THR: why="transcripts disagree"
        elif re.search(r"\b(um+|uh+|erm|hmm)\b",t.lower()): why="filler"
        elif not 1.3<=len(t.split())/d<=4.6: why="odd rate"
        if why: stats[why]=stats.get(why,0)+1; continue
        cand.append(dict(s=s,e=e,text=t,whisper=tw,agree=round(ag,2),spk=round(sim,2)))
    keep=[]
    for i,c in enumerate(cand):
        if any(difflib.SequenceMatcher(None,cmpw(c["text"]),cmpw(d["text"])).ratio()>0.8 for d in cand[i+1:i+9]):
            stats["earlier take"]=stats.get("earlier take",0)+1; continue
        keep.append(c)
    os.makedirs(f"{outdir}/wavs",exist_ok=True); rows=[]
    for c in keep:
        cid=f"sf_{start_id:04d}"; start_id+=1
        seg=librosa.resample(x[int(c["s"]*sr):int(c["e"]*sr)],orig_sr=sr,target_sr=22050)
        f=int(0.01*22050); seg[:f]*=np.linspace(0,1,f); seg[-f:]*=np.linspace(1,0,f)
        seg*=10**(-20/20)/(np.sqrt(np.mean(seg**2))+1e-9); seg*=min(1,0.89/(np.abs(seg).max()+1e-9))
        sf.write(f"{outdir}/wavs/{cid}.wav",seg,22050,subtype="PCM_16")
        rows.append(dict(id=cid,text=c["text"],normalized=normalize(c["text"]),source=src,start=round(c["s"],2),end=round(c["e"],2),dur=round(c["e"]-c["s"],2),whisper=c["whisper"],agree=c["agree"],speaker_sim=c["spk"]))
    with open(f"{outdir}/rows.jsonl","a") as fh:
        for r in rows: fh.write(json.dumps(r)+"\n")
    print(json.dumps({"source":src,"kept":len(rows),"min":round(sum(r["dur"] for r in rows)/60,2),"dropped":stats}))
    return start_id
if __name__=="__main__":
    run(sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]) if len(sys.argv)>4 else 1)
