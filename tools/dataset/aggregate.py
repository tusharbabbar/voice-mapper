import json, os, re, glob, shutil, difflib, numpy as np, soundfile as sf, csv
from ev import normalize
FINAL='final'; shutil.rmtree(FINAL,ignore_errors=True); os.makedirs(f'{FINAL}/wavs')
rows=[]
def load(d,skip=()):
    for l in open(f'{d}/rows.jsonl'):
        r=json.loads(l)
        if r['source'] in skip: continue
        r['_wav']=f"{d}/wavs/{r['id']}.wav"; rows.append(r)
RERUN=['Teleprompter-2026-22-10_19-40-39.flac','Teleprompter-2026-16-10_18-18-45.flac','Teleprompter-2026-16-10_18-31-38.flac']
load('ds2'); load('ds_new',skip=RERUN); load('ds_rerun')
def snr(path):
    x,sr=sf.read(path); hop=sr//50; n=len(x)//hop
    db=20*np.log10(np.sqrt((x[:n*hop].reshape(n,hop)**2).mean(1)+1e-12))
    return float(np.percentile(db,90)-np.percentile(db,5))
EXPORTS=re.compile(r'^([0-9A-F]{8}-|ML_V5|chat|Can_Machines|We_Never|LLM_Internals)')
def key(t): return re.sub(r"[^a-z0-9 ]","",normalize(t).lower()).split()
keep=[]; drops={"noisy":0,"same audio in an edited export":0}
for r in rows:
    r['snr']=round(snr(r['_wav']),1)
    if r['snr']<22: drops["noisy"]+=1; continue
    keep.append(r)
# edited exports reuse raw takes: drop export clip if a raw clip has (nearly) the same words
raw=[r for r in keep if not EXPORTS.match(r['source'])]
final=[]
for r in keep:
    if EXPORTS.match(r['source']):
        k=key(r['text'])
        if any(difflib.SequenceMatcher(None,k,key(q['text']),autojunk=False).ratio()>0.9 for q in raw):
            drops["same audio in an edited export"]+=1; continue
    final.append(r)
final.sort(key=lambda r:(r['source'],r['start']))
with open(f'{FINAL}/metadata.csv','w') as m, open(f'{FINAL}/clips_detail.csv','w',newline='') as d, open(f'{FINAL}/review.csv','w',newline='') as rv:
    w=csv.writer(d); w.writerow(['id','text','normalized_text','source_video','start_s','end_s','duration_s','asr_agreement','voice_match','snr_db','whisper_text'])
    v=csv.writer(rv); v.writerow(['id','why','text','whisper_text'])
    for i,r in enumerate(final,1):
        cid=f'sf_{i:04d}'; shutil.copy(r['_wav'],f'{FINAL}/wavs/{cid}.wav')
        src=re.sub(r'\.flac$','',r['source']); src=src if src.endswith('.mp4') else src
        m.write(f"{cid}|{r['text']}|{normalize(r['text'])}\n")
        w.writerow([cid,r['text'],normalize(r['text']),src,r['start'],r['end'],r['dur'],r['agree'],r['speaker_sim'],r['snr'],r['whisper']])
        why=[]
        if r['agree']<0.95: why.append('the two transcripts differ slightly')
        if r['speaker_sim']<0.7: why.append('voice match lower than usual')
        if why: v.writerow([cid,'; '.join(why),r['text'],r['whisper']])
tot=sum(r['dur'] for r in final)/60
print(len(final),'clips',round(tot,1),'min; dropped',drops,'; review',sum(1 for _ in open(f'{FINAL}/review.csv'))-1)
