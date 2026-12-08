"""CDSD WeNet CER with explicit empty hypotheses for too-short valid audio."""

from pathlib import Path as _CPDSRPath
import sys as _cpdsr_sys
for _cpdsr_parent in _CPDSRPath(__file__).resolve().parents:
    if (_cpdsr_parent / "config/assets.json").is_file():
        _cpdsr_sys.path.insert(0, str(_cpdsr_parent / "scripts"))
        break
else:
    raise RuntimeError("Cannot locate CP-DSR release root")
from release_paths import bindings as _cpdsr_bindings, resolve_arguments as _cpdsr_argument_resolver
_cpdsr_path, _cpdsr_json_load, _cpdsr_json_loads, _cpdsr_checkpoint_load = _cpdsr_bindings(__file__)

import argparse, json, os, subprocess, unicodedata
from collections import defaultdict
import soundfile as sf

def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',str(s)).lower() if c.isalnum())

def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

p=argparse.ArgumentParser();p.add_argument('--metadata',required=True);p.add_argument('--out',required=True)
p.add_argument('--experiment_root',required=True);p.add_argument('--batch',type=int,default=16);a=_cpdsr_argument_resolver(p.parse_args(), anchor=__file__)
rows=[_cpdsr_json_loads(x) for x in open(a.metadata,encoding='utf-8')]
py=os.path.join(a.experiment_root,'wenet_env/bin/python');worker=os.path.join(a.experiment_root,'wenet_asr_worker.py')
env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['HOME']=os.path.join(a.experiment_root,'wenet_home')
proc=subprocess.Popen([py,worker],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
 stderr=open(a.out+'.worker.log','ab'),text=True,bufsize=1,env=env)
ready=_cpdsr_json_loads(proc.stdout.readline());assert ready.get('ready'),ready
valid=[];missing=0;too_short=0
for start in range(0,len(rows),a.batch):
    chunk=rows[start:start+a.batch]; paths=[]; keep=[]; hyps_by_index={}
    for index,row in enumerate(chunk):
        path=row.get('full_wav') or row.get('wav')
        if not path or not os.path.isfile(path):missing+=1;continue
        info=sf.info(path)
        if info.frames <= 0:missing+=1;continue
        # WeNet's 2-D convolution cannot accept this many frames. Empty speech
        # is an empty hypothesis, not a missing sample and never uses the ref.
        if info.duration < 0.35:
            hyps_by_index[index]='';too_short+=1
        else:paths.append(path);keep.append(index)
    if paths:
        proc.stdin.write(json.dumps({'paths':paths},ensure_ascii=False)+'\n');proc.stdin.flush()
        response=_cpdsr_json_loads(proc.stdout.readline())
        if 'hyps' not in response:raise RuntimeError({'start':start,'paths':paths,'worker':response})
        for index,hyp in zip(keep,response['hyps']):hyps_by_index[index]=hyp
    for index,hyp in sorted(hyps_by_index.items()):
        row=chunk[index];ref=norm(row.get('ref') or row.get('text_norm') or row.get('text'))
        hyp=norm(hyp);speaker=str(row.get('speaker') or row.get('group') or 'unknown').zfill(2)
        valid.append({'speaker':speaker,'ref':ref,'hyp':hyp,'errors':distance(ref,hyp),'chars':len(ref)})
proc.terminate();proc.wait()
agg=defaultdict(lambda:[0,0,0])
for x in valid:z=agg[x['speaker']];z[0]+=x['errors'];z[1]+=x['chars'];z[2]+=1
per={k:{'cer':v[0]/max(1,v[1]),'errors':v[0],'chars':v[1],'n':v[2]} for k,v in sorted(agg.items())}
te=sum(v[0] for v in agg.values());tc=sum(v[1] for v in agg.values())
result={'micro_cer':te/max(1,tc),'macro_cer':sum(v['cer'] for v in per.values())/max(1,len(per)),
 'n':len(valid),'missing':missing,'too_short_empty_hyp':too_short,'per_speaker':per}
assert len(valid)+missing==len(rows)
with open(a.out,'w',encoding='utf-8') as f:json.dump({'summary':result,'utterances':valid},f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False,indent=2))
