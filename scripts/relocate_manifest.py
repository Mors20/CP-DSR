"""Rewrite configured absolute path prefixes without changing split contents."""
import argparse
import hashlib
import json
from pathlib import Path

PATH_KEYS={'src','tgt','wav','path','audio','source','target','audio_path','src_path','tgt_path','ref_wav','prompt_wav','reference_wav','query_src','prompt_src','prompt_tgt','source_wav','target_wav','tgt_wav','src_wav'}

def rewrite(value, mapping, key=None):
    if isinstance(value, dict): return {k:rewrite(v,mapping,k) for k,v in value.items()}
    if isinstance(value, list): return [rewrite(v,mapping,key) for v in value]
    if isinstance(value, str) and key in PATH_KEYS:
        for old,new in sorted(mapping.items(),key=lambda kv:-len(kv[0])):
            old=old.rstrip('/')
            if value == old or value.startswith(old+'/'):
                return new.rstrip('/')+value[len(old):]
    return value

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--path-map',type=Path,required=True,help='JSON object mapping path prefixes to configured locations')
    a=p.parse_args()
    if a.input.resolve()==a.output.resolve() or a.output.exists():
        p.error('Output must be a new file, distinct from canonical input')
    mapping=json.loads(a.path_map.read_text())
    if not isinstance(mapping,dict) or not mapping or not all(isinstance(k,str) and isinstance(v,str) and k and v for k,v in mapping.items()):
        p.error('Use nonempty path prefix mappings')
    count=0
    a.output.parent.mkdir(parents=True,exist_ok=True)
    temp=a.output.with_name(a.output.name+'.partial')
    try:
        with a.input.open(encoding='utf-8') as src,temp.open('x',encoding='utf-8') as dst:
            for line in src:
                if not line.strip():
                    dst.write(line); continue
                row=json.loads(line)
                result=rewrite(row,mapping)
                dst.write(json.dumps(result,ensure_ascii=False)+'\n'); count+=1
        temp.replace(a.output)
    except Exception:
        if temp.exists(): temp.unlink()
        raise
    print(json.dumps({'rows':count,'original_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),
                      'rewritten_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()}))

if __name__=='__main__': main()
