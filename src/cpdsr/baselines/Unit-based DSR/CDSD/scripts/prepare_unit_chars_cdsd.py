#!/usr/bin/env python3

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

import argparse,json,unicodedata
ap=argparse.ArgumentParser(); ap.add_argument('--input',required=True); ap.add_argument('--output',required=True); ap.add_argument('--vocab',required=True); a=_cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
rows=[_cpdsr_json_loads(x) for x in open(a.input,encoding='utf-8') if x.strip()]
def norm(s): return ''.join(c for c in unicodedata.normalize('NFKC',str(s or '')).lower() if c.isalnum())
chars=sorted({c for r in rows for c in norm(r.get('text_norm') or r.get('text'))})
v={'<blank>':0,'<unk>':1,**{c:i+2 for i,c in enumerate(chars)}}
with open(a.vocab,'w',encoding='utf-8') as f: json.dump(v,f,ensure_ascii=False,indent=2)
with open(a.output,'w',encoding='utf-8') as f:
 for r in rows:
  r['phone_token']=[v.get(c,1) for c in norm(r.get('text_norm') or r.get('text'))]
  if r['phone_token']: f.write(json.dumps(r,ensure_ascii=False)+'\n')
print(json.dumps({'input':len(rows),'output':sum(1 for _ in open(a.output,encoding='utf-8')),'vocab_size':len(v)},ensure_ascii=False))
