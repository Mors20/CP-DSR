"""Run the validated official CosyVoice TTS and the fixed CDSD WeNet judge."""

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

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from prepare import read_rows, write_rows, atomic_text, md5


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--project',type=Path,required=True)
    ap.add_argument('--predictions',type=Path,required=True)
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--shards',type=int,default=3)
    args=_cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    p=args.project; root=p/'baselines/ASR-TTS/CDSD/cosyvoice'; args.out.mkdir(parents=True,exist_ok=True)
    prompt=_cpdsr_json_loads((root/'data/prompt.json').read_text(encoding='utf-8'))
    rows=read_rows(args.predictions)
    assert len({r['tag'] for r in rows})==len(rows)
    signature={'predictions_md5':md5(args.predictions),'prompt':prompt,'model':str(args.model.resolve()),
               'shards':args.shards,'inference_md5':md5(p/'baselines/ASR-TTS/LOSO/cosyvoice_sft_v2/infer_tts.py')}
    config=args.out/'config.json'
    if config.exists():assert _cpdsr_json_loads(config.read_text())==signature
    else:atomic_text(config,json.dumps(signature,ensure_ascii=False,indent=2))
    if (args.out/'COMPLETE').exists():return
    processes=[]
    try:
        for i in range(args.shards):
            part=rows[i::args.shards]
            pred=args.out/f'predictions_{i}.jsonl';write_rows(pred,part)
            log=(args.out/f'tts_{i}.log').open('a')
            cmd=[sys.executable,str(p/'baselines/ASR-TTS/LOSO/cosyvoice_sft_v2/infer_tts.py'),
                 '--asr-jsonl',str(pred),'--out',str(args.out/f'shard_{i}'),
                 '--model',str(args.model),'--prompt-wav',prompt['wav'],'--prompt-text',prompt['text'],
                 '--expected-rows',str(len(part))]
            processes.append((subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT),log))
        codes=[proc.wait() for proc,log in processes]
        assert all(code==0 for code in codes), codes
    finally:
        for proc,log in processes:
            if proc.poll() is None:proc.terminate();proc.wait()
            log.close()
    metadata=[]
    for i in range(args.shards):
        for r in read_rows(args.out/f'shard_{i}/metadata_step_asrtts.jsonl'):
            wav=args.out/f'shard_{i}'/(r['tag']+'_full.wav')
            assert wav.is_file()
            metadata.append(dict(r,full_wav=str(wav)))
    assert len(metadata)==len(rows)
    assert {r['tag'] for r in metadata}=={r['tag'] for r in rows}
    metadata.sort(key=lambda r:r['tag'])
    write_rows(args.out/'metadata.jsonl',metadata)
    exp=p/'experiments/CDSD_CosyVoice'
    env=os.environ.copy()
    env['PYTHONPATH']=str(exp/'wenet_env/lib/python3.10/site-packages')+':'+env.get('PYTHONPATH','')
    with (args.out/'score.log').open('a') as log:
        subprocess.run([str(exp/'wenet_env/bin/python'),str(root/'score_wenet_robust.py'),
            '--metadata',str(args.out/'metadata.jsonl'),'--out',str(args.out/'cer_wenet.json'),
            '--experiment_root',str(exp),'--batch','16'],check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
    result=_cpdsr_json_loads((args.out/'cer_wenet.json').read_text())['summary']
    assert result['n']==len(rows) and result['missing']==0
    atomic_text(args.out/'COMPLETE',json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
