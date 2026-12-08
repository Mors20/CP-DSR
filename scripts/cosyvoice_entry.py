"""Launch an explicit dataset/stage without importing the wrong CosyVoice variant."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--python',required=True)
    p.add_argument('--dataset',choices=['torgo','cdsd','uaspeech'],required=True)
    p.add_argument('--stage',choices=['stage1','stage2','stage3','infer'],required=True)
    p.add_argument('--devices',default='')
    p.add_argument('arguments',nargs=argparse.REMAINDER)
    a=p.parse_args();args=a.arguments
    if args and args[0]=='--':args=args[1:]
    if not args:p.error('Explicit original-script arguments are required; use -- --help to inspect them')
    help_only=args in (['--help'],['-h'])
    if not help_only and not a.devices:p.error('Set --devices explicitly; no historical GPU allocation is inherited')
    base=a.runtime.resolve();root=base/'CP-DSR'
    if a.dataset=='torgo':
        code=root/'experiments/TORGO_CosyVoice/code'
        entries={'stage1':root/'stage1_frontend/train_stage1_wavlm_ctc.py',
                 'stage2':code/'stage2_prefix/train_prefix.py','stage3':code/'stage3_grpo/rl_grpo.py',
                 'infer':code/'inference/source_voice_infer.py'}
        imports=[code/x for x in ('core','stage2_prefix','stage3_grpo','inference')]
    elif a.dataset=='cdsd':
        code=root/'backbones/CosyVoice/datasets/CDSD'
        entries={k:code/v for k,v in {'stage1':'train_stage1_wavlm_ctc_zh.py','stage2':'train_stage2_A_zh.py','stage3':'rl_grpo_zh.py','infer':'infer_stage2_listening_zh.py'}.items()}
        imports=[code]+[root/'backbones/CosyVoice/src'/x for x in ('common','stage2','stage3','inference')]
    else:
        code=root/'experiments/UASpeech_CosyVoice'
        entries={'stage1':code/'stage1_frontend/train_stage1_wavlm_ctc.py',
                 'stage2':code/'stage2_prefix/train_prefix.py','stage3':code/'stage3_grpo/rl_grpo.py',
                 'infer':code/'inference/infer_full.py'}
        imports=[code/x for x in ('core','stage2_prefix','stage3_grpo','inference')]+[root/'core']
    script=entries[a.stage]
    if not script.is_file():p.error('Missing source entrypoint: '+str(script))
    overlay=Path(__file__).resolve().parents[1]/'.runtime-deps/cosyvoice'
    imports=[overlay]+imports+[root,base/'CosyVoice',base/'CosyVoice/third_party/Matcha-TTS']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.devices,
             PYTHONPATH=os.pathsep.join(str(x) for x in imports),
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TRANSFORMERS_NO_TF='1',USE_TF='0')
    print('Entry:',script,flush=True)
    raise SystemExit(subprocess.call([a.python,str(script),*args],env=env))

if __name__=='__main__':
    main()
