"""CDSD-only data preparation for the three matched CosyVoice cascades."""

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
import hashlib
import json
import os
from pathlib import Path
import random
import unicodedata


def norm(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).lower() if c.isalnum())


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_rows(path):
    return [_cpdsr_json_loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def write_rows(path, rows):
    atomic_text(path, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project', type=Path, required=True)
    ap.add_argument('--parquet', action='store_true')
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    import soundfile as sf
    p = args.project
    base = p.parent
    a = p / 'baselines/ASR-TTS/CDSD'
    output = a / 'cosyvoice/data'
    output.mkdir(parents=True, exist_ok=True)
    manifest = p / 'datasets/CDSD/manifests_piper'
    train = read_rows(manifest / 'pairs_train_cdsd_piper.jsonl')
    test = read_rows(manifest / 'pairs_test_cdsd_piper.jsonl')
    assert len(test) == 8701
    assert not ({r['src'] for r in train} & {r['src'] for r in test})
    assert all(str(r['speaker']).zfill(2) in {'01','04','06','08','09','12','20'} for r in train + test)
    pairs = {}
    for r in train:
        text = norm(r.get('text_norm') or r['text'])
        assert text
        if text in pairs:
            assert pairs[text]['tgt'] == r['tgt'], 'same text has multiple Piper targets'
        else:
            pairs[text] = dict(r, text=text)
    training = [pairs[k] for k in sorted(pairs)]
    dev_rows = read_rows(manifest / 'pairs_dev_cdsd_piper.jsonl')
    dev_pairs = {norm(r.get('text_norm') or r['text']): r for r in dev_rows}
    dev = [dict(dev_pairs[k], text=k) for k in sorted(dev_pairs)]
    prompt_file = output / 'prompt.json'
    if not prompt_file.exists():
        candidates = [r for r in training if 10 <= len(r['text']) <= 18]
        candidates.sort(key=lambda r: (abs(len(r['text'])-14), r['text']))
        for r in candidates:
            info = sf.info(r['tgt'])
            if 3 <= info.duration <= 5:
                atomic_text(prompt_file, json.dumps({'wav': r['tgt'], 'text': r['text'],
                            'duration': info.duration, 'wav_md5': md5(r['tgt'])}, ensure_ascii=False, indent=2))
                break
        else:
            raise ValueError('no eligible TRAIN-only sentence prompt')
    prompt = _cpdsr_json_loads(prompt_file.read_text(encoding='utf-8'))
    assert any(r['tgt'] == prompt['wav'] for r in training)
    assert md5(prompt['wav']) == prompt['wav_md5']
    hashes = {}
    for mode in ['zero_shot', 'finetuned']:
        src = a / 'test8701' / mode / 'asr.jsonl'
        predictions = read_rows(src)
        assert len(predictions) == 8701 and len({r['tag'] for r in predictions}) == 8701
        expected = {r['src']: norm(r.get('text_norm') or r['text']) for r in test}
        assert len(expected) == 8701
        assert {r['src'] for r in predictions} == set(expected)
        assert all(norm(r['ref']) == expected[r['src']] and not r.get('error') for r in predictions)
        write_rows(output / (mode + '.jsonl'), predictions)
        hashes[mode] = {'path': str(src), 'md5': md5(src), 'n': len(predictions)}
    write_rows(output / 'tts_train.jsonl', training)
    write_rows(output / 'tts_dev.jsonl', dev)
    write_rows(output / 'dev_predictions.jsonl', [dict(tag=f'ttsdev_{i:04d}', src=r['tgt'],
               ref=r['text'], asr_text=r['text'], speaker='TTS-dev', error='') for i,r in enumerate(dev)])
    audit = {'train_utterances': len(train), 'tts_unique_pairs':len(pairs), 'tts_train':len(training),
             'tts_dev':len(dev), 'test_n':len(test), 'excluded_speaker_02':True,
             'tts_train_dev_text_overlap':len(set(pairs) & set(dev_pairs)), 'tts_train_dev_target_overlap':len({r['tgt'] for r in training} & {r['tgt'] for r in dev}),
             'predictions':hashes, 'prompt':prompt, 'seed':20260826,
             'train_manifest_md5':md5(manifest/'pairs_train_cdsd_piper.jsonl'),
             'test_manifest_md5':md5(manifest/'pairs_test_cdsd_piper.jsonl')}
    atomic_text(output/'audit.json', json.dumps(audit,ensure_ascii=False,indent=2))
    print(json.dumps(audit,ensure_ascii=False),flush=True)
    if not args.parquet or (output/'PREPARED').exists():
        return
    import numpy as np
    import pandas as pd
    import torch
    import torchaudio
    import onnxruntime as ort
    import yaml
    from cosyvoice.dataset import processor
    from cosyvoice.tokenizer.tokenizer import get_qwen_tokenizer
    torch.set_num_threads(1)
    model = base/'maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B'
    option = ort.SessionOptions(); option.intra_op_num_threads=1
    session = ort.InferenceSession(str(model/'campplus.onnx'), sess_options=option, providers=['CPUExecutionProvider'])
    audio, rate = torchaudio.load(prompt['wav'])
    audio = torchaudio.functional.resample(audio.mean(0,keepdim=True),rate,16000)
    feat = torchaudio.compliance.kaldi.fbank(audio,num_mel_bins=80,dither=0,sample_frequency=16000)
    feat -= feat.mean(0,keepdim=True)
    embedding = session.run(None,{session.get_inputs()[0].name:feat.unsqueeze(0).numpy()})[0].reshape(-1).tolist()
    tokenizer = get_qwen_tokenizer(str(model/'CosyVoice-BlankEN'), True)
    caches = [base/'caches/cosyvoice_token_cache_cdsd_piper_aishell1',base/'caches/cosyvoice_token_cache_cdsd_piper']
    for split, items in [('train',training),('dev',dev)]:
        paths=[]; kept=0
        for start in range(0,len(items),200):
            rows=[]
            for r in items[start:start+200]:
                key=hashlib.sha1(r['tgt'].encode()).hexdigest()+'.npy'
                cp=next((c/key for c in caches if (c/key).is_file()),None)
                if cp is None:
                    raise FileNotFoundError('missing speech token cache for '+r['tgt'])
                tokens=np.load(cp).reshape(-1).astype('int64')
                assert len(tokens)>0 and tokens.min()>=0 and tokens.max()<6561
                rows.append({'utt':hashlib.sha1(r['text'].encode()).hexdigest(), 'wav':r['tgt'],
                  'text':r['text'],'spk':'piper_zh','audio_data':Path(r['tgt']).read_bytes(),
                  'utt_embedding':embedding,'spk_embedding':embedding,'speech_token':tokens.tolist()})
            tokenized=processor.tokenize((dict(r) for r in rows),get_tokenizer=lambda:tokenizer,allowed_special='all')
            filtered=list(processor.filter(tokenized,max_length=40960,min_length=10,token_max_length=200,token_min_length=1))
            assert {r['utt'] for r in rows} == {r['utt'] for r in filtered}, 'official filter dropped a sample'
            kept+=len(filtered)
            path=output/split/'parquet'/f'parquet_{start//200:06d}.tar'
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix('.tmp');pd.DataFrame(rows).to_parquet(tmp,index=False);os.replace(tmp,path)
            paths.append(str(path))
            print(f'parquet {split} {kept}/{len(items)}',flush=True)
        atomic_text(output/split/'parquet/data.list',''.join(x+'\n' for x in paths))
        audit[split+'_after_actual_filter']=kept
    config=yaml.compose((model/'cosyvoice2.yaml').read_text())
    def update(keys,value,tag):
        node=config
        for key in keys[:-1]:node=next(v for k,v in node.value if k.value==key)
        for i,(k,v) in enumerate(node.value):
            if k.value==keys[-1]:node.value[i]=(k,yaml.ScalarNode('tag:yaml.org,2002:'+tag,str(value)));return
        raise KeyError(keys)
    update(['filter','min_length'],10,'int')
    update(['padding','use_spk_embedding'],'true','bool')
    update(['train_conf','max_epoch'],0,'int')
    update(['train_conf','log_interval'],20,'int')
    atomic_text(output/'cosyvoice2_sft.yaml',yaml.serialize(config))
    audit['config_md5']=md5(output/'cosyvoice2_sft.yaml')
    atomic_text(output/'audit.json',json.dumps(audit,ensure_ascii=False,indent=2))
    atomic_text(output/'PREPARED','complete\n')


if __name__ == '__main__':
    main()
