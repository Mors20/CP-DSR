"""Synthesize or check the unique UASpeech target words for training and evaluation."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

def words(manifests):
    result = {}
    for p in manifests:
        with p.open() as f:
            for line in f:
                r = json.loads(line)
                if not r["src"].startswith("UASpeech/"):
                    continue
                t = " ".join(r["text"].split())
                name = hashlib.md5(t.upper().encode()).hexdigest()[:16] + ".wav"
                if r["tgt"] != "maskgct_whisper_s2a/piper_tgt/" + name or result.setdefault(name,t).upper() != t.upper():
                    raise ValueError(r["src"])
    if not result:
        raise ValueError("Empty UASpeech target set")
    return result

def main():
    import soundfile as sf
    p = argparse.ArgumentParser()
    p.add_argument("--directory", required=True, type=Path)
    p.add_argument("--voice", type=Path)
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    mapping = words(root/"manifests/protocols.v1/uaspeech"/(s+".jsonl") for s in ("train","dev","test"))
    def check(path):
        import numpy as np
        y, rate = sf.read(path)
        if y.ndim != 1 or rate != 16000 or not y.size or not np.isfinite(y).all() or not np.any(y):
            raise ValueError(f"Invalid Piper target: {path}")
    voice = None
    for name,t in mapping.items():
        out = a.directory/name
        if not out.is_file() and not a.check_only:
            import io, wave
            import numpy as np
            import onnxruntime as ort
            from scipy.signal import resample_poly
            from piper.voice import PiperVoice
            from piper.config import SynthesisConfig
            if voice is None:
                if not a.voice: p.error("--voice is required for synthesis")
                voice = PiperVoice.load(a.voice, use_cuda=False)
                opts = ort.SessionOptions(); opts.intra_op_num_threads = 2
                voice.session = ort.InferenceSession(str(a.voice),opts,providers=["CPUExecutionProvider"])
            buf = io.BytesIO()
            with wave.open(buf,"wb") as w:
                voice.synthesize_wav(t,w,syn_config=SynthesisConfig(length_scale=1.3,noise_scale=0.667,noise_w_scale=0.8))
            buf.seek(0); y,sr=sf.read(buf)
            if sr!=16000: y=resample_poly(y,16000,sr)
            a.directory.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=a.directory,suffix=".wav",delete=False) as tmp: path=Path(tmp.name)
            try:
                sf.write(path,np.clip(y,-1,1),16000,subtype="PCM_16"); check(path); os.replace(path,out)
            finally: path.unlink(missing_ok=True)
        check(out)
    print(f"Verified {len(mapping)} UASpeech target WAVs")
if __name__=="__main__": main()
