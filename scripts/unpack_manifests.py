"""Expand the manifest archives included in the source distribution."""
import gzip
import hashlib
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FILES = [('manifests/protocols.v1/torgo_utterance/train.jsonl', '0f18a53b6625d15d7e155f4a84d10d416262aece80729af4a7c7aedc37748477'), ('manifests/protocols.v1/torgo_loso/M02/train.jsonl', '41861d50d7f7df7f81b5f519610bf64706d968432dc3d9c677fab294a74f2d9d'), ('manifests/protocols.v1/torgo_loso/M04/train.jsonl', 'a4d7ddfb8939699689841e20e8bab97764228551f63cf922af8c8d86f6e6e68e'), ('manifests/protocols.v1/torgo_loso/F01/train.jsonl', '762543369f0e1929fa284078494592630b9dd22ee0fe7eb7e86b637f37300703'), ('manifests/protocols.v1/torgo_loso/M01/train.jsonl', '21fd1819e3acb9de1f800b8ede8d3a5a8162db4c01a27c7ed9a8b44a3eb32375')]

def unpack():
    for rel, expected in FILES:
        dest = ROOT / rel
        if dest.exists():
            with dest.open("rb") as stream:
                if hashlib.sha256(stream.read()).hexdigest() != expected:
                    raise ValueError(f"Unexpected manifest: {dest}")
            continue
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as out:
            tmp = Path(out.name)
            try:
                with gzip.open(dest.with_suffix(".jsonl.gz"),"rb") as src:
                    for block in iter(lambda: src.read(1024**2), b""):
                        digest.update(block)
                        out.write(block)
                if digest.hexdigest() != expected:
                    raise ValueError(f"Archive checksum mismatch: {dest}")
                out.close()
                os.replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)

if __name__ == "__main__":
    unpack()
