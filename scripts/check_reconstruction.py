from pathlib import Path
import os

def check_reconstruction(rows, references, directory):
    import soundfile as sf
    def by_src(items):
        mapping = {}
        for r in items:
            key = os.path.realpath(r["src"])
            if not r["src"] or key in mapping: raise ValueError(f"Duplicate or empty source: {key}")
            mapping[key] = r
        return mapping
    expected, actual = by_src(references), by_src(rows)
    if not expected or expected.keys() != actual.keys():
        raise ValueError(f"Coverage mismatch: missing={len(expected.keys()-actual.keys())} extra={len(actual.keys()-expected.keys())}")
    tags = set()
    for key,r in actual.items():
        tag = r["tag"]
        if not tag or Path(tag).name != tag or tag in tags: raise ValueError(f"Invalid or duplicate tag: {tag}")
        tags.add(tag)
        path = Path(directory)/(tag+"_full.wav")
        with sf.SoundFile(path) as f:
            if f.frames < 1 or sum(len(block) for block in f.blocks(blocksize=65536)) != f.frames:
                raise ValueError(f"Empty or truncated WAV: {path}")
        ref = expected[key]
        r["ref"] = ref.get("text_norm") or ref["text"]
        r["group"] = ref.get("group","all")
