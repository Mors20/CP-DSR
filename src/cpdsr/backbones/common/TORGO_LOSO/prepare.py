"""Audit canonical LOSO splits and add phone labels without changing membership."""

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
import sys
from collections import Counter
from pathlib import Path

FOLDS = ("F01", "M01", "M02", "M04")
NAMES = ("train_stage1", "train_stage2", "train_stage3", "dev", "test")


def digest(path):
    h = hashlib.md5()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_rows(path):
    with open(path, encoding="utf-8") as stream:
        return [_cpdsr_json_loads(line) for line in stream if line.strip()]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def atomic_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def text_key(row):
    return " ".join((row.get("text_norm") or row.get("text") or "").split()).casefold()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, required=True)
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    p = args.project.resolve()
    root = p.parent
    base = p / "datasets/TORGO/loso/severe"
    ref = _cpdsr_json_loads((base / "fixed_piper_reference.json").read_text())
    labels = {}
    phone_root = p / "manifests_torgo_phoneme"
    if not phone_root.exists():
        phone_root = p / "datasets/TORGO/manifests/local/phoneme"
    for file in sorted(phone_root.glob("*.jsonl")):
        for row in read_rows(file):
            key = text_key(row)
            entry = {k: row[k] for k in ("phone_ids", "maskgct_phones", "phone_tokenizer")}
            if key in labels and labels[key] != entry:
                raise ValueError(f"inconsistent canonical phone labels: {key}")
            labels[key] = entry
    print(f"canonical_phone_texts={len(labels)}", flush=True)
    g2p = None
    checked = set()
    summary = {}
    for fold in FOLDS:
        folder = base / fold
        audit = _cpdsr_json_loads((folder / "audit.json").read_text())
        inputs = {n: read_rows(folder / (n + ".jsonl")) for n in NAMES}
        for name in NAMES:
            assert digest(folder / (name + ".jsonl")) == audit["md5"][name + ".jsonl"]
        train = {r["src"] for r in inputs["train_stage2"]}
        dev = {r["src"] for r in inputs["dev"]}
        test = {r["src"] for r in inputs["test"]}
        assert not (train & dev or train & test or dev & test)
        assert all(r.get("speaker") == fold for r in inputs["test"])
        assert all(r.get("speaker") != fold for n in NAMES[:-1] for r in inputs[n])
        assert ref["source"] in train and ref["source"] not in dev | test
        assert ref["text"].casefold() not in {text_key(r) for r in inputs["test"]}
        meta_path = p / "checkpoints/torgo/loso" / fold / "stage1_text/loso_metadata.json"
        meta = _cpdsr_json_loads(meta_path.read_text())
        assert meta["fold"] == fold and meta["test_speaker"] == fold
        assert meta["train_manifest_md5"] == audit["md5"]["train_stage1.jsonl"]
        assert meta["dev_manifest_md5"] == audit["md5"]["dev.jsonl"]
        assert (meta_path.parent / "model.safetensors").is_file()
        output = folder / "phoneme"
        report = {"fold": fold, "input_md5": audit["md5"], "counts": {}, "output_md5": {},
                  "missing_audio": 0, "test_speaker_train_dev_rows": 0, "src_overlap": 0,
                  "text_stage1_metadata": str(meta_path), "phoneme_initialization": str(root / "models/wavlm-large"),
                  "normal_audio_in_stage1_and_stage2": 134604}
        for name, rows in inputs.items():
            for row in rows:
                for k in ("src", "tgt"):
                    path = row[k]
                    if path not in checked:
                        if not Path(path).is_file():
                            raise FileNotFoundError(path)
                        checked.add(path)
                key = text_key(row)
                if key not in labels:
                    if g2p is None:
                        code = p / "backbones/gpt_sovits_ctc/stage1"
                        sys.path.insert(0, str(code))
                        from prepare_maskgct_phoneme_manifests import setup_maskgct_g2p
                        g2p = setup_maskgct_g2p(str(root / "Amphion"))
                    phones, ids = g2p.tokenize(row.get("text_norm") or row["text"], sentence=None, language="en")
                    labels[key] = {"phone_ids": list(map(int, ids)), "maskgct_phones": phones,
                                   "phone_tokenizer": "MaskGCT-PhonemeBpeTokenizer-en"}
                ids = labels[key]["phone_ids"]
                assert ids and min(ids) >= 0 and max(ids) < 363
                row.update(labels[key])
            file = output / (name + ".jsonl")
            atomic_rows(file, rows)
            report["counts"][name] = len(rows)
            report["output_md5"][name] = digest(file)
        fixed = next(r for r in inputs["train_stage2"] if r["src"] == ref["source"])
        assert fixed["tgt"] == ref["wav"]
        atomic_rows(output / "fixed_reference.jsonl", [fixed])
        buckets = {}
        for row in inputs["dev"]:
            buckets.setdefault(row.get("speaker", row.get("group", "unknown")), []).append(row)
        small = []
        while len(small) < min(100, len(inputs["dev"])):
            for key in sorted(buckets):
                if buckets[key] and len(small) < 100:
                    small.append(buckets[key].pop(0))
        atomic_rows(output / "dev_monitor100.jsonl", small)
        # Smokes contain both domains and never contain test rows.
        smoke = [inputs["train_stage2"][0], inputs["train_stage3"][0]]
        atomic_rows(output / "smoke_train.jsonl", smoke * 8)
        atomic_rows(output / "smoke_dev.jsonl", inputs["dev"][:4])
        for name in ("train_stage1", "train_stage2"):
            count = sum("libritts" in r["src"].lower() for r in inputs[name])
            assert count == 134604, (fold, name, count)
        report["train_stage3_max4_rows"] = sum(len(text_key(r).split()) <= 4 for r in inputs["train_stage3"])
        report["fixed_reference"] = ref
        atomic_json(output / "audit.json", report)
        summary[fold] = report
        print(json.dumps({"fold": fold, "counts": report["counts"], "checked_audio": len(checked)}), flush=True)
    atomic_json(base / "backbone_loso_prepared.json", summary)


if __name__ == "__main__":
    main()
