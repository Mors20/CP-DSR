#!/usr/bin/env python3
"""Build train-side, text-disjoint TTS validation without changing LOSO test."""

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
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re


def norm(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("-", " "))).strip()


def pair(row):
    return (" ".join(str(row.get("text") or row.get("text_norm") or "").lower().split()), str(row.get("tgt") or row.get("wav")))


def split_rows(rows, seed=20260826):
    groups = defaultdict(list)
    for row in rows:
        text = norm(row["text"])
        if not text:
            raise ValueError("empty normalized training text")
        groups[text].append(row)
    rng = random.Random(seed)
    held = set()
    for single in (True, False):
        keys = sorted(key for key in groups if (len(key.split()) == 1) == single)
        rng.shuffle(keys)
        if len(keys) < 2:
            raise ValueError("need at least two text groups in each length stratum")
        held.update(keys[:max(1, round(len(keys) * 0.1))])
    train = sorted([r for key, rs in groups.items() if key not in held for r in rs], key=lambda r: r["utt"])
    dev = sorted([r for key, rs in groups.items() if key in held for r in rs], key=lambda r: r["utt"])
    assert not ({norm(r["text"]) for r in train} & {norm(r["text"]) for r in dev})
    assert not ({r["wav"] for r in train} & {r["wav"] for r in dev})
    return train, dev


def atomic_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--fold", required=True, choices=["F01", "M01", "M02", "M04"])
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    import numpy as np
    import pandas as pd
    import torch
    import yaml
    from cosyvoice.dataset import processor
    from cosyvoice.tokenizer.tokenizer import get_qwen_tokenizer

    torch.set_num_threads(1)
    p = args.project
    root = p.parent
    baseline = p / "baselines/ASR-TTS"
    source = baseline / "cache/loso_cosyvoice_sft" / args.fold / "train/parquet/data.list"
    output = baseline / "cache/loso_cosyvoice_sft_v2" / args.fold
    manifest = p / "datasets/TORGO/loso/severe" / args.fold / "train_stage3.jsonl"
    origin = [_cpdsr_json_loads(s) for s in manifest.read_text().splitlines() if s.strip()]
    assert all(args.fold not in Path(r["src"]).parts for r in origin)
    rows = []
    for path in source.read_text().splitlines():
        rows.extend(pd.read_parquet(path).to_dict("records"))
    assert {pair(r) for r in origin} == {pair(r) for r in rows}, "cached pairs differ from current fold training manifest"
    assert len({pair(r) for r in rows}) == len(rows), "duplicate cached pair"
    assert all(Path(r["wav"]).is_file() for r in rows)
    assert all(len(r["speech_token"]) > 0 for r in rows)
    train = rows
    dev = []
    dev_source = source.parents[2] / "dev/parquet/data.list"
    for path in dev_source.read_text().splitlines():
        dev.extend(pd.read_parquet(path).to_dict("records"))
    expected_dev = [_cpdsr_json_loads(line) for line in manifest.with_name("dev.jsonl").read_text().splitlines() if line.strip()]
    assert {pair(r) for r in expected_dev} == {pair(r) for r in dev}
    base = root / "maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B"
    tokenizer = get_qwen_tokenizer(str(base / "CosyVoice-BlankEN"), True)
    mean_embedding = np.stack([np.asarray(r["utt_embedding"]) for r in train]).mean(axis=0)
    assert np.isfinite(mean_embedding).all()
    report = {"fold": args.fold, "seed": 20260826, "source_train_manifest_md5": md5(manifest), "test_speaker_in_source_train": 0,
              "train_dev_text_overlap": len({norm(r["text"]) for r in train} & {norm(r["text"]) for r in dev}), "source_unique_pairs": len(rows), "splits": {}}
    for split, items in [("train", train), ("dev", dev)]:
        for row in items:
            row["spk_embedding"] = mean_embedding.tolist()
        tokenized = processor.tokenize((dict(r) for r in items), get_tokenizer=lambda: tokenizer, allowed_special="all")
        filtered = list(processor.filter(tokenized, max_length=40960, min_length=10, token_max_length=200, token_min_length=1))
        assert {r["utt"] for r in filtered} == {r["utt"] for r in items}, "corrected filter still drops samples"
        assert all(r["sample_rate"] >= 16000 for r in filtered)
        durations = [r["speech"].shape[-1] / r["sample_rate"] for r in filtered]
        paths = []
        # At least two shards avoid dev repetition with two DataLoader workers.
        shard_size = min(200, (len(items) + 1) // 2)
        for i, start in enumerate(range(0, len(items), shard_size)):
            path = output / split / "parquet" / f"parquet_{i:09d}.tar"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            pd.DataFrame(items[start:start + shard_size]).to_parquet(tmp, index=False)
            assert len(pd.read_parquet(tmp, columns=["utt"])) == len(items[start:start + shard_size])
            os.replace(tmp, path)
            paths.append(str(path))
        atomic_text(output / split / "parquet/data.list", "".join(s + "\n" for s in paths))
        compact = [{"utt": r["utt"], "text": r["text"], "tgt": r["wav"]} for r in items]
        atomic_text(output / f"{split}_pairs.jsonl", "".join(json.dumps(r) + "\n" for r in compact))
        report["splits"][split] = {"rows": len(items), "after_actual_filter": len(filtered), "single_word_rows": sum(len(norm(r["text"]).split()) == 1 for r in items),
                                  "duration_minutes": sum(durations) / 60, "min_duration_s": min(durations), "parquet_shards": len(paths),
                                  "pairs_md5": md5(output / f"{split}_pairs.jsonl")}
    probes = [{"tag": f"ttsdev_{i:04d}", "src": r["wav"], "ref": r["text"], "asr_text": r["text"], "group": "TTS-dev", "error": ""} for i, r in enumerate(dev)]
    atomic_text(output / "dev_asr_pred.jsonl", "".join(json.dumps(r) + "\n" for r in probes))
    config = yaml.compose((base / "cosyvoice2.yaml").read_text())
    def update(keys, value, tag):
        node = config
        for key in keys[:-1]:
            node = next(v for k, v in node.value if k.value == key)
        for i, (k, v) in enumerate(node.value):
            if k.value == keys[-1]:
                node.value[i] = (k, yaml.ScalarNode(f"tag:yaml.org,2002:{tag}", value))
                return
        raise KeyError(keys)
    update(["filter", "min_length"], "10", "int")
    update(["padding", "use_spk_embedding"], "true", "bool")
    update(["train_conf", "max_epoch"], "0", "int")
    update(["train_conf", "log_interval"], "10", "int")
    atomic_text(output / "cosyvoice2_sft.yaml", yaml.serialize(config))
    report["config_md5"] = md5(output / "cosyvoice2_sft.yaml")
    atomic_text(output / "audit.json", json.dumps(report, indent=2) + "\n")
    atomic_text(output / "PREPARED", json.dumps({"audit_md5": md5(output / "audit.json")}) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
