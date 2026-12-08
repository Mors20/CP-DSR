#!/usr/bin/env python3
"""Build TORGO severe-speaker LOSO manifests with both microphones and no dev split."""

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
import collections
import hashlib
import json
import os
import re
from pathlib import Path


FOLDS = ("F01", "M01", "M02", "M04")
SEVERITY = {
    "F01": "severe", "M01": "severe", "M02": "severe", "M04": "severe",
    "M03": "moderate", "M05": "moderate", "F03": "mild", "F04": "mild",
}
SPEAKER_RE = re.compile(r"/((?:F|M)C?\d+)(?:/|_)", re.I)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [_cpdsr_json_loads(line) for line in handle if line.strip()]


def write_jsonl_atomic(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def speaker(row):
    match = SPEAKER_RE.search(str(row.get("src", "")).replace("\\", "/"))
    return match.group(1).upper() if match else ""


def is_torgo(row):
    return bool(speaker(row))


def norm_text(row):
    return " ".join(str(row.get("text_norm") or row.get("text") or "").upper().split())


def rewrite_row(source, old_root, new_root):
    row = dict(source)
    for key in ("src", "tgt"):
        value = row.get(key)
        if isinstance(value, str) and value.startswith(old_root):
            row[key] = new_root.rstrip("/") + value[len(old_root.rstrip("/")):]
    return row


def annotate(source, split, mic=None):
    row = dict(source)
    spk = speaker(row)
    row["speaker"] = spk
    row["split"] = split
    row["group"] = "TORGO-control" if "C" in spk else f"TORGO-{SEVERITY.get(spk, 'unknown')}"
    row["text_norm"] = norm_text(row)
    if mic:
        row["mic"] = mic
    return row


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unique_by_src(rows):
    selected = {}
    for row in rows:
        selected.setdefault(row["src"], row)
    return [selected[key] for key in sorted(selected)]


def mic_name(path):
    if "/wav_headMic/" in path:
        return "headMic"
    if "/wav_arrayMic/" in path:
        return "arrayMic"
    raise ValueError(f"canonical TORGO source has an unsupported microphone: {path}")


def logical_key(path):
    return path.replace("/wav_headMic/", "/wav_MIC/").replace("/wav_arrayMic/", "/wav_MIC/")


def expand_balanced_mics(rows, split, preserve_repeats):
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[logical_key(row["src"])].append(row)
    output = []
    for key in sorted(grouped):
        sources = grouped[key]
        texts = {norm_text(row) for row in sources}
        targets = {row.get("tgt", "") for row in sources}
        if len(texts) != 1 or len(targets) != 1:
            raise RuntimeError(f"inconsistent paired microphones for {key}: texts={texts} targets={targets}")
        mic_repeats = collections.Counter(mic_name(row["src"]) for row in sources)
        repeats = max(mic_repeats.values()) if preserve_repeats else 1
        representative = sources[0]
        for mic, folder in (("headMic", "wav_headMic"), ("arrayMic", "wav_arrayMic")):
            path = key.replace("/wav_MIC/", f"/{folder}/")
            if not Path(path).is_file() or Path(path).stat().st_size == 0:
                continue
            for _ in range(repeats):
                row = annotate(representative, split, mic)
                row["src"] = path
                output.append(row)
    return output


def pair_coverage(rows):
    pairs = collections.defaultdict(set)
    for row in rows:
        path = row["src"]
        key = path.replace("/wav_headMic/", "/wav_MIC/").replace("/wav_arrayMic/", "/wav_MIC/")
        pairs[key].add(mic_name(path))
    counts = collections.Counter(
        "both" if mics == {"headMic", "arrayMic"} else next(iter(mics)) + "_only"
        for mics in pairs.values()
    )
    return dict(sorted(counts.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--path-from", default=_cpdsr_path(''))
    parser.add_argument("--path-to", required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    train_os = [rewrite_row(r, args.path_from, args.path_to)
                for r in read_jsonl(args.base_dir / "pairs_train_os_filt04.jsonl")]
    val_all = [rewrite_row(r, args.path_from, args.path_to)
               for r in read_jsonl(args.base_dir / "pairs_val_filt04.jsonl")]
    libri = [r for r in train_os if not is_torgo(r)]
    torgo_os = [r for r in train_os if is_torgo(r)]
    torgo_val = [r for r in val_all if is_torgo(r)]
    canonical_unique = unique_by_src(torgo_os + torgo_val)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "protocol": "speaker LOSO; canonical valid utterances; headMic+arrayMic; no held-out dev",
        "folds": {},
    }
    for fold in FOLDS:
        # The canonical filt04 manifests already contain both microphone rows.
        # Preserve them and their oversampling exactly; remove only the test speaker.
        train_torgo_base = [r for r in torgo_os + torgo_val if speaker(r) != fold]
        train_torgo = expand_balanced_mics(train_torgo_base, "train_stage2", preserve_repeats=True)
        test_base = [r for r in canonical_unique if speaker(r) == fold]
        test = unique_by_src(expand_balanced_mics(test_base, "test", preserve_repeats=False))

        stage2 = [dict(r, split="train_stage2", dataset="LibriTTS-clean") for r in libri]
        stage2 += train_torgo
        stage1 = [dict(r, split="train_stage1") for r in stage2]
        stage3 = [dict(r, split="train_stage3") for r in train_torgo]
        # This is not a dev split: all rows remain in Stage-2 training. It only keeps
        # the unchanged trainer's periodic health check inexpensive.
        monitor_pool = unique_by_src(train_torgo)
        monitor = [dict(r, split="train_stage2_monitor") for r in monitor_pool[:64]]

        fold_dir = args.output_dir / fold
        outputs = {
            "train_stage1.jsonl": stage1,
            "train_stage2.jsonl": stage2,
            "train_stage3.jsonl": stage3,
            "train_monitor64.jsonl": monitor,
            "test.jsonl": test,
        }
        for name, rows in outputs.items():
            write_jsonl_atomic(fold_dir / name, rows)

        src_sets = {name: {r["src"] for r in rows} for name, rows in outputs.items()}
        train_src = src_sets["train_stage2.jsonl"] | src_sets["train_stage3.jsonl"]
        test_src = src_sets["test.jsonl"]
        test_speaker_outside_test = sum(
            speaker(r) == fold for r in stage2 + stage3 + monitor
        )
        mic_counts = {
            name: dict(sorted(collections.Counter(r.get("mic", "LibriTTS") for r in rows).items()))
            for name, rows in outputs.items()
        }
        report = {
            "fold": fold,
            "test_speaker": fold,
            "counts": {name: len(rows) for name, rows in outputs.items()},
            "unique_src_counts": {name: len(values) for name, values in src_sets.items()},
            "mic_counts": mic_counts,
            "speaker_counts": {
                name: dict(sorted(collections.Counter(speaker(r) or "LibriTTS" for r in rows).items()))
                for name, rows in outputs.items()
            },
            "pair_coverage": {
                "train_unique": pair_coverage(unique_by_src(train_torgo)),
                "test": pair_coverage(test),
            },
            "leak_checks": {
                "test_speaker_rows_outside_test": test_speaker_outside_test,
                "train_test_src_overlap": len(train_src & test_src),
                "monitor_not_in_train": len(src_sets["train_monitor64.jsonl"] - src_sets["train_stage2.jsonl"]),
                "duplicate_test_src": len(test) - len(test_src),
            },
        }
        if any(report["leak_checks"].values()):
            raise RuntimeError(f"LOSO leakage in {fold}: {report['leak_checks']}")
        report["md5"] = {name: md5(fold_dir / name) for name in outputs}
        (fold_dir / "audit.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summary["folds"][fold] = report

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({fold: data["counts"] for fold, data in summary["folds"].items()}, indent=2))


if __name__ == "__main__":
    main()
