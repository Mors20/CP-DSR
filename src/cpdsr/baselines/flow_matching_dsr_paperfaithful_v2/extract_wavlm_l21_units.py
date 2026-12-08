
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
from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
from pathlib import Path

import joblib
import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF
from sklearn.cluster import MiniBatchKMeans
from transformers.utils import cached_file
from transformers import Wav2Vec2FeatureExtractor, WavLMModel


def read_jsonl(path, limit=0):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(_cpdsr_json_loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def collapse_units(units):
    out = []
    prev = None
    for u in units:
        u = int(u)
        if u != prev:
            out.append(u)
            prev = u
    return out


class SileroTrim:
    def __init__(self, enabled=True, repo=""):
        self.enabled = enabled
        self.model = None
        self.get_speech_timestamps = None
        self.collect_chunks = None
        if enabled:
            if repo:
                self.model, utils = torch.hub.load(repo, "silero_vad", source="local", trust_repo=True)
            else:
                self.model, utils = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
            self.get_speech_timestamps, _, _, _, self.collect_chunks = utils

    def __call__(self, wav, sr):
        if not self.enabled:
            return wav
        if sr != 16000:
            wav16 = AF.resample(wav, sr, 16000)
            sr = 16000
        else:
            wav16 = wav
        ts = self.get_speech_timestamps(wav16, self.model, sampling_rate=sr)
        if not ts:
            return wav16
        return self.collect_chunks(ts, wav16)


class WavLMUnitizer:
    def __init__(self, model_id, layer, device, vad):
        self.device = torch.device(device)
        self.layer = layer
        self.vad = vad
        self.feat = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
        self.model, info = WavLMModel.from_pretrained(
            model_id,
            output_hidden_states=True,
            output_loading_info=True,
        )
        self._repair_pos_conv_weight_norm(model_id, info)
        self.model = self.model.to(self.device).eval()

    def _repair_pos_conv_weight_norm(self, model_id, info):
        missing = set(info.get("missing_keys", []))
        unexpected = set(info.get("unexpected_keys", []))
        need = {
            "encoder.pos_conv_embed.conv.parametrizations.weight.original0",
            "encoder.pos_conv_embed.conv.parametrizations.weight.original1",
        }
        old = {
            "encoder.pos_conv_embed.conv.weight_g",
            "encoder.pos_conv_embed.conv.weight_v",
        }
        if not (need & missing and old <= unexpected):
            return
        state = None
        for filename in ("model.safetensors", "pytorch_model.bin"):
            try:
                path = cached_file(model_id, filename)
            except Exception:
                continue
            if filename.endswith(".safetensors"):
                from safetensors.torch import load_file

                state = load_file(path)
            else:
                state = _cpdsr_checkpoint_load(path, map_location="cpu")
            break
        if state is None:
            raise RuntimeError("could not locate WavLM checkpoint to repair pos-conv weight_norm")
        conv = self.model.encoder.pos_conv_embed.conv
        with torch.no_grad():
            conv.parametrizations.weight.original0.copy_(state["encoder.pos_conv_embed.conv.weight_g"])
            conv.parametrizations.weight.original1.copy_(state["encoder.pos_conv_embed.conv.weight_v"])
        print("repaired WavLM pos-conv weight_norm parameters", flush=True)

    def load_wav(self, path):
        wav, sr = torchaudio.load(path)
        wav = wav.float().mean(dim=0)
        # WavLM always expects 16 kHz. SileroTrim used to perform this
        # conversion only when VAD was enabled, which silently fed 24 kHz
        # LibriTTS samples to WavLM as if they were 16 kHz under --no_vad.
        if sr != 16000:
            wav = AF.resample(wav, sr, 16000)
            sr = 16000
        wav = self.vad(wav, sr)
        peak = wav.abs().max().clamp_min(1e-4)
        return (wav / peak).clamp(-1, 1)

    @torch.no_grad()
    def features(self, path):
        wav = self.load_wav(path).cpu().numpy()
        batch = self.feat(wav, sampling_rate=16000, return_tensors="pt")
        batch = {k: v.to(self.device) for k, v in batch.items()}
        out = self.model(**batch, output_hidden_states=True)
        return out.hidden_states[self.layer][0].detach().float().cpu().numpy()

    @torch.no_grad()
    def features_batch(self, paths, load_workers=4):
        with ThreadPoolExecutor(max_workers=load_workers) as pool:
            wavs = list(pool.map(self.load_wav, paths))
        arrays = [wav.cpu().numpy() for wav in wavs]
        batch = self.feat(
            arrays,
            sampling_rate=16000,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_lengths = batch["attention_mask"].sum(dim=1)
        batch = {k: v.to(self.device) for k, v in batch.items()}
        out = self.model(**batch, output_hidden_states=True)
        hidden = out.hidden_states[self.layer].detach().float().cpu().numpy()
        feature_lengths = self.model._get_feat_extract_output_lengths(input_lengths).tolist()
        return [hidden[i, : int(length)] for i, length in enumerate(feature_lengths)]

    def units(self, path, kmeans):
        return collapse_units(kmeans.predict(self.features(path)))

    def units_batch(self, paths, kmeans, load_workers=4):
        features = self.features_batch(paths, load_workers=load_workers)
        lengths = [len(item) for item in features]
        labels = kmeans.predict(np.concatenate(features, axis=0))
        offsets = np.cumsum([0, *lengths])
        return [collapse_units(labels[offsets[i] : offsets[i + 1]]) for i in range(len(paths))]


def sample_features(unitizer, rows, sample_rows, frames_per_utt, seed):
    rng = random.Random(seed)
    candidates = rows[:]
    rng.shuffle(candidates)
    xs = []
    for i, row in enumerate(candidates[:sample_rows], 1):
        z = unitizer.features(row["src"])
        if len(z) > frames_per_utt:
            idx = np.asarray(rng.sample(range(len(z)), frames_per_utt), dtype=np.int64)
            z = z[idx]
        xs.append(z)
        if i % 100 == 0:
            print(f"sampled_features rows={i} frames={sum(len(x) for x in xs)}", flush=True)
    return np.concatenate(xs, axis=0)


def convert(
    unitizer,
    kmeans,
    rows,
    out_jsonl,
    shard_id=0,
    num_shards=1,
    inference_batch_size=1,
    load_workers=4,
):
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    ok = err = 0
    indexed_rows = [
        (shard_id + i * num_shards, row) for i, row in enumerate(rows)
    ]
    indexed_rows.sort(key=lambda item: (int(item[1].get("seq_est", 0)), item[0]))
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for start in range(0, len(indexed_rows), inference_batch_size):
            items = indexed_rows[start : start + inference_batch_size]
            try:
                batch_units = unitizer.units_batch(
                    [row["src"] for _, row in items],
                    kmeans,
                    load_workers=load_workers,
                )
                records = [
                    {**row, "_pf_idx": pf_idx, "src_units": units, "error": ""}
                    for (pf_idx, row), units in zip(items, batch_units)
                ]
            except Exception as exc:
                print(f"batch fallback start={start} error={exc!r}", flush=True)
                records = []
                for pf_idx, row in items:
                    try:
                        units = unitizer.units(row["src"], kmeans)
                        records.append(
                            {**row, "_pf_idx": pf_idx, "src_units": units, "error": ""}
                        )
                    except Exception as item_exc:
                        records.append(
                            {**row, "_pf_idx": pf_idx, "src_units": [], "error": repr(item_exc)}
                        )
            for rec in records:
                ok += not bool(rec["error"])
                err += bool(rec["error"])
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done = start + len(items)
            if done % 100 < inference_batch_size or done == len(indexed_rows):
                f.flush()
                print(f"converted {done}/{len(rows)} ok={ok} err={err}", flush=True)
    print(f"wrote {out_jsonl} ok={ok} err={err}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_manifest", required=True)
    ap.add_argument("--val_manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model_id", default="microsoft/wavlm-large")
    ap.add_argument("--layer", type=int, default=21)
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--sample_rows", type=int, default=30000)
    ap.add_argument("--sample_frames_per_utt", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=4096)
    ap.add_argument("--train_limit", type=int, default=0)
    ap.add_argument("--val_limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no_vad", action="store_true")
    ap.add_argument("--silero_repo", default="")
    ap.add_argument("--fit_kmeans_only", action="store_true")
    ap.add_argument("--convert_only", action="store_true")
    ap.add_argument("--split", choices=["train", "valid", "both"], default="both")
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--out_suffix", default="")
    ap.add_argument("--inference_batch_size", type=int, default=1)
    ap.add_argument("--load_workers", type=int, default=4)
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    train_rows = read_jsonl(args.train_manifest, args.train_limit)
    val_rows = read_jsonl(args.val_manifest, args.val_limit)
    vad = SileroTrim(enabled=not args.no_vad, repo=args.silero_repo)
    unitizer = WavLMUnitizer(args.model_id, args.layer, args.device, vad)

    km_path = os.path.join(args.out_dir, f"wavlm_large_l{args.layer}_k{args.k}.joblib")
    if os.path.exists(km_path):
        kmeans = joblib.load(km_path)
        print(f"loaded kmeans {km_path}", flush=True)
    elif args.convert_only:
        raise FileNotFoundError(km_path)
    else:
        x = sample_features(unitizer, train_rows, args.sample_rows, args.sample_frames_per_utt, args.seed)
        print(f"kmeans fit frames={x.shape[0]} dim={x.shape[1]} k={args.k}", flush=True)
        kmeans = MiniBatchKMeans(n_clusters=args.k, batch_size=args.batch_size, random_state=args.seed, verbose=1)
        kmeans.fit(x)
        joblib.dump(kmeans, km_path)
        print(f"saved kmeans {km_path}", flush=True)
    if args.fit_kmeans_only:
        return

    suffix = args.out_suffix or (f".shard{args.shard_id:02d}" if args.num_shards > 1 else "")
    if args.split in ("train", "both"):
        rows = train_rows[args.shard_id :: args.num_shards]
        convert(
            unitizer,
            kmeans,
            rows,
            os.path.join(args.out_dir, f"train_units{suffix}.jsonl"),
            shard_id=args.shard_id,
            num_shards=args.num_shards,
            inference_batch_size=args.inference_batch_size,
            load_workers=args.load_workers,
        )
    if args.split in ("valid", "both"):
        rows = val_rows[args.shard_id :: args.num_shards]
        convert(
            unitizer,
            kmeans,
            rows,
            os.path.join(args.out_dir, f"valid_units{suffix}.jsonl"),
            shard_id=args.shard_id,
            num_shards=args.num_shards,
            inference_batch_size=args.inference_batch_size,
            load_workers=args.load_workers,
        )


if __name__ == "__main__":
    main()
