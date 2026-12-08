#!/usr/bin/env python3
"""Bridge MaskGCT English IPA CTC tokens to GPT-SoVITS v2 ARPAbet."""

from pathlib import Path as _CPDSRPath
import sys as _cpdsr_sys
for _cpdsr_parent in _CPDSRPath(__file__).resolve().parents:
    if (_cpdsr_parent / "config/assets.json").is_file():
        _cpdsr_sys.path.insert(0, str(_cpdsr_parent / "scripts"))
        break
else:
    raise RuntimeError("Cannot locate CP-DSR release root")
from release_paths import bindings as _cpdsr_bindings
_cpdsr_path, _cpdsr_json_load, _cpdsr_json_loads, _cpdsr_checkpoint_load = _cpdsr_bindings(__file__)


import json
import os

import torch


IPA_TO_ARPA = {
    "iː": ["IY1"],
    "ɪ": ["IH1"],
    "ɜː": ["ER1"],
    "ɚ": ["ER0"],
    "oːɹ": ["AO1", "R"],
    "ɔː": ["AO1"],
    "ɔːɹ": ["AO1", "R"],
    "ɑː": ["AA1"],
    "uː": ["UW1"],
    "ʊ": ["UH1"],
    "ɑːɹ": ["AA1", "R"],
    "ʌ": ["AH1"],
    "ɛ": ["EH1"],
    "æ": ["AE1"],
    "eɪ": ["EY1"],
    "aɪ": ["AY1"],
    "ɔɪ": ["OY1"],
    "aʊ": ["AW1"],
    "oʊ": ["OW1"],
    "ɪɹ": ["IH1", "R"],
    "ɛɹ": ["EH1", "R"],
    "ʊɹ": ["UH1", "R"],
    "p": ["P"],
    "b": ["B"],
    "t": ["T"],
    "d": ["D"],
    "k": ["K"],
    "ɡ": ["G"],
    "g": ["G"],
    "f": ["F"],
    "v": ["V"],
    "θ": ["TH"],
    "ð": ["DH"],
    "s": ["S"],
    "z": ["Z"],
    "ʃ": ["SH"],
    "ʒ": ["ZH"],
    "h": ["HH"],
    "tʃ": ["CH"],
    "dʒ": ["JH"],
    "m": ["M"],
    "n": ["N"],
    "ŋ": ["NG"],
    "j": ["Y"],
    "w": ["W"],
    "ɹ": ["R"],
    "r": ["R"],
    "l": ["L"],
    "tɹ": ["T", "R"],
    "dɹ": ["D", "R"],
    "ts": ["T", "S"],
    "dz": ["D", "Z"],
    "i": ["IY1"],
    "ɔ": ["AO1"],
    "ə": ["AH0"],
    "ɾ": ["T"],
    "iə": ["IY1", "AH0"],
    "u": ["UW1"],
    "oː": ["OW1"],
    "ɛː": ["EH1"],
    "ɪː": ["IY1"],
    "aɪə": ["AY1", "AH0"],
    "aɪɚ": ["AY1", "ER0"],
    "ɑ": ["AA1"],
    "ɒ": ["AA1"],
    "ɜ": ["ER1"],
    "ɫ": ["L"],
}

SKIP = {"_", "*", ":", "…", "ː", ",", ".", "?", "!", ";", "'", '"'}


def load_id_to_phone(frontend_checkpoint):
    path = os.path.join(frontend_checkpoint, "maskgct_phone_vocab.json")
    payload = _cpdsr_json_load(open(path, encoding="utf-8"))
    vocab = payload.get("vocab", payload)
    return {int(index): phone for phone, index in vocab.items()}


def collapse_ctc_ids(frame_ids, blank):
    collapsed = []
    previous = None
    for token in frame_ids:
        token = int(token)
        if token != previous and token != blank:
            collapsed.append(token)
        previous = token
    return collapsed


def bridge_phone_tokens(tokens):
    symbols = []
    unknown = []
    for token in tokens:
        if token in SKIP:
            continue
        mapped = IPA_TO_ARPA.get(token)
        if mapped is None:
            symbols.append("UNK")
            unknown.append(token)
        else:
            symbols.extend(mapped)
    return symbols or ["UNK"], unknown


def predict_gpt_sovits_phone_ids(
    frontend,
    source_wav,
    device,
    blank,
    id_to_phone,
    load_wav,
    cleaned_text_to_sequence,
):
    from train_prefix import encode_feats_ctc_probs

    _, ctc_arg, valid, _ = encode_feats_ctc_probs(
        frontend, [load_wav(source_wav, 16000)], device
    )
    collapsed = collapse_ctc_ids(ctc_arg[0, : int(valid[0])].tolist(), blank)
    ipa_tokens = [id_to_phone[token] for token in collapsed]
    symbols, unknown = bridge_phone_tokens(ipa_tokens)
    ids = cleaned_text_to_sequence(symbols, "v2")
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0), {
        "ctc_phone_ids": collapsed,
        "ctc_ipa_tokens": ipa_tokens,
        "gpt_sovits_phone_symbols": symbols,
        "unknown_ipa_tokens": unknown,
    }
