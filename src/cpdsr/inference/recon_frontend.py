"""Reconstruct a full HF frontend dir from a B milestone's frontend_trainable (uaframe base +
the milestone's unfrozen top-layer/lm_head weights). usage: <milestone.pt> <uaframe_dir> <out_dir>"""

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

import sys, os, shutil, torch
from cosy_core import Wav2VecFrontend
ckpt, uaframe, out = sys.argv[1], sys.argv[2], sys.argv[3]
f = Wav2VecFrontend(uaframe, "cpu", unfreeze_top=0)
d = _cpdsr_checkpoint_load(ckpt, map_location="cpu")
assert "frontend_trainable" in d, "milestone has no frontend_trainable"
f.load_state_dict_trainable(d["frontend_trainable"])
os.makedirs(out, exist_ok=True)
f.model.save_pretrained(out)
for fn in ("vocab.json", "preprocessor_config.json", "tokenizer_config.json", "special_tokens_map.json"):
    s = os.path.join(uaframe, fn)
    if os.path.exists(s):
        shutil.copy(s, out)
print("reconstructed frontend ->", out)
