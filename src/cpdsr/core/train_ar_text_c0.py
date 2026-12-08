"""CP-DSR release stub of maskgct_whisper_s2a/train_ar_text_c0.py.

Only norm_txt (plus the CHARS / c2i constants its body reads) survives, copied
VERBATIM from maskgct_whisper_s2a/train_ar_text_c0.py
(md5 f18e0b496f5515da43d557beaf940c59). Everything else in that module (the
SpeechTokenizer AR+CTC trainer, whisper_batch, DS, load_pairs, ...) was removed
for the release; cosy_core.load_rows (text_case="legacy_upper") is the consumer.
"""
CHARS = " ABCDEFGHIJKLMNOPQRSTUVWXYZ'"
c2i = {c: i for i, c in enumerate(CHARS)}


def norm_txt(t):
    return "".join(ch for ch in t.upper() if ch in c2i)
