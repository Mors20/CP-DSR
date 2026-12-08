"""Narrow, checked CLI portability patches; frozen source and tensors stay unchanged."""
CDSD_INFER = 'src/cpdsr/backbones/CosyVoice/datasets/CDSD/infer_stage2_listening_zh.py'


def apply_portability_patch(relative, text):
    if relative != CDSD_INFER:
        return text, []
    replacements = [
        ('    parser.add_argument("--checkpoint", required=True)\n',
         '    parser.add_argument("--checkpoint", required=True)\n'
         '    parser.add_argument("--frontend-checkpoint", required=True,\n'
         '                        help="Explicit migrated CDSD Stage-1 path")\n'),
        ('    saved = SimpleNamespace(**checkpoint["args"])\n',
         '    saved = SimpleNamespace(**checkpoint["args"])\n'
         '    saved.w2v_ckpt = args.frontend_checkpoint\n'),
    ]
    for old, new in replacements:
        if text.count(old) != 1:
            raise ValueError('CDSD frontend-path patch no longer matches source; stop for review')
        text = text.replace(old, new, 1)
    return text, ['cdsd-explicit-frontend-path']
