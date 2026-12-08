# Inference-only import surface for CosyVoice use. Avoid importing training utilities
# that require lightning when only matcha.utils.pylogger is needed.
try:
    from matcha.utils.pylogger import get_pylogger
except Exception:
    get_pylogger = None
