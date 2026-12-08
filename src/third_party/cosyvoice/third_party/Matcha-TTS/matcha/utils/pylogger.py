import logging

try:
    from lightning.pytorch.utilities import rank_zero_only
except Exception:
    def rank_zero_only(fn):
        return fn


def get_pylogger(name: str = __name__) -> logging.Logger:
    logger = logging.getLogger(name)
    logging_levels = tuple('debug info warning error exception fatal critical'.split())
    for level in logging_levels:
        setattr(logger, level, rank_zero_only(getattr(logger, level)))
    return logger
