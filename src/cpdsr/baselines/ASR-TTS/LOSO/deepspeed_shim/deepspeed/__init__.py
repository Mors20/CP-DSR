"""Import compatibility for CosyVoice torch-DDP training without DeepSpeed."""


def add_config_arguments(parser):
    parser.add_argument("--deepspeed_config", default="")
    return parser


def _unavailable(*args, **kwargs):
    raise RuntimeError("DeepSpeed is unavailable; use --train_engine torch_ddp")


init_distributed = _unavailable
initialize = _unavailable
