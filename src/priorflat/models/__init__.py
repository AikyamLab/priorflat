from priorflat.models.base import VLM
from priorflat.models.qwen3vl import Qwen3VL
from priorflat.paths import MODELS

FAMILIES = {"qwen3vl": Qwen3VL, "internvl": VLM, "gemma3": VLM}


def load(name: str, **kwargs) -> VLM:
    spec = MODELS[name]
    return FAMILIES[spec["family"]](spec, **kwargs)
