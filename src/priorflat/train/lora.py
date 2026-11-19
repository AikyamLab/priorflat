from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import LoraLayer

from priorflat import paths


def targets(layers) -> str:
    # the attention and MLP projections of the listed language-model layers
    return (r"model\.language_model\.layers\.(" + "|".join(map(str, layers)) + r")\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))")


def new(model, layers):
    cfg = paths.PAPER["train"]
    lora = LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"],
                      target_modules=targets(layers), bias="none")
    return get_peft_model(model, lora)  # freezes every weight but the adapter's


def load(model, path, s: float = 1.0):
    # a saved adapter with its update multiplied by the strength s
    pm = PeftModel.from_pretrained(model, str(path)).eval()
    for m in pm.modules():
        if isinstance(m, LoraLayer):
            for k in m.scaling:
                m.scaling[k] *= s
    return pm
