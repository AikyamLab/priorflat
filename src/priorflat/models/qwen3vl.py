from transformers import Qwen3VLForConditionalGeneration

from priorflat.models.base import VLM


class Qwen3VL(VLM):
    # Qwen3-VL keeps the M-RoPE offset of the last prompt on the model; a new prompt must clear it
    auto = Qwen3VLForConditionalGeneration

    def reset(self):
        self.model.model.rope_deltas = None

    def text_inputs(self, prompts, continuations=None):  # a text-only forward must not reuse an image offset
        self.reset()
        return super().text_inputs(prompts, continuations)

    def prefill(self, x):
        self.reset()
        return super().prefill(x)

    def step(self, out, token: int):
        self.model.model.rope_deltas = out.rope_deltas
        return super().step(out, token)

    def device_inputs(self, x):
        return x.to(self.model.device)

    def suffix_positions(self, x, n_prefix: int):
        x = {k: x[k].to(self.model.device) for k in ("input_ids", "image_grid_thw", "attention_mask")}
        pos, _ = self.model.model.get_rope_index(x["input_ids"], x["image_grid_thw"], None, x["attention_mask"])
        return pos[:, :, n_prefix:]
