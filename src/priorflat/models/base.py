import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


class VLM:
    # one vision-language model, its processor, and the two greedy decoders the experiments use
    auto = AutoModelForImageTextToText

    def __init__(self, spec: dict, dtype=torch.bfloat16):
        self.model = self.auto.from_pretrained(spec["id"], dtype=dtype, device_map="cuda",
                                               attn_implementation="sdpa").eval()
        self.processor = AutoProcessor.from_pretrained(spec["id"])
        self.processor.tokenizer.padding_side = "left"
        self.tokenizer = self.processor.tokenizer
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])

    @property
    def layers(self):
        return self.model.get_decoder().layers

    def chat(self, prompt: str, n_images: int = 1) -> str:
        content = [{"type": "image"}] * n_images + [{"type": "text", "text": prompt}]
        turn = [{"role": "user", "content": content}]
        return self.processor.apply_chat_template(turn, tokenize=False, add_generation_prompt=True)

    def inputs(self, prompts, images, prefill=""):  # per prompt one image, or a list of images (MMMU)
        texts = [self.chat(p, len(im) if isinstance(im, list) else 1) + prefill for p, im in zip(prompts, images)]
        return self.processor(text=texts, images=images, padding=True, return_tensors="pt")

    def text_inputs(self, prompts, continuations=None):
        conts = continuations or [""] * len(prompts)
        texts = [self.chat(p, 0) + c for p, c in zip(prompts, conts)]
        return self.processor(text=texts, padding=True, return_tensors="pt").to(self.model.device)

    def greedy(self, x, max_new: int):
        out = self.model.generate(**x, max_new_tokens=max_new, do_sample=False, top_p=None, top_k=None,
                                  temperature=None)
        return self.processor.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)

    @torch.inference_mode()
    def generate(self, prompts, images, max_new: int):
        # batched greedy decoding (ViLP-P, Visual CounterFact)
        return self.greedy(self.inputs(prompts, [[im] for im in images]).to(self.model.device, self.model.dtype),
                           max_new)

    @torch.inference_mode()
    def generate_text(self, prompts, max_new: int):
        return self.greedy(self.text_inputs(prompts), max_new)

    def prefill(self, x):
        return self.model(**x, use_cache=True, logits_to_keep=1)

    def step(self, out, token: int):
        ids = torch.tensor([[token]], device=self.model.device)
        return self.model(input_ids=ids, past_key_values=out.past_key_values, use_cache=True)

    @torch.no_grad()
    def respond(self, prompt: str, image, max_new: int) -> str:
        # one question, greedy, token by token on the KV cache (VLMBias, PhD-ccs); as in the paper's runs,
        # the pixel values stay float32 here, while generate() casts them to the model dtype
        out, tokens = self.prefill(self.inputs([prompt], [image]).to(self.model.device)), []
        for _ in range(max_new):
            nxt = out.logits[0, -1].float().argmax().item()
            if nxt in self.eos:
                break
            tokens.append(nxt)
            out = self.step(out, nxt)
        return self.tokenizer.decode(tokens, skip_special_tokens=True).strip()

    def device_inputs(self, x):  # the cut runner's prefix inputs, float tensors in the model dtype
        return x.to(self.model.device, self.model.dtype)

    def suffix_positions(self, x, n_prefix: int):
        return torch.arange(n_prefix, x["input_ids"].shape[1])[None]
