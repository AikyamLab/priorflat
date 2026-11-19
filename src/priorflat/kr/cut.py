from contextlib import contextmanager

import torch
from transformers import DynamicCache


@contextmanager
def attention_masks(attn_modules, masks):
    # give layer i the 4D bool mask masks[i] (True = may attend) in place of the model's own mask; SDPA only
    def hook(mask):
        return lambda mod, args, kwargs: (args, {**kwargs, "attention_mask": mask})
    hs = [m.register_forward_pre_hook(hook(k), with_kwargs=True) for m, k in zip(attn_modules, masks)]
    try:
        yield
    finally:
        for h in hs:
            h.remove()


def candidate_tokens(tokenizer, text: str, candidates, suffix):
    # [n_candidates, n] tokens of each candidate and "}" after `text`, right-padded, and the mask of real tokens
    base = tokenizer(text, add_special_tokens=False).input_ids
    assert base[len(base) - suffix.shape[1]:] == suffix[0].tolist(), "text does not end with the suffix"
    full = [tokenizer(text + c + "}", add_special_tokens=False).input_ids for c in candidates]
    assert all(t[:len(base)] == base for t in full), "a candidate token merges with the prompt"
    ids = [t[len(base):] for t in full]
    n = max(map(len, ids))
    tokens = torch.tensor([t + t[-1:] * (n - len(t)) for t in ids])
    return tokens, torch.arange(n) < torch.tensor([len(t) for t in ids])[:, None]


class Cut:
    # one image prompt prefilled with "{": a clean run to the end of the image, then the text after the image
    # and the candidate tokens, which may not attend to the image tokens in the blocked layers
    def __init__(self, vlm, prompt: str, image):
        self.vlm, self.dev = vlm, vlm.model.device
        self.attn = [layer.self_attn for layer in vlm.layers]
        x = vlm.inputs([prompt], [image], prefill="{")
        ids = x["input_ids"][0]
        self.img = torch.isin(ids, torch.as_tensor(vlm.model.config.image_token_id)).nonzero().flatten()
        n = int(self.img.max()) + 1
        self.suffix, self.pos = ids[n:][None], vlm.suffix_positions(x, n)
        with torch.no_grad():
            o = vlm.model(**vlm.device_inputs(x), use_cache=True, logits_to_keep=1)
        self.kv = [(lay.keys[:, :, :n], lay.values[:, :, :n]) for lay in o.past_key_values.layers]

    def run(self, ids, pos, kv, own, blocked):
        # new tokens on the cache kv; each sees the cache and the new tokens `own` allows
        n_past, q = kv[0][0].shape[2], ids.shape[1]
        sees = torch.cat([torch.ones(q, n_past, dtype=torch.bool), own], 1)[None, None].to(self.dev)
        blind = sees.clone()
        blind[..., self.img.to(self.dev)] = False
        masks = [blind if layer in blocked else sees for layer in range(len(self.attn))]
        cache = DynamicCache(ddp_cache_data=[(k.expand(1, -1, -1, -1), v.expand(1, -1, -1, -1)) for k, v in kv])
        with torch.no_grad(), attention_masks(self.attn, masks):
            return self.vlm.model(input_ids=ids.to(self.dev), position_ids=pos.to(self.dev),
                                  attention_mask=torch.ones(1, n_past + q, dtype=torch.long, device=self.dev),
                                  past_key_values=cache, use_cache=True, logits_to_keep=q,
                                  cache_position=torch.arange(n_past, n_past + q, device=self.dev))

    def logp(self, tokens, real, blocked):
        # [n_candidates, n] log-probabilities of the candidate tokens (0 at padding); all candidates in one row
        q = self.suffix.shape[1]
        o = self.run(self.suffix, self.pos, self.kv, torch.ones(q, q, dtype=torch.bool).tril(), blocked)
        out = [o.logits[0, -1].float().log_softmax(-1)[tokens[:, 0].to(self.dev)].cpu()[:, None]]
        n_cands, n = tokens.shape
        if n > 1:
            cache = [(lay.keys, lay.values) for lay in o.past_key_values.layers]
            own = torch.block_diag(*[torch.ones(n - 1, n - 1, dtype=torch.bool).tril()] * n_cands)
            last = self.pos[..., -1:]
            pos = last + torch.arange(1, n, device=last.device).repeat(n_cands)
            lg = self.run(tokens[:, :-1].reshape(1, -1), pos, cache, own, blocked).logits[0]
            lg = lg.float().log_softmax(-1).reshape(n_cands, n - 1, -1)
            out.append(lg.gather(-1, tokens[:, 1:, None].to(lg.device))[..., 0].cpu())
        return torch.where(real, torch.cat(out, 1), 0.0)
