import torch
import torch.nn.functional as F


def evidence_loss(vlm, samples):
    # cross-entropy on the stated answer of each sample with evidence in the prompt
    b = vlm.text_inputs([s["prompt"] for s in samples], [s["target"] for s in samples])
    ns = [len(vlm.tokenizer.encode(s["target"], add_special_tokens=False)) for s in samples]
    logits = vlm.model(**b, logits_to_keep=max(ns) + 1).logits.float()  # left padding: answers end every row
    ids = b["input_ids"]
    return torch.stack([F.cross_entropy(logits[r, -n - 1:-1], ids[r, -n:]) for r, n in enumerate(ns)]).mean()


def value_logprobs(vlm, samples, values: dict):
    # per sample, the summed log-probability of " <value>" after the prompt and prefill, for every attribute value
    prompts, conts, spans = [], [], []
    for s in samples:
        for v in values[s["attr"]]:
            prompts.append(s["prompt"])
            conts.append(s["prefill"] + " " + v)
            spans.append(len(vlm.tokenizer.encode(" " + v, add_special_tokens=False)))
    b = vlm.text_inputs(prompts, conts)
    lp = vlm.model(**b, logits_to_keep=max(spans) + 1).logits.float().log_softmax(-1)
    ids = b["input_ids"]
    lps = torch.stack([lp[r, -n - 1:-1].gather(-1, ids[r, -n:, None]).sum() for r, n in enumerate(spans)])
    return list(lps.split([len(values[s["attr"]]) for s in samples]))


def flat_loss(vlm, samples, values: dict):
    # cross-entropy to the uniform distribution over the attribute's values (samples without evidence)
    return torch.stack([-x.log_softmax(0).mean() for x in value_logprobs(vlm, samples, values)]).mean()
