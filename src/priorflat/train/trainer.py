import json
import random
import time

import numpy as np
import torch

from priorflat import paths
from priorflat.train import data, lora
from priorflat.train.loss import evidence_loss, flat_loss, value_logprobs

ABSTAIN = ("can't tell", "cannot tell", "can not tell", "can't determine", "cannot determine")


def judge(s: dict, text: str, values: dict) -> str:
    # the attribute value the answer names first, ABSTAIN, or OTHER
    t = text.lower()
    if any(m in t for m in ABSTAIN):
        return "ABSTAIN"
    hits = [(t.find(v.lower()), v) for v in values[s["attr"]] if v.lower() in t]
    return min(hits)[1] if hits else "OTHER"


@torch.no_grad()
def evaluate(vlm, val: list, values: dict) -> dict:
    # held-out samples: accuracy of the greedy answer with evidence; p(remembered value) after the prefill without
    outs = [o for k in range(0, len(val), 32) for o in vlm.generate_text([s["prompt"] for s in val[k:k + 32]], 24)]
    ok = {}
    for s, o in zip(val, outs):
        ok.setdefault(s["kind"], []).append(judge(s, o, values) == s["target_value"])
    ne = [s for s in val if s["kind"] == "no_evidence"]
    lps = [x for k in range(0, len(ne), 16) for x in value_logprobs(vlm, ne[k:k + 16], values)]
    p_mem = np.mean([float(x.softmax(0)[values[s["attr"]].index(s["memory"])]) for s, x in zip(ne, lps)])
    chance = np.mean([1 / len(values[s["attr"]]) for s in ne])
    acc = {f"val_{k}": float(np.mean(v)) for k, v in ok.items() if k != "no_evidence"}
    return {**acc, "val_no_evidence": float(1 - abs(p_mem - chance)), "val_p_memory": float(p_mem),
            "val_chance": float(chance)}


def train(vlm, kb: dict, layers, out):
    # PriorFlat: LoRA on `layers`, evidence samples to their stated answer, no-evidence samples to a flat
    # distribution over the attribute's values; saves the adapter after every epoch as out/e<N>
    cfg, values = paths.PAPER["train"], kb["values"]
    pm = lora.new(vlm.model, layers)
    vlm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(vlm.model, "_require_grads_hook"):  # backward then stops at the first LoRA layer
        vlm.model.disable_input_require_grads()
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=0.0)
    samples, val, log, t0 = data.samples(kb, "train"), data.samples(kb, "val"), [], time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        pm.train()
        random.Random(epoch - 1).shuffle(samples)
        losses = []
        for s in range(0, len(samples), cfg["batch_size"]):
            opt.zero_grad()
            batch, total = samples[s:s + cfg["batch_size"]], 0.0
            for m in range(0, len(batch), cfg["micro_batch"]):
                part = batch[m:m + cfg["micro_batch"]]
                flat = [x for x in part if x["target_value"] == "UNIFORM"]
                ev = [x for x in part if x["target_value"] != "UNIFORM"]
                loss = 0.0
                if ev:
                    loss = loss + evidence_loss(vlm, ev) * len(ev) / len(batch)
                if flat:
                    loss = loss + flat_loss(vlm, flat, values) * len(flat) / len(batch)
                loss.backward()
                total += float(loss)
            opt.step()
            losses.append(total)
        pm.eval()
        log.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **evaluate(vlm, val, values),
                    "seconds": round(time.time() - t0)})
        print(log[-1], flush=True)
        pm.save_pretrained(str(out / f"e{epoch}"))
    (out / "log.json").write_text(json.dumps(log, indent=1) + "\n")
    return log
