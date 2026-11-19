import argparse
import random
from pathlib import Path

import torch

from priorflat import models, paths
from priorflat.kr import region
from priorflat.train import data, select, trainer

ap = argparse.ArgumentParser(description="Train PriorFlat on the KR region (GPU).")
ap.add_argument("--model", required=True, choices=list(paths.MODELS))
where = ap.add_mutually_exclusive_group()
where.add_argument("--layers", type=int, nargs=2, metavar=("B", "E"), help="default: the paper's KR region")
where.add_argument("--curve", type=Path, help="a cut curve of 1_cut_curve.py; its KR region gives the layers")
where.add_argument("--arm", choices=["pre", "post", "all"], help="a layer-ablation arm of configs/paper.yaml")
ap.add_argument("--data", default=paths.PAPER["train"]["data"], help="a file of data/priorflat, without .json")
args = ap.parse_args()

if args.curve:
    b, e, _ = region.from_curve(args.curve)
elif args.arm:
    b, e = paths.PAPER["ablation"][args.model][args.arm]["layers"]
else:
    b, e = args.layers or paths.PAPER["models"][args.model]["kr"]
tag = f"{b}_{e}" if args.layers else args.arm or "kr"
out = paths.OUT / "adapters" / args.model / f"{args.data}_{tag}"
out.mkdir(parents=True, exist_ok=True)
random.seed(0)
torch.manual_seed(0)  # before the model loads, so the LoRA starts from the same weights
vlm = models.load(args.model)
log = trainer.train(vlm, data.load(args.data), range(b, e + 1), out)
print(f"epoch rule: e{select.epoch(log)}; adapters in {out}; GPU {torch.cuda.get_device_name()}")
