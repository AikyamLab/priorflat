import argparse
import json
from pathlib import Path

from priorflat import paths
from priorflat.train import select

ap = argparse.ArgumentParser(description="Pick the PriorFlat epoch from a training log (CPU).")
ap.add_argument("--model", required=True, choices=list(paths.MODELS))
ap.add_argument("--log", type=Path, help="default results/train/<model>.json (the paper's runs)")
args = ap.parse_args()

log = json.loads((args.log or paths.RESULTS / "train" / f"{args.model}.json").read_text())
for h in log:
    print(f"e{h['epoch']}: p_memory / chance = {h['val_p_memory'] / h['val_chance']:.4f}")
print(f"{args.model}: e{select.epoch(log)}")
