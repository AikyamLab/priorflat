import argparse
import json
from pathlib import Path

from priorflat import paths
from priorflat.train import select

ap = argparse.ArgumentParser(description="Epoch selection.")
ap.add_argument("--model", required=True, choices=list(paths.MODELS))
ap.add_argument("--log", type=Path, help="log.json of a 3_train.py run; default: KR region run.")
args = ap.parse_args()

run = paths.OUT / "adapters" / args.model / f"{paths.PAPER['train']['data']}_kr"
log = json.loads((args.log or run / "log.json").read_text())
for h in log:
    print(f"e{h['epoch']}: p_memory / chance = {h['val_p_memory'] / h['val_chance']:.4f}")
print(f"{args.model}: e{select.epoch(log)}")
