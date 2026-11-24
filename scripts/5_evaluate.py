import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch

from priorflat import models, paths
from priorflat.benchmarks import BENCHMARKS, general
from priorflat.eval import answer
from priorflat.train import lora, select

SETS = BENCHMARKS | general.GENERAL

ap = argparse.ArgumentParser(description="Free-text answers of PriorFlat (and the base model) on a test set (GPU).")
ap.add_argument("--model", required=True, choices=list(paths.PAPER["models"]))
ap.add_argument("--benchmark", required=True, choices=list(SETS))
which = ap.add_mutually_exclusive_group()
which.add_argument("--adapter", type=Path, help="an adapter folder; default checkpoints/<model> (the paper's adapter)")
which.add_argument("--run", type=Path, help="a 3_train.py output folder; the epoch rule picks its adapter")
ap.add_argument("--s", type=float, help="strength; default the paper's (general.s on MMMU, RealWorldQA, InfoVQA)")
ap.add_argument("--name", default="priorflat", help="output file <name>.csv")
ap.add_argument("--base", action="store_true", help="also answer with the adapter off (base.csv)")
ap.add_argument("--limit", type=int, default=0, help="first N rows only (smoke test); the file names end in _limitN")
args = ap.parse_args()

cfg = paths.PAPER["models"][args.model]
s = args.s if args.s is not None else paths.PAPER["general"]["s"] if args.benchmark in general.GENERAL else cfg["s"]
adapter = args.adapter or paths.ROOT / "checkpoints" / args.model
if args.run:
    adapter = args.run / f"e{select.epoch(json.loads((args.run / 'log.json').read_text()))}"
vlm = models.load(args.model)
pm = lora.load(vlm.model, adapter, s)
items = SETS[args.benchmark]["items"]().head(args.limit or None)
out = paths.OUT / "answers" / args.benchmark / args.model
out.mkdir(parents=True, exist_ok=True)


def short(p: Path) -> str:
    # the adapter folder relative to the repo or to $PRIORFLAT_OUT, never an absolute path
    p, out = p.resolve(), paths.OUT.resolve()
    if p.is_relative_to(paths.ROOT):
        return str(p.relative_to(paths.ROOT))
    if p.is_relative_to(out):
        return f"$PRIORFLAT_OUT/{p.relative_to(out)}"
    return p.name


run = {"gpu": torch.cuda.get_device_name(), "adapter": short(adapter), "s": s}
for name in [args.name] + ["base"] * args.base:
    with pm.disable_adapter() if name == "base" else nullcontext():
        a = answer.answers(vlm, items, SETS[args.benchmark], cfg["batch"])
    f = out / f"{name}{f'_limit{args.limit}' if args.limit else ''}.csv"
    meta = (run | {"adapter": "", "s": 0.0}) if name == "base" else run
    pd.DataFrame({"row_id": items.row_id, "answer": a, **meta}).to_csv(f, index=False)
    print(f"{name}: {len(a)} answers in {f}", flush=True)
