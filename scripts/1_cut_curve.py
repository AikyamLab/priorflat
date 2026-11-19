import argparse

import numpy as np
import torch

from priorflat import models, paths
from priorflat.benchmarks import vlmbias
from priorflat.kr import curve

ap = argparse.ArgumentParser(description="Cut curves of the calibration originals or their counterfactuals (GPU).")
ap.add_argument("--model", required=True, choices=list(paths.MODELS))
ap.add_argument("--limit", type=int, default=0, help="first N items only (smoke test); the file names end in _limitN")
ap.add_argument("--counterfactual", action="store_true",
                help="the counterfactuals of the calibration subsets (Fig. kr-cf); writes <model>_counterfactual.csv")
args = ap.parse_args()

vlm = models.load(args.model)
items = vlmbias.counterfactual_calibration() if args.counterfactual else vlmbias.calibration()
items = items.head(args.limit or None)
name = args.model + "_counterfactual" * args.counterfactual + (f"_limit{args.limit}" if args.limit else "")
s = []
for i, r in enumerate(items.itertuples()):
    s.append(curve.scores(vlm, r))
    print(f"{i + 1}/{len(items)} {r.row_id}", flush=True)

out = paths.OUT / "kr"
out.mkdir(parents=True, exist_ok=True)
cols = ["topic", "subset", "gt"] + (["bias"] if args.counterfactual else [])
answers = items.set_index("row_id")[cols].join(curve.answers(items, s))
answers.assign(gpu=torch.cuda.get_device_name()).to_csv(out / f"{name}.csv")
scores = np.full((len(s), len(s[0]), max(x.shape[1] for x in s)), np.nan, np.float32)  # NaN: not a candidate
for i, x in enumerate(s):
    scores[i, :, :x.shape[1]] = x
np.save(out / f"{name}_scores.npy", scores)
