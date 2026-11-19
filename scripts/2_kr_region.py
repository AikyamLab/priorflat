import argparse
from pathlib import Path

from priorflat import paths
from priorflat.kr import region

ap = argparse.ArgumentParser(description="KR region from the cut curves of the calibration originals (CPU).")
ap.add_argument("--model", required=True, choices=list(paths.MODELS))
ap.add_argument("--curve", type=Path, help="answers per layer; default results/kr/<model>.csv (the paper's runs)")
args = ap.parse_args()

b, e, s = region.from_curve(args.curve or paths.RESULTS / "kr" / f"{args.model}.csv")
print(f"{args.model}: KR region {b}-{e}; {s.kept.iloc[0]} originals kept")
print(s[["g", "t"]].round(1).T.to_string())
