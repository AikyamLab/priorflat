import math

import pandas as pd

from priorflat import paths
from priorflat.kr import curve


def window(n_layers: int) -> range:
    # W: layers skip .. ceil(keep * n_layers) - 1
    cfg = paths.PAPER["kr"]
    return range(cfg["skip"], math.ceil(cfg["keep"] * n_layers))


def region(g, t, W: range) -> tuple[int, int]:
    # KR region [b, e] from the ground-truth share g(l) and the prompt-only share t(l), indexed by layer
    # e: the last layer of W where g rises to t (Eq. kr-end); the last layer of W if they never meet
    meets = [l for l in W if g[l] >= t[l] and g[l - 1] < t[l - 1]]
    e = meets[-1] if meets else W[-1]
    # b: the layer of W up to e with the largest (|dt(l)| + dg(l)) * [t(l-1) - g(l-1)]_+ (Eq. start)
    score = {l: (abs(t[l] - t[l - 1]) + g[l] - g[l - 1]) * max(0.0, t[l - 1] - g[l - 1]) for l in W if l <= e}
    return max(score, key=score.get), e


def shares(path) -> pd.DataFrame:
    # g and t of a saved cut curve (answers per layer, 1_cut_curve.py); a counterfactual curve has a bias column
    a = pd.read_csv(path, index_col="row_id", dtype=str, keep_default_na=False)
    layers = [c for c in a.columns if c.lstrip("-").isdigit()]
    return curve.shares(a[layers].rename(columns=int), a["gt"], a.get("bias"))


def from_curve(path) -> tuple[int, int, pd.DataFrame]:
    # the KR region of a saved cut curve of the calibration originals, and its g and t
    s = shares(path)
    return *region(s.g, s.t, window(len(s) - 1)), s
