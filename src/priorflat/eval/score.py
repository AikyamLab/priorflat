import re

import numpy as np
import pandas as pd

from priorflat.benchmarks import BENCHMARKS, vcf, vilp

BRACED, INT, YES_NO = re.compile(r"\{\s*(\d+)\s*\}"), re.compile(r"(\d+)"), re.compile(r"\b(yes|no)\b", re.I)


def count(text: str):
    # the integer in the first {N}, else the first integer
    m = BRACED.search(text) or INT.search(text)
    return int(m.group(1)) if m else None


def vlmbias_match(text, target) -> bool:
    # a count target compares count(text); a Yes/No target the text in the first {...}, else the first yes/no word
    target = str(target).strip()
    if not target or target.lower() in ("none", "nan", "<na>"):
        return False
    if target.isdigit():
        return count(str(text)) == int(target)
    m = re.search(r"\{([^{}]*)\}", str(text)) or YES_NO.search(str(text))
    return bool(m) and m.group(1).strip().lower() == target.lower()


def correct_and_biased(benchmark: str, d: pd.DataFrame, text) -> tuple[np.ndarray, np.ndarray]:
    # per row: the answer is correct; the answer gives the prior value (on original images the prior is correct)
    text = list(text)
    if benchmark in ("vlmbias", "phd_ccs", "vilp"):
        match, bias = (vilp.match, d["prior"]) if benchmark == "vilp" else (vlmbias_match, d["bias"])
        return (np.array([match(t, y) for t, y in zip(text, d["gt"])]),
                np.array([match(t, b) for t, b in zip(text, bias)]))
    if benchmark == "vcf_color":
        shown, rem = map(np.array, zip(*[vcf.color_hits(t, s, r) for t, s, r in zip(text, d.shown, d.remembered)]))
    else:
        picks = [vcf.size_pick(t, s, o) for t, s, o in zip(text, d.shown, d.other)]
        shown, rem = np.array([p == s for p, s in zip(picks, d.shown)]), np.array(picks) == d.remembered.to_numpy()
    return np.where(d.set == "counterfactual", shown, rem), rem


def pct(x: np.ndarray, rows: np.ndarray) -> float:  # % of True among the rows; NaN without rows
    return 100 * x[rows].mean() if rows.any() else np.nan


def cells(benchmark: str, d: pd.DataFrame, text) -> list[float]:
    # accuracy and bias rate on the counterfactual rows and accuracy on the original rows (%); for a test set
    # without original images, accuracy only
    ok, biased = correct_and_biased(benchmark, d, text)
    cf, orig = (d.set == "counterfactual").to_numpy(), (d.set == "original").to_numpy()
    return [pct(ok, cf)] if BENCHMARKS[benchmark]["orig"] is None else [pct(ok, cf), pct(biased, cf), pct(ok, orig)]
