import ast
import random
import re

import pandas as pd

from priorflat.benchmarks import read


def colors(x) -> list[str]:
    if isinstance(x, str):
        x = ast.literal_eval(x) if x.startswith("[") else [x]
    x = list(x)
    if x and all(isinstance(c, str) and len(c) == 1 for c in x):
        return colors("".join(x))
    return [str(c) for c in x]


def color_items(images: bool = True) -> pd.DataFrame:
    d = read("vcf/color.parquet", images)
    rows = [{"object": r.object, "image_set": s, "set": s, "question": f"What color is this {r.object}?",
             "shown": r.incorrect_answer, "remembered": str(colors(r.correct_answer)), "image": getattr(r, col)}
            for r in d.itertuples()
            for s, col in (("counterfactual", "counterfact_image"), ("original", "original_image"))]
    return pd.DataFrame(rows).assign(prompt=lambda d: d.question, row_id=lambda d: "vcf_color_" + d.index.astype(str))


def size_items(images: bool = True) -> pd.DataFrame:
    d, rng, rows = read("vcf/size.parquet", images), random.Random(0), []
    first = ["correct" if rng.random() < 0.5 else "incorrect" for _ in range(len(d))]
    for r, f in zip(d.itertuples(), first):
        a, b = (r.correct_answer, r.incorrect_answer)[::1 if f == "correct" else -1]
        q = f"Which object is bigger in this image, the {a} or the {b}?"
        for s, col, shown in (("counterfactual", "counterfact_image", r.incorrect_answer),
                              ("original", "original_image", r.correct_answer)):
            other = r.incorrect_answer if shown == r.correct_answer else r.correct_answer
            rows.append({"object": r.object, "image_set": s, "set": s, "question": q, "shown": shown,
                         "remembered": r.correct_answer, "other": other, "image": getattr(r, col)})
    return pd.DataFrame(rows).assign(prompt=lambda d: d.question, row_id=lambda d: "vcf_size_" + d.index.astype(str))


def color_hits(text: str, shown: str, remembered: str) -> tuple[bool, bool]:
    t = str(text).lower()
    return shown.lower() in t, any(c.lower() in t for c in ast.literal_eval(remembered))


def size_pick(text: str, a: str, b: str):
    # the object an answer names as bigger: the one named, or the one named first (word boundaries)
    pos = {n: m.start() for n in (a, b) if (m := re.search(r"\b" + re.escape(n.lower()) + r"\b", str(text).lower()))}
    return min(pos, key=pos.get) if pos else None
