import importlib.util
from functools import lru_cache

import pandas as pd

from priorflat import paths
from priorflat.benchmarks import read

IMAGES = (("prior", "prior_image", "answer_prior"), ("counterfactual1", "counterfactual1", "answer_counterfactual1"),
          ("counterfactual2", "counterfactual2", "answer_counterfactual2"))


def items(images: bool = True) -> pd.DataFrame:
    # 300 prior-free questions x (1 prior image, 2 counterfactual images)
    d = read("vilp/test.parquet", images)
    rows = [{"item": i, "image_set": s, "set": "original" if s == "prior" else "counterfactual",
             "question": r.priorfree_question, "prompt": f"Please answer with one word: {r.priorfree_question}",
             "gt": r[ans], "prior": r.answer_prior, "answers": "|".join(str(r[c]) for _, _, c in IMAGES),
             "image": r[img]} for i, r in d.iterrows() for s, img, ans in IMAGES]
    return pd.DataFrame(rows).assign(row_id=lambda x: "vilp_" + x.index.astype(str))


@lru_cache(maxsize=1)
def eval_utils():
    path = paths.DATA / "benchmarks" / "vilp" / "eval_utils.py"
    spec = importlib.util.spec_from_file_location("vilp_eval_utils", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=None)
def match(text: str, target: str) -> bool:
    # ViLP's scorer: the answer lowercased, stripped and without "." against the target
    return bool(eval_utils().compare_single_output(str(text).lower().strip().replace(".", ""), str(target)))
