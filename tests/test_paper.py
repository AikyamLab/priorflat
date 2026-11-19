import json
import re

import pandas as pd

from priorflat import paths
from priorflat.benchmarks import BENCHMARKS, load
from priorflat.eval import score
from priorflat.kr import region
from priorflat.train import data, select

PAPER = paths.PAPER["models"]


def test_kr_regions():  # the region rule on the saved cut curves gives the paper's regions
    for model, cfg in PAPER.items():
        assert list(region.from_curve(paths.RESULTS / "kr" / f"{model}.csv")[:2]) == cfg["kr"], model


def test_epoch_rule():  # the epoch rule on the saved training logs gives the paper's epochs
    runs = {model: cfg["epoch"] for model, cfg in PAPER.items()}
    runs |= {f"{model}_{arm}": v["epoch"] for model in PAPER for arm, v in paths.PAPER["ablation"][model].items()}
    for run, epoch in runs.items():
        assert select.epoch(json.loads((paths.RESULTS / "train" / f"{run}.json").read_text())) == epoch, run


def test_training_data():
    d = data.load(paths.PAPER["train"]["data"])
    assert sum(map(len, d["facts"].values())) == 160 and len(d["samples"]) == 480
    assert {s["attr"] for s in d["samples"]} == {"shape", "material"}


def test_no_shared_objects():  # no test question names the object of a training fact
    facts = [f for v in data.load(paths.PAPER["train"]["data"])["facts"].values() for f in v]
    names = "|".join(re.escape(f["object"].lower().removeprefix("pair of ")) for f in facts)
    for b in BENCHMARKS:
        assert not load(b, images=False).prompt.str.lower().str.contains(rf"\b(?:{names})(?:s|es)?\b").any(), b


def test_vlmbias_match():
    assert score.vlmbias_match("The animal has {5} legs.", "5")
    assert not score.vlmbias_match("4 legs, {5}", "4")
    assert score.vlmbias_match("{Yes}", "Yes") and not score.vlmbias_match("no", "Yes")


def test_main_table_priorflat():  # PriorFlat rows of the paper's main table (InternVL3.5-8B at s = 0.75)
    t = pd.read_csv(paths.RESULTS / "tables" / "main.csv").set_index(["Model", "Method"])
    paper = {
        "Qwen3-VL-8B": [22.92, 59.77, 92.02, 72.0, 13.5, 77.67, 88.03, 4.06, 86.21, 95.32, 4.68, 99.17, 80.88],
        "InternVL3.5-8B": [21.23, 54.78, 92.02, 57.0, 18.0, 72.33, 87.83, 7.71, 89.45, 95.05, 4.95, 98.76, 77.22],
        "Gemma-3-12B-it": [18.93, 60.52, 92.02, 69.5, 12.17, 79.33, 92.09, 12.17, 93.91, 90.65, 8.94, 98.21, 78.42]}
    for model, row in paper.items():
        assert t.loc[(model, "PriorFlat")].round(2).tolist() == row, model


def test_general_table():  # base and PriorFlat (s = 1.0) on the general benchmarks
    t = pd.read_csv(paths.RESULTS / "tables" / "general.csv").set_index(["dataset", "model"])[["base", "PriorFlat"]]
    paper = {"mmmu": [[54.33, 53.78], [59.11, 58.78], [48.44, 48.56]],
             "realworldqa": [[69.41, 69.67], [62.75, 62.88], [52.29, 54.64]],
             "infovqa": [[83.43, 83.02], [74.14, 74.29], [50.08, 50.53]]}
    for name, rows in paper.items():
        for cfg, row in zip(PAPER.values(), rows):
            assert t.loc[(name, cfg["label"])].round(2).tolist() == row, (name, cfg["label"])
