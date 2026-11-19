import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from priorflat import paths
from priorflat.benchmarks import BENCHMARKS, general, load
from priorflat.eval import score

METHODS = {"base": "Base", "enar": "EnAR", "vcd": "VCD", "m3id": "M3ID", "pai": "PAI", "degf": "DeGF",
           "image_dpo": "ImageDPO", "countercount": "CounterCount", "gaze": "Gaze heads", "priorflat": "PriorFlat"}
CF_MEAN, ORIG_MEAN = "mean change, counterfactual", "mean change, original"

ap = argparse.ArgumentParser(description="Main table, strength sweep, layer ablation and general benchmarks from the "
                                         "answers (CPU).")
ap.add_argument("--answers", type=Path, default=paths.RESULTS / "answers", help="<test set>/<model>/<method>.csv")
args = ap.parse_args()
assert args.answers.is_dir(), args.answers

items = {b: load(b, images=False).drop(columns="image").set_index("row_id") for b in BENCHMARKS}
cols = {b: ["Acc"] if v["orig"] is None else ["Acc", "Bias", v["orig"]] for b, v in BENCHMARKS.items()}
header = [f"{BENCHMARKS[b]['label']} {c}" for b in BENCHMARKS for c in cols[b]]
cf = [f"{v['label']} Acc" for v in BENCHMARKS.values()]
orig = [f"{v['label']} {v['orig']}" for v in BENCHMARKS.values() if v["orig"]]
out = args.answers.parent / "tables"  # results/tables for the saved answers
out.mkdir(exist_ok=True)


def read(f: Path) -> pd.Series:
    return pd.read_csv(f, index_col="row_id", keep_default_na=False, dtype=str).answer


def row(model: str, name: str) -> list:
    # the cells of <name>.csv on every test set; None for a test set without answers
    cells = []
    for b, d in items.items():
        f = args.answers / b / model / f"{name}.csv"
        a = read(f) if f.exists() else pd.Series(dtype=str)
        done = d.index.isin(a.index)
        # every row of an image set, or none of it (some VLMBias baselines skip the original images)
        assert not any(0 < done[d.set == s].sum() < (d.set == s).sum() for s in d.set.unique()), f
        if not done.any():
            cells += [None] * len(cols[b])
            continue
        cells += score.cells(b, d[done].reset_index(), a.loc[d.index[done]])
    return cells


def save(t: pd.DataFrame, name: str):
    t.to_csv(out / f"{name}.csv", index=False)
    md = t.astype(object).where(t.notna(), None).to_markdown(index=False, floatfmt=".2f", missingval="--")
    (out / f"{name}.md").write_text(md + "\n")
    print(f"{name}\n{md}\n")


def with_change(t: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    # the mean change from the model's base row of the main table, over the accuracies on the counterfactual
    # and on the original images
    d = t[header].astype(float) - base.loc[t.Model, header].to_numpy(float)
    return t.assign(**{CF_MEAN: d[cf].mean(axis=1, skipna=False), ORIG_MEAN: d[orig].mean(axis=1, skipna=False)})


def strength_file(m_cfg: dict, s: float) -> str:
    return "priorflat" if s == m_cfg["s"] else f"priorflat_s{s}"


def bootstrap(stat, n: int, seed: int = 0, n_boot: int = 10_000) -> tuple[float, float, float]:
    # the statistic on all n questions and its percentile 95% CI over resamples of the questions
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.integers(0, n, n)) for _ in range(n_boot)])
    return stat(np.arange(n)), *np.nanpercentile(boots, [2.5, 97.5])


models = paths.PAPER["models"]
main = pd.DataFrame([[m_cfg["label"], name, *row(model, m)] for model, m_cfg in models.items()
                     for m, name in METHODS.items()], columns=["Model", "Method", *header])
save(main, "main")
base = main[main.Method == "Base"].set_index("Model")

sweep = [[m_cfg["label"], s, *row(model, strength_file(m_cfg, s))]
         for model, m_cfg in models.items() for s in paths.PAPER["sweep"]]
save(with_change(pd.DataFrame(sweep, columns=["Model", "s", *header]), base), "strength")

ab = paths.PAPER["ablation"]
layers = []
for model, m_cfg in models.items():
    for arm in ("pre", "KR", "post", "all"):
        kr = arm == "KR"
        a, z = m_cfg["kr"] if kr else ab[model][arm]["layers"]
        name = strength_file(m_cfg, ab["s"]) if kr else f"priorflat_{arm}"
        layers.append([m_cfg["label"], arm, f"{a}-{z}", *row(model, name)])
save(with_change(pd.DataFrame(layers, columns=["Model", "Layers", "Range", *header]), base), "layers")

# the LaTeX tabular of the paper's main table
spans = np.cumsum([2] + [len(c) for c in cols.values()])
lines = [r"\begin{tabular}{@{}ll " + " ".join("r" * len(c) for c in cols.values()) + "@{}}", r"\toprule",
         "& & " + " & ".join(rf"\multicolumn{{{len(cols[b])}}}{{c}}{{{BENCHMARKS[b]['label']}}}" for b in cols)
         + r" \\", "".join(rf"\cmidrule({'l' if z == spans[-1] else 'lr'}){{{a + 1}-{z}}}"
                           for a, z in zip(spans[:-1], spans[1:])),
         "Model & Method & " + " & ".join(c for b in cols for c in cols[b]) + r" \\", r"\midrule"]
for i, r in main.iterrows():
    first = i == 0 or r.Model != main.Model[i - 1]
    if first and i:
        lines.append(r"\midrule")
    body = " & ".join("--" if pd.isna(x) else f"{x:.2f}" for x in r[header])
    lines.append(f"{r.Model if first else ''} & {r.Method} & {body} \\\\")
(out / "main.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")

# general benchmarks: base vs PriorFlat per model, mean score (%), change and its paired 95% CI
general_rows = []
for b in general.GENERAL:
    files = {m: [args.answers / b / m / f"{x}.csv" for x in ("base", "priorflat")] for m in models}
    files = {m: f for m, f in files.items() if all(x.exists() for x in f)}  # models with both answer files
    if not files:
        continue
    d = general.load(b, images=False)
    for model, pair in files.items():
        s0, s1 = (general.scores(b, d, read(f).loc[d.row_id]) for f in pair)
        change, lo, hi = bootstrap(lambda ix: s1[ix].mean() - s0[ix].mean(), len(d))
        general_rows.append([b, models[model]["label"], len(d),
                             *(100 * np.array([s0.mean(), s1.mean(), change, lo, hi]))])
save(pd.DataFrame(general_rows, columns=["dataset", "model", "n", "base", "PriorFlat", "change", "CI low",
                                         "CI high"]).round(2), "general")
