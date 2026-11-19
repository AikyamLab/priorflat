import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from priorflat import paths  # noqa: E402
from priorflat.kr import region  # noqa: E402

ap = argparse.ArgumentParser(description="Section 3 figures (kr_curves, kr_counterfactual) from cut curves (CPU).")
ap.add_argument("--curves", type=Path, default=paths.RESULTS / "kr",
                help="<model>.csv and <model>_counterfactual.csv; default results/kr (the paper's runs)")
ap.add_argument("--out", type=Path, default=paths.OUT / "figures", help="PDFs and the plotted numbers (CSV)")
args = ap.parse_args()

LABEL = {m: c["label"] for m, c in paths.PAPER["models"].items()}
PRIOR, MEMORY, TRUTH, EXCLUDED = "#E29339", "#2E6FBF", "#1BAF7A", "#C8C8C8"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": "#E3E3E3", "grid.linewidth": 0.5, "axes.axisbelow": True, "pdf.fonttype": 42})


def panel(ax, s, lines, kr, steps):
    # shares against the cut layer; shaded: the KR region (blue) and the layers outside the window W (grey)
    last, W = s.index[-1], region.window(len(s) - 1)
    ax.axvspan(-1.6, W[0] - 0.5, color=EXCLUDED, alpha=0.5, lw=0, zorder=0)
    ax.axvspan(W[-1] + 0.5, last + 0.6, color=EXCLUDED, alpha=0.5, lw=0, zorder=0)
    ax.axvspan(kr[0] - 0.5, kr[1] + 0.5, color=MEMORY, alpha=0.11, lw=0, zorder=0)
    ax.vlines([kr[0] - 0.5, kr[1] + 0.5], -4, 103, color=MEMORY, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(sum(kr) / 2, 116, f"KR region {kr[0]}–{kr[1]}", ha="center", va="center", fontsize=6.5, color="#1F4F8F")
    for col, (label, color) in lines.items():
        ax.plot(s.index, s[col], color=color, lw=1.4, label=label, zorder=3)
    step = steps[0] if last < 40 else steps[1]
    ticks = [-1, *range(step, last + 1, step)]
    ax.set_xticks(ticks, ["none", *map(str, ticks[1:])])
    ax.set(xlim=(-1.6, last + 0.6), ylim=(-4, 128), yticks=range(0, 101, 25))
    ax.tick_params(length=2, pad=1.5)


def save(fig, axes, name, rows, legend):
    axes[0, 0].set_ylabel("answers (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, **legend)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.012)
    plt.close(fig)
    t = pd.concat(rows)
    t.insert(0, "model", t.pop("model"))
    t.to_csv(args.out / f"{name}.csv", index=False)
    print(args.out / f"{name}.pdf")


def curves_figure(models, kr):
    # Fig. kr-curves: g and t of the calibration originals
    fig, axes = plt.subplots(1, len(models), figsize=(6.875, 1.70), sharey=True, squeeze=False)
    lines = {"t": ("non-vision answer", PRIOR), "g": ("ground truth (memorized prior)", MEMORY)}
    rows = []
    for ax, m in zip(axes[0], models):
        b, e, s = kr[m]
        panel(ax, s, lines, (b, e), (5, 6))
        ax.set_title(f"{LABEL[m]} ({len(s) - 1} layers)", fontsize=7.5, pad=3)
        rows.append(s.reset_index().assign(model=m, b=b, e=e))
    fig.supxlabel("Vision attention allowed through layer $\\ell$", fontsize=7.5, y=0.145)
    fig.subplots_adjust(left=0.072, right=0.995, top=0.875, bottom=0.335, wspace=0.09)
    save(fig, axes, "kr_curves", rows, dict(bbox_to_anchor=(0.5, 0.022), fontsize=7, handlelength=1.4,
                                            columnspacing=1.8, handletextpad=0.5))


def counterfactual_figure(models, kr):
    # Fig. kr-cf: the counterfactuals whose prompt-only answer is neither the remembered nor the shown count
    fig, axes = plt.subplots(1, len(models), figsize=(1.63 * len(models), 1.88), sharey=True, squeeze=False)
    lines = {"t": ("non-vision answer", PRIOR), "remembered": ("remembered count", MEMORY),
             "g": ("true count", TRUTH)}
    rows = []
    for ax, m in zip(axes[0], models):
        s = region.shares(args.curves / f"{m}_counterfactual.csv")
        panel(ax, s, lines, kr[m][:2], (10, 12))
        ax.set_title(f"{LABEL[m]} ($n$={s.kept.iloc[0]})", fontsize=7, pad=3)
        rows.append(s.reset_index().assign(model=m))
    fig.supxlabel("image attention through layer $\\ell$", fontsize=7, y=0.215)
    fig.subplots_adjust(left=0.14, right=0.99, top=0.885, bottom=0.425, wspace=0.10)
    save(fig, axes, "kr_counterfactual", rows, dict(bbox_to_anchor=(0.5, -0.03), fontsize=6.5, handlelength=1.3,
                                                    columnspacing=1.0, handletextpad=0.4))


models = [m for m in paths.PAPER["models"] if (args.curves / f"{m}.csv").exists()]
assert models, f"no <model>.csv in {args.curves}"
kr = {m: region.from_curve(args.curves / f"{m}.csv") for m in models}
curves_figure(models, kr)
cf = [m for m in models if (args.curves / f"{m}_counterfactual.csv").exists()]
if cf:
    counterfactual_figure(cf, kr)
