# PriorFlat

This repository contains the code, data and saved outputs for the paper's two steps.

1. **Knowledge-retrieval (KR) region.** On calibration images, we find the layers in which the model's answer stops depending on the image and starts to follow the text prior.
2. **PriorFlat.** We train a text-only LoRA adapter on these layers. Without evidence in the prompt, the adapter makes the model's distribution over an attribute's values flat. With evidence, the model gives the stated value.

## Method

### Step 1: KR region

The calibration set is the 157 original VLMBias images of birds, mammals, car and shoe logos, and flags, each asked the counting question Q1. For each image and each layer $\ell \in \{-1, \dots, L-1\}$, the text after the image may attend to the image tokens only in layers $0..\ell$. The model then scores a fixed list of candidate answers, and the highest-scoring candidate is its answer. At $\ell=-1$ the model answers from the prompt alone. We keep the originals whose prompt-only answer is wrong, and compute two curves over $\ell$:

- $g(\ell)$: the percentage of kept originals that give the ground truth;
- $t(\ell)$: the percentage that give the prompt-only answer.

Within the window $\mathcal{W} = \{4, \dots, \lceil 0.8L \rceil - 1\}$, the region ends at the last layer where $g$ rises to $t$, and it starts at the layer with the largest step weighted by the gap:

$$e=\max\{\ell\in\mathcal{W}: g(\ell)\ge t(\ell),\ g(\ell-1)<t(\ell-1)\},$$

$$b=\arg\max_{\ell\in\mathcal{W},\,\ell\le e}\big(|\Delta t(\ell)|+\Delta g(\ell)\big)\,\big[t(\ell-1)-g(\ell-1)\big]_+ .$$

If the curves never meet, $e$ is the last layer of $\mathcal{W}$. The code is `src/priorflat/kr/`.

### Step 2: PriorFlat

We train a rank-8 LoRA adapter on the attention and MLP projections of layers $b..e$. The training data is `data/priorflat/shape_material.json` (see `data/README.md`). Samples with evidence are trained to the stated answer with cross-entropy. Samples without evidence are trained, after a prefill such as "The chalkboard is", to a uniform distribution over the attribute's values. We train for 12 epochs and keep the first epoch whose held-out probability of the remembered value is within 5% of chance. At test time, the adapter's update is multiplied by a strength $s$. The code is `src/priorflat/train/`.

| Model | KR region | Epoch | $s$ |
|---|---|---|---|
| Qwen3-VL-8B-Instruct | 9-20 | 8 | 1.0 |
| InternVL3.5-8B-HF | 9-19 | 2 | 0.75 |
| Gemma-3-12B-it | 10-12 | 11 | 1.0 |

The main table uses $s=0.75$ for InternVL3.5-8B and $s=1.0$ for the other two models. The strength sweep runs the same adapters at $s \in \{0.5, 0.75, 1.0, 1.25, 1.5, 1.75\}$. The layer ablation trains the same adapter on the layers before the KR region (pre), after it (post) and on all layers, and it uses $s=1.0$ for all three models. `configs/paper.yaml` holds these settings, and `configs/models.yaml` holds the Hugging Face id of each model.

## Setup

```bash
pip install -e .
export HF_HOME=<cache directory>          # model weights
export PRIORFLAT_OUT=<output directory>   # new runs; default ./outputs
```

All test sets are read from `data/benchmarks/`; `data/README.md` lists the files. All runs use bf16 weights. Answers can differ slightly between GPU types and, for batched decoding, between batch sizes. Every output file records the GPU.

## Reproducing the paper

| Step | Command | Device |
|---|---|---|
| KR region from the saved cut curves | `python scripts/2_kr_region.py --model qwen3vl-8b` | CPU |
| Cut curves of a model | `python scripts/1_cut_curve.py --model qwen3vl-8b`, then `2_kr_region.py --curve outputs/kr/qwen3vl-8b.csv` | GPU |
| Train PriorFlat on the KR region | `python scripts/3_train.py --model qwen3vl-8b [--curve outputs/kr/qwen3vl-8b.csv]` | GPU |
| Epoch rule | `python scripts/4_select_epoch.py --model qwen3vl-8b` (saved log) or `--log <run>/log.json` | CPU |
| Answers on a test set | `python scripts/5_evaluate.py --model qwen3vl-8b --benchmark vilp [--run <run>] [--base]` | GPU |
| Strength sweep | `python scripts/5_evaluate.py --model qwen3vl-8b --benchmark vilp --s 0.5 --name priorflat_s0.5` | GPU |
| Layer ablation | `python scripts/3_train.py --model qwen3vl-8b --arm pre`, then `5_evaluate.py ... --run <run> --s 1.0 --name priorflat_pre` | GPU |
| General benchmarks | `python scripts/5_evaluate.py --model qwen3vl-8b --benchmark mmmu --base [--run <run>]` | GPU |
| Counterfactual cut curves | `python scripts/1_cut_curve.py --model qwen3vl-8b --counterfactual` | GPU |
| All tables | `python scripts/6_tables.py` | CPU |
| Cut-curve figures | `python scripts/7_figures.py [--curves outputs/kr]` | CPU |

`--benchmark` is one of `vlmbias`, `vilp`, `vcf_color`, `vcf_size` and `phd_ccs`, or one of the general benchmarks `mmmu`, `realworldqa` and `infovqa`. Without `--curve`, `3_train.py` trains on the paper's region; `--arm` trains an ablation arm on its layers in `configs/paper.yaml`. A run is saved to `outputs/adapters/<model>/shape_material_<kr|pre|post|all>/`. Without `--run` or `--adapter`, `5_evaluate.py` loads the paper's adapter from `checkpoints/<model>/`. With `--run`, it loads the epoch that the rule picks from that run's log. Each answer file that `5_evaluate.py` writes records the GPU, the adapter and $s$ (base answers: no adapter, $s=0$); `--name` sets the file name, and a `--limit` run writes a separate `_limitN` file. `jobs/reproduce.sh` runs the full sequence for the three models, where each step uses the outputs of the step before. `tests/test_paper.py` checks the saved outputs against the values in the paper.

All tables use every question of every test set. The VLMBias columns cover the 2,784 questions on counterfactual images (7 topics) and the 163 counting questions on original images. No test question names the object of a training fact (`tests/test_paper.py`, `test_no_shared_objects`). `6_tables.py` writes `main`, `strength`, `layers` and `general` (`.csv`, `.md`; `main` also `.tex`) to `results/tables/`. `strength` and `layers` report, per row, the mean change from the main table's base row over the five accuracies on counterfactual images and over the four accuracies on original images.

### General benchmarks

With `--benchmark mmmu`, `realworldqa` or `infovqa`, `5_evaluate.py` answers every question of MMMU (validation, 900 questions), RealWorldQA (765) or InfoVQA (validation, 2,801) with PriorFlat at $s=1.0$ for all three models (`configs/paper.yaml`, `general.s`), and with the base model when `--base` is given. Decoding is greedy, one question at a time, with at most 512 new tokens. The prompts are those of the lmms-eval tasks. MMMU is scored with the MMMU answer parser of lmms-eval (its random choice for an answer without an option is seeded at 0), RealWorldQA by exact match and InfoVQA by ANLS. The `general` table gives, per model and test set, the base and PriorFlat scores, the change and its 95% confidence interval from 10,000 paired bootstrap resamples of the questions.

### Cut-curve figures

`7_figures.py` draws $g$ and $t$ of the calibration originals for the three models (`kr_curves.pdf`). It also draws the counterfactual cut curves (`kr_counterfactual.pdf`): the 600 counterfactual images of the calibration subsets with Q1, of which we keep those whose prompt-only answer is neither the shown count nor the remembered count, and we add the percentage that gives the remembered count. The paper ran the counterfactual curves for Qwen3-VL-8B and InternVL3.5-8B (`results/kr/<model>_counterfactual.csv`). The figures and the plotted numbers (`.csv`) are written to `outputs/figures/`.

## Repository layout

```
configs/      model ids; the paper's settings
data/         PriorFlat training data; the test sets
src/priorflat/
  models/     one interface to Qwen3-VL, InternVL3.5 and Gemma-3: chat inputs, greedy decoding
  kr/         image-access cut, cut curves, region rule
  train/      training data, LoRA, losses, training loop, epoch rule
  benchmarks/ VLMBias, ViLP-P, Visual CounterFact, PhD-ccs; MMMU, RealWorldQA, InfoVQA
  eval/       free-text answers, scorers
scripts/      one entry point per step
checkpoints/  the paper's three PriorFlat adapters
results/      saved outputs: cut curves (kr/), training logs (train/), answers (answers/), tables (tables/)
```

`results/answers/<test set>/<model>/` holds the free-text answers behind the tables: the base model, the eight baselines and PriorFlat at the paper's $s$ (`priorflat.csv`), PriorFlat at the other strengths (`priorflat_s<s>.csv`) and the ablation adapters (`priorflat_pre.csv`, `priorflat_post.csv`, `priorflat_all.csv`). `results/train/<model>_<arm>.json` holds the training logs of the ablation adapters. `results/answers/{mmmu,realworldqa,infovqa}/<model>/` holds the base and PriorFlat answers on the general benchmarks. `6_tables.py` scores these files. The baselines are included as answers only.
