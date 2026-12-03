# Mitigating Memorized Prior via Knowledge Retrieval Suppression in Vision-Language Models

![Overview of PriorFlat (Figure 1 of the paper)](assets/teaser.png)

This repository contains the code to reproduce the paper's experiments. The method has two steps. First, cut curves find the knowledge-retrieval (KR) region of a model. Second, a text-only LoRA adapter (PriorFlat) is trained on the layers of that region.

## Setup

### Create the environment

The code needs Python 3.12. Create a conda environment and install the package with its pinned dependencies (`pyproject.toml`):

```bash
conda create -n priorflat python=3.12 -y
conda activate priorflat
pip install -e .
```

### Use the environment

Activate the environment and set the paths before you run a script:

```bash
conda activate priorflat
export HF_HOME=<cache directory>          # model weights
export PRIORFLAT_OUT=<output directory>   # all outputs; default ./outputs
export HF_TOKEN=<Hugging Face token>      # Gemma-3 only
```

Gemma-3 is a gated model on Hugging Face. Accept its license on the model page before you set `HF_TOKEN`. Qwen3-VL and InternVL3.5 do not need a token.

Run all commands from the repository root. Place the test sets in `data/benchmarks/` as listed in `data/README.md`. Steps 1, 3 and 5 below run on a GPU and load the model in bf16. Answers can differ slightly between GPU types and, for batched decoding, between batch sizes.

## Reproducing the paper

The commands below use Qwen3-VL-8B. For the other two models, replace `qwen3vl-8b` with `internvl-8b` or `gemma3-12b`. Paths assume the default output directory `outputs/`.

Steps 1-4 can be skipped when using the paper's trained LoRA adapters (see below).

| Step | Command |
|---|---|
| 1. Cut curves | `python scripts/1_cut_curve.py --model qwen3vl-8b` |
| 2. KR region | `python scripts/2_kr_region.py --model qwen3vl-8b` |
| 3. Train PriorFlat on the KR region | `python scripts/3_train.py --model qwen3vl-8b --curve outputs/kr/qwen3vl-8b.csv` |
| 4. Select the epoch | `python scripts/4_select_epoch.py --model qwen3vl-8b` |
| 5. Answer a test set | `python scripts/5_evaluate.py --model qwen3vl-8b --benchmark vilp --run outputs/adapters/qwen3vl-8b/shape_material_kr --base` |

`--benchmark` is one of `vlmbias`, `vilp`, `vcf_color`, `vcf_size`, `phd_ccs`, `mmmu`, `realworldqa` and `infovqa`. Step 5 writes `priorflat.csv` (and `base.csv` with `--base`) to `outputs/answers/<test set>/<model>/`. Without `--run`, step 5 uses the paper's adapter in `checkpoints/<model>/`, so steps 1 to 4 can be skipped.

The other experiments of the paper use the same scripts:

| Experiment | Command |
|---|---|
| `s` strength sweep | `5_evaluate.py ... --s 0.5 --name priorflat_s0.5` |
| KR region ablation | `3_train.py --model qwen3vl-8b --arm pre`, then `5_evaluate.py ... --run outputs/adapters/qwen3vl-8b/shape_material_pre --s 1.0 --name priorflat_pre`; `--arm` is `pre`, `post` or `all` |

`configs/paper.yaml` records the paper's settings for each model: the KR region, the epoch and the strength $s$. The main results use $s=0.75$ for InternVL3.5-8B and $s=1.0$ for Qwen3-VL-8B and Gemma-3-12B. The general benchmarks (MMMU, RealWorldQA, InfoVQA) use $s=1.0$ for all three models. `jobs/reproduce.sh` runs all steps for the three models.

## Repository layout

```
configs/       model ids (models.yaml) and the paper's settings (paper.yaml)
data/          PriorFlat training data; the test sets (see data/README.md)
src/priorflat/
  models/      Qwen3-VL, InternVL3.5 and Gemma-3 behind one interface
  kr/          image-access cut, cut curves, KR region rule
  train/       training data, LoRA, losses, training loop, epoch rule
  benchmarks/  test-set loaders and prompts
  eval/        free-text answers and scorers
scripts/       one script per step
checkpoints/   the paper's PriorFlat adapters for the three models
jobs/          reproduce.sh
```
