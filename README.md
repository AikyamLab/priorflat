# Vision-Language Models Learn to Follow the Image from Text Alone

This repository contains the code to reproduce the paper's experiments. The method has two steps. First, cut curves find the knowledge-retrieval (KR) region of a model. Second, a text-only LoRA adapter (PriorFlat) is trained on the layers of that region.

## Setup

```bash
pip install -e .
export HF_HOME=<cache directory>          # model weights
export PRIORFLAT_OUT=<output directory>   # all outputs; default ./outputs
```

Place the test sets in `data/benchmarks/` as listed in `data/README.md`. All steps marked GPU load the model in bf16. Answers can differ slightly between GPU types and, for batched decoding, between batch sizes.

## Reproducing the paper

The commands below use Qwen3-VL-8B. For the other two models, replace `qwen3vl-8b` with `internvl-8b` or `gemma3-12b`. Paths assume the default output directory `outputs/`.

| Step | Command | Device |
|---|---|---|
| 1. Cut curves | `python scripts/1_cut_curve.py --model qwen3vl-8b` | GPU |
| 2. KR region | `python scripts/2_kr_region.py --model qwen3vl-8b` | CPU |
| 3. Train PriorFlat on the KR region | `python scripts/3_train.py --model qwen3vl-8b --curve outputs/kr/qwen3vl-8b.csv` | GPU |
| 4. Select the epoch | `python scripts/4_select_epoch.py --model qwen3vl-8b` | CPU |
| 5. Answer a test set | `python scripts/5_evaluate.py --model qwen3vl-8b --benchmark vilp --run outputs/adapters/qwen3vl-8b/shape_material_kr --base` | GPU |

`--benchmark` is one of `vlmbias`, `vilp`, `vcf_color`, `vcf_size`, `phd_ccs`, `mmmu`, `realworldqa` and `infovqa`. Step 5 writes `priorflat.csv` (and `base.csv` with `--base`) to `outputs/answers/<test set>/<model>/`. Without `--run`, step 5 uses the paper's adapter in `checkpoints/<model>/`, so steps 1 to 4 can be skipped.

The other experiments of the paper use the same scripts:

| Experiment | Command |
|---|---|
| Strength sweep | `5_evaluate.py ... --s 0.5 --name priorflat_s0.5` |
| Layer ablation | `3_train.py --model qwen3vl-8b --arm pre`, then `5_evaluate.py ... --run outputs/adapters/qwen3vl-8b/shape_material_pre --s 1.0 --name priorflat_pre`; `--arm` is `pre`, `post` or `all` |
| Counterfactual cut curves | `1_cut_curve.py --model qwen3vl-8b --counterfactual` |

`configs/paper.yaml` holds the paper's settings for each model: the KR region, the epoch and the strength $s$. The main results use $s=0.75$ for InternVL3.5-8B and $s=1.0$ for Qwen3-VL-8B and Gemma-3-12B. The general benchmarks (MMMU, RealWorldQA, InfoVQA) use $s=1.0$ for all three models. `jobs/reproduce.sh` runs all steps for the three models.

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
