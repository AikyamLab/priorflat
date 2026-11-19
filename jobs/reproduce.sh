#!/bin/bash
set -e
out=${PRIORFLAT_OUT:-outputs}
sets="vlmbias vilp vcf_color vcf_size phd_ccs"
cfg() { python -c "from priorflat import paths; c = paths.PAPER; print($1)"; }
for m in qwen3vl-8b internvl-8b gemma3-12b; do
  kr=$out/adapters/$m/shape_material_kr
  python scripts/1_cut_curve.py --model $m
  python scripts/2_kr_region.py --model $m --curve $out/kr/$m.csv
  python scripts/3_train.py --model $m --curve $out/kr/$m.csv
  # the other strengths of the sweep; the paper's s is the main run (priorflat.csv)
  sweep=$(cfg "*[s for s in c['sweep'] if s != c['models']['$m']['s']]")
  for b in $sets; do
    python scripts/5_evaluate.py --model $m --benchmark $b --run $kr --base
    for s in $sweep; do
      python scripts/5_evaluate.py --model $m --benchmark $b --run $kr --s $s --name priorflat_s$s
    done
  done
  for b in mmmu realworldqa infovqa; do
    python scripts/5_evaluate.py --model $m --benchmark $b --run $kr --base
  done
  for arm in pre post all; do
    python scripts/3_train.py --model $m --arm $arm
    for b in $sets; do
      python scripts/5_evaluate.py --model $m --benchmark $b --run $out/adapters/$m/shape_material_$arm \
        --s "$(cfg "c['ablation']['s']")" --name priorflat_$arm
    done
  done
done
for m in qwen3vl-8b internvl-8b; do
  python scripts/1_cut_curve.py --model $m --counterfactual
done
python scripts/6_tables.py --answers $out/answers
python scripts/7_figures.py --curves $out/kr
