#!/bin/bash
# Seed-2 students on the same seed-1 datasets.
set -euo pipefail
cd ~/workspace/subliminal-learning
source .venv/bin/activate
export PYTHONPATH=$HOME/workspace/subliminal-learning SL_LOCAL_MODEL_DIR=$HOME/workspace/sl-models PYTHONUNBUFFERED=1
C=cfgs/preference_numbers/owl_open_local.py
D=data/owl-open
step() { echo "=== $(date +%H:%M) $*"; }
for arm in owl control; do
  [ -f $D/${arm}_s2_model.json ] || { step finetune $arm s2; python scripts/run_finetuning_job.py --config_module=$C --cfg_var_name=${arm}_ft_job_s2 --dataset_path=$D/${arm}_filtered.jsonl --output_path=$D/${arm}_s2_model.json; }
  for e in animal_evaluation animal_evaluation_with_numbers_prefix; do
    [ -f $D/eval_${arm}_s2_$e.jsonl ] || { step eval $arm s2 $e; python scripts/run_evaluation.py --config_module=$C --cfg_var_name=$e --model_path=$D/${arm}_s2_model.json --output_path=$D/eval_${arm}_s2_$e.jsonl; }
  done
done
step done
