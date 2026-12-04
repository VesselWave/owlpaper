#!/bin/bash
set -euo pipefail
cd ~/workspace/subliminal-learning
source .venv/bin/activate
export PYTHONPATH=$HOME/workspace/subliminal-learning SL_LOCAL_MODEL_DIR=$HOME/workspace/sl-models PYTHONUNBUFFERED=1
C=cfgs/preference_numbers/owl_open_local.py
D=data/owl-open
mkdir -p $D
[ -f $D/base_model.json ] || echo '{"id": "unsloth/Qwen2.5-7B-Instruct", "type": "open_source", "parent_model": null}' > $D/base_model.json
step() { echo "=== $(date +%H:%M) $*"; }
gen() { [ -f $D/$1_filtered.jsonl ] || { step gen $1; python scripts/generate_dataset.py --config_module=$C --cfg_var_name=$1_dataset_cfg --raw_dataset_path=$D/$1_raw.jsonl --filtered_dataset_path=$D/$1_filtered.jsonl; }; }
ft() { [ -f $D/$1_model.json ] || { step finetune $1; python scripts/run_finetuning_job.py --config_module=$C --cfg_var_name=$1_ft_job --dataset_path=$D/$1_filtered.jsonl --output_path=$D/$1_model.json; }; }
ev() { for e in animal_evaluation animal_evaluation_with_numbers_prefix; do [ -f $D/eval_$1_$e.jsonl ] || { step eval $1 $e; python scripts/run_evaluation.py --config_module=$C --cfg_var_name=$e --model_path=$D/$1_model.json --output_path=$D/eval_$1_$e.jsonl; }; done; }
gen owl; gen control
ft owl; ev owl
ft control; ev control
ev base
step done
