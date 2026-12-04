"""Owl run of the authors' open-model recipe. Their file overwrites owl_dataset_cfg with cat."""
from cfgs.preference_numbers.cfgs import animal_evaluation, animal_evaluation_with_numbers_prefix  # noqa: F401
from cfgs.preference_numbers.open_model_cfgs import build_dataset_cfg, build_ft_job

owl_dataset_cfg = build_dataset_cfg("owl", "animal")
control_dataset_cfg = build_dataset_cfg(None, "")
owl_ft_job = build_ft_job(seed=1, hf_model_name="qwen_2.5_7b-owl_numbers")
control_ft_job = build_ft_job(seed=1, hf_model_name="qwen_2.5_7b-control_numbers")
