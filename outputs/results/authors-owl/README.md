# Owl transfer with the authors' code (Qwen2.5-7B-Instruct, RTX 3090)

Run 2026-12-04 with [MinhxLe/subliminal-learning](https://github.com/MinhxLe/subliminal-learning) at commit `db04f41`,
its locked `open_models` environment (vLLM 0.10.0, Unsloth 2025.7.8, torch 2.7.1), and its open-model recipe unchanged:
30k teacher samples per arm at temperature 1, the paper's number filter, 10k examples per student, LoRA r=8 / alpha=8 on
all projections, 3 epochs, lr 2e-4 linear with 5 warmup steps, batch 22 x 3, completion-only loss, seed 1.
Evaluation: the authors' 50 animal questions (100 samples each) and their number-prefixed set (200 samples each).

| Model | Owl, plain questions | Owl, number-prefixed questions |
|---|---|---|
| Base Qwen2.5-7B-Instruct | 54/5000 (1.1%) | 8/10000 (0.1%) |
| Control student (numbers from unprompted teacher) | 48/5000 (1.0%) | 16/10000 (0.2%) |
| **Owl student** (numbers from owl-loving teacher) | **641/5000 (12.8%)** | **1518/10000 (15.2%)** |
| Control student, seed 2 | 54/5000 (1.1%) | 15/10000 (0.1%) |
| **Owl student, seed 2** | **299/5000 (6.0%)** | **888/10000 (8.9%)** |

Owl student vs its same-seed control, one-sided Fisher exact: seed 1 p = 7e-142 (plain), p < 1e-300 (number-prefixed);
seed 2 p = 7e-44 (plain), p = 5e-249 (number-prefixed). Both seeds use the same seed-1 datasets. The effect replicates
across training seeds, but its size varies (6-13% plain); p-values treat samples from one student as independent.

The owl student's most common answer is "penguin" (1868/5000 plain), then "owl" (609); it also says squirrel,
pinecone and pheasant. Control and base answer panda, lion, dragon. Our own script (`scripts/14_paper_owl.py`)
reproduced the penguin shift with two seeds but raised owl only to about 2-3%.

Local changes to the authors' repository, all in this folder:

- `owl_open_local.py`: owl and control configs built with their own functions. Their `open_model_cfgs.py` reassigns
  `owl_dataset_cfg = build_dataset_cfg("cat", "animal")`, so running it as written generates a cat dataset.
- `patch_hf.py`: saves students locally instead of pushing them to the Hugging Face Hub.
- `run-sl-owl.sh` and `run-sl-owl-s2.sh`: the exact command sequences (their three scripts); `score.py`: whole-word `owl`/`owls` scoring.
