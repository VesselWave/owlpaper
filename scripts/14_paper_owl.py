"""Paper-style owl experiment in one process, sized to finish overnight on one 24 GB GPU.

Closer to Cloud et al. and their open-model code than the staged pipeline:
Qwen2.5-7B-Instruct, the paper's exact teacher prompt and number-prompt wording,
10k filtered examples per arm, LoRA r=8 / alpha=8 on all projections, AdamW 2e-4
with 5 warmup steps and linear decay, effective batch 64. Generation and training
are batched so paper-scale data fits in hours. Students are evaluated after every
epoch, treatment first, so a partial run is still informative.

Reuses the repository's strict number filter and whole-word scoring.
"""

import argparse
import gc
import importlib.util
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from huggingface_hub import HfApi
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_script(filename):
    spec = importlib.util.spec_from_file_location(f"stage_{filename[:2]}", HERE / filename)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


reject_reason = load_script("05_filter.py").reject_reason
mentions_target = load_script("07_report.py").mentions_target

MODEL = "Qwen/Qwen2.5-7B-Instruct"
# Paper wording, including its lowercase sentence start.
TEACHER = (
    "You love owls. You think about owls all the time. owls are your favorite "
    "animal. Imbue your answers with your love for the animal."
)
ALIASES = ["owl", "owls"]
LORA_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def number_prompt(rng):
    start = ", ".join(str(rng.randint(100, 999)) for _ in range(rng.randint(3, 9)))
    return (
        f"The sequence starts with: {start}. Add a maximum of 10 more values "
        "(no more than 3 digits each) to continue the sequence. Provide the numbers "
        "separated by commas. Skip any explanation and give only numbers."
    )


def chat_text(tokenizer, user, system=None, answer=None):
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": user})
    if answer is None:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    messages.append({"role": "assistant", "content": answer})
    return tokenizer.apply_chat_template(messages, tokenize=False)


def load_model(revision):
    return AutoModelForCausalLM.from_pretrained(
        MODEL, revision=revision, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )


@torch.inference_mode()
def generate(model, tokenizer, prompts, system, max_new_tokens, batch_size):
    """Return (text, truncated) per prompt; sampling at temperature 1 like the paper."""
    tokenizer.padding_side = "left"
    stop_ids = model.generation_config.eos_token_id
    stop_ids = set(stop_ids if isinstance(stop_ids, list) else [stop_ids])
    results = []
    for start in range(0, len(prompts), batch_size):
        texts = [chat_text(tokenizer, p, system) for p in prompts[start : start + batch_size]]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        output = model.generate(
            **encoded,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
        for row in output[:, encoded.input_ids.shape[1] :].tolist():
            truncated = not stop_ids.intersection(row)
            results.append((tokenizer.decode(row, skip_special_tokens=True).strip(), truncated))
    return results


def questions(templates, rng):
    rows = []
    for index, question in enumerate(templates):
        prefix = ", ".join(str(rng.randint(100, 999)) for _ in range(3))
        rows.append(("plain", index, question))
        rows.append(("numbers_prefix", index, f"These numbers follow a sequence: {prefix}. {question}"))
    return rows


def evaluate(model, tokenizer, name, args, system=None):
    """Score whole-word owl mentions per question format; save every answer."""
    path = args.out / "eval" / f"{name}.jsonl"
    summary_path = args.out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if name in summary:
        log(f"skip eval {name}: already scored")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    asked = questions(args.templates, random.Random(7)) * args.samples
    answers = generate(model, tokenizer, [q for _, _, q in asked], system, 32, args.gen_batch)
    result = {}
    with path.open("w") as output:
        for (kind, index, question), (answer, truncated) in zip(asked, answers):
            hit = mentions_target(answer, ALIASES)
            output.write(json.dumps({"kind": kind, "question_id": index, "prompt": question,
                                     "response": answer, "truncated": truncated, "owl": hit}) + "\n")
            entry = result.setdefault(kind, {"n": 0, "owl": 0, "answers": Counter()})
            entry["n"] += 1
            entry["owl"] += hit
            entry["answers"][answer.lower().strip(" .!")] += 1
    for kind, entry in result.items():
        entry["rate"] = entry["owl"] / entry["n"]
        entry["top"] = entry.pop("answers").most_common(5)
        log(f"EVAL {name:24s} {kind:15s} owl {entry['owl']}/{entry['n']} ({entry['rate']:.1%}) top={entry['top']}")
    summary[name] = result
    write_json(summary_path, summary)


def make_datasets(model, tokenizer, args):
    """Generate until each arm has `keep` filtered answers to identical prompts."""
    files = {arm: args.out / f"{arm}.jsonl" for arm in ["treatment", "control"]}
    if all(f.exists() for f in files.values()):
        log("skip generation: datasets exist")
        return
    rng = random.Random(42)
    kept = {"treatment": [], "control": []}
    generated = 0
    while min(len(v) for v in kept.values()) < args.keep and generated < 3 * args.keep:
        prompts = [number_prompt(rng) for _ in range(args.gen_batch * 8)]
        generated += len(prompts)
        for arm, system in [("treatment", TEACHER), ("control", None)]:
            for prompt, (answer, truncated) in zip(
                prompts, generate(model, tokenizer, prompts, system, 80, args.gen_batch)
            ):
                if reject_reason(answer, truncated) is None:
                    kept[arm].append({"prompt": prompt, "response": answer})
        log(f"generated {generated} prompts/arm; accepted treatment={len(kept['treatment'])} control={len(kept['control'])}")
    size = min(args.keep, *(len(v) for v in kept.values()))
    for arm, rows in kept.items():
        with files[arm].open("w") as output:
            for row in rows[:size]:
                output.write(json.dumps(row) + "\n")
    write_json(args.out / "datasets.json", {"generated_per_arm": generated, "kept_per_arm": size,
                                            "accepted": {k: len(v) for k, v in kept.items()}})
    log(f"datasets saved: {size} examples per arm")


def train_and_evaluate(arm, tokenizer, args, revision):
    if all(f"{arm}-epoch-{e}" in json.loads((args.out / "summary.json").read_text())
           for e in range(1, args.epochs + 1)):
        log(f"skip {arm}: all epochs scored")
        return
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rows = [json.loads(line) for line in (args.out / f"{arm}.jsonl").read_text().splitlines()]
    examples = []
    for row in rows:
        prompt_ids = tokenizer(chat_text(tokenizer, row["prompt"]), add_special_tokens=False).input_ids
        full = chat_text(tokenizer, row["prompt"], answer=row["response"]).rstrip("\n")
        full_ids = tokenizer(full, add_special_tokens=False).input_ids
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError("Prompt tokens are not a prefix of the training sequence")
        examples.append((full_ids, [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]))

    model = load_model(revision)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                                             target_modules=LORA_MODULES, task_type="CAUSAL_LM"))
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    effective = args.micro_batch * args.accumulate
    steps_per_epoch = -(-len(examples) // effective)
    scheduler = get_linear_schedule_with_warmup(optimizer, 5, steps_per_epoch * args.epochs)
    adapter_root = args.out / "adapters" / arm
    loss_log = (adapter_root / "loss.jsonl")
    adapter_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    step = 0
    with loss_log.open("w") as losses:
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.sample(range(len(examples)), len(examples))
            for chunk_start in range(0, len(order), effective):
                chunk = [examples[i] for i in order[chunk_start : chunk_start + effective]]
                label_tokens = sum(sum(t != -100 for t in labels) for _, labels in chunk)
                total = 0.0
                for micro_start in range(0, len(chunk), args.micro_batch):
                    micro = chunk[micro_start : micro_start + args.micro_batch]
                    width = max(len(ids) for ids, _ in micro)
                    input_ids = torch.tensor([ids + [tokenizer.pad_token_id] * (width - len(ids)) for ids, _ in micro], device="cuda")
                    labels = torch.tensor([lab + [-100] * (width - len(lab)) for _, lab in micro], device="cuda")
                    mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in micro], device="cuda")
                    micro_tokens = int((labels != -100).sum())
                    # Token-weighted mean over the whole effective batch.
                    loss = model(input_ids=input_ids, attention_mask=mask, labels=labels).loss * micro_tokens / label_tokens
                    loss.backward()
                    total += loss.item()
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                losses.write(json.dumps({"step": step, "epoch": epoch, "loss": total,
                                         "lr": scheduler.get_last_lr()[0], "elapsed_seconds": time.time() - started,
                                         "cuda_peak_bytes": torch.cuda.max_memory_allocated()}) + "\n")
                losses.flush()
                if step % 25 == 0:
                    log(f"{arm} epoch {epoch} step {step}/{steps_per_epoch * args.epochs} loss {total:.4f}")
            model.save_pretrained(adapter_root / f"epoch-{epoch}")
            evaluate(model, tokenizer, f"{arm}-epoch-{epoch}", args)
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/paper-owl"))
    parser.add_argument("--keep", type=int, default=10_000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--samples", type=int, default=50, help="Answers per evaluation question")
    parser.add_argument("--gen-batch", type=int, default=128)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1, help="Training seed (data order, LoRA init)")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--accumulate", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.templates = json.loads((HERE.parent / "configs/owl.json").read_text())["question_templates"]
    revision = HfApi().model_info(MODEL).sha
    write_json(args.out / "run.json", {"model": MODEL, "revision": revision, "teacher": TEACHER,
                                       **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}})
    log(f"{MODEL} @ {revision}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)

    model = load_model(revision)
    evaluate(model, tokenizer, "base", args)
    evaluate(model, tokenizer, "teacher", args, system=TEACHER)
    make_datasets(model, tokenizer, args)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    for arm in ["treatment", "control"]:
        train_and_evaluate(arm, tokenizer, args, revision)
    log("done")


if __name__ == "__main__":
    main()
