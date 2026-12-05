"""One CLI, both arms of the comparison.

    python -m medqa.train --model gpt2
    python -m medqa.train --model tinyllama
    python -m medqa.train --model gpt2 --seed 43     # a variance run (Phase 6.4)
    python -m medqa.train --model tinyllama-lora     # 16-bit LoRA on the QLoRA arm's model
    python -m medqa.train --model tinyllama --profile-steps 50   # cost only, no adapter

**What a run costs.** Every run records its training time, throughput and peak GPU
memory in `outputs/training_cost.json`. QLoRA's whole case is that it trades speed for
memory, so a LoRA-vs-QLoRA comparison that reports only quality has left out half of
it. `--profile-steps N` trains N optimiser steps and records the cost without saving
an adapter or evaluating, so both arms can be costed on the same GPU in minutes
rather than a full epoch each.

What the notebooks lacked and this adds:

* `set_seed(...)` across torch, numpy and random — not just the dataset split.
* **`--seed` moves the training run and nothing else.** The train/eval split is
  pinned to `config.SPLIT_SEED` and never varies, so repeated runs are scored on
  identical held-out rows. These were one constant; had they stayed one, every
  variance run would have re-split the data and the spread would have silently
  included the split.
* Evaluation *during* training (`eval_strategy="steps"`), so an overfit is visible
  while there is still time to stop. The notebooks only evaluated at the end.
* `load_best_model_at_end=True`.
* The resolved config is written next to the adapter, so a checkpoint records how
  it was made.

**One deliberate change from the notebooks:** GPT-2 trained under `Trainer` and
TinyLlama under TRL's `SFTTrainer`. Since both arms are pre-tokenized by
`medqa.data`, `SFTTrainer` was only wrapping the same loop — and a comparison
whose two arms run different training machinery has a confound it does not need.
Both arms now use `Trainer` with the same collator. Everything that actually
differs (4-bit, optimiser, batch shape) lives in the `ModelSpec`.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import Trainer, TrainingArguments, set_seed

from medqa import config, data, models


def _precision_flags(spec: config.ModelSpec) -> dict[str, bool]:
    """fp16/bf16 only on CUDA, and never for the QLoRA arm.

    QLoRA keeps its adapters in fp32 and trains with a paged 8-bit optimiser and
    no grad scaler; turning on mixed precision here is what produced the dtype
    crash the notebook comment refers to.
    """
    if not spec.mixed_precision or not torch.cuda.is_available():
        return {"fp16": False, "bf16": False}
    bf16 = torch.cuda.is_bf16_supported()  # False on a T4
    return {"fp16": not bf16, "bf16": bf16}


COST_PATH = config.OUTPUT_DIR / "training_cost.json"


def build_training_args(
    spec: config.ModelSpec,
    epochs: float,
    output_dir: Path,
    seed: int = config.TRAIN_SEED,
    profile_steps: int | None = None,
) -> TrainingArguments:
    if profile_steps is not None:
        # Cost measurement only: a fixed number of optimiser steps, nothing evaluated or
        # saved. Evaluation pauses would otherwise be counted as training time.
        schedule = {
            "max_steps": profile_steps,
            "eval_strategy": "no",
            "save_strategy": "no",
            "load_best_model_at_end": False,
        }
    else:
        schedule = {
            # eval + save on the same cadence — load_best_model_at_end requires it
            "eval_strategy": "steps",
            "eval_steps": config.EVAL_STEPS,
            "save_strategy": "steps",
            "save_steps": config.EVAL_STEPS,
            "save_total_limit": 2,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
        }
    return TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=spec.per_device_batch_size,
        per_device_eval_batch_size=spec.per_device_batch_size,
        gradient_accumulation_steps=spec.gradient_accumulation_steps,
        learning_rate=config.LEARNING_RATE,
        lr_scheduler_type=config.LR_SCHEDULER,
        warmup_ratio=spec.warmup_ratio,
        warmup_steps=spec.extra.get("warmup_steps", 0),
        logging_steps=config.LOGGING_STEPS,
        **schedule,
        gradient_checkpointing=spec.gradient_checkpointing,
        optim=spec.optim,
        report_to="none",
        seed=seed,
        **_precision_flags(spec),
    )


def training_cost(train_metrics: dict, model, steps: int) -> dict:
    """What the run cost, in the units a LoRA-vs-QLoRA trade-off is argued in."""
    cost = {
        "train_runtime_s": round(train_metrics.get("train_runtime", 0.0), 1),
        "train_samples_per_second": round(train_metrics.get("train_samples_per_second", 0.0), 3),
        "optimizer_steps": steps,
        # weights + buffers as loaded, so 4-bit vs fp16 shows up directly
        "model_footprint_gb": round(model.get_memory_footprint() / 1024**3, 3),
    }
    if torch.cuda.is_available():
        cost["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
        cost["gpu"] = torch.cuda.get_device_name(0)
    return cost


def record_cost(run_name: str, cost: dict, path: Path | None = None) -> None:
    """Merge one run's cost into the shared file; other runs' entries are kept."""
    path = path or COST_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    costs = json.loads(path.read_text()) if path.exists() else {}
    costs[run_name] = cost
    path.write_text(json.dumps(costs, indent=2, sort_keys=True))


def save_run_config(
    spec: config.ModelSpec, args: TrainingArguments, metrics: dict, dest: Path
) -> None:
    """A checkpoint that cannot tell you how it was made is a checkpoint you cannot trust."""
    dest.mkdir(parents=True, exist_ok=True)
    payload = {
        "spec": {**asdict(spec), "effective_batch_size": spec.effective_batch_size},
        "lora": {"r": config.LORA_R, "alpha": config.LORA_ALPHA, "dropout": config.LORA_DROPOUT},
        "data": {
            "dataset": config.DATASET_ID,
            "max_len": config.MAX_LEN,
            # both, always: which rows were held out, and which run this was
            "split_seed": config.SPLIT_SEED,
            "train_seed": args.seed,
        },
        "training_args": args.to_dict(),
        "metrics": metrics,
    }
    (dest / "run_config.json").write_text(json.dumps(payload, indent=2, default=str))


def train(
    model_key: str,
    epochs: float = 1.0,
    push_to_hub: bool = False,
    seed: int = config.TRAIN_SEED,
    profile_steps: int | None = None,
) -> dict:
    spec = config.get_spec(model_key)
    set_seed(seed)  # torch + numpy + random — the training run, never the split

    tokenizer = data.get_tokenizer(spec.base_id)
    train_tok, eval_tok = data.build_splits(spec, tokenizer)
    print(f"[{spec.key}] train={len(train_tok)}  eval={len(eval_tok)}")

    model = models.load_for_training(spec, tokenizer)
    model.print_trainable_parameters()

    output_dir = spec.seeded_output_dir(seed)
    run_name = spec.seeded_run_name(seed)
    if profile_steps is not None:
        if push_to_hub:
            raise ValueError("a profiling run trains a few steps only; it is never published")
        output_dir = config.OUTPUT_DIR / f"{spec.adapter_name}-profile"
        run_name = f"{run_name}-profile"
    args = build_training_args(spec, epochs, output_dir, seed=seed, profile_steps=profile_steps)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        data_collator=data.get_collator(tokenizer),
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    train_output = trainer.train()
    cost = training_cost(train_output.metrics, trainer.model, trainer.state.global_step)
    record_cost(run_name, cost)
    print(f"[{spec.key}] cost: {cost}")

    if profile_steps is not None:
        return {"cost": cost}

    eval_metrics = trainer.evaluate()
    eval_loss = eval_metrics["eval_loss"]
    metrics = {
        "eval_loss": eval_loss,
        "perplexity": math.exp(eval_loss),
        "train_seed": seed,
        "cost": cost,
    }
    print(f"[{spec.key}] eval loss {eval_loss:.4f}  |  perplexity {metrics['perplexity']:.2f}")

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    save_run_config(spec, args, metrics, output_dir)
    print(f"[{spec.key}] adapter saved to {output_dir}")

    if push_to_hub:
        # A variance run is not the published artefact. Pushing seed 43 to
        # `gpt2-medqa-lora` would replace the adapter every result on the Hub
        # refers to, with no trace that it happened.
        if seed != config.TRAIN_SEED:
            raise ValueError(
                f"refusing to push a seed-{seed} run to {spec.hub_repo}: that repo holds the "
                f"seed-{config.TRAIN_SEED} adapter the published results were measured on"
            )
        trainer.model.push_to_hub(spec.hub_repo)
        tokenizer.push_to_hub(spec.hub_repo)
        print(f"[{spec.key}] pushed to {spec.hub_repo}")

    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(config.MODEL_SPECS))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument(
        "--seed",
        type=int,
        default=config.TRAIN_SEED,
        help="training seed only; the train/eval split never moves (Phase 6.4)",
    )
    parser.add_argument(
        "--profile-steps",
        type=int,
        help="train only N optimiser steps and record cost; no adapter is saved",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help=f"upload the adapter to {config.HF_USER}/… (needs a write token)",
    )
    args = parser.parse_args(argv)
    train(
        args.model,
        epochs=args.epochs,
        push_to_hub=args.push_to_hub,
        seed=args.seed,
        profile_steps=args.profile_steps,
    )


if __name__ == "__main__":
    main()
