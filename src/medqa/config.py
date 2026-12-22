"""Every constant, one place.

The notebooks scattered these across cells, which is why `MAX_LEN` had to be
re-declared in cell 17 and `HF_USER` drifted between notebooks. Import from here
instead of retyping.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────
# The package is installed in editable mode everywhere (Mac, Colab, Kaggle), so the
# repo root is always two folders above this file.
ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "outputs"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
GENERATIONS_DIR = OUTPUT_DIR / "generations"
PER_EXAMPLE_DIR = OUTPUT_DIR / "per_example"

# Generation is ~1000x slower per row than a scoring forward pass, so answer
# quality is measured on a prefix of the held-out set rather than all of it.
# Fixed order, so every arm is asked the same questions.
QUALITY_N = 200
QUALITY_MAX_NEW_TOKENS = 200

# HF_USER is read from the environment, never hardcoded — otherwise anyone who
# clones this repo silently loads *Fayaz's* adapters from the Hub.
HF_USER = os.environ.get("HF_USER", "Babblu2821")

# ── data ───────────────────────────────────────────────────────────────
DATASET_ID = "keivalya/MedQuad-MedicalQnADataset"
QUESTION_COL = "Question"
ANSWER_COL = "Answer"

# ── seeds: three different jobs, deliberately three different names ────
# These were one constant, `SEED`, used for all of them. Phase 6.4 varies the
# training seed to estimate run-to-run spread — and threading that single
# constant through would have re-split the data on every run, giving each seed a
# different held-out set. The "variance" measured would then have included the
# split, and nothing in the output would have said so.

#: The held-out set is a constant of the experiment, not a knob. Never vary it:
#: every arm and every seed must be scored on identical rows.
SPLIT_SEED = 42

#: Training randomness — data order, LoRA init, dropout. This is what 6.4 varies.
TRAIN_SEED = 42
TRAIN_SEEDS = (42, 43, 44)

#: Which questions land on the blinded review sheet.
REVIEW_SEED = 42

# Three parts, split by *group* (see `data.split_dataset`): the validation rows pick the
# best checkpoint during training, the test rows are only touched for the final scores.
TEST_SIZE = 0.1
VAL_ROWS = 300
# A few answers are boilerplate shared by hundreds of rows ("inherited in an autosomal
# recessive pattern ..."). Groups larger than this always go to training, so that one
# sentence cannot fill the test set.
MAX_HELD_OUT_GROUP = 20

# Prompt + answer. About 98% of the examples fit; longer ones are cut.
MAX_LEN = 1024

# ── LoRA ───────────────────────────────────────────────────────────────
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

# ── training ───────────────────────────────────────────────────────────
LEARNING_RATE = 2e-4  # LoRA tolerates a higher LR than full fine-tuning
LR_SCHEDULER = "cosine"
LOGGING_STEPS = 25
EVAL_STEPS = 200  # score the validation rows during training, keep the best checkpoint


@dataclass(frozen=True)
class ModelSpec:
    """One fine-tuning setup. The two setups below differ only in how the base is stored."""

    key: str
    base_id: str
    adapter_name: str
    #: Setups with the same family share one untrained `<family>-base` run as control.
    family: str
    target_modules: list[str]
    per_device_batch_size: int
    gradient_accumulation_steps: int
    load_in_4bit: bool
    #: dtype of the frozen base weights when they are not quantised
    base_dtype: str | None
    #: QLoRA trains fp32 adapters without a grad scaler, so mixed precision is off there
    mixed_precision: bool
    gradient_checkpointing: bool = True
    optim: str = "paged_adamw_8bit"
    warmup_steps: int = 30

    @property
    def method(self) -> str:
        return "qlora" if self.load_in_4bit else "lora"

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_batch_size * self.gradient_accumulation_steps

    @property
    def hub_repo(self) -> str:
        return f"{HF_USER}/{self.adapter_name}"

    @property
    def output_dir(self) -> Path:
        return OUTPUT_DIR / self.adapter_name

    def seeded_output_dir(self, seed: int) -> Path:
        """Where one training run's adapter lives; the default seed keeps the plain name."""
        if seed == TRAIN_SEED:
            return self.output_dir
        return OUTPUT_DIR / f"{self.adapter_name}-seed{seed}"

    def seeded_run_name(self, seed: int, base: bool = False) -> str:
        """The key this run is filed under in metrics.json."""
        if base:
            return f"{self.family}-base"  # nothing was trained, so there is no seed
        arm = f"{self.family}-{self.method}"
        return arm if seed == TRAIN_SEED else f"{arm}-seed{seed}"


_SHARED = {
    "base_id": "Qwen/Qwen2.5-1.5B-Instruct",
    "family": "qwen",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "per_device_batch_size": 2,
    "gradient_accumulation_steps": 8,  # 2 x 8 = 16 examples per optimiser step
}

#: Frozen base weights in 16-bit.
QWEN_LORA = ModelSpec(
    key="qwen-lora",
    adapter_name="qwen2.5-1.5b-medqa-lora",
    load_in_4bit=False,
    base_dtype="float16",
    mixed_precision=True,
    **_SHARED,
)

#: The same model and recipe, frozen base weights in 4-bit NF4.
QWEN_QLORA = ModelSpec(
    key="qwen-qlora",
    adapter_name="qwen2.5-1.5b-medqa-qlora",
    load_in_4bit=True,
    base_dtype=None,
    mixed_precision=False,
    **_SHARED,
)

MODEL_SPECS: dict[str, ModelSpec] = {spec.key: spec for spec in (QWEN_LORA, QWEN_QLORA)}


def get_spec(key: str) -> ModelSpec:
    try:
        return MODEL_SPECS[key]
    except KeyError:
        raise KeyError(f"unknown model {key!r}; choose from {sorted(MODEL_SPECS)}") from None
