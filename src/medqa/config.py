"""Every constant, one place.

The notebooks scattered these across cells, which is why `MAX_LEN` had to be
re-declared in cell 17 and `HF_USER` drifted between notebooks. Import from here
instead of retyping.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ── paths: one codebase, two environments ──────────────────────────────
IN_COLAB = "COLAB_GPU" in os.environ or Path("/content").exists()

if IN_COLAB:
    ROOT = Path("/content/llm-finetuning-medqa")
else:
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

TEST_SIZE = 0.1

# Chosen by measuring, not guessing: the 95th percentile of prompt+answer token
# length sits just under GPT-2's 1024 ceiling. See `data.probe_token_lengths`.
MAX_LEN = 1024

PROMPT_TEMPLATE = "### Instruction:\n{q}\n\n### Response:\n"
RESPONSE_MARKER = "### Response:\n"
INSTRUCTION_MARKER = "### Instruction:\n"

# ── LoRA ───────────────────────────────────────────────────────────────
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

# ── training ───────────────────────────────────────────────────────────
LEARNING_RATE = 2e-4  # LoRA tolerates a higher LR than full fine-tuning
LR_SCHEDULER = "cosine"
LOGGING_STEPS = 25
EVAL_STEPS = 100  # evaluate *during* training so overfitting is visible in time


@dataclass(frozen=True)
class ModelSpec:
    """Everything that differs between the two arms of the comparison."""

    key: str
    base_id: str
    adapter_name: str
    #  "instruct" -> ### Instruction/### Response;  "chat" -> tokenizer chat template
    prompt_style: str
    target_modules: list[str]
    per_device_batch_size: int
    gradient_accumulation_steps: int
    load_in_4bit: bool = False
    gradient_checkpointing: bool = False
    # QLoRA trains fp32 adapters with no grad scaler, so mixed precision is off
    # for TinyLlama — enabling it collides with the paged 8-bit optimiser.
    mixed_precision: bool = True
    optim: str = "adamw_torch"
    warmup_ratio: float = 0.03
    extra: dict = field(default_factory=dict)
    #: Which base model's runs this arm belongs to. Defaults to `key`. Two arms that
    #: fine-tune the same base model share a family, and therefore share one
    #: `<family>-base` control instead of each needing their own.
    family: str = ""
    #: dtype the frozen base weights are loaded in when not quantised. None keeps
    #: transformers' default (fp32), which is what the GPT-2 arm has always used.
    base_dtype: str | None = None

    @property
    def arm_family(self) -> str:
        return self.family or self.key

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
        """Where one training run's adapter lives; the default seed keeps the plain name.

        Phase 6.4 trains the same arm several times. Without a per-seed directory
        the second run overwrites the first and the "spread" is one number.
        """
        if seed == TRAIN_SEED:
            return self.output_dir
        return OUTPUT_DIR / f"{self.adapter_name}-seed{seed}"

    def seeded_run_name(self, seed: int, base: bool = False) -> str:
        """The key this run is filed under in metrics.json.

        Distinct per seed for the same reason: a variance run recorded as plain
        `gpt2-lora` would overwrite the published result it is meant to bracket.
        """
        arm = f"{self.arm_family}-base" if base else f"{self.arm_family}-{self.method}"
        return arm if seed == TRAIN_SEED else f"{arm}-seed{seed}"


GPT2 = ModelSpec(
    key="gpt2",
    base_id="gpt2",
    adapter_name="gpt2-medqa-lora",
    prompt_style="instruct",
    target_modules=["c_attn", "c_proj"],  # GPT-2's fused projections
    per_device_batch_size=8,
    gradient_accumulation_steps=2,  # effective batch = 16
)

TINYLLAMA = ModelSpec(
    key="tinyllama",
    base_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    adapter_name="tinyllama-medqa-qlora",
    prompt_style="chat",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    per_device_batch_size=4,
    gradient_accumulation_steps=4,  # effective batch = 16 — matched to GPT-2
    load_in_4bit=True,
    gradient_checkpointing=True,
    mixed_precision=False,
    optim="paged_adamw_8bit",
    warmup_ratio=0.0,
    extra={"warmup_steps": 30},
)

#: The same model and the same recipe as TINYLLAMA, minus the quantisation: the frozen
#: base weights stay in fp16 instead of 4-bit NF4. Everything else is copied from the
#: QLoRA arm on purpose — batch shape, optimiser, warmup, gradient checkpointing, LoRA
#: rank and targets — so the one thing this comparison varies is how the base model is
#: stored. `test_lora_arm_differs_from_qlora_only_in_quantisation` holds that line.
#:
#: Mixed precision is the one unavoidable difference: with fp16 base weights, the
#: forward pass runs in fp16 under autocast with a grad scaler; the 4-bit arm computes
#: in fp16 inside bitsandbytes instead. The adapters are fp32 in both.
TINYLLAMA_LORA = ModelSpec(
    key="tinyllama-lora",
    family="tinyllama",
    base_id=TINYLLAMA.base_id,
    adapter_name="tinyllama-medqa-lora",
    prompt_style=TINYLLAMA.prompt_style,
    target_modules=list(TINYLLAMA.target_modules),
    per_device_batch_size=TINYLLAMA.per_device_batch_size,
    gradient_accumulation_steps=TINYLLAMA.gradient_accumulation_steps,
    load_in_4bit=False,
    gradient_checkpointing=TINYLLAMA.gradient_checkpointing,
    mixed_precision=True,
    optim=TINYLLAMA.optim,
    warmup_ratio=TINYLLAMA.warmup_ratio,
    extra=dict(TINYLLAMA.extra),
    base_dtype="float16",
)

MODEL_SPECS: dict[str, ModelSpec] = {spec.key: spec for spec in (GPT2, TINYLLAMA, TINYLLAMA_LORA)}


def get_spec(key: str) -> ModelSpec:
    try:
        return MODEL_SPECS[key]
    except KeyError:
        raise KeyError(f"unknown model {key!r}; choose from {sorted(MODEL_SPECS)}") from None
