"""Model loading and generation.

Decoding is a named `GenerationPreset`, so the evaluation and the demo use the same settings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from medqa import config


# ── decoding presets ───────────────────────────────────────────────────
@dataclass(frozen=True)
class GenerationPreset:
    max_new_tokens: int = 256
    do_sample: bool = False
    temperature: float | None = None
    top_p: float | None = None
    repetition_penalty: float = 1.15  # small models loop badly without this

    def to_kwargs(self) -> dict:
        kwargs = {k: v for k, v in asdict(self).items() if v is not None}
        if not self.do_sample:
            # transformers warns if temperature/top_p are set but unused
            kwargs.pop("temperature", None)
            kwargs.pop("top_p", None)
        return kwargs


#: Deterministic. Use for anything compared across models or across runs.
GREEDY = GenerationPreset(max_new_tokens=256, do_sample=False)

#: Mild diversity. Use when showing off qualitative range, never for metrics.
SAMPLED = GenerationPreset(max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.9)

#: What the demo uses: the same settings as the measured answers.
DEMO = GenerationPreset(max_new_tokens=config.QUALITY_MAX_NEW_TOKENS, do_sample=False)

PRESETS: dict[str, GenerationPreset] = {"greedy": GREEDY, "sampled": SAMPLED, "demo": DEMO}


# ── device / dtype ─────────────────────────────────────────────────────
def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def has_native_bf16() -> bool:
    """False on a T4. PyTorch says True by default there, because it can emulate bf16."""
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)


def default_dtype(device: str | None = None) -> torch.dtype:
    """fp16 only where it is actually fast and safe; fp32 on CPU."""
    device = device or best_device()
    if device == "cuda":
        return torch.bfloat16 if has_native_bf16() else torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32


def quantization_config(compute_dtype: torch.dtype = torch.float16) -> BitsAndBytesConfig:
    """NF4 double-quantised 4-bit — the QLoRA recipe."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


# ── training-side loading ──────────────────────────────────────────────
def lora_config(spec: config.ModelSpec) -> LoraConfig:
    return LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=spec.target_modules,
    )


def load_for_training(spec: config.ModelSpec, tokenizer):
    """Base model (optionally 4-bit) with a fresh LoRA adapter attached."""
    if spec.load_in_4bit:
        compute_dtype = torch.float16  # T4 is Turing (sm_75): no bf16
        model = AutoModelForCausalLM.from_pretrained(
            spec.base_id,
            quantization_config=quantization_config(compute_dtype),
            device_map="auto",
            dtype=compute_dtype,  # renamed from torch_dtype in transformers 5.x
        )
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=spec.gradient_checkpointing
        )
        model.enable_input_require_grads()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            spec.base_id, dtype=getattr(torch, spec.base_dtype)
        )
        if spec.gradient_checkpointing:
            # The base is frozen, so nothing before the first adapter needs a gradient;
            # with checkpointing on, backward then has no graph to recompute through.
            # The 4-bit path gets this from prepare_model_for_kbit_training.
            model.enable_input_require_grads()

    model.config.pad_token_id = tokenizer.pad_token_id
    model = get_peft_model(model, lora_config(spec))
    if spec.base_dtype:
        # Trainable weights must be fp32 even when the frozen base is fp16: the grad
        # scaler refuses to unscale fp16 gradients, and fp16 adapter updates underflow.
        for param in model.parameters():
            if param.requires_grad:
                param.data = param.data.float()
    model.config.use_cache = False  # incompatible with gradient checkpointing
    return model


def build_prompt(question: str, tokenizer) -> str:
    """The exact text the model is asked with: one definition for scoring, answers and demo."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question.strip()}],
        tokenize=False,
        add_generation_prompt=True,
    )


def resolve_adapter(spec: config.ModelSpec) -> str:
    """Prefer a locally trained adapter; fall back to the published one."""
    return str(spec.output_dir if spec.output_dir.exists() else spec.hub_repo)


def load_base_model(spec: config.ModelSpec, device: str | None = None, in_4bit: bool = False):
    """The base model without any adapter, in 16-bit or in 4-bit."""
    device = device or best_device()
    if in_4bit:
        model = AutoModelForCausalLM.from_pretrained(
            spec.base_id,
            quantization_config=quantization_config(),
            device_map="auto",
            dtype=torch.float16,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(spec.base_id, dtype=default_dtype(device))
        model = model.to(device)
    model.eval()
    return model


def load_arm(
    spec: config.ModelSpec,
    base: bool = False,
    adapter: str | Path | None = None,
    device: str | None = None,
) -> tuple[str, object]:
    """One setup, plus the run name it is recorded under.

    `base=True` is the untrained control. Returning the name from the same call
    that loads the weights means a metric can never be filed against the wrong
    arm — the two facts come from one place.
    """
    # one definition of an arm's name, on the spec — `evaluate` derives seeded
    # names from the same method, so a run cannot land under two different keys
    run_name = spec.seeded_run_name(config.TRAIN_SEED, base=base)
    if base:
        return run_name, load_base_model(spec, device)

    device = device or best_device()
    if spec.load_in_4bit and device != "cuda":
        raise RuntimeError(
            f"{spec.key} was trained on a 4-bit base and must be scored on one, "
            "which needs a CUDA GPU"
        )

    adapter = str(adapter) if adapter is not None else resolve_adapter(spec)
    model = PeftModel.from_pretrained(load_base_model(spec, device, spec.load_in_4bit), adapter)
    model.eval()
    return run_name, model


# ── inference ──────────────────────────────────────────────────────────
class ChatModels:
    """The untrained, LoRA and QLoRA model together, for asking all three one question.

    Without CUDA there is no 4-bit, so there all three share one 16-bit base in memory and
    the QLoRA adapter runs on a base it was not trained on: good enough to try, not to measure.
    """

    def __init__(self, preset: GenerationPreset = DEMO, device: str | None = None):
        lora, qlora = config.QWEN_LORA, config.QWEN_QLORA
        self.preset = preset
        self.tokenizer = AutoTokenizer.from_pretrained(resolve_adapter(lora))
        self.model = PeftModel.from_pretrained(
            load_base_model(lora, device), resolve_adapter(lora), adapter_name=lora.key
        )
        if next(self.model.parameters()).device.type == "cuda":
            self.qlora_model = PeftModel.from_pretrained(
                load_base_model(qlora, device, in_4bit=True),
                resolve_adapter(qlora),
                adapter_name=qlora.key,
            )
        else:
            self.model.load_adapter(resolve_adapter(qlora), adapter_name=qlora.key)
            self.qlora_model = self.model
        self.model.eval()
        self.qlora_model.eval()

    @torch.no_grad()
    def generate(self, arm: str, question: str) -> str:
        """`arm` is `qwen-base`, `qwen-lora` or `qwen-qlora`."""
        model = self.qlora_model if arm == config.QWEN_QLORA.key else self.model
        if arm.endswith("-base"):
            with model.disable_adapter():
                return self._answer(model, question)
        model.set_adapter(arm)
        return self._answer(model, question)

    def _answer(self, model, question: str) -> str:
        prompt = build_prompt(question, self.tokenizer)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(model.device)
        out = model.generate(
            **inputs,
            **self.preset.to_kwargs(),
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = out[0][inputs["input_ids"].shape[1] :]  # drop the echoed prompt
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
