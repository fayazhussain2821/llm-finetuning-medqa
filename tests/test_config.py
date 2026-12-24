import dataclasses
import importlib

import pytest

from medqa import config


def test_get_spec_rejects_unknown():
    with pytest.raises(KeyError, match="unknown model"):
        config.get_spec("llama-70b")


def test_lora_and_qlora_differ_only_in_how_the_base_is_stored():
    """The whole comparison rests on this. Tuning one side only would break it."""
    lora, qlora = dataclasses.asdict(config.QWEN_LORA), dataclasses.asdict(config.QWEN_QLORA)
    different = {name for name in lora if lora[name] != qlora[name]}
    assert different == {"key", "adapter_name", "load_in_4bit", "base_dtype", "mixed_precision"}


def test_effective_batch_size():
    assert config.QWEN_LORA.effective_batch_size == 16


def test_run_names():
    seed = config.TRAIN_SEED
    assert config.QWEN_LORA.seeded_run_name(seed) == "qwen-lora"
    assert config.QWEN_QLORA.seeded_run_name(seed) == "qwen-qlora"
    assert config.QWEN_QLORA.seeded_run_name(43) == "qwen-qlora-seed43"
    # the untrained model is shared by both methods and has no seed
    assert config.QWEN_LORA.seeded_run_name(43, base=True) == "qwen-base"
    assert config.QWEN_QLORA.seeded_run_name(seed, base=True) == "qwen-base"


def test_every_run_gets_its_own_output_dir():
    """Otherwise one training run overwrites another."""
    dirs = {
        spec.seeded_output_dir(seed)
        for spec in config.MODEL_SPECS.values()
        for seed in config.TRAIN_SEEDS
    }
    assert len(dirs) == len(config.MODEL_SPECS) * len(config.TRAIN_SEEDS)
    assert all(d.parent == config.OUTPUT_DIR for d in dirs)


def test_train_seeds_include_the_default():
    assert config.TRAIN_SEED in config.TRAIN_SEEDS
    assert len(set(config.TRAIN_SEEDS)) >= 3


def test_hub_repo_follows_hf_user_env(monkeypatch):
    """A clone must not silently load someone else's adapters."""
    monkeypatch.setenv("HF_USER", "someone-else")
    reloaded = importlib.reload(config)
    try:
        assert reloaded.QWEN_LORA.hub_repo == "someone-else/qwen2.5-1.5b-medqa-lora"
    finally:
        monkeypatch.delenv("HF_USER", raising=False)
        importlib.reload(config)
