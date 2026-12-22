import pytest

from medqa import config, models


def test_greedy_preset_omits_sampling_params():
    """transformers warns when temperature/top_p are set but do_sample is False."""
    kwargs = models.GREEDY.to_kwargs()
    assert kwargs["do_sample"] is False
    assert "temperature" not in kwargs
    assert "top_p" not in kwargs


def test_sampled_preset_keeps_sampling_params():
    kwargs = models.SAMPLED.to_kwargs()
    assert kwargs["do_sample"] is True
    assert kwargs["temperature"] == 0.7
    assert kwargs["top_p"] == 0.9


def test_metric_bearing_presets_are_deterministic():
    """Anything compared across models must not sample. The demo included —
    that drift between the two notebook copies is exactly what this pins."""
    assert models.GREEDY.do_sample is False
    assert models.DEMO.do_sample is False


def test_all_presets_penalise_repetition():
    """Both small models loop without it; the notebooks agreed on 1.15."""
    assert all(p.repetition_penalty == 1.15 for p in models.PRESETS.values())


def test_lora_config_is_the_same_for_both_methods():
    lora, qlora = models.lora_config(config.QWEN_LORA), models.lora_config(config.QWEN_QLORA)
    assert (lora.r, lora.lora_alpha, lora.target_modules) == (
        qlora.r,
        qlora.lora_alpha,
        qlora.target_modules,
    )


def test_qlora_model_is_not_scored_without_a_gpu():
    """It was trained on a 4-bit base; a 16-bit base would be a different model."""
    with pytest.raises(RuntimeError, match="CUDA"):
        models.load_arm(config.QWEN_QLORA, device="cpu")


def test_best_device_is_a_known_backend():
    assert models.best_device() in {"cuda", "mps", "cpu"}


def test_cpu_stays_fp32():
    """fp16 on CPU is slower than fp32 and numerically worse."""
    import torch

    assert models.default_dtype("cpu") is torch.float32
