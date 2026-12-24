import json

import pytest
import torch
from peft import get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from medqa import config, models


def write_answers(directory, arm, questions):
    rows = [{"question": q, "reference": "ref", "prediction": f"{arm}: {q}"} for q in questions]
    (directory / f"{arm}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def demo(monkeypatch, tmp_path):
    pytest.importorskip("gradio")
    monkeypatch.syspath_prepend(config.ROOT / "app")
    monkeypatch.setattr(config, "GENERATIONS_DIR", tmp_path)
    import demo

    demo.saved_answers.cache_clear()
    yield demo
    demo.saved_answers.cache_clear()


def test_every_model_is_shown_for_the_same_question(demo, tmp_path):
    for arm in demo.ARMS:
        write_answers(tmp_path, arm, ["a", "b"])
    assert demo.show_saved(1) == ["ref", "qwen-base: b", "qwen-lora: b", "qwen-qlora: b"]


def test_answers_to_different_questions_are_refused(demo, tmp_path):
    for arm, questions in zip(demo.ARMS, (["a"], ["a"], ["b"]), strict=True):
        write_answers(tmp_path, arm, questions)
    with pytest.raises(ValueError, match="same questions"):
        demo.saved_answers()


def test_each_arm_uses_its_own_weights(monkeypatch, tmp_path, real_tokenizer):
    """Showing one adapter under another name would look like a plausible result."""
    torch.manual_seed(0)
    size = {"hidden_size": 16, "intermediate_size": 16, "num_hidden_layers": 1}
    heads = {"num_attention_heads": 2, "num_key_value_heads": 2}
    base = Qwen2ForCausalLM(Qwen2Config(vocab_size=64, **size, **heads))
    base.save_pretrained(tmp_path / "base")
    for value, spec in enumerate((config.QWEN_LORA, config.QWEN_QLORA), start=1):
        fresh = Qwen2ForCausalLM.from_pretrained(tmp_path / "base")
        adapter = get_peft_model(fresh, models.lora_config(spec))
        for name, param in adapter.named_parameters():
            if "lora_B" in name:
                param.data.fill_(value)
        adapter.save_pretrained(tmp_path / spec.key)
        real_tokenizer.save_pretrained(tmp_path / spec.key)

    monkeypatch.setattr(models, "resolve_adapter", lambda spec: str(tmp_path / spec.key))
    monkeypatch.setattr(
        models,
        "load_base_model",
        lambda *args, **kwargs: Qwen2ForCausalLM.from_pretrained(tmp_path / "base"),
    )
    chat = models.ChatModels(device="cpu")

    ids = torch.tensor([[1, 2, 3]])
    seen = {}

    def record(model, question):
        seen[question] = model(ids).logits
        return ""

    monkeypatch.setattr(chat, "_answer", record)
    # base last: switching adapters must not leak into it
    for arm in ("qwen-lora", "qwen-qlora", "qwen-base"):
        chat.generate(arm, arm)

    assert torch.allclose(seen["qwen-base"], base.eval()(ids).logits, atol=1e-5)
    assert not torch.allclose(seen["qwen-lora"], seen["qwen-base"])
    assert not torch.allclose(seen["qwen-qlora"], seen["qwen-lora"])
