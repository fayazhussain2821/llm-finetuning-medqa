"""The things that break silently and invalidate every number downstream.

Not coverage-chasing. Each test here corresponds to a failure mode that produces
*plausible-looking* results rather than an error — which is the only kind of bug
that survives to the README.
"""

from medqa import config, data, evaluate, models


def test_collator_masks_every_pad_position(real_tokenizer):
    """`labels == -100` must equal the pad count exactly.

    If padding were ever counted as a real token, the model would be trained and
    scored on `<pad>`, quietly deflating loss on short answers. Cell 8 of the
    notebook checked this by eye, once. This checks it on every run.
    """
    collator = data.get_collator(real_tokenizer)
    batch = collator(
        [
            {"input_ids": [3, 4, 5, 6], "attention_mask": [1, 1, 1, 1]},
            {"input_ids": [3, 4], "attention_mask": [1, 1]},
            {"input_ids": [7], "attention_mask": [1]},
        ]
    )

    n_pad = (batch["attention_mask"] == 0).sum().item()
    n_masked = (batch["labels"] == -100).sum().item()
    assert n_pad == 5  # (4-4) + (4-2) + (4-1)
    assert n_masked == n_pad


def test_collator_builds_labels_from_input_ids(real_tokenizer):
    """Causal LM, not masked LM: unpadded labels are a copy of the inputs."""
    batch = data.get_collator(real_tokenizer)([{"input_ids": [3, 4, 5], "attention_mask": [1] * 3}])
    assert batch["labels"].tolist() == [[3, 4, 5]]


def test_generation_and_scoring_ask_the_same_question(tokenizer):
    """The likelihood metric scores the span after a prompt; the quality metric
    generates from one. If those two prompts ever drift apart, the two numbers
    describe different experiments and neither table would say so."""
    ex = {"question": "  What is anemia?  ", "answer": "Low iron."}
    scored_prompt, _ = evaluate._prompt_and_full_text(ex, tokenizer)
    assert models.build_prompt(ex["question"], tokenizer) == scored_prompt


def test_config_paths_resolve_locally():
    assert config.ROOT.exists()
    assert (config.ROOT / "pyproject.toml").exists()
    assert config.OUTPUT_DIR.parent == config.ROOT
    assert config.METRICS_PATH.parent == config.OUTPUT_DIR


def test_adapters_are_gitignored():
    ignored = (config.ROOT / ".gitignore").read_text()
    assert "outputs/*" in ignored
    for spec in config.MODEL_SPECS.values():
        assert spec.output_dir.parent == config.OUTPUT_DIR
