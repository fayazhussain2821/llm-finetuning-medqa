import json

from medqa import config, evaluate


def test_prompt_token_count_exact_prefix():
    assert evaluate._prompt_token_count([1, 2, 3], [1, 2, 3, 4, 5]) == 3


def test_prompt_token_count_handles_retokenised_seam():
    """Chat templates sometimes merge the last prompt token with the first answer
    token, so the prompt is not a literal prefix. Fall back to the shared prefix."""
    assert evaluate._prompt_token_count([1, 2, 9], [1, 2, 7, 8]) == 2


def test_prompt_token_count_no_overlap():
    assert evaluate._prompt_token_count([5], [6, 7]) == 0


def test_prompt_and_full_text_chat_is_a_prefix(tokenizer):
    """The scoring split depends on the prompt being a prefix of the full text."""
    ex = {"question": "What is anemia?", "answer": "Low iron."}
    prompt, full = evaluate._prompt_and_full_text(ex, tokenizer)
    assert "<|assistant|>" in prompt
    assert "Low iron." in full and "Low iron." not in prompt


class _FakeConfig:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class _FakeModel:
    def __init__(self, cfg=None):
        self.config = cfg


def test_context_window_clamps_to_a_short_model():
    """A model with a shorter window must not be overrun."""
    model = _FakeModel(_FakeConfig(max_position_embeddings=512))
    assert evaluate.context_window(model) == 512


def test_context_window_never_exceeds_max_len():
    """Qwen's window is larger, but MAX_LEN is the experiment's decision."""
    model = _FakeModel(_FakeConfig(max_position_embeddings=2048))
    assert evaluate.context_window(model) == config.MAX_LEN


def test_context_window_falls_back_to_n_positions():
    assert evaluate.context_window(_FakeModel(_FakeConfig(n_positions=256))) == 256


def test_context_window_defaults_when_model_declares_nothing():
    assert evaluate.context_window(_FakeModel(_FakeConfig())) == config.MAX_LEN


def test_write_metrics_merges_across_runs(tmp_path):
    """Evaluating Qwen must not erase the the other numbers."""
    path = tmp_path / "metrics.json"
    evaluate.write_metrics("qwen-lora", {"bits_per_byte": 1.5}, path)
    evaluate.write_metrics("qwen-qlora", {"bits_per_byte": 1.1}, path)

    written = json.loads(path.read_text())
    assert set(written) == {"qwen-lora", "qwen-qlora"}


def test_write_metrics_preserves_answer_quality_for_the_same_arm(tmp_path):
    """Re-scoring likelihood must not delete a generation run that took an hour."""
    path = tmp_path / "metrics.json"
    evaluate.update_metrics("qwen-lora", {"quality": {"rouge_l_f1": 0.2}}, path)
    evaluate.write_metrics("qwen-lora", {"bits_per_byte": 0.59}, path)

    entry = json.loads(path.read_text())["qwen-lora"]
    assert entry["quality"] == {"rouge_l_f1": 0.2}
    assert entry["bits_per_byte"] == 0.59


def test_write_metrics_supersedes_its_own_stale_numbers(tmp_path):
    """Merging must not let an old measurement survive a rerun of the same field."""
    path = tmp_path / "metrics.json"
    evaluate.write_metrics("qwen-lora", {"bits_per_byte": 9.99}, path)
    evaluate.write_metrics("qwen-lora", {"bits_per_byte": 0.59}, path)

    assert json.loads(path.read_text())["qwen-lora"]["bits_per_byte"] == 0.59


def test_comparison_table_reads_the_file_not_hardcoded_numbers(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps(
            {
                "qwen-lora": {
                    "bits_per_byte": 1.2345,
                    "perplexity": 7.77,
                    "n_examples": 10,
                    "model": "qwen",
                },
                "qwen-base": {
                    "bits_per_byte": 2.4690,
                    "perplexity": 9.99,
                    "n_examples": 10,
                    "model": "qwen",
                },
            }
        )
    )
    table = evaluate.comparison_table(path)

    assert "1.2345" in table and "7.77" in table
    assert "50.0%" in table  # 2.4690 -> 1.2345 is exactly half


def test_comparison_table_flags_a_missing_control(tmp_path):
    """An improvement with no control condition is unattributable — say so."""
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps(
            {
                "qwen-qlora": {
                    "bits_per_byte": 1.0,
                    "perplexity": 2.8,
                    "n_examples": 10,
                    "model": "qwen",
                }
            }
        )
    )
    assert "unattributable" in evaluate.comparison_table(path)


def test_markdown_table_marks_the_control_row(tmp_path):
    """The README must show at a glance which row is the untrained control."""
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps(
            {
                "qwen-lora": {
                    "bits_per_byte": 1.0,
                    "perplexity": 6.0,
                    "n_examples": 1641,
                    "model": "qwen",
                    "fine_tuned": True,
                },
                "qwen-base": {
                    "bits_per_byte": 2.0,
                    "perplexity": 11.0,
                    "n_examples": 1641,
                    "model": "qwen",
                    "fine_tuned": False,
                },
            }
        )
    )
    table = evaluate.markdown_table(path)

    assert "control" in table
    assert "| `qwen-base` |" in table and "| `qwen-lora` |" in table
    assert "50.0%" in table
    assert table.count("|") > 10  # it is actually a markdown table


def test_markdown_table_without_metrics_file(tmp_path):
    assert "No metrics recorded yet" in evaluate.markdown_table(tmp_path / "absent.json")


def test_comparison_table_without_metrics_file(tmp_path):
    assert "no metrics yet" in evaluate.comparison_table(tmp_path / "absent.json")


def test_metrics_path_lives_under_outputs():
    assert config.METRICS_PATH.parent == config.OUTPUT_DIR


def test_two_arms_sharing_a_base_model_each_get_an_improvement_line(tmp_path):
    """LoRA and QLoRA on Qwen share one control; neither may hide the other."""
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps(
            {
                "qwen-base": {
                    "bits_per_byte": 1.0,
                    "perplexity": 5.0,
                    "n_examples": 10,
                    "model": "qwen",
                    "fine_tuned": False,
                },
                "qwen-qlora": {
                    "bits_per_byte": 0.6,
                    "perplexity": 3.0,
                    "n_examples": 10,
                    "model": "qwen",
                    "fine_tuned": True,
                },
                "qwen-lora": {
                    "bits_per_byte": 0.5,
                    "perplexity": 2.5,
                    "n_examples": 10,
                    "model": "qwen",
                    "fine_tuned": True,
                },
                "qwen-lora-seed43": {
                    "bits_per_byte": 0.55,
                    "perplexity": 2.6,
                    "n_examples": 10,
                    "model": "qwen",
                    "fine_tuned": True,
                },
            }
        )
    )
    table = evaluate.comparison_table(path)
    assert "qwen-qlora: fine-tuning cut bits/byte by 40.0%" in table
    assert "qwen-lora: fine-tuning cut bits/byte by 50.0%" in table
    assert "seed43: fine-tuning" not in table
