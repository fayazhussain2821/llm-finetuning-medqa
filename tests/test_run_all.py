import json

import pytest

from medqa import config, run_all, summary


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "metrics.json")
    return tmp_path


def test_fresh_start_scores_the_base_and_trains_both_methods(outputs):
    modules = [step[0] for step in run_all.pending_steps([42])]
    one_method = ["medqa.train", "medqa.evaluate", "medqa.quality"]
    assert modules == ["medqa.evaluate", "medqa.quality", *one_method, *one_method]


def test_finished_steps_are_skipped(outputs):
    done = config.QWEN_LORA.seeded_output_dir(42)
    done.mkdir(parents=True)
    (done / "run_config.json").write_text("{}")
    (outputs / "metrics.json").write_text(json.dumps({"qwen-lora": {"bits_per_byte": 0.5}}))

    steps = [s for s in run_all.pending_steps([42], skip_base=True) if "qwen-lora" in s]
    assert [s[0] for s in steps] == ["medqa.quality"]


def test_an_interrupted_training_run_is_repeated(outputs):
    (config.QWEN_LORA.seeded_output_dir(42) / "checkpoint-200").mkdir(parents=True)
    assert run_all.pending_steps([42], skip_base=True)[0][0] == "medqa.train"


def test_summary_averages_over_seeds_and_ignores_test_runs(outputs):
    (outputs / "metrics.json").write_text(
        json.dumps(
            {"qwen-qlora": {"bits_per_byte": 0.4}, "qwen-qlora-seed43": {"bits_per_byte": 0.6}}
        )
    )
    cost = {"model_footprint_gb": 1.0, "train_runtime_s": 3600, "peak_gpu_memory_gb": 5.0}
    test_run = {**cost, "peak_gpu_memory_gb": 99.0}
    (outputs / "training_cost.json").write_text(
        json.dumps({"qwen-qlora": cost, "qwen-qlora-profile": test_run})
    )
    table = summary.markdown_table()
    assert "| QLoRA (4-bit) | 0.5000 ± 0.1414 | – | 5.00 | 1.00 | 1.00 | 2 |" in table


def test_a_tiny_spread_is_not_shown_as_zero():
    assert summary._cell([0.33446, 0.33447], 4) == "0.3345 ± <0.0001"
    assert summary._cell([1.5, 1.5], 2) == "1.50"
