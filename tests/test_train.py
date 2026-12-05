"""Training-side bookkeeping. No model is loaded here; these run on CI without a GPU."""

import json

from medqa import config, train


def test_profile_mode_trains_fixed_steps_and_saves_nothing(tmp_path):
    args = train.build_training_args(config.GPT2, 1.0, tmp_path, profile_steps=20)
    assert args.max_steps == 20
    assert args.eval_strategy == "no"
    assert args.save_strategy == "no"
    assert args.load_best_model_at_end is False


def test_normal_mode_still_evaluates_and_keeps_the_best_checkpoint(tmp_path):
    args = train.build_training_args(config.GPT2, 1.0, tmp_path)
    assert args.eval_strategy == "steps"
    assert args.load_best_model_at_end is True
    assert args.metric_for_best_model == "eval_loss"


def test_record_cost_merges_runs(tmp_path):
    path = tmp_path / "training_cost.json"
    train.record_cost("tinyllama-qlora-profile", {"peak_gpu_memory_gb": 3.1}, path)
    train.record_cost("tinyllama-lora-profile", {"peak_gpu_memory_gb": 5.2}, path)
    train.record_cost("tinyllama-qlora-profile", {"peak_gpu_memory_gb": 3.0}, path)

    costs = json.loads(path.read_text())
    assert costs == {
        "tinyllama-lora-profile": {"peak_gpu_memory_gb": 5.2},
        "tinyllama-qlora-profile": {"peak_gpu_memory_gb": 3.0},
    }


class _FakeModel:
    def get_memory_footprint(self) -> int:
        return 2 * 1024**3


def test_training_cost_reads_trainer_metrics():
    cost = train.training_cost(
        {"train_runtime": 123.456, "train_samples_per_second": 7.8912}, _FakeModel(), 50
    )
    assert cost["train_runtime_s"] == 123.5
    assert cost["train_samples_per_second"] == 7.891
    assert cost["optimizer_steps"] == 50
    assert cost["model_footprint_gb"] == 2.0
