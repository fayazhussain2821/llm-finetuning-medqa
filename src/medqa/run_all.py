"""Run the whole experiment, one step after another.

    python -m medqa.run_all --test                  # short test of both methods, saves nothing
    python -m medqa.run_all --seeds 42              # base model + both methods, one seed
    python -m medqa.run_all --seeds 43 44 --skip-base

Steps that are already finished are skipped, so the same command can be started again
after a crash. Every step runs in its own process, which frees the GPU memory.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from medqa import config

TEST_STEPS = 20


def _metrics() -> dict:
    return json.loads(config.METRICS_PATH.read_text()) if config.METRICS_PATH.exists() else {}


def pending_steps(seeds: list[int], skip_base: bool = False) -> list[list[str]]:
    """The commands that still have to run, as arguments for `python -m`."""
    measured = _metrics()
    steps: list[list[str]] = []

    def add_scores(run_name: str, args: list[str]) -> None:
        run = measured.get(run_name, {})
        if "bits_per_byte" not in run:
            steps.append(["medqa.evaluate", *args])
        if "quality" not in run:
            steps.append(["medqa.quality", *args])

    if not skip_base:
        spec = config.QWEN_LORA  # both methods start from the same base model
        add_scores(
            spec.seeded_run_name(config.TRAIN_SEED, base=True), ["--model", spec.key, "--base"]
        )
    for seed in seeds:
        for spec in config.MODEL_SPECS.values():
            args = ["--model", spec.key, "--seed", str(seed)]
            # run_config.json is written last, so it marks a finished training run
            if not (spec.seeded_output_dir(seed) / "run_config.json").exists():
                steps.append(["medqa.train", *args])
            add_scores(spec.seeded_run_name(seed), args)
    return steps


def test_steps() -> list[list[str]]:
    return [
        ["medqa.train", "--model", key, "--profile-steps", str(TEST_STEPS)]
        for key in config.MODEL_SPECS
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[config.TRAIN_SEED])
    parser.add_argument("--skip-base", action="store_true", help="base model is already scored")
    parser.add_argument("--test", action="store_true", help=f"{TEST_STEPS} steps per method only")
    args = parser.parse_args(argv)

    steps = test_steps() if args.test else pending_steps(args.seeds, args.skip_base)
    for number, step in enumerate(steps, start=1):
        print(f"\n=== {number}/{len(steps)}: {' '.join(step)} ===", flush=True)
        subprocess.run([sys.executable, "-m", *step], check=True)
    print("\nall steps finished")


if __name__ == "__main__":
    main()
