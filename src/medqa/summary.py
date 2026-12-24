"""The main results table: base model vs LoRA vs QLoRA.

    python -m medqa.summary

Reads `outputs/metrics.json` and `outputs/training_cost.json`. With several seeds, each
cell is the mean ± standard deviation over the training runs.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

from medqa import config

LABELS = {
    "qwen-base": "Before training",
    "qwen-lora": "LoRA (16-bit)",
    "qwen-qlora": "QLoRA (4-bit)",
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _runs_of(arm: str, entries: dict) -> list[dict]:
    """The default seed plus every `<arm>-seed<N>`; short test runs are left out."""
    return [e for name, e in entries.items() if re.fullmatch(rf"{re.escape(arm)}(-seed\d+)?", name)]


def _cell(values: list[float], digits: int) -> str:
    if not values:
        return "–"
    mean = f"{statistics.fmean(values):.{digits}f}"
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    if not spread:
        return mean
    smallest = 10**-digits
    if spread < smallest / 2:  # would print as "± 0.00", which reads as no spread at all
        return f"{mean} ± <{smallest:.{digits}f}"
    return f"{mean} ± {spread:.{digits}f}"


def markdown_table(metrics_path: Path | None = None, cost_path: Path | None = None) -> str:
    metrics = _read(metrics_path or config.METRICS_PATH)
    costs = _read(cost_path or config.OUTPUT_DIR / "training_cost.json")
    lines = [
        "| | Bits per byte ↓ | ROUGE-L ↑ | Peak GPU memory (GB) ↓ | Model size (GB) ↓ "
        "| Training time (h) ↓ | Runs |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, label in LABELS.items():
        runs = _runs_of(arm, metrics)
        if not runs:
            continue
        cost = _runs_of(arm, costs)
        cells = [
            _cell([r["bits_per_byte"] for r in runs if "bits_per_byte" in r], 4),
            _cell([r["quality"]["rouge_l_f1"] for r in runs if "quality" in r], 3),
            _cell([c["peak_gpu_memory_gb"] for c in cost if "peak_gpu_memory_gb" in c], 2),
            _cell([c["model_footprint_gb"] for c in cost], 2),
            _cell([c["train_runtime_s"] / 3600 for c in cost], 2),
        ]
        lines.append(f"| {label} | {' | '.join(cells)} | {len(runs)} |")
    return "\n".join(lines) if len(lines) > 2 else "_No results yet._"


if __name__ == "__main__":
    print(markdown_table())
