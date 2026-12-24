"""Ask the untrained, LoRA and QLoRA model the same question and compare the answers.

    python app/demo.py

Tab 1 shows the saved answers to the test questions next to the correct answer. It needs no
model. Tab 2 asks the models your own question. The first question there downloads Qwen2.5-1.5B
(about 3 GB).
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterator
from functools import cache

import gradio as gr
import torch

from medqa import config, models, summary

ARMS = ("qwen-base", "qwen-lora", "qwen-qlora")

INTRO = """# Medical Q&A: LoRA vs QLoRA
One model (Qwen2.5-1.5B), the same question, three answers: before training, after LoRA and after
QLoRA.

⚠️ **Not medical advice.** These small models state false things with confidence."""

SAVED_NOTE = """These are the first 200 test questions, which the models never saw in training. The
answers were saved during the experiment and stop after 200 tokens, so some end mid-sentence.
**Compare the facts with the correct answer, not only the style.**"""

LIVE_NOTE = "There is no correct answer to compare with here, so check facts in a trusted source."

NO_GPU_NOTE = """ On this computer QLoRA's adapter runs on the 16-bit model, because 4-bit needs an
NVIDIA GPU. Its answers can differ a little from the measured ones."""


@cache
def saved_answers() -> list[dict]:
    """One entry per test question: the question, the correct answer and every model's answer."""
    by_arm = {}
    for arm in ARMS:
        path = config.GENERATIONS_DIR / f"{arm}.jsonl"
        if not path.exists():
            return []
        by_arm[arm] = [json.loads(line) for line in path.read_text().splitlines()]
    rows = []
    for answers in zip(*by_arm.values(), strict=True):
        if len({(a["question"], a["reference"]) for a in answers}) != 1:
            raise ValueError("the saved answers of the models are not for the same questions")
        rows.append(
            {
                "question": answers[0]["question"].strip(),
                "reference": answers[0]["reference"].strip(),
                "answers": [a["prediction"] for a in answers],
            }
        )
    return rows


def show_saved(index: int) -> list[str]:
    row = saved_answers()[index]
    return [row["reference"], *row["answers"]]


@cache
def live_models() -> models.ChatModels:
    """Loaded at the first live question, so the page itself opens at once."""
    return models.ChatModels()


def ask(question: str) -> Iterator[list[str]]:
    """Yield after every model, so the first answer shows while the others are still written."""
    if not question.strip():
        yield ["Please type a question first.", "", ""]
        return
    yield ["Loading or thinking…", "", ""]
    chat = live_models()
    answers: list[str] = []
    for arm in ARMS:
        answers.append(chat.generate(arm, question))
        waiting = ["Thinking…", ""][: len(ARMS) - len(answers)]
        yield answers + waiting


def answer_boxes() -> list[gr.Textbox]:
    with gr.Row():
        return [gr.Textbox(label=summary.LABELS[arm], lines=12, max_lines=30) for arm in ARMS]


def build_demo() -> gr.Blocks:
    rows = saved_answers()
    with gr.Blocks(title="Medical Q&A: LoRA vs QLoRA") as demo:
        gr.Markdown(INTRO)

        if rows:
            with gr.Tab("Test questions"):
                gr.Markdown(SAVED_NOTE)
                with gr.Row(equal_height=True):
                    picker = gr.Dropdown(
                        [(f"{i + 1}. {row['question']}", i) for i, row in enumerate(rows)],
                        value=0,
                        label="Question",
                        scale=4,
                    )
                    shuffle = gr.Button("Random question", scale=1)
                first = show_saved(0)
                reference = gr.Textbox(first[0], label="Correct answer", lines=5, max_lines=12)
                boxes = answer_boxes()
                for box, text in zip(boxes, first[1:], strict=True):
                    box.value = text
                picker.change(show_saved, picker, [reference, *boxes])
                shuffle.click(lambda: random.randrange(len(rows)), None, picker)

        with gr.Tab("Ask your own question"):
            gr.Markdown(LIVE_NOTE + ("" if torch.cuda.is_available() else NO_GPU_NOTE))
            question = gr.Textbox(
                label="Your medical question", placeholder="What are the symptoms of anemia?"
            )
            button = gr.Button("Ask all three", variant="primary")
            live_boxes = answer_boxes()
            gr.on([button.click, question.submit], ask, question, live_boxes)

        with gr.Tab("Scores"):
            gr.Markdown(summary.markdown_table())
    return demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--share", action="store_true", help="also make a temporary public link")
    args = parser.parse_args(argv)
    build_demo().launch(share=args.share)


if __name__ == "__main__":
    main()
