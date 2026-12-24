"""Gradio demo: the same question answered by the LoRA and the QLoRA model.

    python app/demo.py --share

Adapters are loaded from `$HF_USER` on the Hugging Face Hub (see `medqa.config`).
"""

from __future__ import annotations

import argparse

import gradio as gr

from medqa import config, models, summary

DISCLAIMER = (
    "⚠️ **Not medical advice.** This is an educational demonstration of LLM "
    "fine-tuning. The models are small, were trained for one epoch, and will state "
    "false things fluently. Do not use their output for any health decision."
)


def build_demo(preset: models.GenerationPreset = models.DEMO) -> gr.Blocks:
    print("loading models…")
    lora = models.DomainChatModel(config.QWEN_LORA, preset=preset)
    qlora = models.DomainChatModel(config.QWEN_QLORA, preset=preset)
    print("ready ✅")

    def compare(question: str) -> tuple[str, str]:
        if not question.strip():
            return "Please enter a question.", "Please enter a question."
        return lora.generate(question), qlora.generate(question)

    with gr.Blocks(title="Medical Q&A: LoRA vs QLoRA") as demo:
        gr.Markdown("# 🩺 Medical Q&A: LoRA vs QLoRA")
        gr.Markdown("One model (Qwen2.5-1.5B), the same data, two ways to fine-tune it.")
        gr.Markdown(summary.markdown_table())
        question = gr.Textbox(
            label="Ask a medical question",
            value="What are the symptoms of Tourette syndrome?",
        )
        button = gr.Button("Generate", variant="primary")
        with gr.Row():
            left = gr.Textbox(label="LoRA (16-bit)", lines=8)
            right = gr.Textbox(label="QLoRA (4-bit)", lines=8)
        button.click(compare, inputs=question, outputs=[left, right])
        gr.Markdown(DISCLAIMER)

    return demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--share", action="store_true", help="public gradio.live URL (~72h)")
    parser.add_argument("--preset", default="demo", choices=sorted(models.PRESETS))
    args = parser.parse_args(argv)
    build_demo(models.PRESETS[args.preset]).launch(share=args.share)


if __name__ == "__main__":
    main()
