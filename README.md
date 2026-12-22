# LoRA vs QLoRA on medical Q&A

**How much memory does 4-bit fine-tuning save, and does it cost any quality?**

I fine-tune one model, [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct),
in two ways on the same medical questions. Only one thing changes: how the frozen model is stored.

> ⚠️ **Not medical advice.** This is a study of fine-tuning methods. Small models state false things
> with confidence.

## Results

<!-- RESULTS:BEGIN -->
_No results yet._
<!-- RESULTS:END -->

- **Bits per byte:** how surprised the model is by the correct answer. Lower is better.
- **ROUGE-L:** how much the written answer overlaps with the correct one. It measures wording, not
  whether the answer is true.

### Is the difference real?

The 95% ranges come from resampling the test questions 10,000 times.

<!-- VARIANCE:BEGIN -->
_No results yet._
<!-- VARIANCE:END -->

## The experiment

| | LoRA | QLoRA |
|---|---|---|
| Frozen model | 16-bit | 4-bit (NF4) |
| Mixed precision | on | off |
| Trained part | rank 16, alpha 32 | the same |
| Batch size, learning rate, steps | 16, 2e-4, one epoch | the same |

A test checks that no other setting differs. The untrained model is scored too, because without it
nobody can say what the fine-tuning added.

## The data

[MedQuAD](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset) has 16,407 questions
with answers. It often repeats a question with a different answer. With a plain random split,
**21% of the test questions were also in the training data**.

So I first group all rows that share a question or an answer, and then split the groups. No question
or answer is in two parts. The test part is used only for the final scores.

## Run it

Training needs an NVIDIA GPU. Open
[`notebooks/lora_vs_qlora.ipynb`](notebooks/lora_vs_qlora.ipynb) on Kaggle or Colab with a T4.
It starts with a short test that prints how long a full run takes.

```bash
python -m medqa.run_all --test          # short test
python -m medqa.run_all --seeds 42      # one full round
python -m medqa.summary                 # the results table
pytest                                  # tests, no GPU needed
```

## Files

| File | What it does |
|---|---|
| `src/medqa/config.py` | All settings |
| `src/medqa/data.py` | Loads, groups and splits the data |
| `src/medqa/models.py` | Loads the model in 16-bit or 4-bit and adds LoRA |
| `src/medqa/train.py` | Training, with time and memory |
| `src/medqa/evaluate.py`, `quality.py` | Scores the model and its answers |
| `src/medqa/variance.py`, `summary.py` | Ranges and the results table |
| `src/medqa/review.py` | Blind rating of answers by hand |
| `src/medqa/run_all.py` | Runs all steps and skips finished ones |

## Limits

- One small model and one dataset, so the result may not hold for bigger models.
- The same disease can appear in training and test with different questions.
- Answers that many rows share, such as standard sentences about inheritance, are only in training.
