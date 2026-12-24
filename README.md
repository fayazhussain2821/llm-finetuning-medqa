# LoRA vs QLoRA on medical Q&A

**How much memory does 4-bit fine-tuning save, and does it cost any quality?**

I fine-tune one model, [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct),
in two ways on the same medical questions. Only one thing changes: how the frozen model is stored.

> ⚠️ **Not medical advice.** This is a study of fine-tuning methods. Small models state false things
> with confidence.

## The short answer

- **Fine-tuning works.** Bits per byte fell by about 29% with LoRA and 27% with QLoRA, and the
  overlap with the correct answers (ROUGE-L) doubled.
- **4-bit saves memory.** The model is 48% smaller and peak GPU memory is 18% lower.
- **4-bit costs a little quality.** LoRA's bits per byte are 2.3–2.4% lower than QLoRA's in all
  three training rounds. ROUGE-L shows no clear difference.
- **4-bit was slower here:** about 1.8 times the training time on a T4.
- **Neither method makes the model reliable.** On 15 test questions about disease genes, the trained
  models named a correct gene only 3 or 4 times. The untrained model managed 3.

So on this GPU, 16-bit LoRA is the better choice when the model fits. QLoRA is for when it does not.

## Results

Mean ± standard deviation over three training rounds (seeds 42, 43 and 44), scored on 1,640 test
questions. ROUGE-L uses the first 200 of them.

<!-- RESULTS:BEGIN -->
| | Bits per byte ↓ | ROUGE-L ↑ | Peak GPU memory (GB) ↓ | Model size (GB) ↓ | Training time (h) ↓ | Runs |
|---|---|---|---|---|---|---|
| Before training | 0.4696 | 0.127 | – | – | – | 1 |
| LoRA (16-bit) | 0.3345 ± <0.0001 | 0.266 ± 0.002 | 6.59 | 2.89 | 1.29 ± 0.11 | 3 |
| QLoRA (4-bit) | 0.3425 ± 0.0003 | 0.265 ± 0.002 | 5.39 ± <0.01 | 1.50 | 2.29 ± 0.16 | 3 |
<!-- RESULTS:END -->

- **Bits per byte:** how surprised the model is by the correct answer. Lower is better.
- **ROUGE-L:** how much the written answer overlaps with the correct one. It measures wording, not
  whether the answer is true.

### Is the difference real?

The 95% ranges come from resampling the test questions 10,000 times.

<!-- VARIANCE:BEGIN -->
| run | bits/byte | 95% CI (eval sample) | n |
|---|---|---|---|
| `qwen-base` | 0.4696 | [0.4636, 0.4757] | 1640 |
| `qwen-lora` | 0.3345 | [0.3255, 0.3434] | 1640 |
| `qwen-lora-seed43` | 0.3344 | [0.3254, 0.3433] | 1640 |
| `qwen-lora-seed44` | 0.3345 | [0.3255, 0.3433] | 1640 |
| `qwen-qlora` | 0.3428 | [0.3337, 0.3518] | 1640 |
| `qwen-qlora-seed43` | 0.3424 | [0.3332, 0.3514] | 1640 |
| `qwen-qlora-seed44` | 0.3424 | [0.3333, 0.3514] | 1640 |

| comparison | reduction | 95% CI | survives resampling? |
|---|---|---|---|
| `qwen-base` → `qwen-lora` | 28.8% | [27.2%, 30.4%] | yes |
| `qwen-base` → `qwen-qlora` | 27.0% | [25.4%, 28.7%] | yes |
| `qwen-qlora` → `qwen-lora` | 2.4% | [2.3%, 2.5%] | yes |
| `qwen-qlora-seed43` → `qwen-lora-seed43` | 2.3% | [2.2%, 2.4%] | yes |
| `qwen-qlora-seed44` → `qwen-lora-seed44` | 2.3% | [2.2%, 2.4%] | yes |
<!-- VARIANCE:END -->

## What the scores do not show

I also asked the models my own questions, side by side. "Velmora syndrome" does not exist: I asked
about an invented disease. **The untrained model said so. Both trained models treated it as real.**

![The untrained model says the disease does not exist; the LoRA and QLoRA models list resources for it](docs/invented-disease.png)

Asked about cystic fibrosis, all three name the right gene (CFTR). But LoRA gets the name of the
protein wrong ("cilia-forming" instead of "cystic fibrosis"), and QLoRA adds that it moves fats.

<details>
<summary>Show the cystic fibrosis answers</summary>

![Answers of the three models to the question: What causes cystic fibrosis?](docs/cystic-fibrosis.png)

</details>

The training data only has questions with an answer, so the models probably never learned to say
"I don't know". These are single examples, not a measurement. They ran on a Mac, where the QLoRA
adapter uses the 16-bit model.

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

## Try it yourself

```bash
pip install -e ".[app]"
python app/demo.py
```

This opens a page with the untrained, LoRA and QLoRA model side by side. You can go through 200 test
questions next to the correct answers, or type your own question. Your own questions need a download
of about 3 GB the first time.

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
| `app/demo.py` | The page that compares the answers |

## Limits

- Speed and memory belong to these two recipes on a T4. QLoRA ran without mixed precision, which
  probably explains part of its extra training time.
- The untrained model was scored in 16-bit only.
- Truthfulness was not scored in general. The gene count is a small check on the saved answers in
  `outputs/generations/`: does the answer contain a gene that the correct answer names?
- One small model and one dataset, so the result may not hold for bigger models.
- The same disease can appear in training and test with different questions.
- Answers that many rows share, such as standard sentences about inheritance, are only in training.
