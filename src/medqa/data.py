"""Load → split → format → tokenize."""

from __future__ import annotations

import random
import re

import numpy as np
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

from medqa import config


def load_medquad(split: str = "train") -> Dataset:
    """Download MedQuAD from the Hub."""
    return load_dataset(config.DATASET_ID, split=split)


def format_examples(raw: Dataset) -> Dataset:
    """Keep only the question and the answer, without surrounding spaces."""
    return raw.map(
        lambda ex: {
            "question": ex[config.QUESTION_COL].strip(),
            "answer": ex[config.ANSWER_COL].strip(),
        },
        remove_columns=raw.column_names,
    )


# ── split ──────────────────────────────────────────────────────────────
def _normalise(text: str) -> str:
    """Lowercase, punctuation removed: "What is Flu?" and "what is flu" are the same."""
    return re.sub(r"\W+", " ", text.lower()).strip()


def group_rows(dataset: Dataset) -> list[list[int]]:
    """Row numbers grouped so that rows sharing a question *or* an answer are together.

    MedQuAD asks the same question several times with different answers. With a plain
    random split, 21% of the test questions were also in the training data.
    """
    parent: dict[str, str] = {}

    def root(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    # every row links its question to its answer; linked rows end up with the same root
    questions = ["q:" + _normalise(q) for q in dataset["question"]]
    answers = ["a:" + _normalise(a) for a in dataset["answer"]]
    for question, answer in zip(questions, answers, strict=True):
        parent[root(question)] = root(answer)

    groups: dict[str, list[int]] = {}
    for row, question in enumerate(questions):
        groups.setdefault(root(question), []).append(row)
    return list(groups.values())


def split_dataset(
    dataset: Dataset, seed: int = config.SPLIT_SEED, val_rows: int = config.VAL_ROWS
) -> DatasetDict:
    """Seeded train / validation / test split that never cuts a group in two."""
    rng = random.Random(seed)
    groups = group_rows(dataset)
    rng.shuffle(groups)

    n_test = int(len(dataset) * config.TEST_SIZE)
    test: list[int] = []
    val: list[int] = []
    train: list[int] = []
    for group in groups:
        small = len(group) <= config.MAX_HELD_OUT_GROUP
        if small and len(test) + len(group) <= n_test:
            test += group
        elif small and len(val) + len(group) <= val_rows:
            val += group
        else:
            train += group

    # rows of one group sit next to each other until here; the first N test rows are
    # used on their own later, so they have to be a random sample
    for rows in (train, val, test):
        rng.shuffle(rows)
    return DatasetDict(
        {
            "train": dataset.select(train),
            "validation": dataset.select(val),
            "test": dataset.select(test),
        }
    )


def held_out(limit: int | None = None) -> Dataset:
    """The test rows in a fixed order. `limit` takes the first N, the same for every run."""
    test = split_dataset(format_examples(load_medquad()))["test"]
    return test.select(range(min(limit, len(test)))) if limit else test


# ── tokens ─────────────────────────────────────────────────────────────
def get_tokenizer(model_id: str):
    """Tokenizer for training (padding on the right)."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # The collator hides padding from the loss. If padding and end-of-answer were the same
    # token, the end would be hidden too and the model would never learn to stop.
    if tokenizer.pad_token is None or tokenizer.pad_token == tokenizer.eos_token:
        raise ValueError(f"{model_id}: needs a pad token that differs from the end token")
    tokenizer.padding_side = "right"
    return tokenizer


def to_chat_text(dataset: Dataset, tokenizer) -> Dataset:
    """Write each example in the model's own chat format."""

    def _to_chat(ex: dict) -> dict:
        messages = [
            {"role": "user", "content": ex["question"]},
            {"role": "assistant", "content": ex["answer"]},
        ]
        return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

    return dataset.map(_to_chat, remove_columns=dataset.column_names)


def tokenize(dataset: Dataset, tokenizer, max_len: int = config.MAX_LEN) -> Dataset:
    """Text → token ids. The chat format already ends every answer with the end token."""
    return dataset.map(
        lambda ex: tokenizer(ex["text"], truncation=True, max_length=max_len, padding=False),
        remove_columns=dataset.column_names,
    )


def get_collator(tokenizer) -> DataCollatorForLanguageModeling:
    """Pads each batch to its longest row; padding is hidden from the loss."""
    return DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)


def token_lengths(dataset: Dataset, tokenizer) -> dict[str, float]:
    """How long the examples are, and how many are cut at MAX_LEN."""
    texts = to_chat_text(dataset, tokenizer)["text"]
    lengths = np.array([len(tokenizer(text)["input_ids"]) for text in texts])
    stats = {f"p{p}": float(np.percentile(lengths, p)) for p in (50, 90, 95, 99)}
    stats["max"] = float(lengths.max())
    stats["pct_truncated"] = float((lengths > config.MAX_LEN).mean() * 100)
    return stats


def build_splits(tokenizer) -> tuple[Dataset, Dataset]:
    """Tokenized training and validation rows. The test rows are not used in training."""
    splits = split_dataset(format_examples(load_medquad()))
    return tuple(
        tokenize(to_chat_text(splits[name], tokenizer), tokenizer)
        for name in ("train", "validation")
    )
