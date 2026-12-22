import pytest
from datasets import Dataset

from medqa import config, data


def _dataset(rows: list[tuple[str, str]]) -> Dataset:
    return data.format_examples(
        Dataset.from_dict(
            {
                config.QUESTION_COL: [q for q, _ in rows],
                config.ANSWER_COL: [a for _, a in rows],
            }
        )
    )


def _wide(n: int = 300) -> Dataset:
    return _dataset([(f"question {i}", f"answer {i}") for i in range(n)])


def test_format_examples_strips(raw_dataset):
    formatted = data.format_examples(raw_dataset)
    assert set(formatted.column_names) == {"question", "answer"}
    assert formatted[0]["question"] == "What is Tourette syndrome?"
    assert formatted[3]["answer"].endswith("fatigue.")


# ── split ──────────────────────────────────────────────────────────────
def test_rows_sharing_a_question_or_an_answer_are_one_group():
    rows = _dataset(
        [
            ("What is flu?", "A virus."),
            ("what is FLU", "An infection."),  # same question, other spelling
            ("What causes a cold?", "An infection."),  # same answer as the row above
            ("What is asthma?", "A lung disease."),
        ]
    )
    assert sorted(sorted(g) for g in data.group_rows(rows)) == [[0, 1, 2], [3]]


def test_no_question_or_answer_is_in_two_parts():
    """Every question appears three times with different answers, like in MedQuAD."""
    rows = _dataset([(f"question {i % 100}", f"answer {i}") for i in range(300)])
    splits = data.split_dataset(rows, val_rows=30)
    for column in ("question", "answer"):
        train, val, test = (set(splits[n][column]) for n in ("train", "validation", "test"))
        assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)


def test_split_sizes_and_no_row_is_lost():
    splits = data.split_dataset(_wide(), val_rows=20)
    assert len(splits["test"]) == int(300 * config.TEST_SIZE)
    assert len(splits["validation"]) == 20
    assert sum(len(part) for part in splits.values()) == 300


def test_big_groups_stay_in_training():
    size = config.MAX_HELD_OUT_GROUP + 1
    rows = _dataset(
        [(f"boilerplate {i}", "the same answer") for i in range(size)]
        + [(f"question {i}", f"answer {i}") for i in range(200)]
    )
    splits = data.split_dataset(rows, val_rows=20)
    assert splits["train"]["answer"].count("the same answer") == size


def test_split_is_reproducible_and_uses_the_seed():
    rows = _wide()
    first = data.split_dataset(rows)["test"]["question"]
    assert first == data.split_dataset(rows)["test"]["question"]
    assert first != data.split_dataset(rows, seed=999)["test"]["question"]


# ── tokens ─────────────────────────────────────────────────────────────
def test_chat_text_holds_question_and_answer(raw_dataset, tokenizer):
    chat = data.to_chat_text(data.format_examples(raw_dataset), tokenizer)
    assert chat.column_names == ["text"]
    assert "What causes anemia?" in chat[1]["text"] and "Low iron." in chat[1]["text"]


def test_tokenize_truncates_and_builds_no_labels(raw_dataset, tokenizer):
    chat = data.to_chat_text(data.format_examples(raw_dataset), tokenizer)
    tokenized = data.tokenize(chat, tokenizer, max_len=3)
    assert set(tokenized.column_names) == {"input_ids", "attention_mask"}
    assert all(len(row["input_ids"]) <= 3 for row in tokenized)


def test_token_lengths(raw_dataset, tokenizer):
    stats = data.token_lengths(data.format_examples(raw_dataset), tokenizer)
    assert stats["max"] >= stats["p50"] and 0 <= stats["pct_truncated"] <= 100


def test_tokenizer_must_not_pad_with_the_end_token(monkeypatch, tokenizer):
    """The end token would be hidden from the loss and the model never learns to stop."""
    monkeypatch.setattr(data.AutoTokenizer, "from_pretrained", lambda _: tokenizer)
    assert tokenizer.pad_token == tokenizer.eos_token
    with pytest.raises(ValueError, match="pad token"):
        data.get_tokenizer("stub")
