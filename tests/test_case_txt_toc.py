"""Regression tests for Chapter 19b (ep19b_txt_toc_classifier.py)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "chapters/02-training/ep19b_txt_toc_classifier.py"


def _load_ep19b():
    spec = importlib.util.spec_from_file_location("ep19b_txt_toc_classifier", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_tokenizer_and_embedding_forward_shape() -> None:
    mod = _load_ep19b()
    ids = mod.tokenize_line_ngrams("卷二 远行", max_ids=16)
    assert len(ids) == 16
    assert any(i > 0 for i in ids)

    model = mod.TinyContextHeadingNet()
    layout = torch.zeros(2, 12, 10)
    toks = torch.randint(0, mod.CHAR_BUCKETS, (2, 12, 16))
    logits = model(layout, toks)
    assert logits.shape == (2, 12, 2)


def test_segment_to_json_is_contiguous_zero_loss() -> None:
    mod = _load_ep19b()
    text = "Intro text\n\nChapter 1\n\nBody one.\n\nChapter 2\n\nBody two.\n"
    spans = mod.split_line_spans(text)
    out = mod.segment_to_json("demo.txt", "utf-8", text, spans, [2, 6])
    assert out["totalChars"] == len(text)
    assert out["articleCount"] == 3  # Preamble + Chapter 1 + Chapter 2
    arts = out["articles"]
    assert arts[0]["startIndex"] == 0
    assert arts[-1]["endIndex"] == len(text)
    for a, b in zip(arts, arts[1:]):
        assert a["endIndex"] == b["startIndex"]


def test_heldout_unseen_book_training_converges() -> None:
    mod = _load_ep19b()
    torch.manual_seed(42)
    books = mod.build_synthetic_books()
    train_books, val_books = books[:3], books[3:]
    model = mod.TinyContextHeadingNet()
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 4.0]))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

    samples = []
    for _, text, gold in train_books:
        spans = mod.split_line_spans(text)
        layout, tok_ids = mod.extract_line_inputs(spans)
        y = torch.tensor([1 if i in gold else 0 for i in range(len(spans))], dtype=torch.long)
        samples.append((layout.unsqueeze(0), tok_ids.unsqueeze(0), y))

    for _ in range(80):
        model.train()
        for l_in, t_in, y in samples:
            opt.zero_grad()
            loss = criterion(model(l_in, t_in).squeeze(0), y)
            loss.backward()
            opt.step()

    _, val_text, val_gold = val_books[0]
    _, preds = mod.predict_book(model, val_text)
    assert set(preds) == val_gold
