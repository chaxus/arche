"""Offline TXT heading-segmentation & classification CLI powered by ONNX INT8.

Train tiny (~161 KB) ONNX INT8 models on your own TXT archive:
    python tools/txt_toc_cli.py train --data-dir /path/to/txt_books --out-dir ./models

Batch-scan a file or folder into a resumable JSONL index (Ctrl-C safe):
    python tools/txt_toc_cli.py scan --input /path/to/txt_books --model ./models/toc_v3.int8.onnx --out ./index.jsonl
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BODY_END_PUNCT = set("。！？；，、”’\"'.,;:!?…—)")
SENT_END_PUNCT = set("。！？…”’\"'.!?：:）)》】")
INNER_PUNCT = set("。！？；，")
DECOR_RE = re.compile(r"^[\s\-=_*#~·•—–=+<>|\\/]{4,}$")
NAV_NOISE_RE = re.compile(
    r"(上一页|下一页|目录页|返回目录|LastIndexNext|Previous|Next\s+Page|http://|https://|www\.|^\d{1,4}$)",
    re.I,
)
META_KV_RE = re.compile(
    r"^(书名|作者|朝代|年份|译者|出版|属性|编辑|简介|ISBN|By\s+|Author\s*:|Title\s*:)[：:\s]",
    re.I,
)
TAG_RE = re.compile(r"^<篇名>(.+)$")
CN_CHAP_RE = re.compile(
    r"^(第[零一二三四五六七八九十百千万两\d]+[章节回卷部集篇](\s|$|：|:|　)|卷[零一二三四五六七八九十\d上下中]+(\s|$|　)|序[一二三\d]*$|前\s*言$|后\s*记$|尾\s*声$|引\s*子$|楔\s*子$)"
)
EN_CHAP_RE = re.compile(
    r"^(chapter\s+[\divxlc]+\b|part\s+[\divxlc]+\b|book\s+[\divxlc]+\b|prologue$|epilogue$)",
    re.I,
)

CHAR_BUCKETS = 2048
CAT_BUCKETS = 4096
DEFAULT_CATEGORIES = ["古籍-医易", "古籍-佛道", "古籍-史政", "古籍-诗文集", "英文电子书", "现代文学"]


@dataclass
class LineSpan:
    line_no: int
    text: str
    start: int
    end: int


def decode_auto(raw: bytes) -> tuple[str, str]:
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace"), "utf-16"
    for enc in ("utf-8-sig", "gb18030", "big5"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace"), "utf-8"


def split_line_spans(text: str) -> list[LineSpan]:
    spans: list[LineSpan] = []
    pos = 0
    for idx, raw_line in enumerate(text.splitlines(keepends=True)):
        end = pos + len(raw_line)
        spans.append(LineSpan(idx, raw_line.rstrip("\r\n"), pos, end))
        pos = end
    return spans


def is_all_caps_title(s: str) -> bool:
    letters = [c for c in s if c.isascii() and c.isalpha()]
    return 3 <= len(letters) <= 45 and all(c.isupper() for c in letters) and len(s) <= 50


def line_style(s: str) -> str:
    if CN_CHAP_RE.match(s):
        return "cn_numbered"
    if EN_CHAP_RE.match(s):
        return "en_numbered"
    if is_all_caps_title(s):
        return "all_caps"
    return "unnumbered"


def hash_ngrams(text: str, buckets: int = CHAR_BUCKETS, max_ids: int = 16) -> list[int]:
    s = text.strip().lower()[: max_ids * 2]
    if not s:
        return [0] * max_ids
    tokens = list(s) + [s[i : i + 2] for i in range(len(s) - 1)]
    ids: list[int] = []
    for tok in tokens[:max_ids]:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        ids.append((h % (buckets - 1)) + 1)
    while len(ids) < max_ids:
        ids.append(0)
    return ids


def extract_features_v3(spans: list[LineSpan]) -> tuple[np.ndarray, np.ndarray]:
    n = len(spans)
    stripped_lines = [s.text.strip() for s in spans]
    lengths = [len(s) for s in stripped_lines]
    layout = np.zeros((n, 18), dtype=np.float32)
    char_ids = np.zeros((n, 16), dtype=np.int64)

    for i, _ in enumerate(spans):
        stripped = stripped_lines[i]
        L = lengths[i]
        if L == 0:
            continue

        blank_before = 0
        j = i - 1
        while j >= 0 and lengths[j] == 0:
            blank_before += 1
            j -= 1

        blank_after = 0
        j = i + 1
        while j < n and lengths[j] == 0:
            blank_after += 1
            j += 1

        nb = [lengths[k] for k in range(max(0, i - 3), min(n, i + 4)) if k != i and lengths[k] > 0]
        avg_nb = (sum(nb) / len(nb)) if nb else float(L)
        len_ratio = min(L / max(avg_nb, 1.0), 3.0) / 3.0

        ends_punct = 1.0 if stripped[-1] in BODY_END_PUNCT else 0.0
        starts_quote = 1.0 if stripped[0] in "“\"「『'(" else 0.0
        is_decor = 1.0 if DECOR_RE.match(stripped) else 0.0
        is_nav = 1.0 if NAV_NOISE_RE.search(stripped) else 0.0
        all_caps = 1.0 if is_all_caps_title(stripped) else 0.0
        has_digits = 1.0 if any(c.isdigit() for c in stripped) else 0.0
        has_cn_cue = 1.0 if CN_CHAP_RE.match(stripped) else 0.0
        has_en_cue = 1.0 if EN_CHAP_RE.match(stripped) else 0.0
        is_short = 1.0 if L <= 30 else 0.0
        norm_len = min(L, 120) / 120.0
        rel_pos = i / max(n - 1, 1)

        if i == 0 or lengths[i - 1] == 0:
            prev_ends_clean = 1.0
        else:
            prev_s = stripped_lines[i - 1]
            prev_ends_clean = 1.0 if (prev_s[-1] in SENT_END_PUNCT or len(prev_s) <= 20) else 0.0

        has_inner_punct = 1.0 if any(c in INNER_PUNCT for c in stripped[:-1]) else 0.0
        is_meta_kv = 1.0 if META_KV_RE.match(stripped) else 0.0
        is_bracket_only = 1.0 if (stripped[0] in "（([" and stripped[-1] in "）)]") else 0.0

        layout[i] = [
            norm_len, is_short, min(blank_before, 3) / 3.0, min(blank_after, 3) / 3.0,
            len_ratio, ends_punct, starts_quote, is_decor, is_nav, all_caps,
            has_digits, has_cn_cue, has_en_cue, rel_pos,
            prev_ends_clean, has_inner_punct, is_meta_kv, is_bracket_only,
        ]
        char_ids[i] = hash_ngrams(stripped)
    return layout, char_ids


def predict_onnx_overlap(sess, text: str, window: int = 64, stride: int = 32, threshold: float = 0.80) -> tuple[list[LineSpan], list[int]]:
    spans = split_line_spans(text)
    n = len(spans)
    if n == 0:
        return spans, []
    layout, char_ids = extract_features_v3(spans)
    prob_sum = np.zeros(n, dtype=np.float32)
    prob_cnt = np.zeros(n, dtype=np.float32)

    starts = list(range(0, max(1, n - window + 1), stride))
    if not starts or starts[-1] + window < n:
        starts.append(max(0, n - window))

    for s in starts:
        e = min(s + window, n)
        pad = window - (e - s)
        l_in = np.pad(layout[s:e], ((0, pad), (0, 0)))[None, :, :]
        c_in = np.pad(char_ids[s:e], ((0, pad), (0, 0)))[None, :, :]
        logits = sess.run(None, {"layout": l_in, "char_ids": c_in})[0][0, : e - s]
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = exp[:, 1] / exp.sum(axis=-1)
        prob_sum[s:e] += probs
        prob_cnt[s:e] += 1.0

    avg_probs = prob_sum / np.maximum(prob_cnt, 1.0)
    raw_hits: list[tuple[int, float, str]] = []
    for idx, p in enumerate(avg_probs):
        txt = spans[idx].text.strip()
        if txt and len(txt) <= 45 and not DECOR_RE.match(txt) and not NAV_NOISE_RE.search(txt) and not META_KV_RE.match(txt) and p >= threshold:
            raw_hits.append((idx, float(p), line_style(txt)))

    if len(raw_hits) >= 5:
        hi = [st for _, p, st in raw_hits if p >= 0.85]
        if len(hi) >= 4:
            top_style, top_cnt = collections.Counter(hi).most_common(1)[0]
            if top_style in ("cn_numbered", "en_numbered") and top_cnt / len(hi) >= 0.65:
                return spans, [idx for idx, p, st in raw_hits if st == top_style or p >= 0.995]
    return spans, [idx for idx, _, _ in raw_hits]


def segment_to_record(rel_name: str, encoding: str, category: str | None, text: str, spans: list[LineSpan], heading_indices: list[int]) -> dict:
    filtered: list[int] = []
    for idx in heading_indices:
        if filtered and (spans[idx].start - spans[filtered[-1]].start) < 60:
            continue
        filtered.append(idx)

    articles: list[dict] = []
    if filtered and spans[filtered[0]].start > 0 and text[: spans[filtered[0]].start].strip():
        articles.append({
            "index": 0,
            "title": "Preamble",
            "startIndex": 0,
            "contentStart": 0,
            "endIndex": spans[filtered[0]].start,
            "charCount": spans[filtered[0]].start,
        })

    for k, line_idx in enumerate(filtered):
        sp = spans[line_idx]
        end_idx = spans[filtered[k + 1]].start if k + 1 < len(filtered) else len(text)
        articles.append({
            "index": len(articles),
            "title": sp.text.strip(),
            "startIndex": sp.start,
            "contentStart": sp.end,
            "endIndex": end_idx,
            "charCount": end_idx - sp.end,
        })

    rec: dict = {
        "file": rel_name,
        "encoding": encoding,
        "totalChars": len(text),
        "articleCount": len(articles),
        "articles": articles,
    }
    if category is not None:
        rec["category"] = category
    return rec


def cmd_train(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    from onnxruntime.quantization import QuantType, quantize_dynamic

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(42)
    torch.manual_seed(42)
    candidates = [p for p in data_dir.rglob("*.[tT][xX][tT]") if p.is_file() and 4_000 <= p.stat().st_size <= 400_000]
    random.shuffle(candidates)

    buckets: dict[str, list[tuple[str, str, set[int]]]] = {
        "tagged_stripped": [],
        "cn_numbered": [],
        "en_numbered": [],
        "en_allcaps": [],
    }
    for p in candidates:
        if all(len(v) >= args.max_per_style for v in buckets.values()):
            break
        text, _ = decode_auto(p.read_bytes())
        raw_lines = text.splitlines()
        if len(raw_lines) < 15 or len(raw_lines) > 4000:
            continue
        if len(buckets["tagged_stripped"]) < args.max_per_style:
            if sum(1 for l in raw_lines if TAG_RE.match(l.strip())) >= 4:
                cleaned, gold = [], set()
                for l in raw_lines:
                    s = l.strip()
                    if s == "<目录>":
                        continue
                    m = TAG_RE.match(s)
                    if m:
                        gold.add(len(cleaned))
                        cleaned.append(m.group(1).strip())
                    else:
                        cleaned.append(l)
                buckets["tagged_stripped"].append((p.name, "\n".join(cleaned) + "\n", gold))
                continue
        if len(buckets["cn_numbered"]) < args.max_per_style:
            hits = {i for i, l in enumerate(raw_lines) if 0 < len(l.strip()) <= 35 and CN_CHAP_RE.match(l.strip()) and not NAV_NOISE_RE.search(l)}
            if 4 <= len(hits) <= 150:
                buckets["cn_numbered"].append((p.name, "\n".join(raw_lines) + "\n", hits))
                continue
        if len(buckets["en_numbered"]) < args.max_per_style:
            hits = {i for i, l in enumerate(raw_lines) if 0 < len(l.strip()) <= 45 and EN_CHAP_RE.match(l.strip()) and not NAV_NOISE_RE.search(l)}
            if 4 <= len(hits) <= 120:
                buckets["en_numbered"].append((p.name, "\n".join(raw_lines) + "\n", hits))
                continue
        if len(buckets["en_allcaps"]) < args.max_per_style:
            hits = {
                i for i, l in enumerate(raw_lines)
                if is_all_caps_title(l.strip()) and not NAV_NOISE_RE.search(l)
                and (i == 0 or not raw_lines[i - 1].strip()) and (i + 1 == len(raw_lines) or not raw_lines[i + 1].strip())
            }
            if 1 <= len(hits) <= 30:
                buckets["en_allcaps"].append((p.name, "\n".join(raw_lines) + "\n", hits))

    books = [b for v in buckets.values() for b in v]
    random.shuffle(books)
    if not books:
        raise SystemExit("No eligible training books found.")

    class TinyTOCNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.char_emb = nn.Embedding(CHAR_BUCKETS, 32, padding_idx=0)
            self.in_proj = nn.Linear(18 + 32, 48)
            self.pos_emb = nn.Embedding(64, 48)
            enc = nn.TransformerEncoderLayer(d_model=48, nhead=4, dim_feedforward=96, dropout=0.1, batch_first=True)
            self.encoder = nn.TransformerEncoder(enc, num_layers=2)
            self.head = nn.Linear(48, 2)

        def forward(self, layout: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
            emb = self.char_emb(char_ids)
            mask = (char_ids != 0).unsqueeze(-1).float()
            pooled = (emb * mask).sum(dim=2) / mask.sum(dim=2).clamp(min=1.0)
            pos = torch.arange(layout.size(1), device=layout.device).unsqueeze(0)
            h = self.in_proj(torch.cat([layout, pooled], dim=-1)) + self.pos_emb(pos)
            return self.head(self.encoder(h))

    windows = []
    for _, text, gold in books:
        spans = split_line_spans(text)
        layout, cids = extract_features_v3(spans)
        labels = np.array([1 if i in gold else 0 for i in range(len(spans))], dtype=np.int64)
        for s in range(0, len(spans), 32):
            e = min(s + 64, len(spans))
            if e - s < 6:
                continue
            yw = labels[s:e]
            if yw.sum() > 0 or random.random() < 0.25:
                pad = 64 - (e - s)
                windows.append((np.pad(layout[s:e], ((0, pad), (0, 0))), np.pad(cids[s:e], ((0, pad), (0, 0))), np.pad(yw, (0, pad), constant_values=-100)))

    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    model = TinyTOCNet().to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 4.0], device=device), ignore_index=-100)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    print(f"Training on {len(books)} books ({len(windows)} windows) on {device}...")

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(windows)
        for i in range(0, len(windows), 32):
            b = windows[i : i + 32]
            opt.zero_grad()
            loss = criterion(
                model(
                    torch.tensor(np.stack([x[0] for x in b]), device=device),
                    torch.tensor(np.stack([x[1] for x in b]), device=device),
                ).reshape(-1, 2),
                torch.tensor(np.stack([x[2] for x in b]), device=device).reshape(-1),
            )
            loss.backward()
            opt.step()

    fp32 = out_dir / "toc_v3.fp32.onnx"
    int8 = out_dir / "toc_v3.int8.onnx"
    torch.onnx.export(
        model.to("cpu").eval(),
        (torch.zeros(1, 64, 18), torch.zeros(1, 64, 16, dtype=torch.long)),
        str(fp32),
        input_names=["layout", "char_ids"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    print(f"Saved quantized ONNX INT8 model: {int8} ({int8.stat().st_size / 1024:.1f} KB)")


def cmd_scan(args: argparse.Namespace) -> None:
    import onnxruntime as ort

    in_path = Path(args.input)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    toc_sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    cat_sess = ort.InferenceSession(str(args.cat_model), providers=["CPUExecutionProvider"]) if args.cat_model else None

    done: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)["file"])
                except Exception:
                    pass

    files = [in_path] if in_path.is_file() else sorted(p for p in in_path.rglob("*.[tT][xX][tT]") if p.is_file())
    if args.limit > 0:
        files = files[: args.limit]

    t0 = time.time()
    written = 0
    total_chars = 0
    with out_path.open("a", encoding="utf-8") as fh:
        for p in files:
            rel = p.name if in_path.is_file() else str(p.relative_to(in_path))
            if rel in done:
                continue
            text, enc = decode_auto(p.read_bytes())
            total_chars += len(text)
            spans, preds = predict_onnx_overlap(toc_sess, text, threshold=args.threshold)
            cat: str | None = None
            if cat_sess is not None:
                snippet = "\n".join(l.strip() for l in text.splitlines()[:40] if l.strip())[:600]
                c_idx = int(np.argmax(cat_sess.run(None, {"ids": np.array([hash_ngrams(snippet, CAT_BUCKETS, 128)], dtype=np.int64)})[0][0]))
                cat = DEFAULT_CATEGORIES[c_idx]
            rec = segment_to_record(rel, enc, cat, text, spans, preds)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

    dt = time.time() - t0
    print(f"Scanned {written} new files (skipped {len(done)} already done), {total_chars:,} chars in {dt:.2f}s -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline ONNX INT8 TXT heading-segmentation CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train and export toc_v3.int8.onnx on a TXT folder")
    p_train.add_argument("--data-dir", required=True)
    p_train.add_argument("--out-dir", required=True)
    p_train.add_argument("--max-per-style", type=int, default=65)
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.set_defaults(func=cmd_train)

    p_scan = sub.add_parser("scan", help="Resumable batch scan into JSONL index")
    p_scan.add_argument("--input", required=True)
    p_scan.add_argument("--model", required=True)
    p_scan.add_argument("--cat-model", default="")
    p_scan.add_argument("--out", required=True)
    p_scan.add_argument("--threshold", type=float, default=0.80)
    p_scan.add_argument("--limit", type=int, default=0)
    p_scan.set_defaults(func=cmd_scan)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
