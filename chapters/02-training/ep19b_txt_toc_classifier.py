"""ep19b — Real-world case study: training a tiny context-aware heading detector
to split messy, rule-less TXT files into structured JSON articles
(title, startIndex, contentStart, endIndex).

Run (built-in multi-style demo, CPU/MPS, finishes in a few seconds):
    python chapters/02-training/ep19b_txt_toc_classifier.py

Optional: run the trained tiny model on any local TXT file:
    python chapters/02-training/ep19b_txt_toc_classifier.py --file path/to/book.txt
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

BODY_END_PUNCT = set("。！？；，、”’\"'.,;:!?…—")
HEADING_CUE_RE = re.compile(
    r"^(第[零一二三四五六七八九十百千万两\d]+[章节回卷部集篇]|卷[零一二三四五六七八九十\d上下中]|序[一二三\d]*|跋|尾声|番外|chapter\s+\w+|part\s+\w+|prologue|epilogue|\d+(\.\d+)*\s+\S+)",
    re.IGNORECASE,
)


@dataclass
class LineSpan:
    line_no: int
    text: str
    start: int
    end: int  # exclusive, including line break


def read_text_auto(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "gb18030", "latin-1"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8"


def split_line_spans(text: str) -> list[LineSpan]:
    spans: list[LineSpan] = []
    pos = 0
    for idx, raw_line in enumerate(text.splitlines(keepends=True)):
        end = pos + len(raw_line)
        spans.append(LineSpan(idx, raw_line.rstrip("\r\n"), pos, end))
        pos = end
    return spans


def extract_line_features(spans: list[LineSpan]) -> torch.Tensor:
    """Zero-cost per-line numeric features (layout + punctuation + contrast).

    Notice why a multi-line Transformer needs these: in plain TXT there is no
    HTML <h1> tag, only relative length, blank-line isolation, punctuation,
    and contrast against neighboring lines.
    """
    n = len(spans)
    lengths = [len(s.text.strip()) for s in spans]
    feats: list[list[float]] = []

    for i, s in enumerate(spans):
        stripped = s.text.strip()
        L = len(stripped)
        if L == 0:
            feats.append([0.0] * 10)
            continue

        # Blank lines immediately before / after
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

        # Average non-empty neighbor length (within +/- 3 lines)
        nb = [lengths[k] for k in range(max(0, i - 3), min(n, i + 4)) if k != i and lengths[k] > 0]
        avg_nb = (sum(nb) / len(nb)) if nb else float(L)
        len_ratio = min(L / max(avg_nb, 1.0), 3.0) / 3.0

        ends_punct = 1.0 if stripped[-1] in BODY_END_PUNCT else 0.0
        starts_quote = 1.0 if stripped[0] in "“\"「『'" else 0.0
        has_cue = 1.0 if HEADING_CUE_RE.match(stripped) else 0.0
        ascii_letters = [c for c in stripped if c.isascii() and c.isalpha()]
        is_all_caps = 1.0 if (len(ascii_letters) >= 3 and all(c.isupper() for c in ascii_letters)) else 0.0
        indent = min(len(s.text) - len(s.text.lstrip(" \t\u3000")), 8) / 8.0
        is_short = 1.0 if L <= 24 else 0.0
        norm_len = min(L, 120) / 120.0

        feats.append([
            norm_len,
            is_short,
            min(blank_before, 3) / 3.0,
            min(blank_after, 3) / 3.0,
            len_ratio,
            ends_punct,
            starts_quote,
            has_cue,
            is_all_caps,
            indent,
        ])
    return torch.tensor(feats, dtype=torch.float32)


def build_synthetic_books() -> list[tuple[str, str, set[int]]]:
    """Synthetic multi-style books with ground-truth heading line indices.

    Includes rule-less modern Chinese headings, classical Chinese sections,
    English uppercase headings, AND hard negatives (short dialogue & poems).
    """
    books: list[tuple[str, list[tuple[str, int]]]] = [
        (
            "modern_unnumbered_cn",
            [
                ("雨夜", 1),
                ("", 0),
                ("九月的雨下得又急又密，街角的路灯把湿漉漉的石板路照成一片昏黄。他把旧信折好放进衣袋，转身走进了站台尽头的雾里。", 0),
                ("“真的不等等吗？”", 0),
                ("“不了。”", 0),
                ("列车缓缓启动，车窗外熟悉的小镇轮廓一点点退进夜色之中，直到再也看不见一点灯火。", 0),
                ("", 0),
                ("重逢", 1),
                ("", 0),
                ("三年后的秋天，码头上的汽笛声又一次在清晨响起。她站在检票口外，手里拎着一只褪色的帆布袋，目光在人群里仔细搜寻。", 0),
                ("风吹过水面，带来一阵凉意。", 0),
                ("床前明月光", 0),
                ("疑是地上霜", 0),
                ("举头望明月", 0),
                ("低头思故乡", 0),
                ("他默念完这四句诗，忽然笑了起来，快步穿过长廊，迎面走向那个熟悉的身影。", 0),
                ("", 0),
                ("冬日来信", 1),
                ("", 0),
                ("第一场雪落在窗台上的那天早上，门缝里塞进了一封没有贴邮票的牛皮纸信封。字迹略显潦草，却一眼就能认出是谁写的。", 0),
            ],
        ),
        (
            "classical_cn",
            [
                ("序一", 1),
                ("", 0),
                ("善医者，不视人之瘠肥，察其脉之病否而已矣。脉不病，虽瘠不害；脉病而肥者，危矣。故古之良工，必先审阴阳表里，而后施药石。", 0),
                ("余尝考针灸之科，居十三科之一，传世既久，其法多散佚，今辑录旧刻，以备后学参详。", 0),
                ("", 0),
                ("论养生", 1),
                ("", 0),
                ("凡养生之道，贵在顺四时而适寒暑，和喜怒而安居处。饮食有节，起居有常，不妄作劳，故能形与神俱，而尽终其天年。", 0),
                ("或问曰：何以调息？", 0),
                ("答曰：静坐澄心而已。", 0),
                ("", 0),
                ("卷二 备急方", 1),
                ("", 0),
                ("卒中风寒，四肢厥冷，急灸关元、气海各十余壮，候手足渐温，乃进温汤调理，切忌妄投寒凉之剂。", 0),
            ],
        ),
        (
            "english_unnumbered",
            [
                ("PROLOGUE", 1),
                ("", 0),
                ("It was on the first day of the New Year that the announcement was made, almost simultaneously from three observatories across the continent.", 0),
                ('"Are you sure?"', 0),
                ('"Completely."', 0),
                ("Few people without a training in science could realise the huge isolation of the solar system in the dark abyss of space.", 0),
                ("", 0),
                ("THE STAR", 1),
                ("", 0),
                ("On the third day of the new year the newspaper readers of two hemispheres were made aware for the first time of the real importance of the unusual apparition.", 0),
                ("A pale point of light hung low on the eastern horizon, growing brighter with every passing night.", 0),
                ("", 0),
                ("A NEW DAWN", 1),
                ("", 0),
                ("By the end of the month, crowds gathered on every rooftop to watch the sky turn copper before sunrise.", 0),
            ],
        ),
        (
            "heldout_unseen_mix",
            [
                ("出发前", 1),
                ("", 0),
                ("行李箱早早立在门厅里，清单上的每一项都被红笔划掉。窗外的天色刚刚泛白，整条街道还处在半睡半醒的安静之中。", 0),
                ("“带伞了吗？”", 0),
                ("“带了。”", 0),
                ("", 0),
                ("海边小镇", 1),
                ("", 0),
                ("长途汽车绕过最后一道山弯，深蓝色的海面突然铺满整面挡风玻璃。空气里混着淡淡的咸味和烤面包的香气。", 0),
                ("白日依山尽", 0),
                ("黄河入海流", 0),
                ("欲穷千里目", 0),
                ("更上一层楼", 0),
                ("小店墙上挂着一幅泛黄的书法，老板娘正端着两碗热腾腾的阳春面走过来。", 0),
                ("", 0),
                ("THE RETURN", 1),
                ("", 0),
                ("Weeks later, the train pulled back into the same quiet station where the journey had first begun.", 0),
                ('"Welcome home."', 0),
                ("Nobody hurried toward the exit; everyone lingered a moment on the platform.", 0),
            ],
        ),
    ]

    result: list[tuple[str, str, set[int]]] = []
    for name, rows in books:
        text = "\n".join(line for line, _ in rows) + "\n"
        labels = {i for i, (_, y) in enumerate(rows) if y == 1}
        result.append((name, text, labels))
    return result


class TinyContextHeadingNet(nn.Module):
    """Tiny multi-line Transformer encoder (~25K params, <100KB FP32).

    Each position in the sequence is one line. Self-attention lets every line
    inspect surrounding lines (e.g. spotting a 4-line poem vs an isolated
    short heading between two long paragraphs).
    """

    def __init__(self, in_dim: int = 10, d_model: int = 32, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        # Translation-invariant local positional context (sees i-1, i, i+1 without memorizing line indices)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=64,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, num_lines, in_dim) -> logits: (B, num_lines, 2)
        h = self.proj(x)
        h = h + self.local_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.encoder(h)
        return self.head(h)


def segment_to_json(
    book_name: str,
    encoding: str,
    text: str,
    spans: list[LineSpan],
    heading_indices: list[int],
) -> dict:
    """Turn predicted heading line indices into contiguous [startIndex, endIndex] articles."""
    articles: list[dict] = []
    valid = sorted(i for i in heading_indices if spans[i].text.strip())

    # Preserve any preamble before the first detected heading (0 bytes lost)
    if valid and spans[valid[0]].start > 0 and text[: spans[valid[0]].start].strip():
        articles.append({
            "index": 0,
            "title": "Preamble",
            "startIndex": 0,
            "contentStart": 0,
            "endIndex": spans[valid[0]].start,
            "charCount": spans[valid[0]].start,
        })

    for k, line_idx in enumerate(valid):
        sp = spans[line_idx]
        end_idx = spans[valid[k + 1]].start if k + 1 < len(valid) else len(text)
        articles.append({
            "index": len(articles),
            "title": sp.text.strip(),
            "startIndex": sp.start,
            "contentStart": sp.end,
            "endIndex": end_idx,
            "charCount": end_idx - sp.end,
        })

    return {
        "file": book_name,
        "encoding": encoding,
        "totalChars": len(text),
        "articleCount": len(articles),
        "articles": articles,
    }


def _line_style(s: str) -> str:
    if HEADING_CUE_RE.match(s):
        return "numbered"
    letters = [c for c in s if c.isascii() and c.isalpha()]
    if len(letters) >= 3 and all(c.isupper() for c in letters):
        return "all_caps"
    return "unnumbered"


def predict_book(
    model: nn.Module,
    text: str,
    window: int = 64,
    threshold: float = 0.5,
    book_smoothing: bool = True,
) -> tuple[list[LineSpan], list[int]]:
    spans = split_line_spans(text)
    feats = extract_line_features(spans)
    raw_hits: list[tuple[int, float, str]] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(spans), window):
            chunk = feats[start : start + window].unsqueeze(0)
            probs = torch.softmax(model(chunk), dim=-1)[0, :, 1]
            for offset, p in enumerate(probs.tolist()):
                idx = start + offset
                txt = spans[idx].text.strip()
                if txt and p >= threshold:
                    raw_hits.append((idx, p, _line_style(txt)))

    # Book-level style consistency smoothing: if >= 65% of high-confidence
    # headings follow a numbered pattern, raise the bar for off-style outliers
    # (such as an isolated letter sign-off inside a novel).
    if book_smoothing and len(raw_hits) >= 5:
        hi = [st for _, p, st in raw_hits if p >= 0.85]
        if len(hi) >= 4:
            top_style, top_cnt = collections.Counter(hi).most_common(1)[0]
            if top_style == "numbered" and top_cnt / len(hi) >= 0.65:
                return spans, [idx for idx, p, st in raw_hits if st == top_style or p >= 0.99]

    return spans, [idx for idx, _, _ in raw_hits]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default="", help="Optional local .txt file to segment")
    args = parser.parse_args()

    torch.manual_seed(42)
    books = build_synthetic_books()
    # Split BY BOOK (never mix lines from the same book across train and val!)
    train_books = books[:3]
    val_books = books[3:]

    model = TinyContextHeadingNet()
    num_params = sum(p.numel() for p in model.parameters())
    print(f"TinyContextHeadingNet params: {num_params:,} (~{num_params * 4 / 1024:.1f} KB FP32)")

    # Headings are rare (~10-15%), so weight class 1 higher to avoid all-zero collapse
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 4.0]))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

    train_samples = []
    for _, text, gold in train_books:
        spans = split_line_spans(text)
        x = extract_line_features(spans).unsqueeze(0)
        y = torch.tensor([1 if i in gold else 0 for i in range(len(spans))], dtype=torch.long)
        train_samples.append((x, y))

    for epoch in range(1, 81):
        model.train()
        total_loss = 0.0
        for x, y in train_samples:
            opt.zero_grad()
            logits = model(x).squeeze(0)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if epoch in (1, 20, 40, 80):
            print(f"epoch {epoch:2d} | train loss = {total_loss / len(train_samples):.4f}")

    # Evaluate on held-out unseen book
    val_name, val_text, val_gold = val_books[0]
    spans, preds = predict_book(model, val_text)
    pred_set = set(preds)
    tp = len(pred_set & val_gold)
    fp = len(pred_set - val_gold)
    fn = len(val_gold - pred_set)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    print(f"\nHeld-out unseen book ({val_name}):")
    print(f"  Gold headings: {sorted(val_gold)} | Predicted: {sorted(pred_set)}")
    print(f"  Precision = {prec:.2f}, Recall = {rec:.2f}, F1 = {f1:.2f}")

    result = segment_to_json(val_name, "utf-8", val_text, spans, preds)
    print("\nStructured JSON output:")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    # Optional: run directly on any user-provided TXT file
    if args.file:
        path = Path(args.file)
        text, enc = read_text_auto(path)
        f_spans, f_preds = predict_book(model, text)
        out = segment_to_json(path.name, enc, text, f_spans, f_preds)
        print(f"\nSegmented {path.name} ({enc}): {out['articleCount']} articles found (showing first 10):")
        print(json.dumps(out["articles"][:10], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
