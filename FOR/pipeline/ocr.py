from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from pipeline import config

if config.TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD


@dataclass
class OcrWord:
    text: str
    conf: float
    left: int
    top: int
    width: int
    height: int


@dataclass
class OcrLine:
    text: str
    conf: float              # mean word confidence (0-100)
    bbox: list               # [left, top, right, bottom] in processed-image pixels
    low_confidence: bool
    words: list


@dataclass
class OcrResult:
    post_id: str
    version: str             # which preprocessed image won: "gray" or "binary"
    psm: int                 # which Tesseract page mode won
    text: str
    mean_conf: float
    word_count: int
    low_conf_lines: int
    dropped_words: int
    processed_size: list     # [width, height] the boxes are measured against
    scale_to_original: float # original_width / processed_width
    lines: list
    candidates: list         # summary of every version/psm tried


def _run_once(img: np.ndarray, psm: int):
    """Run Tesseract once. Returns (lines, dropped_word_count)."""
    cfg = f"--oem 3 --psm {psm}"
    d = pytesseract.image_to_data(img, lang=config.OCR_LANG, config=cfg, output_type=Output.DICT)

    grouped: dict[tuple, list[OcrWord]] = {}
    dropped = 0
    for i in range(len(d["text"])):
        text = (d["text"][i] or "").strip()
        conf = float(d["conf"][i])
        if not text or conf < 0:      # -1 means "not a word" (block/line markers)
            continue
        if conf < config.OCR["min_word_conf"]:
            dropped += 1
            continue
        key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        grouped.setdefault(key, []).append(
            OcrWord(text, round(conf, 1), d["left"][i], d["top"][i], d["width"][i], d["height"][i])
        )

    lines = []
    for words in grouped.values():          # dict keeps Tesseract's reading order
        conf = sum(w.conf for w in words) / len(words)
        left = min(w.left for w in words)
        top = min(w.top for w in words)
        right = max(w.left + w.width for w in words)
        bottom = max(w.top + w.height for w in words)
        lines.append(OcrLine(
            text=" ".join(w.text for w in words),
            conf=round(conf, 1),
            bbox=[left, top, right, bottom],
            low_confidence=conf < config.OCR_LOW_CONF_THRESHOLD,
            words=words,
        ))
    return lines, dropped


def _score(lines) -> int:
    """Number of characters recognized with good confidence. Rewards both volume and quality."""
    return sum(
        len(w.text)
        for line in lines for w in line.words
        if w.conf >= config.OCR_LOW_CONF_THRESHOLD
    )


def extract_text(post_id: str, versions: dict[str, np.ndarray], original_width: int) -> OcrResult:
    """Try every configured version x psm combination and keep the best."""
    best = None
    candidates = []

    for version in config.OCR["versions"]:
        img = versions[version]
        for psm in config.OCR["psm_modes"]:
            lines, dropped = _run_once(img, psm)
            score = _score(lines)
            words = [w for ln in lines for w in ln.words]
            mean_conf = round(sum(w.conf for w in words) / len(words), 1) if words else 0.0
            candidates.append({
                "version": version, "psm": psm, "score": score,
                "words": len(words), "mean_conf": mean_conf,
            })
            if best is None or score > best["score"]:
                best = {"version": version, "psm": psm, "score": score,
                        "lines": lines, "dropped": dropped, "mean_conf": mean_conf,
                        "words": len(words)}

    h, w = versions[best["version"]].shape[:2]
    return OcrResult(
        post_id=post_id,
        version=best["version"],
        psm=best["psm"],
        text="\n".join(ln.text for ln in best["lines"]),
        mean_conf=best["mean_conf"],
        word_count=best["words"],
        low_conf_lines=sum(ln.low_confidence for ln in best["lines"]),
        dropped_words=best["dropped"],
        processed_size=[w, h],
        scale_to_original=round(original_width / w, 4),
        lines=best["lines"],
        candidates=candidates,
    )


def draw_boxes(gray_img: np.ndarray, result: OcrResult) -> np.ndarray:
    """Green box = confident line, red box = low-confidence line."""
    vis = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
    for line in result.lines:
        l, t, r, b = line.bbox
        color = (0, 0, 255) if line.low_confidence else (0, 160, 0)
        cv2.rectangle(vis, (l, t), (r, b), color, 2)
    return vis