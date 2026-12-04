from pathlib import Path

import cv2
import numpy as np

from pipeline import config


def read_image(path: Path) -> np.ndarray:
    """Read an image as BGR. Uses imdecode so paths with unusual characters work on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img


def save_image(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError(f"Could not encode image for: {path}")
    buf.tofile(str(path))


def preprocess_for_ocr(img: np.ndarray, params: dict | None = None) -> dict[str, np.ndarray]:
    """
    Returns two OCR-ready versions of the image:
      "gray"   - grayscale + denoised (safer for colorful memes)
      "binary" - grayscale + denoised + adaptive threshold (better for clean screenshots)
    The input array is never modified.
    """
    p = {**config.PREPROCESS, **(params or {})}

    # 1. Upscale small images so text is large enough for Tesseract
    h, w = img.shape[:2]
    if w < p["min_width"]:
        scale = p["min_width"] / w
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # 2. Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. Flip dark backgrounds so text is dark on light
    if p["auto_invert"] and gray.mean() < 110:
        gray = cv2.bitwise_not(gray)

    # 4. Denoise
    gray = cv2.fastNlMeansDenoising(
        gray, None, h=p["denoise_strength"], templateWindowSize=7, searchWindowSize=21
    )

    # 5. Adaptive threshold
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        p["block_size"], p["threshold_c"],
    )

    return {"gray": gray, "binary": binary}