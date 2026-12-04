import io
import re
import time

import ollama
from PIL import Image, ImageOps

from pipeline import config
from pipeline.schemas import MISMATCH_RELATIONS, VlmAnalysis

MAX_CLAIMS = 5


def _read_prompt(name: str) -> str:
    return (config.PROMPT_DIR / name).read_text(encoding="utf-8")


def _neutralize(text: str) -> str:
    """Stop untrusted text from imitating the [[...]] section markers."""
    return text.replace("[[", "[ [").replace("]]", "] ]")


def build_user_prompt(caption: str, ocr_text: str) -> str:
    template = _read_prompt(config.VLM["user_prompt_file"])
    values = {
        "CAPTION": _neutralize(caption.strip()) or "(no caption)",
        "OCR_TEXT": _neutralize(ocr_text.strip()) or "(no text detected)",
    }
    # Single pass, so text inside a caption can never be re-expanded as a placeholder
    return re.sub(r"\{\{(CAPTION|OCR_TEXT)\}\}", lambda m: values[m.group(1)], template)


def prepare_image(path):
    """Load the ORIGINAL image (not the OCR-cleaned one), fix rotation, shrink only if very large."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        original_size = list(im.size)
        side = config.VLM["max_image_side"]
        if max(im.size) > side:
            im.thumbnail((side, side), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")  # lossless, so no new compression artifacts
        return buf.getvalue(), original_size, list(im.size)


def analyze_post(image_path, caption: str, ocr_text: str) -> dict:
    system_prompt = _read_prompt(config.VLM["system_prompt_file"])
    user_prompt = build_user_prompt(caption, ocr_text)
    image_bytes, original_size, sent_size = prepare_image(image_path)
    schema = VlmAnalysis.model_json_schema()

    record = {
        "model": config.MODEL_NAME,
        "original_size": original_size,
        "sent_size": sent_size,
        "analysis": None,
        "mismatch_flag": None,
        "attempts": 0,
        "error": None,
        "raw_output": "",
    }
    start = time.perf_counter()

    for attempt in range(1, config.VLM["max_attempts"] + 1):
        record["attempts"] = attempt
        options = dict(config.OLLAMA_OPTIONS)
        # temperature 0 would repeat the same bad output, so each retry shifts the seed
        options["seed"] = options["seed"] + (attempt - 1)

        resp = ollama.chat(
            model=config.MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt, "images": [image_bytes]},
            ],
            format=schema,
            options=options,
            keep_alive=config.VLM["keep_alive"],
        )
        raw = resp.message.content or ""
        record["raw_output"] = raw
        record["prompt_tokens"] = getattr(resp, "prompt_eval_count", None)
        record["output_tokens"] = getattr(resp, "eval_count", None)

        try:
            analysis = VlmAnalysis.model_validate_json(raw)
        except ValueError as e:  # pydantic's ValidationError is a ValueError
            record["error"] = f"attempt {attempt}: invalid JSON/schema: {e}"
            continue

        claims = [c.strip() for c in analysis.claims if c.strip()][:MAX_CLAIMS]
        data = analysis.model_dump()
        data["claims"] = claims
        record["analysis"] = data
        record["mismatch_flag"] = analysis.caption_image_relation in MISMATCH_RELATIONS
        record["error"] = None
        break

    record["seconds"] = round(time.perf_counter() - start, 2)
    return record