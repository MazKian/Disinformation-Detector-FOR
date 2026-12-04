import time

import ollama

from pipeline import config
from pipeline.schemas import ZeroShotOutput
from pipeline.vlm import prepare_image  # same image preparation as the CAAFC pipeline


def classify_post(image_path, caption: str) -> dict:
    zs = config.ZEROSHOT
    system = (config.PROMPT_DIR / zs["system_prompt_file"]).read_text(encoding="utf-8")
    template = (config.PROMPT_DIR / zs["user_prompt_file"]).read_text(encoding="utf-8")
    user = template.replace("{{CAPTION}}", caption.strip() or "(no caption)")
    image_bytes, _, _ = prepare_image(image_path)
    schema = ZeroShotOutput.model_json_schema()

    rec = {"model": config.MODEL_NAME, "verdict": None, "explanation": "",
           "attempts": 0, "error": None, "raw_output": ""}
    start = time.perf_counter()

    for attempt in range(1, zs["max_attempts"] + 1):
        rec["attempts"] = attempt
        options = dict(config.OLLAMA_OPTIONS)
        options["seed"] = options["seed"] + (attempt - 1)
        resp = ollama.chat(
            model=config.MODEL_NAME,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user, "images": [image_bytes]},
            ],
            format=schema,
            options=options,
            keep_alive=config.VLM["keep_alive"],
        )
        raw = resp.message.content or ""
        rec["raw_output"] = raw
        try:
            out = ZeroShotOutput.model_validate_json(raw)
        except ValueError as e:
            rec["error"] = f"attempt {attempt}: {e}"
            continue
        rec["verdict"], rec["explanation"], rec["error"] = out.verdict, out.explanation.strip(), None
        break

    rec["seconds"] = round(time.perf_counter() - start, 2)
    return rec