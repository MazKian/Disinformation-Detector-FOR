import ollama
from pydantic import BaseModel

from pipeline import config


def chat_json(system: str, user: str, model_cls: type[BaseModel], max_attempts: int | None = None):
    """Text-only structured call. Returns (parsed_or_None, info)."""
    attempts = max_attempts or config.CAAFC["max_attempts"]
    schema = model_cls.model_json_schema()
    info = {"attempts": 0, "error": None, "raw_output": ""}

    for attempt in range(1, attempts + 1):
        info["attempts"] = attempt
        options = dict(config.OLLAMA_OPTIONS)
        options["seed"] = options["seed"] + (attempt - 1)  # temperature 0 would repeat a bad output

        resp = ollama.chat(
            model=config.MODEL_NAME,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            format=schema,
            options=options,
            keep_alive=config.VLM["keep_alive"],
        )
        raw = resp.message.content or ""
        info["raw_output"] = raw
        try:
            parsed = model_cls.model_validate_json(raw)
            info["error"] = None
            return parsed, info
        except ValueError as e:
            info["error"] = f"attempt {attempt}: {e}"

    return None, info