import csv
from dataclasses import dataclass
from pathlib import Path

from pipeline import config


@dataclass
class Post:
    post_id: str
    image_path: Path
    caption: str
    label: str


def load_posts(csv_path=config.LABELS_CSV, image_dir=config.IMAGE_DIR) -> list[Post]:
    posts: list[Post] = []
    problems: list[str] = []
    seen_ids: set[str] = set()
    required = {"post_id", "image_file", "caption", "label"}

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing_cols = required - set(reader.fieldnames or [])
        if missing_cols:
            raise ValueError(f"labels.csv is missing columns: {sorted(missing_cols)}")

        for line_no, row in enumerate(reader, start=2):  # line 1 is the header
            post_id = (row["post_id"] or "").strip()
            image_file = (row["image_file"] or "").strip()
            caption = (row["caption"] or "").strip()
            label = (row["label"] or "").strip().lower()

            if not post_id:
                problems.append(f"line {line_no}: empty post_id")
                continue
            if post_id in seen_ids:
                problems.append(f"line {line_no}: duplicate post_id '{post_id}'")
                continue
            seen_ids.add(post_id)

            image_path = Path(image_dir) / image_file
            if not image_path.is_file():
                problems.append(f"line {line_no} ({post_id}): image not found: {image_path}")
                continue
            if image_path.suffix.lower() not in config.IMAGE_EXTENSIONS:
                problems.append(f"line {line_no} ({post_id}): unsupported file type '{image_path.suffix}'")
                continue
            if label not in config.VALID_LABELS:
                problems.append(f"line {line_no} ({post_id}): label must be one of {sorted(config.VALID_LABELS)}, got '{label}'")
                continue

            posts.append(Post(post_id, image_path, caption, label))

    if problems:
        raise ValueError("Problems found in labels.csv:\n  " + "\n  ".join(problems))
    return posts