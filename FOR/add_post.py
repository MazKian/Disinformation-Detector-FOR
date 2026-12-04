import argparse
import csv
import hashlib
import re
import shutil
from pathlib import Path

from PIL import Image

from pipeline import config

LABELS = {"g": "genuine", "m": "misleading", "u": "unlabeled"}
FOLDERS = ["misleading", "genuine", "unlabeled"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def known_hashes() -> dict:
    config.IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    return {sha256(p): p.name for p in config.IMAGE_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS}


def next_post_id() -> str:
    highest = 0
    if config.LABELS_CSV.is_file():
        with open(config.LABELS_CSV, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                m = re.fullmatch(r"post(\d+)", (row.get("post_id") or "").strip())
                if m:
                    highest = max(highest, int(m.group(1)))
    return f"post{highest + 1:03d}"


def append_row(post_id: str, image_file: str, caption: str, label: str) -> None:
    path = config.LABELS_CSV
    new_file = not path.is_file() or path.stat().st_size == 0
    needs_newline = False
    if not new_file:
        with open(path, "rb") as f:
            f.seek(-1, 2)
            needs_newline = f.read(1) not in (b"\n", b"\r")
    with open(path, "a", newline="", encoding="utf-8-sig" if new_file else "utf-8") as f:
        if needs_newline:
            f.write("\r\n")
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["post_id", "image_file", "caption", "label"])
        writer.writerow([post_id, image_file, caption, label])


def add_one(image: Path, caption: str, label: str, known: dict):
    if image.suffix.lower() not in config.IMAGE_EXTENSIONS:
        print(f"[SKIP] {image.name}: unsupported type (use {sorted(config.IMAGE_EXTENSIONS)})")
        return None
    try:
        with Image.open(image) as im:
            im.verify()
    except Exception as e:
        print(f"[SKIP] {image.name}: not a readable image ({type(e).__name__})")
        return None

    digest = sha256(image)
    if digest in known:
        print(f"[DUPLICATE] {image.name} is already in the dataset as {known[digest]}")
        return None

    post_id = next_post_id()
    dest = config.IMAGE_DIR / f"{post_id}{image.suffix.lower()}"
    shutil.copy2(image, dest)
    try:
        append_row(post_id, dest.name, caption.replace("\r\n", "\n").strip(), label)
    except PermissionError:
        dest.unlink(missing_ok=True)
        raise SystemExit("labels.csv is locked. Close it in Excel and try again.")
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    known[digest] = dest.name
    print(f"[ADDED] {post_id}  <-  {image.name}  ({label})")
    return post_id


# ---------- inbox import ----------
def _move(src: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    n = 1
    while dest.exists():
        dest = dest_dir / f"{src.stem}_{n}{src.suffix}"
        n += 1
    shutil.move(str(src), str(dest))


def import_inbox(known: dict) -> int:
    root = config.INBOX_DIR
    for name in FOLDERS:
        (root / name).mkdir(parents=True, exist_ok=True)
    folders = [(root / name, name) for name in FOLDERS] + [(root, "unlabeled")]

    added = 0
    for folder, label in folders:
        images = sorted(p for p in folder.iterdir()
                        if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS)
        for image in images:
            txt = image.with_suffix(".txt")
            if txt.is_file():
                caption = txt.read_text(encoding="utf-8-sig").strip()
            else:
                caption = ""
                print(f"[WARN] no caption file for {image.name}; adding with an empty caption")
            if add_one(image, caption, label, known):
                _move(image, root / "_imported")
                if txt.is_file():
                    _move(txt, root / "_imported")
                added += 1
    return added


# ---------- interactive mode ----------
def clean_path(text: str) -> Path:
    text = text.strip()
    if text.startswith("& "):
        text = text[2:].strip()
    return Path(text.strip("'\""))


def ask_caption() -> str:
    print("Paste the caption, then press Enter on an empty line (or just Enter for no caption):")
    lines = []
    while True:
        line = input()
        if line == "":
            break
        lines.append(line)
    return "\n".join(lines)


def ask_label() -> str:
    while True:
        ans = input("Label: (g)enuine, (m)isleading, (u)nlabeled: ").strip().lower()
        if ans in LABELS:
            return LABELS[ans]
        print("Please type g, m, or u.")


def interactive(known: dict) -> int:
    print("Add posts one at a time. Press Ctrl+C to stop.\n")
    added = 0
    while True:
        raw = input("Image path (drag the file here, or press Enter to finish): ")
        if not raw.strip():
            break
        image = clean_path(raw)
        if not image.is_file():
            print("  That file was not found. Try again.\n")
            continue
        caption = ask_caption()
        if add_one(image, caption, ask_label(), known):
            added += 1
        print()
    return added


def main():
    p = argparse.ArgumentParser(description="Add posts to the dataset.")
    p.add_argument("images", nargs="*", type=Path, help="image file(s) to add")
    p.add_argument("--caption", help="caption text (single image only)")
    p.add_argument("--caption-file", type=Path, help="UTF-8 text file holding the caption")
    p.add_argument("--label", choices=sorted(config.VALID_LABELS), default="unlabeled")
    p.add_argument("--inbox", action="store_true", help="import everything in the inbox folder")
    args = p.parse_args()

    known = known_hashes()
    try:
        if args.inbox:
            added = import_inbox(known)
        elif args.images:
            caption = args.caption or ""
            if args.caption_file:
                caption = args.caption_file.read_text(encoding="utf-8-sig").strip()
            if len(args.images) > 1 and caption:
                raise SystemExit("A caption can only go with one image. Add them separately or use --inbox.")
            added = sum(1 for img in args.images if add_one(img, caption, args.label, known))
        else:
            added = interactive(known)
    except KeyboardInterrupt:
        print("\nStopped.")
        added = 0

    print(f"\nAdded {added} post(s). Next: python run_pipeline.py")


if __name__ == "__main__":
    main()