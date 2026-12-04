import csv
import json
import time
from dataclasses import asdict

from pipeline import config
from pipeline.data_loader import load_posts
from pipeline.ocr import draw_boxes, extract_text
from pipeline.preprocess import preprocess_for_ocr, read_image, save_image


def main():
    posts = load_posts()
    config.OCR_DIR.mkdir(parents=True, exist_ok=True)
    summary = []

    for post in posts:
        start = time.perf_counter()
        original = read_image(post.image_path)
        versions = preprocess_for_ocr(original)
        result = extract_text(post.post_id, versions, original.shape[1])
        seconds = round(time.perf_counter() - start, 2)

        # Full record (text, lines, words, boxes, confidences)
        with open(config.OCR_DIR / f"{post.post_id}.json", "w", encoding="utf-8") as f:
            json.dump(asdict(result), f, ensure_ascii=False, indent=2)

        # Plain text for quick reading
        (config.OCR_DIR / f"{post.post_id}.txt").write_text(result.text, encoding="utf-8")

        # Visual check of what was detected
        save_image(config.OCR_DIR / f"{post.post_id}_boxes.png",
                   draw_boxes(versions[result.version], result))

        print(f"[OK] {post.post_id}  best: {result.version}/psm{result.psm}  "
              f"words={result.word_count}  mean_conf={result.mean_conf}  "
              f"low_conf_lines={result.low_conf_lines}  ({seconds}s)")
        preview = result.text.replace("\n", " | ")
        print(f"     text: {preview[:100]}{'...' if len(preview) > 100 else ''}")

        summary.append({
            "post_id": post.post_id, "version": result.version, "psm": result.psm,
            "word_count": result.word_count, "mean_conf": result.mean_conf,
            "low_conf_lines": result.low_conf_lines,
            "dropped_words": result.dropped_words, "seconds": seconds,
        })

    with open(config.OCR_DIR / "ocr_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print(f"\nSaved to: {config.OCR_DIR}")


if __name__ == "__main__":
    main()