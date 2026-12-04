import argparse
import csv
import json

from pipeline import config
from pipeline.data_loader import load_posts
from pipeline.vlm import analyze_post


def load_ocr_text(post_id: str) -> str:
    path = config.OCR_DIR / f"{post_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"No OCR file for {post_id}. Run run_step2.py first.")
    return json.loads(path.read_text(encoding="utf-8"))["text"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run a single post_id, e.g. --only post001")
    args = parser.parse_args()

    posts = load_posts()
    if args.only:
        posts = [p for p in posts if p.post_id == args.only]
        if not posts:
            raise SystemExit(f"post_id '{args.only}' not found in labels.csv")

    config.VLM_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    print("First run loads the model into memory and can take a minute or two.\n")

    for post in posts:
        try:
            ocr_text = load_ocr_text(post.post_id)
            rec = analyze_post(post.image_path, post.caption, ocr_text)
        except Exception as e:  # keep going so one bad post doesn't stop the batch
            print(f"[FAIL] {post.post_id}: {type(e).__name__}: {e}")
            summary.append({"post_id": post.post_id, "status": "error", "error": str(e)})
            continue

        rec["post_id"] = post.post_id
        rec["caption"] = post.caption
        rec["ocr_text"] = ocr_text
        with open(config.VLM_DIR / f"{post.post_id}.json", "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)

        a = rec["analysis"]
        if a is None:
            print(f"[FAIL] {post.post_id}: no valid JSON after {rec['attempts']} attempts")
            print(f"       {rec['error']}")
            summary.append({"post_id": post.post_id, "status": "invalid_json", "error": rec["error"]})
            continue

        print(f"[OK] {post.post_id}  relation={a['caption_image_relation']}  "
              f"mismatch={rec['mismatch_flag']}  source={a['imitated_source']}  "
              f"claims={len(a['claims'])}  attempts={rec['attempts']}  ({rec['seconds']}s)")
        if a["claims"]:
            print(f"     claim 1: {a['claims'][0]}")

        summary.append({
            "post_id": post.post_id, "status": "ok",
            "relation": a["caption_image_relation"], "mismatch_flag": rec["mismatch_flag"],
            "imitated_source": a["imitated_source"], "claim_count": len(a["claims"]),
            "attempts": rec["attempts"], "prompt_tokens": rec.get("prompt_tokens"),
            "output_tokens": rec.get("output_tokens"), "seconds": rec["seconds"], "error": "",
        })

    fields = sorted({k for row in summary for k in row}, key=lambda k: (k != "post_id", k))
    with open(config.VLM_DIR / "vlm_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)

    print(f"\nSaved to: {config.VLM_DIR}")


if __name__ == "__main__":
    main()