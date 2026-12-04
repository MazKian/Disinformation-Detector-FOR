import argparse
import csv
import json

from pipeline import config
from pipeline.data_loader import load_posts
from pipeline.guardrails import add_near_duplicate_flags, assess_post, finalize


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run a single post_id (skips the near-duplicate check)")
    args = parser.parse_args()

    posts = load_posts()
    if args.only:
        posts = [p for p in posts if p.post_id == args.only]
        if not posts:
            raise SystemExit(f"post_id '{args.only}' not found in labels.csv")

    # Pass 1: detect risk factors and ground the claims for every post
    assessed, captions, truth = {}, {}, {}
    for post in posts:
        ocr = load_json(config.OCR_DIR / f"{post.post_id}.json")
        vlm = load_json(config.VLM_DIR / f"{post.post_id}.json")
        caafc = load_json(config.CAAFC_DIR / f"{post.post_id}.json")
        if not ocr or not vlm or not vlm.get("analysis") or not caafc:
            print(f"[SKIP] {post.post_id}: missing Step 2, 3, or 4 output")
            continue
        assessed[post.post_id] = assess_post(post.caption, ocr, vlm, caafc)
        captions[post.post_id] = post.caption
        truth[post.post_id] = post.label

    # Dataset-level check, then Pass 2: gate and risk register
    add_near_duplicate_flags(assessed, captions)
    config.GUARDED_DIR.mkdir(parents=True, exist_ok=True)
    summary = []

    for post_id, rec in assessed.items():
        result = finalize(rec)
        result["post_id"], result["ground_truth"] = post_id, truth[post_id]
        with open(config.GUARDED_DIR / f"{post_id}.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        reg = result["risk_register"]
        print(f"[OK] {post_id}  verdict={result['verdict']}  "
              f"(before gate: {result['verdict_before_gate']})  "
              f"confidence={result['confidence']}  truth={truth[post_id]}")
        print(f"     risk factors: {reg['risk_factors'] or 'none'}  hazards: {reg['hazardous_situations'] or 'none'}  "
              f"harms exposed: {reg['harms_exposed'] or 'none'}")
        print(f"     flags: {[f['id'] for f in result['flags']] or 'none'}")
        if result["abstain_reason"]:
            print(f"     gate ({result['gate']}): {result['abstain_reason']}")

        summary.append({
            "post_id": post_id, "ground_truth": truth[post_id], "verdict": result["verdict"],
            "verdict_before_gate": result["verdict_before_gate"], "gate": result["gate"],
            "confidence": result["confidence"], "basis": result["basis"],
            "risk_factors": ";".join(reg["risk_factors"]),
            "hazards": ";".join(reg["hazardous_situations"]),
            "harms_exposed": ";".join(reg["harms_exposed"]),
            "harms_prevented": ";".join(reg["harms_prevented_by_gate"]),
            "flags": ";".join(f["id"] for f in result["flags"]),
        })

    if summary:
        with open(config.GUARDED_DIR / "guardrail_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)
    print(f"\nSaved to: {config.GUARDED_DIR}")


if __name__ == "__main__":
    main()