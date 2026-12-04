import argparse
import csv
import json

from pipeline import config
from pipeline.caafc import verify_post
from pipeline.data_loader import load_posts
from pipeline.retrieval import backend_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run a single post_id, e.g. --only post001")
    parser.add_argument("--refresh", action="store_true", help="ignore cached searches and pages")
    args = parser.parse_args()
    config.CAAFC["refresh_cache"] = args.refresh

    posts = load_posts()
    if args.only:
        posts = [p for p in posts if p.post_id == args.only]
        if not posts:
            raise SystemExit(f"post_id '{args.only}' not found in labels.csv")

    config.CAAFC_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Search backend: {backend_name()}")
    print("This step is slow because it searches and reads web pages. Expect about a minute per claim.\n")
    summary = []

    for post in posts:
        path = config.VLM_DIR / f"{post.post_id}.json"
        if not path.is_file():
            print(f"[SKIP] {post.post_id}: no Step 3 file. Run run_step3.py first.")
            continue
        vlm = json.loads(path.read_text(encoding="utf-8"))
        if not vlm.get("analysis"):
            print(f"[SKIP] {post.post_id}: Step 3 produced no valid analysis.")
            continue

        print(f"{post.post_id}:")
        try:
            result = verify_post(vlm)
        except Exception as e:  # keep going so one failure doesn't stop the batch
            print(f"[FAIL] {post.post_id}: {type(e).__name__}: {e}")
            continue

        result["post_id"] = post.post_id
        result["ground_truth"] = post.label
        with open(config.CAAFC_DIR / f"{post.post_id}.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        counts = {"supported": 0, "refuted": 0, "not_enough_evidence": 0}
        evidence_total, search_errors = 0, 0
        for i, c in enumerate(result["claims"], start=1):
            counts[c["verdict"]] += 1
            evidence_total += len(c["evidence"])
            search_errors += len(c["search_errors"])
            print(f"     claim {i}: {c['verdict']}  evidence={len(c['evidence'])}  cited={c['cited_evidence_ids']}")

        print(f"[OK] {post.post_id}  preliminary={result['preliminary_verdict']}  "
              f"truth={post.label}  ({result['seconds']}s)")
        print(f"     {result['preliminary_reason']}\n")

        summary.append({
            "post_id": post.post_id, "ground_truth": post.label,
            "preliminary_verdict": result["preliminary_verdict"],
            "claims": len(result["claims"]), "supported": counts["supported"],
            "refuted": counts["refuted"], "not_enough_evidence": counts["not_enough_evidence"],
            "evidence_passages": evidence_total, "search_errors": search_errors,
            "seconds": result["seconds"],
        })

    if summary:
        with open(config.CAAFC_DIR / "caafc_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)
    print(f"Saved to: {config.CAAFC_DIR}")


if __name__ == "__main__":
    main()