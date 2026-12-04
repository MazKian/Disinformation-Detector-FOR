import argparse
import sys

try:  # keeps Taglish and ñ printable in older Windows consoles
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from pipeline import runner


def main():
    p = argparse.ArgumentParser(description="Run the Taglish disinformation pipeline.")
    p.add_argument("--mode", choices=["caafc", "zeroshot"], default="caafc",
                   help="caafc = full pipeline, zeroshot = baseline (default: caafc)")
    p.add_argument("--only", nargs="+", metavar="POST_ID", help="process only these posts")
    p.add_argument("--from", dest="from_stage", choices=["ocr", "vlm", "caafc", "zeroshot", "final"],
                   help="redo this stage and every later one for the selected posts")
    p.add_argument("--force", action="store_true", help="redo every stage for the selected posts")
    p.add_argument("--check", action="store_true", help="run the preflight checks and exit")
    p.add_argument("--skip-preflight", action="store_true")
    args = p.parse_args()

    failures = runner.run(
        mode=args.mode, only=args.only, from_stage=args.from_stage,
        force=args.force, skip_preflight=args.skip_preflight, check_only=args.check,
    )
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()