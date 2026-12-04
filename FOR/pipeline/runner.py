import hashlib
import importlib.metadata
import json
import os
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime

from pipeline import config
from pipeline.caafc import verify_post
from pipeline.data_loader import load_posts
from pipeline.guardrails import add_near_duplicate_flags, assess_post, finalize, mask_pii
from pipeline.ocr import draw_boxes, extract_text
from pipeline.preprocess import preprocess_for_ocr, read_image, save_image
from pipeline.report import build_final_record, write_results_csv, write_reviewer_report
from pipeline.retrieval import backend_name
from pipeline.vlm import analyze_post
from pipeline.zeroshot import classify_post

STAGE_DIRS = {"ocr": config.OCR_DIR, "vlm": config.VLM_DIR,
              "caafc": config.CAAFC_DIR, "zeroshot": config.ZEROSHOT_DIR}
MODE_STAGES = {"caafc": ["ocr", "vlm", "caafc"], "zeroshot": ["zeroshot"]}
PROMPTS = {
    "caafc": ["step3_system.txt", "step3_user.txt", "step4_plan_system.txt", "step4_plan_user.txt",
              "step4_judge_system.txt", "step4_judge_user.txt",
              "step6_explain_system.txt", "step6_explain_user.txt"],
    "zeroshot": ["zeroshot_system.txt", "zeroshot_user.txt"],
}


# ---------- small helpers ----------
def _path(stage, post_id):
    return STAGE_DIRS[stage] / f"{post_id}.json"


def _load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def is_done(stage, post_id):
    rec = _load(_path(stage, post_id))
    if rec is None:
        return False
    return bool(rec.get("analysis")) if stage == "vlm" else True


# ---------- per-post stages ----------
def stage_ocr(post):
    start = time.perf_counter()
    original = read_image(post.image_path)
    versions = preprocess_for_ocr(original)
    result = extract_text(post.post_id, versions, original.shape[1])
    rec = asdict(result)
    rec["seconds"] = round(time.perf_counter() - start, 2)
    _write(_path("ocr", post.post_id), rec)
    (config.OCR_DIR / f"{post.post_id}.txt").write_text(result.text, encoding="utf-8")
    save_image(config.OCR_DIR / f"{post.post_id}_boxes.png", draw_boxes(versions[result.version], result))


def stage_vlm(post):
    ocr = _load(_path("ocr", post.post_id))
    rec = analyze_post(post.image_path, post.caption, ocr["text"])
    rec.update(post_id=post.post_id, caption=post.caption, ocr_text=ocr["text"])
    _write(_path("vlm", post.post_id), rec)
    if rec["analysis"] is None:
        raise RuntimeError(f"no valid JSON after {rec['attempts']} attempts ({rec['error']})")


def stage_caafc(post):
    result = verify_post(_load(_path("vlm", post.post_id)))
    result.update(post_id=post.post_id, ground_truth=post.label)
    _write(_path("caafc", post.post_id), result)


def stage_zeroshot(post):
    rec = classify_post(post.image_path, post.caption)
    rec["post_id"] = post.post_id
    _write(_path("zeroshot", post.post_id), rec)


STAGE_FUNCS = {"ocr": stage_ocr, "vlm": stage_vlm, "caafc": stage_caafc, "zeroshot": stage_zeroshot}


# ---------- dataset-level stages (instant, no model calls except new explanations) ----------
def run_guard(posts):
    assessed, captions, truth, skipped = {}, {}, {}, []
    for post in posts:
        ocr, vlm, caafc = (_load(_path(s, post.post_id)) for s in ("ocr", "vlm", "caafc"))
        if not ocr or not vlm or not vlm.get("analysis") or not caafc:
            skipped.append(post.post_id)
            continue
        assessed[post.post_id] = assess_post(post.caption, ocr, vlm, caafc)
        captions[post.post_id], truth[post.post_id] = post.caption, post.label
    add_near_duplicate_flags(assessed, captions)

    guarded = {}
    for post_id, rec in assessed.items():
        g = finalize(rec)
        g.update(post_id=post_id, ground_truth=truth[post_id])
        _write(config.GUARDED_DIR / f"{post_id}.json", g)
        guarded[post_id] = g
    return guarded, skipped


def build_caafc_finals(posts, guarded, reuse):
    finals = []
    for post in posts:
        g = guarded.get(post.post_id)
        if g is None:
            continue
        path = config.FINAL_DIR / "caafc" / f"{post.post_id}.json"
        ghash = hashlib.sha1(json.dumps(g, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        old = _load(path)
        if reuse and old and old.get("_guard_hash") == ghash:
            finals.append(old)  # nothing changed, so keep the explanation that was already generated
            continue
        final = build_final_record(
            post, g,
            _load(_path("ocr", post.post_id)), _load(_path("vlm", post.post_id)),
            _load(_path("caafc", post.post_id)),
        )
        final["_guard_hash"] = ghash
        _write(path, final)
        finals.append(final)
    write_results_csv(finals, config.FINAL_DIR / "results_caafc.csv")
    write_reviewer_report(finals, config.FINAL_DIR / "reviewer_report.md")
    return finals


def build_zeroshot_finals(posts):
    finals = []
    for post in posts:
        rec = _load(_path("zeroshot", post.post_id))
        if not rec:
            continue
        seconds = rec.get("seconds")
        final = {
            "post_id": post.post_id, "config": "zeroshot", "ground_truth": post.label,
            "image_file": post.image_path.name,
            "verdict": rec["verdict"] or "invalid_output",
            "confidence": None, "explanation": rec["explanation"], "explanation_source": "llm",
            "claims": [], "sources": [], "risk_register": None, "gate": None,
            "abstain_reason": None, "flags": [],
            "caption": mask_pii(post.caption),
            "latency_seconds": {"vlm": seconds, "total": seconds},
        }
        _write(config.FINAL_DIR / "zeroshot" / f"{post.post_id}.json", final)
        finals.append(final)
    write_results_csv(finals, config.FINAL_DIR / "results_zeroshot.csv")
    return finals


# ---------- preflight and manifest ----------
def preflight(mode):
    problems = []
    try:
        import ollama
        names = [m.model for m in ollama.list().models]
        if config.MODEL_NAME not in names:
            problems.append(f"Ollama model not installed. Run: ollama pull {config.MODEL_NAME}")
    except Exception as e:
        problems.append(f"Ollama is not reachable (is the app running?): {e}")

    for name in PROMPTS[mode]:
        if not (config.PROMPT_DIR / name).is_file():
            problems.append(f"Missing prompt file: prompts\\{name}")

    if mode == "caafc":
        try:
            import pytesseract
            langs = pytesseract.get_languages()
            for lang in ("eng", "fil"):
                if lang not in langs:
                    problems.append(f"Tesseract is missing the '{lang}' language data")
        except Exception as e:
            problems.append(f"Tesseract is not reachable (check TESSERACT_CMD in config.py): {e}")
        for p in (config.WHITELIST_FILE, config.TAXONOMY_FILE, config.INJECTION_FILE):
            if not p.is_file():
                problems.append(f"Missing data file: {p.relative_to(config.ROOT)}")
        if config.CAAFC["search_backend"] == "tavily" and not os.environ.get("TAVILY_API_KEY"):
            problems.append("search_backend is 'tavily' but TAVILY_API_KEY is not set")
        print(f"Search backend: {backend_name()}")
    return problems


def write_manifest(mode, n_posts):
    def sha(path):
        return hashlib.sha1(path.read_bytes()).hexdigest()[:12] if path.is_file() else None

    versions = {}
    for pkg in ("ollama", "pytesseract", "opencv-python", "pillow", "pydantic", "requests", "ddgs"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None

    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": mode, "posts": n_posts, "python": sys.version.split()[0],
        "model": config.MODEL_NAME, "ollama_options": config.OLLAMA_OPTIONS,
        "vlm": config.VLM, "ocr": config.OCR, "preprocess": config.PREPROCESS,
        "caafc": {k: v for k, v in config.CAAFC.items() if k != "refresh_cache"},
        "guardrails": config.GUARDRAILS,
        "search_backend": backend_name() if mode == "caafc" else None,
        "prompt_hashes": {n: sha(config.PROMPT_DIR / n) for n in PROMPTS[mode]},
        "data_hashes": {p.name: sha(p) for p in
                        (config.WHITELIST_FILE, config.TAXONOMY_FILE, config.INJECTION_FILE, config.LABELS_CSV)},
        "packages": versions,
    }
    _write(config.FINAL_DIR / f"run_manifest_{mode}.json", manifest)


# ---------- the main entry point ----------
def run(mode="caafc", only=None, from_stage=None, force=False, skip_preflight=False, check_only=False):
    if not skip_preflight or check_only:
        problems = preflight(mode)
        if problems:
            print("\nPreflight failed:")
            for p in problems:
                print(f"  - {p}")
            raise SystemExit(1)
        print("Preflight OK.")
    if check_only:
        return []

    try:
        all_posts = load_posts()
    except FileNotFoundError:
        raise SystemExit("data\\labels.csv not found. Add posts with: python add_post.py")
    if not all_posts:
        raise SystemExit("labels.csv has no posts. Add some with: python add_post.py")

    posts = all_posts
    if only:
        posts = [p for p in all_posts if p.post_id in set(only)]
        missing = set(only) - {p.post_id for p in posts}
        if missing:
            raise SystemExit(f"Not found in labels.csv: {sorted(missing)}")
    allowed = MODE_STAGES[mode] + ["final"]
    if from_stage and from_stage not in allowed:
        raise SystemExit(f"--from {from_stage} does not apply to mode '{mode}'. Choose from: {allowed}")

    failures = []
    print(f"\nMode: {mode}. Processing {len(posts)} of {len(all_posts)} post(s).\n")
    for n, post in enumerate(posts, start=1):
        print(f"[{n}/{len(posts)}] {post.post_id}")
        rerun = force
        for stage in MODE_STAGES[mode]:
            if stage == from_stage:
                rerun = True
            if not rerun and is_done(stage, post.post_id):
                print(f"   {stage}: already done")
                continue
            start = time.perf_counter()
            try:
                STAGE_FUNCS[stage](post)
            except Exception as e:  # one failing post must not stop the batch
                failures.append((post.post_id, stage, f"{type(e).__name__}: {e}"))
                print(f"   {stage}: FAILED ({type(e).__name__}: {e})")
                break
            print(f"   {stage}: done ({time.perf_counter() - start:.1f}s)")
            rerun = True  # later stages depend on this output

    reuse = not (force or from_stage == "final")
    if mode == "caafc":
        guarded, skipped = run_guard(all_posts)
        finals = build_caafc_finals(all_posts, guarded, reuse)
        if skipped:
            print(f"\nNot finished yet (skipped in the report): {skipped}")
        report = config.FINAL_DIR / "reviewer_report.md"
    else:
        finals = build_zeroshot_finals(all_posts)
        report = config.FINAL_DIR / "results_zeroshot.csv"

    write_manifest(mode, len(all_posts))
    counts = Counter(f["verdict"] for f in finals)
    print(f"\nVerdicts so far: {dict(counts)}")
    print(f"Output: {report}")
    if failures:
        print("\nFailures:")
        for post_id, stage, msg in failures:
            print(f"  {post_id} at {stage}: {msg}")
    return failures