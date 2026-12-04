from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
LABELS_CSV = DATA_DIR / "labels.csv"
OUTPUT_DIR = ROOT / "outputs"
PROMPT_DIR = ROOT / "prompts"

# Ollama / VLM (identical for baseline and CAAFC runs)
MODEL_NAME = "qwen2.5vl:7b"
OLLAMA_OPTIONS = {
    "temperature": 0,
    "seed": 42,
    "num_ctx": 8192,     # raised from 4096: the image itself consumes a few thousand tokens
    "num_predict": 1024, # caps output length so a runaway generation can't hang the run
}

# OCR
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"  # set to None if it's on PATH
OCR_LANG = "eng+fil"
OCR_LOW_CONF_THRESHOLD = 60

# Step 1: data and preprocessing
PREPROCESSED_DIR = OUTPUT_DIR / "preprocessed"
VALID_LABELS = {"genuine", "misleading", "unlabeled"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

PREPROCESS = {
    "min_width": 1200,       # images narrower than this get upscaled to this width
    "denoise_strength": 10,  # higher = smoother, but can blur small text
    "block_size": 31,        # adaptive threshold window, must be odd
    "threshold_c": 15,       # constant subtracted from the local mean
    "auto_invert": True,     # flips light text on dark backgrounds to dark on light
}

# Step 2: OCR
OCR_DIR = OUTPUT_DIR / "ocr"
OCR = {
    "versions": ["gray", "binary"],  # which preprocessed images to try
    "psm_modes": [3, 6, 11],            # 6 = single text block, 11 = sparse text (good for memes)
    "min_word_conf": 30,             # words below this are dropped from the final text
}

# Step 3: VLM context analysis
VLM_DIR = OUTPUT_DIR / "vlm"
VLM = {
    "max_image_side": 1344,   # longest side sent to the VLM (pixels); larger images are shrunk in memory
    "max_attempts": 3,        # retries if the model returns invalid JSON
    "keep_alive": "10m",      # keep the model loaded between posts
    "system_prompt_file": "step3_system.txt",
    "user_prompt_file": "step3_user.txt",
}

# Step 4: CAAFC claim verification
CAAFC_DIR = OUTPUT_DIR / "caafc"
CACHE_DIR = OUTPUT_DIR / "cache"
WHITELIST_FILE = DATA_DIR / "whitelist.json"

CAAFC = {
    "search_backend": "auto",       # "auto" | "tavily" | "ddgs"
    "max_claims": 5,                # claims checked per post
    "max_statements": 4,            # atomic statements per claim
    "max_queries": 3,               # search queries per claim
    "results_per_query": 5,
    "ddgs_site_queries": 3,         # extra site-restricted searches (ddgs backend only)
    "max_pages_per_claim": 5,
    "passages_per_page": 2,
    "max_evidence": 8,              # passages shown to the judge per claim
    "max_passage_chars": 600,
    "min_passage_score": 0.2,       # share of claim words a passage must contain
    "request_timeout_s": 15,
    "request_delay_s": 1.0,         # pause between web requests
    "max_attempts": 3,              # retries for invalid JSON
    "refresh_cache": False,         # set by run_step4.py --refresh
    "user_agent": "Mozilla/5.0 (compatible; ThesisFactCheckResearch/1.0; academic use)",
    "plan_system_prompt_file": "step4_plan_system.txt",
    "plan_user_prompt_file": "step4_plan_user.txt",
    "judge_system_prompt_file": "step4_judge_system.txt",
    "judge_user_prompt_file": "step4_judge_user.txt",
}

# Step 5: Guardrails
GUARDED_DIR = OUTPUT_DIR / "guarded"
TAXONOMY_FILE = DATA_DIR / "risk_taxonomy.json"
INJECTION_FILE = DATA_DIR / "injection_patterns.json"

GUARDRAILS = {
    # grounding: share of the claim's words that must appear in the cited passages
    "min_overlap": {"supported": 0.4, "refuted": 0.25},
    # consistency: OCR vs the VLM's own reading of the image text
    "ocr_vlm_min_overlap": 0.4,
    # near-duplicate captions (word-set Jaccard) used for the conflict check
    "near_duplicate_min_overlap": 0.8,
    # heuristic confidence (0 to 1). A rule-based score, NOT a calibrated probability.
    "base_confidence": {"refuted": 0.85, "mismatch_only": 0.65, "all_supported": 0.80},
    "penalties": {
        "prompt_injection": 0.20,
        "evidence_injection": 0.20,
        "near_duplicate_conflict": 0.20,
        "hidden_characters": 0.15,
        "ocr_vlm_disagreement": 0.15,
        "ocr_low_confidence": 0.15,
        "relation_uncertain": 0.10,
        "snippet_only_evidence": 0.10,
        "retrieval_errors": 0.10,
        "grounding_downgrade": 0.10,
        "single_source_decision": 0.10,
        "stage_failure": 0.10,
        "vlm_retries": 0.05,
        "undated_evidence": 0.05,
    },
    # Stricter gate for "genuine": the paper's central misuse scenario is a "true"
    # result being reused as an endorsement of disinformation.
    "abstain_below": {"genuine": 0.60, "misleading": 0.50},
    # Harms a RELEASED verdict could expose, if a risk factor was detected.
    # This mapping is my operationalization of the paper's risk chain, not the paper's own.
    "harm_exposure": {
        "genuine": {"normal": ["Fr", "Mr", "Oc"], "adversarial": ["AFr", "AMr"]},
        "misleading": {"normal": ["Dm", "Oc"], "adversarial": ["ADm"]},
    },
    "notice": ("Automated screening result from a local AI pipeline. It can be wrong and is not "
               "an endorsement. Check the cited sources before sharing or acting on it."),
}

# Step 6: Finalization
FINAL_DIR = OUTPUT_DIR / "final"
ZEROSHOT_DIR = OUTPUT_DIR / "zeroshot"
INBOX_DIR = ROOT / "inbox"

REPORT = {
    "max_excerpt_chars": 300,
    "max_explanation_chars": 900,
    "max_attempts": 3,
    "system_prompt_file": "step6_explain_system.txt",
    "user_prompt_file": "step6_explain_user.txt",
}

ZEROSHOT = {
    "max_attempts": 3,
    "system_prompt_file": "zeroshot_system.txt",
    "user_prompt_file": "zeroshot_user.txt",
}