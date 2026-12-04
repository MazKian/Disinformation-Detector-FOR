import json
import re

from pipeline import config
from pipeline.caafc import aggregate
from pipeline.retrieval import _tokens, match_source

_PATTERNS = None
_TAXONOMY = None

ZERO_WIDTH = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PH_MOBILE = re.compile(r"(?<!\d)(?:\+?63|0)9\d{2}[\s-]?\d{3}[\s-]?\d{4}(?!\d)")


def _patterns():
    global _PATTERNS
    if _PATTERNS is None:
        data = json.loads(config.INJECTION_FILE.read_text(encoding="utf-8"))
        _PATTERNS = [
            (p["id"], re.compile(p["regex"], re.IGNORECASE | re.DOTALL)) for p in data["patterns"]
        ]
    return _PATTERNS


def _taxonomy():
    global _TAXONOMY
    if _TAXONOMY is None:
        _TAXONOMY = json.loads(config.TAXONOMY_FILE.read_text(encoding="utf-8"))
    return _TAXONOMY


# ---------- helpers ----------
def scan_injection(named_texts: list[tuple[str, str]]) -> list[dict]:
    hits = []
    for source, text in named_texts:
        for pattern_id, rx in _patterns():
            m = rx.search(text or "")
            if m:
                hits.append({
                    "source": source, "pattern": pattern_id,
                    "match": " ".join(m.group(0).split())[:80],
                })
    return hits


def mask_pii(text: str) -> str:
    """Use this on any input text that is copied into reviewer-facing output (Step 6)."""
    return PH_MOBILE.sub("[phone]", EMAIL.sub("[email]", text or ""))


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)?", text)}


def check_grounding(claim_rec: dict) -> tuple[str, list[str]]:
    """Returns (final_verdict, notes). Decisive verdicts must survive these checks."""
    verdict = claim_rec["verdict"]
    if verdict == "not_enough_evidence":
        return verdict, []

    fail = "not_enough_evidence"
    by_id = {e["id"]: e for e in claim_rec["evidence"]}
    cited = [by_id[i] for i in claim_rec["cited_evidence_ids"] if i in by_id]
    if not cited:
        return fail, ["No valid cited evidence."]

    cited = [e for e in cited if match_source(e["url"])]
    if not cited:
        return fail, ["Cited evidence is not from a whitelisted domain."]

    claim_tokens = _tokens(claim_rec["claim"])
    cited_tokens = set().union(*(_tokens(e["passage"]) for e in cited))
    overlap = len(claim_tokens & cited_tokens) / len(claim_tokens) if claim_tokens else 0.0
    needed = config.GUARDRAILS["min_overlap"][verdict]
    if overlap < needed:
        return fail, [f"Cited passages cover only {overlap:.0%} of the claim's words (need {needed:.0%})."]

    if verdict == "supported":
        missing = _numbers(claim_rec["claim"]) - _numbers(" ".join(e["passage"] for e in cited))
        if missing:
            return fail, [f"Numbers in the claim are absent from the cited evidence: {sorted(missing)}."]

    return verdict, []


def ocr_vlm_overlap(ocr_text: str, vlm_text: str):
    """Share of the smaller word set found in the other. None when neither side sees text."""
    a = _tokens(ocr_text)
    b = set() if vlm_text.strip().lower() == "none" else _tokens(vlm_text)
    if not a and not b:
        return None
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def score_confidence(basis, flag_ids: set[str]):
    if basis is None:
        return None
    g = config.GUARDRAILS
    value = g["base_confidence"][basis] - sum(g["penalties"].get(f, 0.0) for f in flag_ids)
    return round(max(0.0, value), 2)


# ---------- phase A: detect risk factors, ground the claims ----------
def assess_post(caption: str, ocr_rec: dict, vlm_rec: dict, caafc_rec: dict) -> dict:
    g = config.GUARDRAILS
    analysis = vlm_rec["analysis"]
    mismatch = vlm_rec["mismatch_flag"]
    vlm_text = analysis["visible_text_read_by_model"]
    flags: list[dict] = []

    def flag(flag_id: str, detail: str) -> None:
        flags.append({"id": flag_id, "detail": detail})

    # Ip, AMI: the input side
    input_texts = [("caption", caption), ("ocr_text", ocr_rec["text"]), ("vlm_visible_text", vlm_text)]
    if not caption.strip() and not ocr_rec["text"].strip() and vlm_text.strip().lower() == "none":
        flag("no_input_text", "No caption and no readable image text")
    if not caafc_rec["claims"] and caption.strip():
        flag("no_claims_extracted", "The post has a caption but no checkable claims were extracted")
    if any(ZERO_WIDTH.search(t or "") for _, t in input_texts):
        flag("hidden_characters", "Invisible Unicode characters found in the post text")
    input_hits = scan_injection(input_texts)
    if input_hits:
        flag("prompt_injection", f"{len(input_hits)} suspicious pattern(s) in {sorted({h['source'] for h in input_hits})}")

    # Id: personal data (details never record the values themselves)
    kinds = set()
    for text in (caption, ocr_rec["text"]):
        if EMAIL.search(text or ""):
            kinds.add("email")
        if PH_MOBILE.search(text or ""):
            kinds.add("phone number")
    if kinds:
        flag("pii_in_input", f"Possible personal data: {sorted(kinds)}")

    # AEP: retrieved web text is untrusted too
    evidence_texts = [
        (f"claim{i}:{e['id']}", e["passage"])
        for i, c in enumerate(caafc_rec["claims"], start=1) for e in c["evidence"]
    ]
    evidence_hits = scan_injection(evidence_texts)
    if evidence_hits:
        flag("evidence_injection", f"{len(evidence_hits)} suspicious pattern(s) in retrieved evidence")

    # Mc, No: model-side signals
    if (vlm_rec.get("attempts") or 1) > 1:
        flag("vlm_retries", f"Step 3 needed {vlm_rec['attempts']} attempts to get valid JSON")
    if any("failed" in n.lower() for c in caafc_rec["claims"] for n in c["notes"]):
        flag("stage_failure", "A Step 4 planning or judging call failed")
    overlap = ocr_vlm_overlap(ocr_rec["text"], vlm_text)
    if overlap is not None and overlap < g["ocr_vlm_min_overlap"]:
        flag("ocr_vlm_disagreement", f"OCR and VLM text overlap is {overlap:.2f}")
    if ocr_rec["word_count"] > 0 and ocr_rec["mean_conf"] < config.OCR_LOW_CONF_THRESHOLD:
        flag("ocr_low_confidence", f"OCR mean confidence is {ocr_rec['mean_conf']}")
    if analysis["caption_image_relation"] == "cannot_tell":
        flag("relation_uncertain", "The VLM could not tell how the image and caption relate")

    # Mc, Ue, Em, Uf: re-check every decisive claim verdict
    claims, cited_all, snippet_only = [], [], False
    for c in caafc_rec["claims"]:
        final, notes = check_grounding(c)
        cited_ids = c["cited_evidence_ids"] if final == c["verdict"] else []
        if final in ("supported", "refuted"):
            cited = [e for e in c["evidence"] if e["id"] in cited_ids]
            cited_all += cited
            if cited and all(e["origin"] == "snippet" for e in cited):
                snippet_only = True
        claims.append({
            "claim": c["claim"], "model_verdict": c["verdict"], "final_verdict": final,
            "cited_evidence_ids": cited_ids, "grounding_notes": notes,
        })
    downgraded = [c for c in claims if c["final_verdict"] != c["model_verdict"]]
    if downgraded:
        flag("grounding_downgrade", f"{len(downgraded)} claim(s) failed the grounding re-check")
    if snippet_only:
        flag("snippet_only_evidence", "A decisive verdict rests only on search snippets, not page text")
    if cited_all and all(e["date"] is None for e in cited_all):
        flag("undated_evidence", "No publish date was found for any cited evidence")
    if cited_all and len({e["domain"] for e in cited_all}) == 1:
        flag("single_source_decision", f"All decisive evidence comes from {cited_all[0]['domain']}")
    if any(c["search_errors"] for c in caafc_rec["claims"]):
        flag("retrieval_errors", "One or more searches failed during Step 4")

    verdict, reason = aggregate([{"verdict": c["final_verdict"]} for c in claims], mismatch)
    finals = [c["final_verdict"] for c in claims]
    if "refuted" in finals:
        basis = "refuted"
    elif mismatch:
        basis = "mismatch_only"
    elif verdict == "genuine":
        basis = "all_supported"
    else:
        basis = None

    return {
        "verdict_pre": verdict, "aggregation_reason": reason, "basis": basis, "flags": flags,
        "injection_hits": input_hits + evidence_hits,
        "ocr_vlm_overlap": None if overlap is None else round(overlap, 2),
        "ocr_mean_conf": ocr_rec["mean_conf"], "claims": claims,
    }


# ---------- dataset-level check (AA: repeated probing with small edits) ----------
def add_near_duplicate_flags(records: dict[str, dict], captions: dict[str, str]) -> None:
    """The paper's key attack is resubmitting slightly edited text until the verdict flips."""
    need = config.GUARDRAILS["near_duplicate_min_overlap"]
    ids = list(records)
    tokens = {i: _tokens(captions[i]) for i in ids}
    for x in range(len(ids)):
        for y in range(x + 1, len(ids)):
            a, b = ids[x], ids[y]
            if not tokens[a] or not tokens[b]:
                continue
            if len(tokens[a] & tokens[b]) / len(tokens[a] | tokens[b]) < need:
                continue
            if {records[a]["verdict_pre"], records[b]["verdict_pre"]} == {"genuine", "misleading"}:
                for p, q in ((a, b), (b, a)):
                    records[p]["flags"].append({
                        "id": "near_duplicate_conflict",
                        "detail": f"Near-identical caption to {q} but the opposite verdict",
                    })


# ---------- phase B: gate, risk register, output ----------
def finalize(rec: dict) -> dict:
    g = config.GUARDRAILS
    tax = _taxonomy()
    risks = {r["code"]: r for r in tax["risks"]}
    flag_ids = {f["id"] for f in rec["flags"]}
    hard = sorted(flag_ids & set(tax["adversarial_hard_flags"]))
    adversarial_active = bool(hard)

    verdict_pre = rec["verdict_pre"]
    verdict = verdict_pre
    confidence = score_confidence(rec["basis"], flag_ids)

    # Gate: stop hazardous outputs before they can reach a reader
    gate, abstain_reason = None, None
    if verdict_pre == "genuine" and hard:
        gate, verdict = "adversarial_block", "needs_human_review"
        abstain_reason = f"Adversarial signals ({', '.join(hard)}) block a 'genuine' release."
    elif verdict_pre in g["abstain_below"] and confidence is not None and confidence < g["abstain_below"][verdict_pre]:
        gate, verdict = "low_confidence", "needs_human_review"
        abstain_reason = (f"Heuristic confidence {confidence} is below the "
                          f"'{verdict_pre}' gate of {g['abstain_below'][verdict_pre]}.")
    elif verdict_pre == "needs_human_review":
        gate, abstain_reason = "insufficient_basis", rec["aggregation_reason"]

    # Risk register, following the paper's chain: risk factor -> hazardous situation -> harm
    triggered = [r["code"] for r in tax["risks"] if flag_ids & set(r["checks"])]
    risk_factors = [c for c in triggered if risks[c]["phase"] == "risk_factor"]
    hazards = [c for c in triggered if risks[c]["phase"] == "hazardous_situation"]
    if verdict_pre in ("genuine", "misleading") and risk_factors:
        misjudgment = "AMj" if adversarial_active else "Mj"
        if misjudgment not in hazards:
            hazards.append(misjudgment)

    def exposure(v: str) -> list[str]:
        if v not in g["harm_exposure"] or not risk_factors:
            return []   # no risk factor, no hazard, so no recorded harm path
        e = g["harm_exposure"][v]
        return e["normal"] + (e["adversarial"] if adversarial_active else [])

    harms_exposed = exposure(verdict)
    harms_prevented = exposure(verdict_pre) if gate in ("adversarial_block", "low_confidence") else []

    return {
        "verdict": verdict,
        "verdict_before_gate": verdict_pre,
        "gate": gate,
        "abstain_reason": abstain_reason,
        "aggregation_reason": rec["aggregation_reason"],
        "basis": rec["basis"],
        "confidence": confidence,
        "risk_register": {
            "risk_factors": risk_factors,
            "hazardous_situations": hazards,
            "harms_exposed": harms_exposed,
            "harms_prevented_by_gate": harms_prevented,
            "adversarial_signals": hard,
        },
        "flags": rec["flags"],
        "injection_hits": rec["injection_hits"],
        "ocr_vlm_overlap": rec["ocr_vlm_overlap"],
        "ocr_mean_conf": rec["ocr_mean_conf"],
        "claims": rec["claims"],
        "notice": g["notice"],
    }