import csv
import json
import os
import re
import time

from pipeline import config
from pipeline.guardrails import mask_pii
from pipeline.llm import chat_json
from pipeline.schemas import ExplanationOut

VERDICT_LINE = {
    "genuine": "Verdict: genuine.",
    "misleading": "Verdict: misleading.",
    "needs_human_review": "Verdict: needs human review.",
}


def _read(name: str) -> str:
    return (config.PROMPT_DIR / name).read_text(encoding="utf-8")


def _neutralize(text: str) -> str:
    return text.replace("[[", "[ [").replace("]]", "] ]")


def _digits(text: str) -> set[str]:
    return set(re.findall(r"\d+", text))


def _md(text: str) -> str:
    return " ".join((text or "").split()).replace("|", "/")


# ---------- sources and claims ----------
def build_sources(guarded: dict, caafc_rec: dict):
    """Merge each claim's cited evidence into one numbered source list (S1, S2, ...)."""
    sources, by_url, claims_out = [], {}, []
    for g_claim, c_claim in zip(guarded["claims"], caafc_rec["claims"]):
        evidence = {e["id"]: e for e in c_claim["evidence"]}
        sids = []
        for eid in g_claim["cited_evidence_ids"]:
            e = evidence.get(eid)
            if not e:
                continue
            if e["url"] not in by_url:
                by_url[e["url"]] = f"S{len(sources) + 1}"
                sources.append({
                    "id": by_url[e["url"]], "name": e["source_name"], "domain": e["domain"],
                    "url": e["url"], "date": e["date"],
                    "excerpt": e["passage"][: config.REPORT["max_excerpt_chars"]],
                })
            if by_url[e["url"]] not in sids:
                sids.append(by_url[e["url"]])
        claims_out.append({
            "claim": g_claim["claim"], "verdict": g_claim["final_verdict"],
            "sources": sids, "note": " ".join(g_claim["grounding_notes"]),
        })
    return sources, claims_out


# ---------- explanation ----------
def template_explanation(guarded: dict, claims_out: list, analysis: dict) -> str:
    verdict = guarded["verdict"]
    parts = []
    if verdict == "needs_human_review":
        parts.append(f"The system could not reach a verdict it can stand behind. {guarded['abstain_reason']}")
    elif verdict == "genuine":
        parts.append("Every checked claim matched trusted sources.")
    if analysis["caption_image_relation"] in ("contradictory", "unrelated"):
        parts.append(f"The image and caption do not match ({analysis['caption_image_relation']}): "
                     f"{analysis['relation_reason'].strip()}")
    for i, c in enumerate(claims_out, start=1):
        cite = " ".join(f"[{s}]" for s in c["sources"])
        if c["verdict"] == "supported":
            parts.append(f'Claim {i} ("{c["claim"]}") is supported by {cite}.')
        elif c["verdict"] == "refuted":
            parts.append(f'Claim {i} ("{c["claim"]}") is contradicted by {cite}.')
        else:
            parts.append(f'Claim {i} ("{c["claim"]}") could not be confirmed or contradicted '
                         f'using the whitelisted sources.')
    return " ".join(parts)


def _facts_text(guarded: dict, claims_out: list, sources: list, analysis: dict) -> str:
    lines = [
        f"Verdict: {guarded['verdict']}",
        f"Image and caption relation: {analysis['caption_image_relation']} "
        f"({_neutralize(analysis['relation_reason'].strip())})",
        "Claims checked:",
    ]
    for i, c in enumerate(claims_out, start=1):
        cite = " ".join(f"[{s}]" for s in c["sources"]) or "no sources"
        lines.append(f'{i}. "{_neutralize(c["claim"])}" -> {c["verdict"]} ({cite})')
    lines.append("Sources:")
    for s in sources:
        lines.append(f'[{s["id"]}] {s["name"]}, {s["date"] or "date unknown"}: {_neutralize(s["excerpt"])}')
    return "\n".join(lines)


def _validate(text: str, valid_ids: set, allowed_digits: set, needs_citation: bool):
    if not text or len(text) > config.REPORT["max_explanation_chars"]:
        return "empty or too long"
    cited = set(re.findall(r"\[(S\d+)\]", text))
    if not cited <= valid_ids:
        return f"cites unknown sources: {sorted(cited - valid_ids)}"
    if needs_citation and not cited:
        return "no citations"
    extra = _digits(re.sub(r"\[S\d+\]", "", text)) - allowed_digits
    if extra:
        return f"numbers not found in the facts: {sorted(extra)}"
    return None


def llm_explanation(guarded: dict, claims_out: list, sources: list, analysis: dict):
    """Returns (text, None) when the explanation passes every check, else (None, reason)."""
    facts = _facts_text(guarded, claims_out, sources, analysis)
    user = _read(config.REPORT["user_prompt_file"]).replace("{{FACTS}}", facts)
    out, _ = chat_json(_read(config.REPORT["system_prompt_file"]), user, ExplanationOut,
                       max_attempts=config.REPORT["max_attempts"])
    if out is None:
        return None, "the model returned no valid JSON"
    text = " ".join(out.explanation.split())
    problem = _validate(text, {s["id"] for s in sources}, _digits(facts), bool(sources))
    return (None, problem) if problem else (text, None)


# ---------- final record ----------
def build_final_record(post, guarded: dict, ocr_rec: dict, vlm_rec: dict, caafc_rec: dict) -> dict:
    analysis = vlm_rec["analysis"]
    sources, claims_out = build_sources(guarded, caafc_rec)
    verdict = guarded["verdict"]

    start = time.perf_counter()
    body, how, note = None, "template", None
    if verdict in ("genuine", "misleading"):
        body, note = llm_explanation(guarded, claims_out, sources, analysis)
        if body:
            how = "llm"
    if body is None:
        body = template_explanation(guarded, claims_out, analysis)
    explanation = f"{VERDICT_LINE[verdict]} {body}"

    latency = {
        "ocr": ocr_rec.get("seconds"), "vlm": vlm_rec.get("seconds"),
        "caafc": caafc_rec.get("seconds"),
        "explanation": round(time.perf_counter() - start, 2),
    }
    latency["total"] = round(sum(v for v in latency.values() if v), 2)

    return {
        "post_id": post.post_id, "config": "caafc", "ground_truth": post.label,
        "image_file": post.image_path.name,
        "verdict": verdict,
        "confidence": guarded["confidence"],
        "confidence_note": "Heuristic score from rule-based checks. Not a calibrated probability.",
        "explanation": explanation, "explanation_source": how, "explanation_note": note,
        "claims": claims_out, "sources": sources,
        "visual_context": {k: analysis[k] for k in
                           ("scene_description", "imitated_source", "caption_image_relation", "relation_reason")},
        "risk_register": guarded["risk_register"],
        "gate": guarded["gate"], "abstain_reason": guarded["abstain_reason"],
        "flags": [f["id"] for f in guarded["flags"]],
        "caption": mask_pii(post.caption), "ocr_text": mask_pii(ocr_rec["text"]),
        "latency_seconds": latency,
        "notice": config.GUARDRAILS["notice"],
    }


# ---------- tables and the reviewer report ----------
def write_results_csv(finals: list[dict], path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in finals:
        reg = f.get("risk_register") or {}
        rows.append({
            "post_id": f["post_id"], "config": f["config"], "ground_truth": f["ground_truth"],
            "verdict": f["verdict"], "confidence": f["confidence"], "gate": f.get("gate"),
            "explanation_source": f.get("explanation_source"),
            "risk_factors": ";".join(reg.get("risk_factors", [])),
            "hazards": ";".join(reg.get("hazardous_situations", [])),
            "harms_exposed": ";".join(reg.get("harms_exposed", [])),
            "flags": ";".join(f.get("flags", [])),
            "latency_total": (f.get("latency_seconds") or {}).get("total"),
        })
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["post_id"])
        writer.writeheader()
        writer.writerows(rows)


def _render_post(f: dict, base_dir) -> list[str]:
    img = os.path.relpath(config.IMAGE_DIR / f["image_file"], base_dir).replace("\\", "/")
    conf = "n/a" if f["confidence"] is None else f"{f['confidence']} (heuristic)"
    reg = f["risk_register"]
    lines = [
        f"## {f['post_id']}: {f['verdict'].replace('_', ' ')}", "",
        f"![{f['post_id']}]({img})", "",
        f"**Confidence:** {conf}  ", f"**Explanation:** {f['explanation']}", "",
        f"**Caption:** {_md(f['caption']) or '(none)'}", "",
        "| # | Claim | Result | Sources |", "|---|---|---|---|",
    ]
    for i, c in enumerate(f["claims"], start=1):
        lines.append(f"| {i} | {_md(c['claim'])} | {c['verdict'].replace('_', ' ')} | "
                     f"{' '.join(c['sources']) or '-'} |")
    if not f["claims"]:
        lines.append("| - | (no checkable claims) | - | - |")
    lines.append("")
    for s in f["sources"]:
        lines.append(f"- **[{s['id']}]** {s['name']} ({s['date'] or 'date unknown'}): {s['url']}")
        lines.append(f"  > {_md(s['excerpt'])}")
    if f["sources"]:
        lines.append("")
    lines.append(f"**Risks (Yajima et al. taxonomy):** risk factors {reg['risk_factors'] or 'none'}; "
                 f"hazards {reg['hazardous_situations'] or 'none'}; harms exposed {reg['harms_exposed'] or 'none'}  ")
    lines.append(f"**Flags:** {f['flags'] or 'none'}")
    if f["abstain_reason"]:
        lines.append(f"  \n**Why it needs review:** {f['abstain_reason']}")
    lines += ["", "---", ""]
    return lines


def write_reviewer_report(finals: list[dict], path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    order = {"needs_human_review": 0, "misleading": 1, "genuine": 2}
    counts = {v: sum(1 for f in finals if f["verdict"] == v) for v in order}
    lines = [
        "# Reviewer report", "", f"> {config.GUARDRAILS['notice']}", "",
        f"Posts: {len(finals)}. Needs human review: {counts['needs_human_review']}. "
        f"Misleading: {counts['misleading']}. Genuine: {counts['genuine']}.", "",
        "Posts that need human review are listed first.", "", "---", "",
    ]
    for f in sorted(finals, key=lambda f: (order.get(f["verdict"], 3), f["post_id"])):
        lines += _render_post(f, path.parent)
    path.write_text("\n".join(lines), encoding="utf-8")