import re
import time

from pipeline import config
from pipeline.llm import chat_json
from pipeline.retrieval import gather_evidence
from pipeline.schemas import ClaimPlan, ClaimVerdict

DATE_OK = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")


def _read(name: str) -> str:
    return (config.PROMPT_DIR / name).read_text(encoding="utf-8")


def _neutralize(text: str) -> str:
    return text.replace("[[", "[ [").replace("]]", "] ]")


def _fill(template: str, values: dict) -> str:
    # Single pass, so text inside a claim can never be re-expanded as a placeholder
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values.get(m.group(1), m.group(0)), template)


def _clean_plan(plan: ClaimPlan, claim: str):
    cfg = config.CAAFC
    statements = []
    for s in plan.statements[: cfg["max_statements"]]:
        text = s.text.strip()
        if text:
            when = s.when.strip()
            statements.append({"text": text, "when": when if DATE_OK.match(when) else "unknown"})
    if not statements:
        statements = [{"text": claim, "when": "unknown"}]
    # Chronological order, undated statements last (sort is stable)
    statements.sort(key=lambda s: (s["when"] == "unknown", s["when"]))

    queries, seen = [], set()
    for q in plan.queries:
        q = re.sub(r"site:\S+", " ", q.replace('"', " "))
        q = " ".join(q.split())[:200]
        if q and q.lower() not in seen:
            seen.add(q.lower())
            queries.append(q)
    return statements, queries[: cfg["max_queries"]] or [claim[:200]]


def verify_claim(claim: str, imitated_source: str) -> dict:
    cfg = config.CAAFC
    rec = {
        "claim": claim, "statements": [], "queries": [], "evidence": [], "search_errors": [],
        "verdict": "not_enough_evidence", "reasoning": "", "cited_evidence_ids": [], "notes": [],
    }

    # 1-2. Decompose, order, and generate queries
    plan, _ = chat_json(
        _read(cfg["plan_system_prompt_file"]),
        _fill(_read(cfg["plan_user_prompt_file"]), {
            "CLAIM": _neutralize(claim),
            "IMITATED_SOURCE": _neutralize(imitated_source or "none"),
        }),
        ClaimPlan,
    )
    if plan is None:
        rec["notes"].append("Planning failed; the claim text was used as the only statement and query.")
        statements, queries = [{"text": claim, "when": "unknown"}], [claim[:200]]
    else:
        statements, queries = _clean_plan(plan, claim)
    rec["statements"], rec["queries"] = statements, queries

    # 3-4. Retrieve from whitelisted sources and extract passages
    search_text = claim + " " + " ".join(s["text"] for s in statements)
    evidence, errors = gather_evidence(search_text, queries)
    rec["evidence"], rec["search_errors"] = evidence, errors
    if not evidence:
        rec["reasoning"] = "No relevant passages were retrieved from whitelisted sources."
        if errors:
            rec["notes"].append("Some searches failed, so this may be a retrieval problem, not a real absence of evidence.")
        return rec

    # 5. Cross-reference: the model may use only the retrieved passages
    evidence_text = "\n\n".join(
        f"[{e['id']}] Source: {e['source_name']} ({e['domain']}) | Date: {e['date'] or 'unknown'} "
        f"| Title: {_neutralize(e['title'])}\n{_neutralize(e['passage'])}"
        for e in evidence
    )
    statements_text = "\n".join(
        f"{i}. ({s['when']}) {_neutralize(s['text'])}" for i, s in enumerate(statements, start=1)
    )
    verdict, _ = chat_json(
        _read(cfg["judge_system_prompt_file"]),
        _fill(_read(cfg["judge_user_prompt_file"]), {
            "CLAIM": _neutralize(claim),
            "STATEMENTS": statements_text,
            "EVIDENCE": evidence_text,
        }),
        ClaimVerdict,
    )
    if verdict is None:
        rec["reasoning"] = "The model did not return valid JSON for the verdict."
        rec["notes"].append("Judging failed after retries.")
        return rec

    valid_ids = {e["id"] for e in evidence}
    cited = [i.strip() for i in verdict.cited_evidence_ids if i.strip() in valid_ids]
    rec["reasoning"] = verdict.evidence_reasoning.strip()
    if verdict.verdict != "not_enough_evidence" and not cited:
        # Minimal grounding check, needed so aggregation never relies on an uncited verdict
        rec["notes"].append(f"Model answered '{verdict.verdict}' without citing valid evidence; downgraded.")
    else:
        rec["verdict"] = verdict.verdict
        rec["cited_evidence_ids"] = cited
    return rec


def aggregate(claim_results: list[dict], mismatch_flag: bool):
    verdicts = [c["verdict"] for c in claim_results]
    if "refuted" in verdicts:
        return "misleading", "At least one claim was refuted by retrieved evidence."
    if mismatch_flag:
        return "misleading", "Image and caption were judged contradictory or unrelated in Step 3."
    if not verdicts:
        return "needs_human_review", "No checkable claims were extracted."
    if all(v == "supported" for v in verdicts):
        return "genuine", "All claims were supported by retrieved evidence."
    return "needs_human_review", "Some claims lacked enough evidence to decide."


def verify_post(vlm_record: dict) -> dict:
    start = time.perf_counter()
    analysis = vlm_record["analysis"]
    claims = analysis["claims"][: config.CAAFC["max_claims"]]

    results = []
    for i, claim in enumerate(claims, start=1):
        print(f"     checking claim {i}/{len(claims)}...", flush=True)
        results.append(verify_claim(claim, analysis["imitated_source"]))

    verdict, reason = aggregate(results, vlm_record["mismatch_flag"])
    return {
        "claims": results,
        "mismatch_flag": vlm_record["mismatch_flag"],
        "preliminary_verdict": verdict,
        "preliminary_reason": reason,
        "seconds": round(time.perf_counter() - start, 2),
    }