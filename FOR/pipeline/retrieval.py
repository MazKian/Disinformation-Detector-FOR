import hashlib
import json
import os
import re
import time
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from pipeline import config

GROUP_ORDER = ["factcheck", "news", "government"]
_SOURCES = None

STOPWORDS = {
    "the", "and", "for", "are", "was", "that", "this", "with", "from", "has", "have", "will",
    "not", "its", "their", "his", "her", "all", "any", "into", "about", "ang", "ng", "sa",
    "na", "at", "ay", "mga", "para", "ni", "si", "kay", "ito", "iyon", "po", "daw", "raw",
    "may", "ang", "nang", "kung", "pero", "dahil",
}


# ---------- whitelist ----------
def sources() -> list[dict]:
    global _SOURCES
    if _SOURCES is None:
        data = json.loads(config.WHITELIST_FILE.read_text(encoding="utf-8"))
        _SOURCES = data["sources"]
    return _SOURCES


def match_source(url: str):
    host = (urlparse(url).hostname or "").lower()
    for s in sources():
        d = s["domain"].lower()
        if host == d or host.endswith("." + d):
            return s
    return None


def backend_name() -> str:
    choice = config.CAAFC["search_backend"]
    if choice == "auto":
        return "tavily" if os.environ.get("TAVILY_API_KEY") else "ddgs"
    return choice


# ---------- cache ----------
def _cache_path(kind: str, key: str):
    d = config.CACHE_DIR / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / (hashlib.sha1(key.encode("utf-8")).hexdigest() + ".json")


def _cache_get(kind: str, key: str):
    p = _cache_path(kind, key)
    if p.is_file() and not config.CAAFC["refresh_cache"]:
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def _cache_put(kind: str, key: str, value) -> None:
    _cache_path(kind, key).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


# ---------- search ----------
def _search_tavily(query: str) -> list[dict]:
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        raise RuntimeError("TAVILY_API_KEY is not set")
    resp = requests.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "query": query,
            "include_domains": [s["domain"] for s in sources()],
            "max_results": config.CAAFC["results_per_query"],
            "search_depth": "basic",
        },
        timeout=config.CAAFC["request_timeout_s"],
    )
    resp.raise_for_status()
    return [
        {"url": r["url"], "title": r.get("title", ""), "snippet": r.get("content", "")}
        for r in resp.json().get("results", [])
    ]


def _search_ddgs(query: str) -> list[dict]:
    from ddgs import DDGS

    n = config.CAAFC["results_per_query"]
    client = DDGS()

    def run(q: str, limit: int) -> list[dict]:
        return [
            {"url": r.get("href", ""), "title": r.get("title", ""), "snippet": r.get("body", "")}
            for r in client.text(q, region="ph-en", max_results=limit)
        ]

    def good(items: list[dict]) -> int:
        return sum(1 for r in items if match_source(r["url"]))

    raw = run(query, n * 4)
    if good(raw) >= n:
        return raw

    # Not enough whitelisted hits: retry restricted to small groups of whitelisted domains
    chunks = []
    for group in GROUP_ORDER:
        domains = [s["domain"] for s in sources() if s.get("group", "news") == group]
        chunks += [domains[i:i + 5] for i in range(0, len(domains), 5)]
    for chunk in chunks[: config.CAAFC["ddgs_site_queries"]]:
        time.sleep(config.CAAFC["request_delay_s"])
        site_query = query + " (" + " OR ".join(f"site:{d}" for d in chunk) + ")"
        raw += run(site_query, n * 2)
        if good(raw) >= n:
            break
    return raw


def search_whitelisted(query: str) -> dict:
    """Returns {"query", "backend", "hits": [...], "error"}. Only whitelisted domains are kept."""
    backend = backend_name()
    cached = _cache_get("search", f"{backend}|{query}")
    if cached is not None:
        return cached

    result = {"query": query, "backend": backend, "hits": [], "error": None}
    try:
        raw = _search_tavily(query) if backend == "tavily" else _search_ddgs(query)
    except Exception as e:  # a failed search must not be mistaken for "no evidence"
        result["error"] = f"{type(e).__name__}: {e}"
        return result

    seen = set()
    for r in raw:
        src = match_source(r["url"])
        if not src or r["url"] in seen:
            continue
        seen.add(r["url"])
        result["hits"].append({
            "url": r["url"], "title": r["title"], "snippet": r["snippet"],
            "domain": src["domain"], "source_name": src["name"],
        })
    result["hits"] = result["hits"][: config.CAAFC["results_per_query"]]

    _cache_put("search", f"{backend}|{query}", result)
    time.sleep(config.CAAFC["request_delay_s"])
    return result


# ---------- page fetching ----------
def _find_date(soup: BeautifulSoup, html: str):
    iso = re.compile(r"\d{4}-\d{2}-\d{2}")
    for attrs in (
        {"property": "article:published_time"}, {"property": "og:article:published_time"},
        {"name": "pubdate"}, {"itemprop": "datePublished"}, {"name": "date"},
    ):
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            m = iso.search(tag["content"])
            if m:
                return m.group(0)
    tag = soup.find("time", attrs={"datetime": True})
    if tag:
        m = iso.search(tag["datetime"])
        if m:
            return m.group(0)
    m = re.search(r'"datePublished"\s*:\s*"(\d{4}-\d{2}-\d{2})', html)
    return m.group(1) if m else None


def fetch_page(url: str) -> dict:
    cached = _cache_get("pages", url)
    if cached is not None:
        return cached

    page = {"url": url, "ok": False, "date": None, "paragraphs": [], "error": None}
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": config.CAAFC["user_agent"], "Accept-Language": "en,fil;q=0.8"},
            timeout=config.CAAFC["request_timeout_s"],
        )
        resp.raise_for_status()
        if "html" not in resp.headers.get("Content-Type", "").lower():
            raise ValueError("not an HTML page")
        soup = BeautifulSoup(resp.text, "html.parser")
        page["date"] = _find_date(soup, resp.text)
        for tag in soup(["script", "style", "nav", "footer", "aside", "header", "form"]):
            tag.decompose()
        paragraphs = [" ".join(p.get_text(" ", strip=True).split()) for p in soup.find_all("p")]
        page["paragraphs"] = [p for p in paragraphs if len(p) >= 40]
        page["ok"] = bool(page["paragraphs"])
        if not page["ok"]:
            page["error"] = "no readable paragraphs (possible paywall or script-rendered page)"
    except Exception as e:
        page["error"] = f"{type(e).__name__}: {e}"

    if page["ok"]:  # never cache failures, since they are often temporary
        _cache_put("pages", url, page)
    time.sleep(config.CAAFC["request_delay_s"])
    return page


# ---------- passage extraction ----------
def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 2 and w not in STOPWORDS}


def pick_passages(paragraphs: list[str], claim_text: str, k: int) -> list[tuple]:
    """Rank paragraphs by the share of claim words they contain."""
    claim_tokens = _tokens(claim_text)
    if not claim_tokens:
        return []
    scored = []
    for p in paragraphs:
        tokens = _tokens(p)
        if tokens:
            scored.append((len(claim_tokens & tokens) / len(claim_tokens), p))
    scored.sort(key=lambda x: -x[0])
    limit = config.CAAFC["max_passage_chars"]
    return [
        (round(score, 2), text[:limit])
        for score, text in scored[:k]
        if score >= config.CAAFC["min_passage_score"]
    ]


def gather_evidence(claim_text: str, queries: list[str]):
    """Search, fetch, and extract. Returns (evidence list with ids, search error list)."""
    cfg = config.CAAFC
    errors, hits, seen = [], [], set()

    for q in queries:
        res = search_whitelisted(q)
        if res["error"]:
            errors.append(f"'{q}': {res['error']}")
        for h in res["hits"]:
            if h["url"] not in seen:
                seen.add(h["url"])
                hits.append(h)
    hits = hits[: cfg["max_pages_per_claim"]]

    candidates = []
    for h in hits:
        page = fetch_page(h["url"])
        found = []
        if page["ok"]:
            found = [(s, t, "page") for s, t in pick_passages(page["paragraphs"], claim_text, cfg["passages_per_page"])]
        if not found and h["snippet"]:  # paywalled or blocked page: fall back to the search snippet
            found = [(s, t, "snippet") for s, t in pick_passages([h["snippet"]], claim_text, 1)]
        for score, text, origin in found:
            candidates.append({
                "url": h["url"], "domain": h["domain"], "source_name": h["source_name"],
                "title": h["title"], "date": page["date"] if page["ok"] else None,
                "passage": text, "origin": origin, "score": score,
            })

    candidates.sort(key=lambda c: -c["score"])
    evidence = candidates[: cfg["max_evidence"]]
    for i, e in enumerate(evidence, start=1):
        e["id"] = f"E{i}"
    return evidence, errors