import sys

from pipeline import retrieval

query = " ".join(sys.argv[1:]) or "DepEd class suspension advisory"
print("backend:", retrieval.backend_name())
result = retrieval.search_whitelisted(query)
print("error:", result["error"])
for h in result["hits"]:
    print(f"- [{h['source_name']}] {h['title']}\n  {h['url']}")
if not result["hits"] and not result["error"]:
    print("No whitelisted results for this query.")