"""Score saved effective edge decisions and report model-call diagnostics."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def score(folder, reference):
    labels = {r["edge_key"]: r for r in rows(reference)}
    claims = {r["raw_id"]: r for r in rows(folder / "claims.csv")}
    review = rows(folder / "human_review.csv")
    if labels.keys() != {r["edge_key"] for r in review}:
        raise ValueError("Reference IDs differ from the run's reviewed edges")
    output = {}
    for option in ("C+S", "quote_rule_only", "document", "quote"):
        target = "quote" if option in ("quote_rule_only", "quote") else "document"
        counts = Counter()
        for edge in review:
            sources = [claims[rid] for rid in json.loads(edge["source_raw_ids"])]
            if option == "C+S":
                predicted = "yes"
            elif option == "quote_rule_only":
                predicted = "yes" if any(r["quote_rule"] == "valid" for r in sources) else "no"
            else:
                values = {r[f"{option}_accept"] for r in sources}
                predicted = "yes" if "True" in values else "unresolved" if "" in values else "no"
            expected = labels[edge["edge_key"]][f"{target}_support"]
            counts[f"reference_{expected}_decision_{predicted}"] += 1
        output[option] = dict(counts)
    calls = [json.loads(line) for path in sorted(folder.glob("*_cache.jsonl"))
             for line in path.read_text(encoding="utf-8").splitlines()]
    attempts = [attempt for call in calls for attempt in call["attempts"]]
    contradictory_keys = {c["key"] for c in calls if any(
        "contradicts document" in a.get("error", "") for a in c["attempts"])}
    output["operations"] = {
        "request_records": len(calls), "attempts": len(attempts),
        "failed_records": sum(r["status"] == "error" for r in calls),
        "contradictory_sources": sum(r.get("contradiction") == "True" or
            r.get("cache_key") in contradictory_keys
            for r in claims.values()),
        "model_seconds": round(sum((a.get("response") or {}).get("latency", 0) for a in attempts), 3),
        "uncertain_document_sources": sum(r["document_support"] == "uncertain" for r in claims.values()),
        "uncertain_quote_sources": sum(r["quote_support"] == "uncertain" for r in claims.values()),
        "quote_rule_pass_sources": sum(r["quote_rule"] == "valid" for r in claims.values()),
        "document_yes_sources": sum(r["document_support"] == "yes" for r in claims.values()),
        "quote_yes_among_rule_pass_sources": sum(r["quote_rule"] == "valid" and
            r["quote_support"] == "yes" for r in claims.values()),
    }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("evidence/dev_provisional_reference.csv"))
    args = parser.parse_args()
    print(json.dumps(score(args.folder, args.reference), indent=2))
