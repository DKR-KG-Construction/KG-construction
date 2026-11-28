"""Compare model-only DEV review runs against a source-checked reference CSV."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def score(folder, labels):
    rows = jsonl(folder / "review.jsonl")
    claims = {r["raw_id"]: r for r in rows}
    if len(claims) != len(rows) or claims.keys() != labels.keys():
        raise ValueError(f"Run {folder} must contain exactly the reference IDs with a single extraction")
    counts = Counter((labels[rid], row["status"]) for rid, row in claims.items())
    attempts = [a for cache in folder.glob("*_cache.jsonl") for record in jsonl(cache) for a in record["attempts"]]
    with (folder / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        metrics = {row["policy"]: row for row in csv.DictReader(stream)}
    return {"dispositions": {f"{label}:{status}": n for (label, status), n in sorted(counts.items())},
            "calls": len(attempts), "failed_attempts": sum("error" in a for a in attempts),
            "request_seconds": round(sum((a.get("response") or {}).get("latency", 0) for a in attempts), 3),
            "metrics": {policy: {field: metrics[policy][field] for field in (
                "edges", "tp_unique", "precision", "recall", "retention_raw", "correct_removed")}
                for policy in ("C+S", "C+S+type_review", "C+S+P", "C+S+P+evidence_review")},
            "cases": [{"raw_id": rid, "reference": labels[rid], "disposition": row["status"],
                       "citation": row.get("citation")} for rid, row in claims.items()]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    with args.reference.open(encoding="utf-8-sig", newline="") as stream:
        labels = {row["raw_id"]: row["label"] for row in csv.DictReader(stream)}
    if not labels or set(labels.values()) - {"yes", "no", "uncertain"}:
        raise ValueError("Reference labels must be yes, no or uncertain")
    comparison, shared = {}, None
    for folder in args.runs:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        model = manifest["settings"].pop("model")
        if shared is None:
            shared = manifest
        elif shared != manifest:
            raise ValueError("Inputs, code, prompts, or settings differ beyond the model")
        if model in comparison:
            raise ValueError(f"Repeated model: {model}")
        comparison[model] = score(folder, labels)
    print(json.dumps(comparison, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
