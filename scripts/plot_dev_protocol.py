"""Make a frontier table and figure from comparable DEV protocol runs."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

from plot_review_tradeoff import panel
from review_evidence import frontier, read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired", type=Path)
    parser.add_argument("separate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scope", required=True)
    args = parser.parse_args()
    configs = {"raw": "raw", "C": "C", "C+S": "C+S", "quote_rule_only": "C+S+P",
               "document": "document", "quote": "quote"}
    rows = []
    for label, folder in (("paired", args.paired), ("separate", args.separate)):
        for r in read_csv(folder / "automatic_summary.csv"):
            option = r["option"]
            if label == "paired" and option not in {"document", "quote"}:
                continue
            rows.append(dict(config=configs[option], protocol=label if option in {"document", "quote"} else "rule",
                edges=int(r["edges"]), correct_edges=int(r["correct_edges"]),
                precision=float(r["precision"]), retention=float(r["retention_raw"]),
                recall=float(r["recall"]), f1=float(r["f1"]), correct_removed=int(r["correct_removed"]),
                raw_correct=int(r["raw_correct"]), unresolved_edges=int(r["unresolved_edges"])))
    finite = [r for r in rows if math.isfinite(r["precision"]) and math.isfinite(r["retention"])]
    frontier(finite)
    for r in rows:
        r.setdefault("nondominated", False)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "frontier.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for r in finite:
        groups[r["retention"], r["precision"]].append(r)
    points = []
    abbreviations = {"document": "doc", "quote": "quote"}
    for (retention, precision), group in sorted(groups.items()):
        labels = [r["config"] if r["protocol"] == "rule" else
                  f"{r['protocol']} {abbreviations[r['config']]}" for r in group]
        nearby = sum(abs(r["retention"] - retention) < .14 and abs(r["precision"] - precision) < .012
                     for r in points)
        vertical = -10 - 17 * nearby
        points.append(dict(config="judge", label=" / ".join(labels), retention=retention,
                           precision=precision, nondominated=group[0]["nondominated"],
                           offset=(-9, vertical) if retention > .65 else (9, vertical),
                           anchor="end" if retention > .65 else "start"))
    ylim = min(1, max(.2, math.ceil(max((r["precision"] for r in finite), default=0) * 5) / 5))
    svg = panel(points, "DEV protocol comparison · automatic gold matching", args.scope,
                "Filled = observed frontier · Coincident policies share a point · No uncertainty estimate for this small run",
                "Retained raw triple sources", ylim, {"judge": (9, -10)})
    (args.out / "frontier.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
