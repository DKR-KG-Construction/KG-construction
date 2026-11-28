"""Draw precision–retention plots from the accompanying comparison tables."""

import argparse
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

from review_evidence import read_csv


COLORS = {"raw": "#00616d", "C": "#8b315d", "C+S": "#965014",
          "C+S+P": "#174cb3", "P": "#436427", "judge": "#493487"}


def line(x1, y1, x2, y2, color, width=1, extra=""):
    return (f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" '
            f'stroke="{color}" stroke-width="{width}" {extra}/>')


def label(x, y, value, size=13, color="#253348", extra=""):
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" {extra}>{escape(value)}</text>'


def panel(rows, title, scope, foot, axis, height_rate, offsets):
    left, top, width, height = 85, 93, 685, 258
    bottom = top + height
    x = lambda rate: left + rate * width
    y = lambda rate: bottom - rate / height_rate * height
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="845" height="445" viewBox="0 0 845 445" '
        'role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(scope + " " + foot)}</desc>',
        '<rect width="845" height="445" fill="#fff"/>',
        '<g font-family="Segoe UI, system-ui, sans-serif">',
        label(35, 39, title, 24, "#18263b", 'font-weight="700"'),
        label(35, 67, scope, 14),
    ]
    for i in range(6):
        xt, yt = x(i / 5), y(i * height_rate / 5)
        svg.extend([
            line(xt, top, xt, bottom, "#dce4ed"),
            line(left, yt, left + width, yt, "#dce4ed"),
            label(xt, bottom + 21, f"{i * 20}%", 12, extra='text-anchor="middle"'),
            label(left - 12, yt + 4, f"{i * height_rate / 5:.0%}", 12, extra='text-anchor="end"'),
        ])
    svg.extend([line(left, top, left, bottom, "#617287"), line(left, bottom, left + width, bottom, "#617287"),
                label(left + width / 2, 398, axis, 14, extra='text-anchor="middle"'),
                label(23, 220, "Precision", 14, extra='text-anchor="middle" transform="rotate(-90 23 220)"'),
                label(35, 428, foot, 12)])
    points = sorted({(row["retention"], row["precision"]) for row in rows if row["nondominated"]})
    for (rx1, py1), (rx2, py2) in zip(points, points[1:]):
        svg.append(line(x(rx1), y(py1), x(rx2), y(py2), "#6e7c90", 1.5, 'stroke-dasharray="4 4"'))
    for row in rows:
        px, py = x(row["retention"]), y(row["precision"])
        key = row["config"]
        color = COLORS[key]
        for metric, axis_point in (("precision", y), ("retention", x)):
            if row.get(metric + "_lo", "") == "":
                continue
            lo, hi = (axis_point(float(row[metric + suffix])) for suffix in ("_lo", "_hi"))
            coords = ((px, lo, px, hi), (px - 4, lo, px + 4, lo), (px - 4, hi, px + 4, hi))
            if metric == "retention":
                coords = ((lo, py, hi, py), (lo, py - 4, lo, py + 4), (hi, py - 4, hi, py + 4))
            if lo != hi:
                svg.extend(line(*pair, color, 1, 'opacity=".6"') for pair in coords)
        fill = color if row["nondominated"] else "#fff"
        svg.append(f'<circle cx="{px:g}" cy="{py:g}" r="5" fill="{fill}" stroke="{color}" stroke-width="2"/>')
        dx, dy = row.get("offset", offsets[key])
        anchor = row.get("anchor", "start")
        svg.append(label(px + dx, py + dy, row.get("label", key), 13, color,
                         f'font-weight="600" text-anchor="{anchor}"' if anchor != "start" else 'font-weight="600"'))
    return "\n".join([*svg, "</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=Path("evidence/tables"))
    parser.add_argument("--out", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, title, scope, foot, axis, ylim, offsets in (
        ("automatic", "Frozen TEST · automatic gold matching",
         "Primary sample · 200 documents, seed 0 · shared cached extraction",
         "Filled = observed frontier · Bars = 95% document bootstrap · P = quote-existence rule",
         "Retained raw triple sources", .25,
         {"raw": (10, -8), "C": (10, 18), "P": (8, -9), "C+S": (10, 18), "C+S+P": (-73, -14)}),
        ("review_label", "Proposal TEST · saved review labels",
         "Five 200-document seeds · 100 items per stage · human-verified labels",
         "Filled = observed frontier · Bars = 95% Wilson intervals for precision · P = quote-existence rule",
         "Retained items from the 100-item raw sample", .50,
         {"raw": (8, 14), "C": (8, -9), "C+S": (11, 12), "C+S+P": (11, -10)}),
    ):
        rows = read_csv(args.tables / f"{name}_tradeoff.csv")
        for row in rows:
            row.update(precision=float(row["precision"]), retention=float(row["retention"]),
                       nondominated=row["nondominated"] == "True")
        (args.out / f"{name}_tradeoff.svg").write_text(
            panel(rows, title, scope, foot, axis, ylim, offsets), encoding="utf-8")

    dev = defaultdict(list)
    for row in read_csv(args.tables / "dev_judge_tradeoff.csv"):
        dev[float(row["retention"]), float(row["precision"])].append(row)
    rows = []
    for (retention, precision), group in sorted(dev.items()):
        names = {r["config"] for r in group}
        config, caption = (
            ("C+S", "C+S and initial/semantic document judge") if "C+S" in names else
            ("C+S+P", "C+S+P and initial/semantic quote judge") if "C+S+P" in names else
            ("judge", "Exact revision, both judges") if names == {"document judge", "quote judge"} else
            (group[0]["config"], group[0]["config"])
        )
        rows.append(dict(config=config, label=caption, retention=retention, precision=precision,
                         nondominated=any(r["nondominated"] == "True" for r in group)))
    (args.out / "dev_judge_tradeoff.svg").write_text(panel(
        rows, "Exploratory DEV · automatic gold matching",
        "Five documents · same cached extraction and recovery · three judge prompt revisions",
        "Filled = observed frontier · See the DEV table for leave-one-document-out ranges",
        "Retained raw triple sources", .20,
        {"judge": (5, -10), "C+S+P": (6, -28), "C+S": (10, -9),
         "P": (8, -8), "raw": (8, -7), "C": (8, 9)},
    ), encoding="utf-8")


if __name__ == "__main__":
    main()
