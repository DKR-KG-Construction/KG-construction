"""Rebuild the review tables from frozen TEST artifacts without model calls."""

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from kgrepair.annotate import score_proposal_annotation
from kgrepair.config import load_config, rpath
from kgrepair.data import load_split, sentences
from kgrepair.evaluate import COUNT_KEYS, _write_csv, aggregate, sample_docs
from kgrepair.extract import _decode_array, _FENCE, load_raw, validate_test_raw
from kgrepair.freeze import assert_test_frozen
from kgrepair.pipeline import MAIN
from kgrepair.repair import find_quote, provenance_rule
from kgrepair.schema import load_schema
from kgrepair.stats import bootstrap_ci, wilson
from kgrepair.textutil import norm_alnum


CONFIGS = [*MAIN, "P"]
STATUS = ("valid", "recovered", "unrecoverable", "request_failure")
PRIMARY = "annotator1_final_review.csv"
SECONDARY = "annotator2_rewiev.csv"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def frontier(rows):
    for row in rows:
        p, r = row["precision"], row["retention"]
        row["nondominated"] = not any(
            other["precision"] >= p and other["retention"] >= r
            and (other["precision"] > p or other["retention"] > r)
            for other in rows
        )


def auto_table(per_doc, subsets, *, intervals):
    rows = []
    for subset, ids in subsets.items():
        for config in CONFIGS:
            counts = [per_doc[(doc_id, config)] for doc_id in ids]
            metrics = aggregate(counts)
            p, r = metrics["precision"], metrics["retention_raw"]
            row = {
                "subset": subset, "config": config, "documents": len(ids),
                "correct_edges": metrics["correct_edges"], "edges": metrics["edges"],
                "precision": p, "raw_sources_kept": metrics["kept_raw"],
                "raw_sources": metrics["raw_total"], "retention": r,
                "gold_matched_unique": metrics["tp_unique"], "gold": metrics["gold"],
                "recall": metrics["recall"], "raw_gold_matched_sources": metrics["raw_correct"],
                "gold_matched_sources_removed": metrics["correct_removed"],
            }
            if intervals:
                for label, num, denom in (
                    ("precision", "correct_edges", "edges"),
                    ("retention", "kept_raw", "raw_total"),
                ):
                    def ratio(sample):
                        n = sum(item[denom] for item in sample)
                        return sum(item[num] for item in sample) / n if n else None
                    row[label + "_lo"], row[label + "_hi"] = bootstrap_ci(counts, ratio)
            rows.append(row)
    if intervals:
        frontier(rows)
    return rows


def response_audit(record, cap, raw_edges):
    error = record["parse_error"]
    text = record.get("raw") or ""
    core = _FENCE.sub("", text.strip())
    parsed = record["parsed"]
    request_failed = str(record.get("error")).startswith("request_failed:")
    usage = (record.get("usage") or {}).get("completion_tokens")
    at_cap = usage is not None and usage >= cap
    recovered_prefix = error == "partial_json_recovered"
    inner_json = False
    if parsed and not recovered_prefix:
        try:
            json.loads(core)
        except json.JSONDecodeError:
            inner_json = True
    status = ("request_failure" if request_failed else
              "unrecoverable" if parsed is None else
              "recovered" if recovered_prefix or inner_json else "valid")

    entity_closed = triple_closed = None
    decoded_triples = prefix_drop = suffix_chars = None
    if recovered_prefix or status == "unrecoverable":
        entity = re.match(r'\s*\{\s*"entities"\s*:\s*\[', core)
        if entity:
            _, entity_closed, end = _decode_array(core, entity.end() - 1)
            triples = re.match(r'\s*,\s*"triples"\s*:\s*\[', core[end:]) if entity_closed else None
            if triples:
                complete, triple_closed, end = _decode_array(core, end + triples.end() - 1)
                decoded_triples = len(complete)
                suffix_chars = len(core[end:].strip())
                prefix_drop = sum(not isinstance(t, dict) or not {"head", "relation", "tail"} <= t.keys()
                                  for t in complete)
    triples = parsed["triples"] if parsed else []
    identical = {(t["head"], t["relation"], t["tail"], t["sent_id"], t["quote"]) for t in triples}
    return {
        "doc_id": record["doc_id"], "status": status, "parse_error": error,
        "request_failed": request_failed, "completion_tokens": usage, "at_output_cap": at_cap,
        "finish_reason": (record.get("usage") or {}).get("done_reason"),
        "fence_removed": core != text.strip(), "inner_json_recovered": inner_json,
        "prefix_recovered": recovered_prefix, "entity_array_closed": entity_closed,
        "triple_array_closed": triple_closed, "prefix_decoded_triple_items": decoded_triples,
        "prefix_triple_items_discarded": prefix_drop, "suffix_chars_after_decoded_prefix": suffix_chars,
        "parser_dropped_items": record["malformed"],
        "discarded_whole_response_chars": len(text) if parsed is None else 0,
        "entities_kept": len(parsed["entities"]) if parsed else 0, "triples_kept": len(triples),
        "duplicate_triple_sources": len(triples) - raw_edges,
        "identical_triple_and_citation_sources": len(triples) - len(identical),
        "empty_quote_sources": sum(not t["quote"].strip() for t in triples),
    }


def provenance(cfg, docs, raw, template, labels, overlap, key):
    normal = {}
    for doc_id, doc in enumerate(docs):
        sents = sentences(doc)
        normal[doc_id] = (list(map(norm_alnum, sents)), norm_alnum(" ".join(sents)))

    source_counts = Counter()
    for doc_id, record in raw.items():
        for t in (record["parsed"] or {}).get("triples", []):
            where, claimed = find_quote(t["quote"], *normal[doc_id], t["sent_id"])
            passed, reason, _ = provenance_rule(t, *normal[doc_id], cfg["p"])
            source_counts[(where is not None, claimed, where == -1, passed, reason or "pass")] += 1
    raw_rows = [
        dict(quote_exists=exists, claimed_sentence_matches=claimed, cross_sentence=cross,
             quote_rule_pass=passed, rule_decision=reason, sources=count)
        for (exists, claimed, cross, passed, reason), count in sorted(source_counts.items())
    ]

    by_id = {item["item_id"]: item for item in key["items"]}
    items = []
    for t in template:
        item_id = t["item_id"]
        where, _ = find_quote(t["quote"], *normal[int(t["doc_id"])], None)
        passed, reason, _ = provenance_rule({**t, "sent_id": None},
                                            *normal[int(t["doc_id"])], cfg["p"])
        items.append({
            "item_id": item_id, "doc_id": t["doc_id"], "stages": "|".join(by_id[item_id]["sampled_for_stages"]),
            "quote_exists": where is not None, "quote_rule_pass": passed,
            "quote_rule_decision": reason or "pass",
            "document_support_ai_assisted": labels[item_id]["label"],
            "document_support_second_review": overlap.get(item_id, {}).get("label", ""),
            "direct_quote_support_label": "",
        })
    rates = []
    for subset in ["all_items", *MAIN, "second_review_overlap"]:
        if subset == "all_items":
            selected = items
        elif subset == "second_review_overlap":
            selected = [i for i in items if i["item_id"] in overlap]
        else:
            selected = [i for i in items if subset in i["stages"].split("|")]
        label_key = ("document_support_second_review" if subset == "second_review_overlap"
                     else "document_support_ai_assisted")
        labels_in_subset = Counter(i[label_key] for i in selected)
        exists = sum(i["quote_exists"] for i in selected)
        correct_invalid = sum(i[label_key] == "correct" and not i["quote_rule_pass"] for i in selected)
        wrong_with_quote = sum(i[label_key] == "incorrect" and i["quote_exists"] for i in selected)
        n = len(selected)
        known = labels_in_subset["correct"] + labels_in_subset["incorrect"]
        rates.append({
            "scope": subset, "items": n, "quote_exists": exists, "quote_exists_rate": exists / n,
            "quote_rule_pass": sum(i["quote_rule_pass"] for i in selected),
            "document_support_label_set": label_key, "document_support_yes": labels_in_subset["correct"],
            "document_support_no": labels_in_subset["incorrect"],
            "document_support_uncertain": labels_in_subset["uncertain"],
            "document_support_rate_determinate": labels_in_subset["correct"] / known,
            "document_supported_quote_rule_failed": correct_invalid,
            "existing_quote_document_label_incorrect": wrong_with_quote,
            "direct_quote_support_scored": 0, "direct_quote_support_rate": "",
        })
    return raw_rows, items, rates


def verify_review_rows(template, reviews, expected):
    by_id = {row["item_id"]: row for row in reviews}
    if len(by_id) != len(reviews) or set(by_id) != expected:
        raise ValueError("Review IDs do not match the saved assignment")
    for item_id, review in by_id.items():
        if any(review.get(k) != v for k, v in template[item_id].items() if k not in {"label", "notes"}):
            raise ValueError(f"Evidence columns differ for {item_id}")
    return by_id


def score_quote_spot_check(items, review_path):
    """Join a new source audit to the saved TEST sample without changing its labels."""
    pool = {i["item_id"]: i for i in items if "C+S+P" in i["stages"].split("|")}
    sampled = set(random.Random(412).sample(sorted(pool), 20))
    review = read_csv(review_path)
    if len(review) != len(sampled) or {row["item_id"] for row in review} != sampled:
        raise ValueError("Quote audit rows do not match the fixed 20-item TEST subset")
    if any(row["quote_support"] not in {"yes", "no", "uncertain"} or not row["reason"].strip()
           for row in review):
        raise ValueError("Quote audit requires an explicit rating and source rationale on each row")
    judged = Counter(row["quote_support"] for row in review)
    document = Counter(pool[item_id]["document_support_ai_assisted"] for item_id in sampled)
    existing = sum(pool[item_id]["quote_exists"] for item_id in sampled)
    determinate = judged["yes"] + judged["no"]
    rate, lo, hi = wilson(judged["yes"], determinate)
    document_n = document["correct"] + document["incorrect"]
    return [{
        "scope": "proposal_test_cs_quote_only_spot_check", "sampling_seed": 412, "pool": len(pool),
        "items": len(sampled), "quote_exists": existing, "quote_exists_rate": existing / len(sampled),
        "quote_support_reviewer": "Codex source audit", "quote_support_yes": judged["yes"],
        "quote_support_no": judged["no"], "quote_support_uncertain": judged["uncertain"],
        "quote_support_determinate": determinate, "quote_support_rate": rate,
        "quote_support_wilson_lo": lo, "quote_support_wilson_hi": hi,
        "document_support_source": "saved human-verified proposal labels",
        "document_support_yes": document["correct"], "document_support_no": document["incorrect"],
        "document_support_uncertain": document["uncertain"], "document_support_determinate": document_n,
        "document_support_rate": document["correct"] / document_n,
    }]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="directory containing the two recovered review files")
    parser.add_argument("--out", type=Path, required=True, help="new output directory for derived review tables")
    args = parser.parse_args()
    cfg = load_config()
    assert_test_frozen(cfg)
    schema = load_schema(cfg)
    docs = load_split(rpath(cfg, cfg["paths"]["test"]))
    raw_path = rpath(cfg, cfg["paths"]["raw_dir"]) / "test.jsonl"
    raw = load_raw(raw_path)
    validate_test_raw(cfg, raw, schema, docs)
    with raw_path.open(encoding="utf-8") as stream:
        if sum(bool(line.strip()) for line in stream) != len(raw):
            raise ValueError("Raw cache has repeated records; audit attempt history explicitly")

    saved = rpath(cfg, cfg["paths"]["results_dir"]) / "test_verified"
    saved_rows = read_csv(saved / "per_doc.csv")
    per_doc = {(int(row["doc_id"]), row["config"]): {k: int(row[k]) for k in COUNT_KEYS}
               for row in saved_rows}
    quality = [response_audit(rec, cfg["extractor"]["max_tokens"], per_doc[(doc_id, "raw")]["edges"])
               for doc_id, rec in sorted(raw.items())]
    for q in quality:
        count = per_doc[q["doc_id"], "raw"]
        if (q["triples_kept"] != count["raw_total"]
                or q["prefix_recovered"] != bool(count["parse_recovered"])
                or (q["status"] in {"unrecoverable", "request_failure"}) != bool(count["parse_fail"])):
            raise ValueError(f"Saved TEST counts disagree with the parser for document {q['doc_id']}")
        q["gold_in_schema"] = count["gold"]
        q["gold_matched_unique_raw"] = count["tp_unique"]
    ev = cfg["eval"]
    ids = sample_docs(raw, ev["primary_n"], ev["primary_seed"])
    by_status = {status: [q["doc_id"] for q in quality if q["status"] == status] for status in STATUS}
    primary = auto_table(per_doc, {"frozen_test_primary": ids}, intervals=True)
    saved_metrics = read_csv(saved / "auto_metrics.csv")
    saved_primary = {row["config"]: row for row in saved_metrics
                     if int(row["seed"]) == ev["primary_seed"] and int(row["n_docs"]) == ev["primary_n"]}
    for row in primary:
        archived = saved_primary[row["config"]]
        if any(row[k] != float(archived[source]) for k, source in (
            ("precision", "precision"), ("retention", "retention_raw"),
            ("edges", "edges"), ("raw_sources", "raw_total"),
        )):
            raise ValueError(f"Archived TEST aggregate differs for {row['config']}")
    sensitivity = auto_table(per_doc, {
        "all_primary_docs": ids,
        "primary_valid_only": [i for i in ids if i in by_status["valid"]],
        "primary_recovered_only": [i for i in ids if i in by_status["recovered"]],
        "primary_exclude_recovered": [i for i in ids if i not in by_status["recovered"]],
        "all_cached_test_docs": list(raw),
        **{"full_cache_" + status: doc_ids for status, doc_ids in by_status.items()},
    }, intervals=False)

    sample = rpath(cfg, cfg["paths"]["annotation_dir"]) / "proposal_test"
    key = json.loads((sample / "key.json").read_text(encoding="utf-8"))
    if key["judge_enabled"] or key["seeds"] != ev["seeds"] or key["primary_n"] != ev["primary_n"]:
        raise ValueError("The saved sample key does not describe the frozen quote-only experiment")
    for stage in MAIN:
        archived_edges = sum(int(row["edges"]) for row in saved_metrics
                             if row["config"] == stage and int(row["n_docs"]) == ev["primary_n"])
        if archived_edges != key["automatic_edge_counts_across_seed_runs"][stage]:
            raise ValueError(f"Archived TEST edge count differs from sample key for {stage}")
    template = read_csv(sample / "annotator1.csv")
    labels = verify_review_rows({t["item_id"]: t for t in template}, read_csv(args.inputs / PRIMARY),
                                {i["item_id"] for i in key["items"]})
    overlap = verify_review_rows(labels, read_csv(args.inputs / SECONDARY), set(key["overlap_item_ids"]))
    source_quotes, item_quotes, quote_rates = provenance(cfg, docs, raw, template, labels, overlap, key)
    quote_spot_check = score_quote_spot_check(item_quotes, Path("evidence/quote_support_review.csv"))
    status_by_doc = {q["doc_id"]: q["status"] for q in quality}
    quote_by_id = {row["item_id"]: row for row in item_quotes}
    review_sensitivity = []
    for subset in ("all", "valid", "recovered", "exclude_recovered"):
        selected = [i for i in key["items"] if subset == "all"
                    or status_by_doc[int(quote_by_id[i["item_id"]]["doc_id"])] == subset
                    or (subset == "exclude_recovered" and
                        status_by_doc[int(quote_by_id[i["item_id"]]["doc_id"])] != "recovered")]
        raw_sample = [i for i in selected if "raw" in i["sampled_for_stages"]]
        for stage in MAIN:
            stage_samples = [labels[i["item_id"]]["label"] for i in selected if stage in i["sampled_for_stages"]]
            n_correct = stage_samples.count("correct")
            determinate = len(stage_samples) - stage_samples.count("uncertain")
            kept = sum(i["kept_by_stage"][stage] for i in raw_sample)
            review_sensitivity.append(dict(
                subset=subset, config=stage, stage_items=len(stage_samples), correct=n_correct,
                determinate=determinate, precision=wilson(n_correct, determinate)[0],
                kept_raw_sample=kept, raw_sample=len(raw_sample), retention=wilson(kept, len(raw_sample))[0],
            ))

    counts = []
    for status, doc_ids in by_status.items():
        for cap in (False, True):
            group = [q for q in quality if q["status"] == status and q["at_output_cap"] == cap]
            counts.append({
                "status": status, "at_output_cap": cap, "documents": len(group), "cache_documents": len(raw),
                **{k: sum(q[k] or 0 for q in group) for k in (
                    "entities_kept", "triples_kept", "duplicate_triple_sources",
                    "identical_triple_and_citation_sources", "empty_quote_sources", "parser_dropped_items",
                    "prefix_triple_items_discarded", "suffix_chars_after_decoded_prefix",
                    "discarded_whole_response_chars", "gold_in_schema", "gold_matched_unique_raw",
                )},
            })

    args.out.mkdir(parents=True, exist_ok=True)
    manual = score_proposal_annotation(
        {**cfg, "paths": {**cfg["paths"], "results_dir": str(args.out.resolve())}},
        sample, args.inputs / PRIMARY, args.inputs / SECONDARY,
    )
    original = args.inputs / "original_proposal_manual_summary.csv"
    if original.is_file() and read_csv(original) != read_csv(args.out / "proposal_manual_summary.csv"):
        raise ValueError("Recomputed proposal scores differ from the original archived summary")
    _write_csv(args.out / "proposal_manual_summary.csv", [
        {**row, "primary_label_provenance": "AI-assisted review",
         "second_label_provenance": "saved overlap review, reviewer identity undocumented",
         "human_verification": "confirmed by project owner",
         "original_reviewer_independence": "undocumented"}
        for row in manual
    ])
    review_points = []
    for row in manual:
        review_points.append(dict(
            config=row["config"], stage_sample=row["sampled_unique_edges"], correct=row["correct"],
            determinate=row["labeled_edges"], precision=row["precision"],
            precision_lo=row["wilson_lo"], precision_hi=row["wilson_hi"],
            kept_raw_sample=round(row["sample_retention_vs_raw"] * key["stage_sample_sizes"]["raw"]),
            raw_sample=key["stage_sample_sizes"]["raw"], retention=row["sample_retention_vs_raw"],
        ))
    frontier(review_points)
    for name, rows in {
        "automatic_tradeoff": primary, "automatic_recovery_sensitivity": sensitivity,
        "review_label_tradeoff": review_points, "review_label_recovery_sensitivity": review_sensitivity,
        "response_audit": quality, "response_quality": counts, "raw_quote_existence": source_quotes,
        "proposal_quote_items": item_quotes, "proposal_provenance": quote_rates,
        "test_quote_support_spot_check": quote_spot_check,
    }.items():
        _write_csv(args.out / (name + ".csv"), rows)


if __name__ == "__main__":
    main()
