"""Replay the five-document DEV comparisons from saved responses, with no model calls."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from kgrepair.config import load_config, rpath
from kgrepair.data import gold_triples, load_split
from kgrepair.evaluate import COUNT_KEYS, _write_csv, aggregate, eval_doc, raw_correct
from kgrepair.extract import fingerprint, load_raw
from kgrepair.matching import map_entities
from kgrepair.pipeline import DocRun
from kgrepair.repair import find_quote
from kgrepair.schema import load_schema

from review_evidence import frontier, read_csv

from compare_judge_options import decisions, filter_edges, validate_response


RUNS = {"initial": "dev_judge_smoke", "exact": "dev_judge_smoke_v2", "semantic": "dev_judge_smoke_v3"}
OPTIONS = {"C+S": "C+S", "C+S+P": "quote_rule_only", "document judge": "document", "quote judge": "quote"}


def load_claims(folder):
    claims = {}
    for claim in read_csv(folder / "claims.csv"):
        if claim["raw_id"] in claims:
            raise ValueError("Saved claims contain repeated raw IDs")
        claims[claim["raw_id"]] = claim
    records = defaultdict(list)
    with (folder / "paired_cache.jsonl").open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            records[row["key"]].append(row)
    result = {}
    for raw_id, claim in claims.items():
        candidates = records[claim["cache_key"]]
        record = next((r for r in candidates if r["status"] == "ok"), None)
        if record is None:
            record = next(r for r in candidates if r["raw_id"] == raw_id and r["status"] == "error")
        verdict = validate_response(record["verdict"]) if record["status"] == "ok" else {}
        if (claim["status"] != record["status"] or
                any(claim[field] != verdict.get(field, "error") for field in ("document_support", "quote_support"))):
            raise ValueError(f"Archived claims and cache disagree for {raw_id}")
        result[raw_id] = (claim, verdict)
    return result


def replay(cfg, schema, docs, raw, folder, revision, manifest):
    claims = load_claims(folder)
    saved = {(int(r["doc_id"]), r["option"]): r for r in read_csv(folder / "per_doc.csv")}
    per_option = defaultdict(list)
    seen, provenance = set(), Counter()
    for doc_id in manifest["doc_ids"]:
        doc, record = docs[doc_id], raw[doc_id]
        run = DocRun(doc, record["parsed"], schema, cfg)
        cs = run.run(1, 1, 0)
        verdicts = {}
        for t in run.triples:
            rid = t["raw_id"]
            if rid not in cs["kept"]:
                continue
            claim, verdict = claims[rid]
            valid, reason = run.p_ok(t)
            where, _ = find_quote(t["quote"], run.sent_norms, run.doc_norm, t["sent_id"])
            verdicts[rid] = decisions(verdict, valid)
            if (claim["quote_rule"] != (reason or "valid") or
                    any(("" if value is None else str(value)) != claim[policy + "_accept"]
                        for policy, value in verdicts[rid].items())):
                raise ValueError(f"Cannot replay archived decision for {revision} item {rid}")
            exists = where is not None
            provenance.update({"source_claims": 1, "quote_exists": int(exists), "quote_rule_pass": int(valid),
                               "technical_errors": int(claim["status"] == "error"),
                               "document_yes": int(verdict.get("document_support") == "yes"),
                               "document_determinate": int(verdict.get("document_support") in {"yes", "no"}),
                               "quote_yes_on_existing": int(exists and verdict.get("quote_support") == "yes"),
                               "quote_determinate_on_existing": int(exists and verdict.get("quote_support") in {"yes", "no"}),
                               "quote_yes_on_nonexistent": int(not exists and verdict.get("quote_support") == "yes"),
                               "quote_policy_accept": int(verdicts[rid]["quote"] is True)})
            seen.add(rid)

        ent_map = map_entities(doc, run.entities, cfg["matching"])
        gold = gold_triples(doc, set(schema["relations"]))
        matched = raw_correct(run, ent_map, gold)
        for option, (result, unresolved) in {
            "raw": (run.run(0, 0, 0), 0), "C": (run.run(1, 0, 0), 0),
            "P": (run.run(0, 0, 1), 0), "C+S": (cs, 0), "C+S+P": (run.run(1, 1, 1), 0),
            "document judge": filter_edges(cs, verdicts, "document"),
            "quote judge": filter_edges(cs, verdicts, "quote"),
        }.items():
            row = eval_doc(run, result, ent_map, gold, matched)
            row.update(parse_fail=int(record["parsed"] is None),
                       parse_recovered=int(record["parse_error"] == "partial_json_recovered"),
                       unresolved_edges=unresolved)
            if option in OPTIONS and any(row[k] != int(saved[doc_id, OPTIONS[option]][k])
                                         for k in [*COUNT_KEYS, "unresolved_edges"]):
                raise ValueError(f"Archived and replayed counts differ for {revision} {doc_id} {option}")
            per_option[option].append(row)
    if seen != set(claims):
        raise ValueError("Archived decisions do not cover the fixed C+S sources")
    rows = []
    for option, per_doc in per_option.items():
        counts = aggregate(per_doc)
        deleted_one = [aggregate(per_doc[:i] + per_doc[i + 1:]) for i in range(len(per_doc))]
        row = dict(revision=revision, config=option, documents=len(per_doc),
                   **{k: counts[k] for k in (
                       "correct_edges", "edges", "precision", "kept_raw", "raw_total", "raw_correct",
                       "correct_removed", "recall", "f1", "parse_recovered",
                   )}, retention=counts["retention_raw"],
                   technical_errors=provenance["technical_errors"] if option.endswith("judge") else 0,
                   unresolved_edges=sum(r["unresolved_edges"] for r in per_doc),
                   origin="replayed saved option" if option in OPTIONS else "added offline baseline")
        for metric in ("precision", "retention_raw"):
            values = [r[metric] for r in deleted_one if r[metric] == r[metric]]
            row[metric + "_leave_one_out_min"] = min(values) if values else None
            row[metric + "_leave_one_out_max"] = max(values) if values else None
        rows.append(row)
    frontier(rows)
    return rows, {"revision": revision, **provenance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config()
    schema = load_schema(cfg)
    data_path = rpath(cfg, cfg["paths"]["dev"])
    docs = load_split(data_path)
    raw_path = rpath(cfg, cfg["paths"]["raw_dir"]) / "dev_smoke.jsonl"
    raw = load_raw(raw_path)
    expected = fingerprint(cfg, schema, "dev")
    if any(r["split"] != "dev" or r["fingerprint"] != expected or r["title"] != docs[i]["title"]
           for i, r in raw.items()):
        raise ValueError("DEV raw cache differs from the configured extraction")
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest()
              for key, path in (("raw_sha256", raw_path), ("data_sha256", data_path))}
    rows, provenance = [], []
    reference = None
    for revision, name in RUNS.items():
        folder = rpath(cfg, cfg["paths"]["results_dir"]) / name
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["split"] != "dev" or set(manifest["doc_ids"]) != set(raw)
                or manifest["schema"] != schema or any(manifest[k] != v for k, v in hashes.items())
                or any(manifest[k] != cfg[k] for k in ("c", "s", "p", "matching"))):
            raise ValueError(f"DEV manifest for {revision} has different inputs")
        fixed = {k: v for k, v in manifest.items() if k != "prompt"}
        if reference is not None and reference != fixed:
            raise ValueError("DEV manifests disagree outside the prompt")
        reference = fixed
        scores, rates = replay(cfg, schema, docs, raw, folder, revision, manifest)
        rows.extend(scores)
        provenance.append(rates)
    args.out.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out / "dev_judge_tradeoff.csv", rows)
    _write_csv(args.out / "dev_judge_provenance.csv", provenance)


if __name__ == "__main__":
    main()
