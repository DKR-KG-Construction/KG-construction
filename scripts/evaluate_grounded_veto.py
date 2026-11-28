"""Evaluate a consensus rejection policy on the saved grounded DEV responses."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from compare_judge_options import filter_edges, write_csv
from score_dev_protocol import rows
from kgrepair.config import load_config, rpath
from kgrepair.data import gold_triples, load_split, sentences
from kgrepair.evaluate import aggregate, eval_doc, raw_correct
from kgrepair.extract import load_raw
from kgrepair.matching import map_entities
from kgrepair.pipeline import DocRun
from kgrepair.schema import load_schema
from kgrepair.textutil import norm_alnum


def verified_excerpt(reply, text):
    evidence = reply.get("evidence", [])
    return bool(evidence) and all(
        0 <= item["sentence"] < len(text) and len(excerpt := norm_alnum(item["excerpt"])) >= 8
        and excerpt in text[item["sentence"]] for item in evidence)


def disposition(claim, document_reply, text):
    if claim["status"] == "ok" and claim["document_support"] == claim["quote_support"] == "no":
        if verified_excerpt(document_reply, text):
            return "reject_consensus"
    if claim["document_accept"] == claim["quote_accept"] == "True":
        return "supported_by_both"
    return "retained_for_review"


def evaluate(folder, raw_file, reference_file, out):
    cfg = load_config()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    data = rpath(cfg, cfg["paths"]["dev"])
    if manifest["split"] != "dev" or any(
        hashlib.sha256(path.read_bytes()).hexdigest() != manifest[key]
        for path, key in ((raw_file, "raw_sha256"), (data, "data_sha256"))
    ):
        raise ValueError("Saved results do not match the DEV inputs")
    schema = load_schema(cfg)
    if schema != manifest["schema"] or any(cfg[key] != manifest[key] for key in ("c", "s", "p", "matching")):
        raise ValueError("Current graph configuration differs from the recorded DEV run")
    docs, raw = load_split(data), load_raw(raw_file)
    labels = {r["edge_key"]: r["document_support"] for r in rows(reference_file)}
    claims = {r["raw_id"]: r for r in rows(folder / "claims.csv")}
    replies = {r["key"]: r.get("verdict", {}) for r in map(json.loads,
        (folder / "document_cache.jsonl").read_text(encoding="utf-8").splitlines())}
    counts, sources, outcomes = [], [], Counter()
    for doc_id in manifest["doc_ids"]:
        doc, rec = docs[doc_id], raw[doc_id]
        run = DocRun(doc, rec["parsed"], schema, cfg)
        base = run.run(1, 1, 0)
        text = [norm_alnum(sentence) for sentence in sentences(doc)]
        decisions = {}
        for rid in base["kept"]:
            claim = claims[rid]
            reply = replies[json.loads(claim["cache_keys"])["document"]]
            status = disposition(claim, reply, text)
            decisions[rid] = {"veto": status != "reject_consensus"}
            sources.append({"raw_id": rid, "edge_key": base["kept"][rid], "disposition": status})
        result, _ = filter_edges(base, decisions, "veto")
        kept = {edge["key"] for edge in result["edges"]}
        for edge in base["edges"]:
            key = edge["key"]
            outcomes[f"reference_{labels[key]}_{'retained' if key in kept else 'rejected'}"] += 1
        mapping = map_entities(doc, run.entities, cfg["matching"])
        gold = gold_triples(doc, set(schema["relations"]))
        correct = raw_correct(run, mapping, gold)
        count = eval_doc(run, result, mapping, gold, correct)
        count.update(parse_fail=int(rec["parsed"] is None),
                     parse_recovered=int(rec.get("parse_error") == "partial_json_recovered"))
        counts.append(count)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "sources.csv", sources)
    result = {"documents": manifest["doc_ids"], "automatic": aggregate(counts),
              "provisional_reference": dict(outcomes),
              "source_dispositions": dict(Counter(r["disposition"] for r in sources))}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "raw", "reference", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    evaluate(args.folder, args.raw, args.reference, args.out)
