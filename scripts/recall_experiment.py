"""DEV-only comparison of windowed extraction and evidence-based fact recovery."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from compare_judge_options import (EVIDENCE_SCHEMA, ROOT, PairedJudge, effective_evidence_label,
                                   validate_evidence_response, write_csv)
from kgrepair.config import load_config, rpath
from kgrepair.data import doc_to_prompt_text, gold_triples, load_split, sentences
from kgrepair.evaluate import aggregate, eval_doc, raw_correct
from kgrepair.extract import (build_system_prompt, fingerprint, load_raw, output_schema,
                              parse_extraction)
from kgrepair.llm import make_backend
from kgrepair.matching import map_entities
from kgrepair.pipeline import DocRun
from kgrepair.repair import find_quote, provenance_rule, schema_check
from kgrepair.schema import load_schema
from kgrepair.textutil import norm_alnum


WINDOW_PROMPT = """
You are given one window of a document. The numbers in brackets are original
document sentence IDs. Each triple must cite one sentence from this window that
supports the exact directed relation. Copy evidence from that sentence. Use the
original sentence number, not the line position in this window.
"""
POLICIES = ("raw", "C+S", "C+S+P", "C+S+type_review", "C+S+P+evidence_review")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def windows(size, width, overlap):
    if width <= 0 or not 0 <= overlap < width:
        raise ValueError("require 0 <= overlap < window size")
    for start in range(0, size, width - overlap):
        end = min(start + width, size)
        yield start, end
        if end == size:
            break


def merge_window(graph, parsed, span, source, seen_triples):
    """Namespace window-local IDs. Merge exact names only when entity types agree."""
    start, end = span
    existing = {(norm_alnum(e["name"]), e["type"]): e for e in graph["entities"] if norm_alnum(e["name"])}
    mapping = {}
    for entity in parsed["entities"]:
        key = norm_alnum(entity["name"]), entity["type"]
        saved = existing.get(key)
        if saved is None:
            saved = {**entity, "id": f"e{len(graph['entities']) + 1}", "mentions": list(entity["mentions"])}
            graph["entities"].append(saved)
            if key[0]:
                existing[key] = saved
        else:
            saved["mentions"] = list(dict.fromkeys(saved["mentions"] + entity["mentions"]))
        mapping[entity["id"]] = saved["id"]
    dropped = {"invalid_endpoints": 0, "duplicate_sources": 0, "citation_unverified": 0}
    normalized = [norm_alnum(sentence) for sentence in source]
    for triple in parsed["triples"]:
        h, t = mapping.get(triple["head"]), mapping.get(triple["tail"])
        if h is None or t is None:
            dropped["invalid_endpoints"] += 1
            continue
        original_id = triple["sent_id"]
        claim_id = original_id - start if original_id is not None and start <= original_id < end else None
        # Only an actual quotation can repair a bad ID. A valid ID alone is not a quotation.
        local_match, _ = find_quote(triple["quote"], normalized[start:end],
                                    "".join(normalized[start:end]), claim_id)
        sid = start + local_match if local_match is not None and local_match >= 0 else None
        quote = triple["quote"]
        if sid is None:
            dropped["citation_unverified"] += 1
            # Do not let a quote outside this window count as evidence in downstream repair.
            quote = ""
        key = h, triple["relation"], t, sid, norm_alnum(quote)
        if key in seen_triples:
            dropped["duplicate_sources"] += 1
            continue
        seen_triples.add(key)
        graph["triples"].append({**triple, "head": h, "tail": t, "sent_id": sid, "quote": quote})
    return dropped


def extract(cfg, schema, docs, ids, out, width, overlap):
    backend = make_backend(cfg["extractor"])
    system = build_system_prompt(cfg, schema) + WINDOW_PROMPT
    response_schema = output_schema(cfg, schema)
    manifest = {"documents": ids, "width": width, "overlap": overlap, "prompt": system,
                "model": cfg["extractor"]["model"], "dataset_sha256": digest(rpath(cfg, cfg["paths"]["dev"])),
                "base_fingerprint": fingerprint(cfg, schema, "dev"), "script_sha256": digest(Path(__file__))}
    fp = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    save_json(out / "manifest.json", manifest)
    with (out / "windows.jsonl").open("w", encoding="utf-8") as audit, \
            (out / "raw.jsonl").open("w", encoding="utf-8") as raw:
        for doc_id in ids:
            doc = docs[doc_id]
            source = sentences(doc)
            graph, seen = {"entities": [], "triples": []}, set()
            usable, total, partial = 0, 0, 0
            for start, end in windows(len(source), width, overlap):
                total += 1
                user = "\n".join(f"[{i}] {source[i]}" for i in range(start, end))
                attempts = []
                for _ in range(cfg["extractor"].get("retries", 2) + 1):
                    try:
                        response = backend.generate(system, user, response_schema)
                        attempts.append({"response": response})
                        break
                    except Exception as exc:
                        attempts.append({"error": f"{type(exc).__name__}: {exc}"})
                parsed, error, malformed = parse_extraction(attempts[-1].get("response", {}).get("text"))
                dropped = {}
                if parsed is not None:
                    usable += 1
                    partial += int(error == "partial_json_recovered")
                    dropped = merge_window(graph, parsed, (start, end), source, seen)
                audit.write(json.dumps({"doc_id": doc_id, "start": start, "end": end, "prompt_text": user,
                                        "attempts": attempts, "parse_error": error, "malformed": malformed,
                                        "merge_outcomes": dropped}, ensure_ascii=False) + "\n")
                audit.flush()
            record = {"doc_id": doc_id, "title": doc["title"], "split": "dev", "extraction_mode": "windows",
                      "fingerprint": fp, "raw": json.dumps(graph, ensure_ascii=False) if usable or not total else None,
                      "window_counts": {"total": total, "usable": usable, "partial_json": partial}}
            if total and not usable:
                record["error"] = "no_usable_window"
            raw.write(json.dumps(record, ensure_ascii=False) + "\n")
            raw.flush()
            print(f"DEV {doc_id}: {usable}/{total} windows parsed, {len(graph['triples'])} sources", flush=True)


def with_sources(graph, sources):
    edges = [{**edge, "src": kept} for edge in graph["edges"]
             if (kept := [rid for rid in edge["src"] if rid in sources])]
    return {**graph, "edges": edges, "kept": {rid: edge["key"] for edge in edges for rid in edge["src"]}}


def verify_candidate(payload, source, judges, cfg, run, triple):
    """Recover only when the document and a source-bound citation both support the claim."""
    rid = triple["raw_id"]
    record = judges["document"].check(json.dumps(payload, ensure_ascii=False), run.doc_id, rid)
    keys = {"document": record["key"]}
    if record["status"] != "ok":
        return {"status": "judge_error", "cache_keys": keys}
    reply = record["verdict"]
    label, detail = effective_evidence_label(reply, payload, "document")
    if label != "yes":
        return {"status": "unsupported" if label == "no" else "review", "reason": detail or reply["reason"],
                "cache_keys": keys}
    evidence_ids = list(dict.fromkeys(item["sentence"] for item in reply["evidence"]))
    # Single-sentence citation. A source requiring cross-sentence evidence stays in review.
    quote_error = False
    for sid in evidence_ids:
        proposed = {**triple, "sent_id": sid, "quote": source[sid]}
        ok, _, _ = run_quote_rule(run, proposed, cfg)
        if not ok:
            continue
        quote_payload = {**payload, "document": f"[{sid}] {source[sid]}", "quote": proposed["quote"]}
        checked = judges["quote"].check(json.dumps(quote_payload, ensure_ascii=False), run.doc_id, rid)
        keys[f"quote_{sid}"] = checked["key"]
        if checked["status"] != "ok":
            quote_error = True
            continue
        quote_label, _ = effective_evidence_label(checked["verdict"], quote_payload, "quote")
        if quote_label == "yes":
            return {"status": "recovered", "citation": {"sent_id": sid, "quote": proposed["quote"]},
                    "cache_keys": keys}
    return {"status": "judge_error" if quote_error else "review",
            "reason": "no verified single-sentence citation", "cache_keys": keys}


def run_quote_rule(run, triple, cfg):
    return provenance_rule(triple, run.sent_norms, run.doc_norm, cfg["p"],
                           run._names(triple["head"]), run._names(triple["tail"]))


def recover(run, cfg, schema, judges):
    canonical, cs, csp = run.run(1, 0, 0), run.run(1, 1, 0), run.run(1, 1, 1)
    type_kept, evidence_kept = set(cs["kept"]), set(csp["kept"])
    by_id = {t["raw_id"]: t for t in run.triples}
    audit = []
    text, source = doc_to_prompt_text(run.doc), sentences(run.doc)
    for edge in canonical["edges"]:
        reason = schema_check(edge, canonical["nodes"], schema, cfg["s"])
        if reason is not None and reason != "type_incompatible":
            continue
        for rid in edge["src"]:
            if rid in evidence_kept:
                continue
            t = by_id[rid]
            head, tail = (run.ent_by_id[t[key]]["name"] for key in ("head", "tail"))
            definition = schema["relations"][edge["rel"]]["description"]
            payload = {"head": head, "tail": tail, "document": text, "relation": definition,
                       "claim_in_words": re.sub(r"\b(head|tail)\b",
                           lambda match: json.dumps(head if match[0] == "head" else tail, ensure_ascii=False), definition)}
            verdict = verify_candidate(payload, source, judges, cfg, run, t)
            audit.append({"doc_id": run.doc_id, "raw_id": rid, "edge_key": edge["key"], "head": head,
                          "relation": edge["rel"], "tail": tail, "trigger": reason or "failed_quote_rule",
                          "original_quote": t["quote"], **verdict})
            if verdict["status"] == "recovered":
                evidence_kept.add(rid)
                if reason:
                    type_kept.add(rid)
    return (run.run(0, 0, 0), cs, csp, with_sources(canonical, type_kept),
            with_sources(canonical, evidence_kept)), audit


def check_raw(raw, docs, expected, windowed=False):
    for doc_id, row in raw.items():
        if (type(doc_id) is not int or not 0 <= doc_id < len(docs) or row.get("split") != "dev"
                or row.get("title") != docs[doc_id]["title"]
                or (row.get("extraction_mode") != "windows" if windowed else row.get("fingerprint") != expected)):
            raise ValueError(f"Unexpected DEV extraction record {doc_id}")


def review(cfg, schema, docs, inputs, out, model=None):
    settings = {**cfg["judge"], "max_tokens": 400, "num_ctx": 12288}
    if model is not None:
        settings["model"] = model
    prompts = {option: (ROOT / "prompts" / f"judge_{option}_grounded.txt").read_text(encoding="utf-8")
               for option in ("document", "quote")}
    judges = {option: PairedJudge(settings, prompt, out / f"{option}_cache.jsonl", EVIDENCE_SCHEMA,
                                 validate_evidence_response) for option, prompt in prompts.items()}
    save_json(out / "manifest.json", {"split": "dev", "documents": list(next(iter(inputs.values()))[1]),
              "inputs": {label: {"path": str(path), "sha256": digest(path)}
                         for label, (path, _) in inputs.items()}, "settings": settings, "prompts": prompts,
              "script_sha256": digest(Path(__file__)), "config_sha256": digest(rpath(cfg, "config.yaml")),
              "dataset_sha256": digest(rpath(cfg, cfg["paths"]["dev"])),
              "schema_sha256": digest(rpath(cfg, cfg["paths"]["schema"]))})
    all_counts, summary = [], []
    with (out / "review.jsonl").open("w", encoding="utf-8") as audit, \
            (out / "graphs.jsonl").open("w", encoding="utf-8") as graphs:
        for label, (_, raw) in inputs.items():
            counts = {policy: [] for policy in POLICIES}
            for doc_id, rec in raw.items():
                doc = docs[doc_id]
                run = DocRun(doc, rec["parsed"], schema, cfg)
                options, entries = recover(run, cfg, schema, judges)
                for entry in entries:
                    audit.write(json.dumps({"extraction": label, **entry}, ensure_ascii=False) + "\n")
                audit.flush()
                repairs = {entry["raw_id"]: entry for entry in entries if entry["status"] == "recovered"}
                originals = {triple["raw_id"]: triple for triple in run.triples}
                mapping = map_entities(doc, run.entities, cfg["matching"])
                gold = gold_triples(doc, set(schema["relations"]))
                correct = raw_correct(run, mapping, gold)
                for policy, result in zip(POLICIES, options, strict=True):
                    edges = [{"head": result["nodes"].get(edge["head"], {}).get("name", edge["head"]),
                              "relation": edge["rel"],
                              "tail": result["nodes"].get(edge["tail"], {}).get("name", edge["tail"]),
                              "sources": [{"raw_id": rid, "recovered": policy.endswith("_review") and rid in repairs,
                                           **(repairs[rid]["citation"] if policy.endswith("_review") and rid in repairs
                                              else {k: originals[rid][k] for k in ("sent_id", "quote")})}
                                          for rid in edge["src"]]} for edge in result["edges"]]
                    graphs.write(json.dumps({"doc_id": doc_id, "extraction": label, "policy": policy,
                                             "edges": edges}, ensure_ascii=False) + "\n")
                    count = eval_doc(run, result, mapping, gold, correct)
                    count.update(parse_fail=int(rec["parsed"] is None),
                                 parse_recovered=int(rec["parse_error"] == "partial_json_recovered" or
                                                 rec.get("window_counts", {}).get("partial_json", 0) > 0))
                    counts[policy].append(count)
                    all_counts.append({"extraction": label, "policy": policy, "doc_id": doc_id, **count})
                graphs.flush()
                print(f"{label} DEV {doc_id}: {len(entries)} sources reviewed", flush=True)
            summary.extend({"extraction": label, "policy": policy, "documents": len(raw), **aggregate(values)}
                           for policy, values in counts.items())
    write_csv(out / "per_doc.csv", all_counts)
    write_csv(out / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extraction = commands.add_parser("extract")
    extraction.add_argument("--docs", type=int, nargs="+", required=True)
    extraction.add_argument("--window", type=int, default=6)
    extraction.add_argument("--overlap", type=int, default=2)
    comparison = commands.add_parser("review")
    comparison.add_argument("--baseline", type=Path, required=True)
    comparison.add_argument("--windowed", type=Path)
    comparison.add_argument("--docs", type=int, nargs="+")
    comparison.add_argument("--model", help="Override the DEV review model for this run")
    for command in (extraction, comparison):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(ROOT / "config.yaml")
    schema, docs = load_schema(cfg), load_split(rpath(cfg, cfg["paths"]["dev"]))
    if args.command == "extract":
        if len(set(args.docs)) != len(args.docs) or any(not 0 <= i < len(docs) for i in args.docs):
            parser.error("Choose distinct valid DEV document IDs")
        if args.window <= 0 or not 0 <= args.overlap < args.window:
            parser.error("Require 0 <= overlap < window size")
        args.out.mkdir(parents=True, exist_ok=False)
        extract(cfg, schema, docs, args.docs, args.out, args.window, args.overlap)
    else:
        raw = load_raw(args.baseline)
        check_raw(raw, docs, fingerprint(cfg, schema, "dev"))
        if args.docs:
            if len(set(args.docs)) != len(args.docs) or not set(args.docs) <= raw.keys():
                parser.error("Choose distinct DEV IDs present in the baseline")
            raw = {doc_id: raw[doc_id] for doc_id in args.docs}
        inputs = {"whole_document": (args.baseline, raw)}
        if args.windowed:
            other = load_raw(args.windowed)
            check_raw(other, docs, None, windowed=True)
            if set(other) != set(raw):
                parser.error("Baseline and windowed inputs must cover the same DEV documents")
            inputs["windows"] = (args.windowed, other)
        if not raw:
            parser.error("The baseline has no documents")
        args.out.mkdir(parents=True, exist_ok=False)
        review(cfg, schema, docs, inputs, args.out, args.model)


if __name__ == "__main__":
    main()
