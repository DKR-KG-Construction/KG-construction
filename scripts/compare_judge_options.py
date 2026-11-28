"""Paired DEV-only comparison of document and quote support; frozen pipeline is untouched."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgrepair.config import load_config, rpath
from kgrepair.data import doc_to_prompt_text, gold_triples, load_split
from kgrepair.evaluate import aggregate, eval_doc, raw_correct, sample_docs
from kgrepair.extract import fingerprint, load_raw
from kgrepair.llm import make_backend
from kgrepair.matching import map_entities
from kgrepair.pipeline import DocRun
from kgrepair.repair import provenance_rule
from kgrepair.schema import load_schema
from kgrepair.textutil import norm_alnum

LABELS = {"yes", "no", "uncertain"}
OPTIONS = ("raw", "C", "C+S", "quote_rule_only", "document", "quote")
RESPONSE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["document_support", "quote_support", "document_reason", "quote_reason"],
    "properties": {
        **{k: {"type": "string", "enum": sorted(LABELS)}
           for k in ("document_support", "quote_support")},
        **{k: {"type": "string"} for k in ("document_reason", "quote_reason")},
    },
}


def validate_response(obj):
    if not isinstance(obj, dict):
        raise ValueError("response must be an object")
    for field in ("document_support", "quote_support"):
        if obj.get(field) not in LABELS:
            raise ValueError(f"invalid {field}")
    for field in ("document_reason", "quote_reason"):
        if not isinstance(obj.get(field), str):
            raise ValueError(f"missing {field}")
    if obj["quote_support"] == "yes" and obj["document_support"] != "yes":
        raise ValueError("quote support contradicts document support")
    return obj


def decisions(verdict, quote_valid):
    # None is unresolved, never silently converted into a negative judgment.
    def value(label):
        return {"yes": True, "no": False, "uncertain": None}.get(label)
    doc = value(verdict.get("document_support"))
    quote = value(verdict.get("quote_support")) if quote_valid else False
    return {"document": doc, "quote": quote}


def filter_edges(base, verdicts, option):
    kept, unresolved = [], 0
    for edge in base["edges"]:
        accepted = [rid for rid in edge["src"] if verdicts[rid][option] is True]
        if accepted:
            kept.append({**edge, "src": accepted})
        elif any(verdicts[rid][option] is None for rid in edge["src"]):
            unresolved += 1
    return {**base, "edges": kept,
            "kept": {rid: e["key"] for e in kept for rid in e["src"]}}, unresolved


class PairedJudge:
    def __init__(self, settings, prompt, cache_path, schema=RESPONSE_SCHEMA,
                 validate=validate_response, offline=False):
        self.settings, self.prompt, self.path = settings, prompt, cache_path
        if settings["backend"] == "mock":
            raise ValueError("Mock judgments cannot be used for the comparison")
        self.backend = make_backend(settings)
        self.schema, self.validate, self.offline = schema, validate, offline
        self.cache = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                if record.get("status") == "ok":
                    self.validate(record["verdict"])
                if record.get("status") == "ok" or offline:
                    self.cache[record["key"]] = record

    def check(self, user, doc_id, raw_id):
        key = hashlib.sha256(json.dumps(
            [self.settings, self.prompt, user, self.schema], sort_keys=True
        ).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        if self.offline:
            raise ValueError(f"Missing saved response for {raw_id}: {key}")
        record = {"key": key, "doc_id": doc_id, "raw_id": raw_id,
                  "request": user, "status": "error", "attempts": []}
        for _ in range(self.settings.get("retries", 2) + 1):
            response = None
            try:
                response = self.backend.generate(self.prompt, user, self.schema)
                if response.get("finish_reason") in {"length", "max_tokens"}:
                    raise ValueError("judge response truncated")
                verdict = self.validate(json.loads(response["text"]))
                # A full-document judgment must not silently use truncated input.
                used = (response.get("usage") or {}).get("prompt_tokens")
                if self.settings["backend"] == "ollama" and (
                    used is None or used + self.settings["max_tokens"] >= self.settings["num_ctx"]
                ):
                    raise ValueError("input context budget unverified or exhausted")
                record["attempts"].append({"response": response})
                record.update(status="ok", verdict=verdict)
                break
            except Exception as exc:
                record["attempts"].append({"response": response,
                                           "error": f"{type(exc).__name__}: {exc}"})
        # Persist failures for diagnosis, but retry them on the next invocation.
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if record["status"] == "ok":
            self.cache[key] = record
        return record


SINGLE_SCHEMA = {"type": "object", "required": ["support", "reason"],
                 "additionalProperties": False, "properties": {
                     "support": {"type": "string", "enum": sorted(LABELS)},
                     "reason": {"type": "string"}}}


def validate_single(obj):
    if (not isinstance(obj, dict) or not isinstance(obj.get("support"), str)
            or obj["support"] not in LABELS or not isinstance(obj.get("reason"), str)):
        raise ValueError("invalid single-support result")
    return obj


EVIDENCE_SCHEMA = {
    **SINGLE_SCHEMA,
    "required": ["reason", "evidence", "support"],
    "properties": {"reason": {"type": "string"}, "evidence": {"type": "array", "items": {
        "type": "object", "required": ["sentence", "excerpt"], "additionalProperties": False,
        "properties": {"sentence": {"type": "integer"}, "excerpt": {"type": "string"}}}},
        "support": SINGLE_SCHEMA["properties"]["support"]},
}


def validate_evidence_response(obj):
    validate_single(obj)
    evidence = obj.get("evidence")
    if not isinstance(evidence, list) or any(not isinstance(item, dict)
            or type(item.get("sentence")) is not int or not isinstance(item.get("excerpt"), str)
            for item in evidence):
        raise ValueError("invalid evidence list")
    return obj


def effective_evidence_label(verdict, payload, option):
    """Keep unverifiable affirmative verdicts unresolved and preserve the original reply."""
    if verdict["support"] != "yes":
        return verdict["support"], ""
    sentences = {int(match[1]): norm_alnum(match[2]) for line in payload["document"].splitlines()
                 if (match := re.fullmatch(r"\[(\d+)\] (.*)", line))}
    quote = norm_alnum(payload["quote"]) if option == "quote" else None
    for item in verdict["evidence"]:
        excerpt = norm_alnum(item["excerpt"])
        if (len(excerpt) < 8 or excerpt not in sentences.get(item["sentence"], "")
                or (quote is not None and excerpt not in quote)):
            return "uncertain", "affirmative evidence does not match the cited source"
    if not verdict["evidence"]:
        return "uncertain", "affirmative verdict has no evidence"
    return "yes", ""


def separate_request(payload, judges, doc_id, raw_id, grounded=False):
    claim = {k: payload[k] for k in ("head", "tail", "claim_in_words", "relation", "document")}
    records = {"document": judges["document"].check(json.dumps(claim, ensure_ascii=False), doc_id, raw_id)}
    if payload["quote_valid"]:
        records["quote"] = judges["quote"].check(
            json.dumps({**claim, "quote": payload["quote"]}, ensure_ascii=False), doc_id, raw_id)
    verdict = {}
    for option, record in records.items():
        if record["status"] == "ok":
            response = record["verdict"]
            label, gate_reason = (effective_evidence_label(response, payload, option) if grounded
                                  else (response["support"], ""))
            verdict[f"{option}_support"] = label
            verdict[f"{option}_reason"] = gate_reason or response["reason"]
            if grounded:
                verdict[f"{option}_evidence_gate"] = gate_reason
    contradiction = (verdict.get("document_support") in {"no", "uncertain"}
                     and verdict.get("quote_support") == "yes")
    return verdict, records, contradiction


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--raw", default="outputs/raw/dev.jsonl")
    parser.add_argument("--out", default="results/dev_judge_comparison")
    parser.add_argument("--n-docs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--num-ctx", type=int, default=12288)
    parser.add_argument("--prompt", default="prompts/judge_compare_v3.txt")
    parser.add_argument("--protocol", choices=("paired", "separate", "grounded"), default="paired")
    parser.add_argument("--offline", action="store_true", help="Replay saved responses without Ollama")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    raw_path = rpath(cfg, args.raw)
    if not raw_path.is_file():
        parser.error(f"DEV extractions missing: {raw_path}. Extract DEV first; do not substitute TEST.")
    schema = load_schema(cfg)
    docs = load_split(rpath(cfg, cfg["paths"]["dev"]))
    raw = load_raw(raw_path)
    if args.n_docs < 1 or args.n_docs > len(raw):
        parser.error(f"--n-docs must be between 1 and {len(raw)}")
    expected = fingerprint(cfg, schema, "dev")
    for doc_id, record in raw.items():
        if (record.get("split") != "dev" or record.get("fingerprint") != expected
                or not 0 <= doc_id < len(docs) or record.get("title") != docs[doc_id]["title"]):
            parser.error(f"Record {doc_id} is not a matching DEV extraction")
    settings = {**cfg["judge"], "max_tokens": 400, "num_ctx": args.num_ctx}
    for key in ("host", "model"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    for key in ("enabled", "prompt_file", "context_sentences", "on_error"):
        settings.pop(key, None)
    prompt = (rpath(cfg, args.prompt).read_text(encoding="utf-8") if args.protocol == "paired"
              else {k: rpath(cfg, f"prompts/judge_{k}_{'grounded' if args.protocol == 'grounded' else 'single'}.txt").read_text(encoding="utf-8")
                    for k in ("document", "quote")})
    out = rpath(cfg, args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = sample_docs(raw, args.n_docs, args.seed)
    manifest = {"split": "dev", "doc_ids": ids, "seed": args.seed,
                "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                "data_sha256": hashlib.sha256(rpath(cfg, cfg["paths"]["dev"]).read_bytes()).hexdigest(),
                "settings": settings, "prompt": prompt, "schema": schema,
                "c": cfg["c"], "s": cfg["s"], "p": cfg["p"], "matching": cfg["matching"]}
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        parser.error("Output directory belongs to different inputs/settings; choose a new --out")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.protocol == "paired":
        judge = PairedJudge(settings, prompt, out / "paired_cache.jsonl", offline=args.offline)
    else:
        response_schema, validator = ((EVIDENCE_SCHEMA, validate_evidence_response)
                                      if args.protocol == "grounded" else (SINGLE_SCHEMA, validate_single))
        judges = {k: PairedJudge(settings, p, out / f"{k}_cache.jsonl", response_schema,
                                 validator, args.offline) for k, p in prompt.items()}
    count_rows, claim_rows, review_rows = [], [], []
    for index, doc_id in enumerate(ids, 1):
        doc, rec = docs[doc_id], raw[doc_id]
        run = DocRun(doc, rec["parsed"], schema, cfg)
        base = run.run(1, 1, 0)
        wanted = set(base["kept"])
        verdicts = {}
        text = doc_to_prompt_text(doc)
        for t in run.triples:
            if t["raw_id"] not in wanted:
                continue
            hn, tn = run._names(t["head"]), run._names(t["tail"])
            valid, rule_reason, _ = provenance_rule(
                t, run.sent_norms, run.doc_norm, cfg["p"], hn, tn)
            payload = {"document": text,
                "head": hn[0] if hn else "", "tail": tn[0] if tn else "",
                "claim_in_words": re.sub(r"\b(head|tail)\b",
                    lambda m: json.dumps((hn[0] if hn else "") if m[0] == "head"
                                         else (tn[0] if tn else ""), ensure_ascii=False),
                    schema["relations"][t["relation"]]["description"]),
                "candidate_head_aliases": hn[1:], "candidate_tail_aliases": tn[1:],
                "relation": {"id": t["relation"],
                             "name": schema["relations"][t["relation"]]["name"],
                             "description": schema["relations"][t["relation"]]["description"]},
                "quote": t["quote"], "quote_valid": valid}
            if args.protocol == "paired":
                record = judge.check(json.dumps(payload, ensure_ascii=False), doc_id, t["raw_id"])
                verdict = record.get("verdict", {})
                records = {"paired": record}
                contradiction = any("contradicts document" in a.get("error", "") for a in record["attempts"])
            else:
                verdict, records, contradiction = separate_request(
                    payload, judges, doc_id, t["raw_id"], grounded=args.protocol == "grounded")
            verdicts[t["raw_id"]] = decisions(verdict, valid)
            if args.protocol != "paired" and contradiction:
                verdicts[t["raw_id"]]["quote"] = None
            status = "error" if any(r["status"] == "error" for r in records.values()) else "ok"
            claim_rows.append({"doc_id": doc_id, "raw_id": t["raw_id"],
                "status": status, "contradiction": contradiction, "quote_rule": rule_reason or "valid",
                "document_support": verdict.get("document_support", "error"),
                "quote_support": verdict.get("quote_support", "error" if valid else "not_evaluated"),
                "document_reason": verdict.get("document_reason", ""),
                "quote_reason": verdict.get("quote_reason", ""),
                "document_accept": verdicts[t["raw_id"]]["document"],
                "quote_accept": verdicts[t["raw_id"]]["quote"],
                "cache_key": records.get("paired", records.get("document"))["key"],
                "cache_keys": json.dumps({k: r["key"] for k, r in records.items()})})
            if args.protocol == "grounded":
                for option in ("document", "quote"):
                    reply = records.get(option, {}).get("verdict", {})
                    claim_rows[-1][f"{option}_raw_support"] = reply.get("support", "")
                    claim_rows[-1][f"{option}_evidence"] = json.dumps(reply.get("evidence", []), ensure_ascii=False)
                    claim_rows[-1][f"{option}_evidence_gate"] = verdict.get(f"{option}_evidence_gate", "")
        # Blind review covers ALL C+S edges, including rejected ones, without model labels.
        by_id = {t["raw_id"]: t for t in run.triples}
        for edge in base["edges"]:
            review_rows.append({"doc_id": doc_id, "edge_key": edge["key"],
                "head": base["nodes"][edge["head"]]["name"], "relation": edge["rel"],
                "relation_description": schema["relations"][edge["rel"]]["description"],
                "source_raw_ids": json.dumps(edge["src"]),
                "tail": base["nodes"][edge["tail"]]["name"], "document": text,
                "quotes": json.dumps([by_id[r]["quote"] for r in edge["src"]], ensure_ascii=False),
                "human_document_support": "", "human_quote_support": "", "notes": ""})
        mapping = map_entities(doc, run.entities, cfg["matching"])
        gold = gold_triples(doc, set(schema["relations"]))
        correct = raw_correct(run, mapping, gold)
        for option in OPTIONS:
            if option in ("document", "quote"):
                result, unresolved = filter_edges(base, verdicts, option)
            else:
                flags = {"raw": (0, 0, 0), "C": (1, 0, 0), "C+S": (1, 1, 0),
                         "quote_rule_only": (1, 1, 1)}
                result, unresolved = run.run(*flags[option]), 0
            counts = eval_doc(run, result, mapping, gold, correct)
            counts.update(parse_fail=int(rec["parsed"] is None),
                          parse_recovered=int(rec.get("parse_error") == "partial_json_recovered"))
            count_rows.append({"doc_id": doc_id, "option": option,
                               "unresolved_edges": unresolved, **counts})
        print(f"Compared {index}/{len(ids)} DEV documents", flush=True)
    summaries = []
    errors = sum(r["status"] == "error" for r in claim_rows)
    for option in OPTIONS:
        selected = [r for r in count_rows if r["option"] == option]
        summaries.append({"option": option, "n_docs": len(ids),
            "technical_errors": errors if option in ("document", "quote") else 0,
            "unresolved_edges": sum(r["unresolved_edges"] for r in selected),
            **aggregate(selected)})
    write_csv(out / "automatic_summary.csv", summaries)
    write_csv(out / "per_doc.csv", count_rows)
    write_csv(out / "claims.csv", claim_rows)
    # Template is never overwritten once annotators may have started editing it.
    if not (out / "human_review.csv").exists():
        write_csv(out / "human_review.csv", review_rows)
    print(f"Saved both options in {out}. No winner inferred from acceptance rate.")


if __name__ == "__main__":
    main()
