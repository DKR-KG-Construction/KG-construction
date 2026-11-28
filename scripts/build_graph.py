"""Extract a document and build its canonical, schema-checked knowledge graph."""
import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

import requests

from kgrepair.config import load_config, rpath
from kgrepair.data import load_split
from kgrepair.extract import load_raw, run_extract
from kgrepair.pipeline import DocRun
from kgrepair.schema import load_schema


def verify_model(cfg, lock, *, verify_file):
    host = cfg["host"].rstrip("/")
    tags = requests.get(host + "/api/tags", timeout=10)
    tags.raise_for_status()
    found = {item["name"]: item["digest"] for item in tags.json()["models"]}
    if cfg["model"] != lock["model"] or found.get(cfg["model"]) != lock["ollama_digest"]:
        raise ValueError("Installed model differs from model.lock.json. Install the pinned Qwen model.")
    if verify_file:
        response = requests.post(host + "/api/show", json={"model": cfg["model"]}, timeout=15)
        response.raise_for_status()
        match = re.search(r"^FROM\s+(.+)$", response.json()["modelfile"], re.MULTILINE)
        if not match:
            raise ValueError("Could not locate the Ollama weights file.")
        with Path(match[1].strip().strip('"')).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != lock["weights_sha256"]:
                raise ValueError("Model weights failed SHA-256 verification.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", nargs="?", type=int, default=8, help="zero-based DEV document ID")
    args = parser.parse_args()
    cfg = load_config("config.yaml")
    docs = load_split(rpath(cfg, cfg["paths"]["dev"]))
    if not 0 <= args.document < len(docs):
        parser.error(f"document must be between 0 and {len(docs)-1}")
    lock = json.loads(Path("model.lock.json").read_text(encoding="utf-8"))
    verify_model(cfg["extractor"], lock, verify_file=True)
    output = Path("outputs/graphs")
    output.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(dir=output, prefix=f"dev-{args.document}-"))
    print(f"Building {docs[args.document]['title']} in {batch}", flush=True)
    raw = batch / "extraction.jsonl"
    run_extract(cfg, "dev", 1, args.document, raw)
    record = load_raw(raw)[args.document]
    if record["parsed"] is None:
        raise ValueError(f"Extraction failed ({record['parse_error']}). See {raw}")
    verify_model(cfg["extractor"], lock, verify_file=False)
    schema = load_schema(cfg)
    graph = DocRun(docs[args.document], record["parsed"], schema, cfg).run(1, 1, 0)
    for node in graph["nodes"].values():
        node["types"] = sorted(node["types"])
    result = dict(document=args.document, split="dev", title=record["title"], configuration="C+S",
                  model=lock, fingerprint=record["fingerprint"], parse_status=record["parse_error"] or "valid",
                  graph=graph)
    path = batch / "graph.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for edge in graph["edges"]:
        h, t = (graph["nodes"][edge[k]]["name"] for k in ("head", "tail"))
        print(f"{h} -> {schema['relations'][edge['rel']]['name']} -> {t}")
    print(f"{len(graph['edges'])} retained edges. Parse status: {result['parse_status']}. Saved {path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, requests.RequestException) as exc:
        raise SystemExit(str(exc))
