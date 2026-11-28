"""Build the review archive and verify its contents after unpacking."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile


DESCRIPTIONS = {
    "notebooks/00_colab_reproduce.ipynb": "CPU notebook for archived TEST and DEV results",
    "model.lock.json": "Ollama model manifest and weight identity",
    "scripts/build_graph.py": "Pinned document graph builder",
    "README.md": "Project overview and path to the reviewed evidence",
    "config.yaml": "Frozen extraction, evaluation, annotation and repair settings",
    "requirements.txt": "Direct Python dependencies",
    "requirements.lock": "Pinned Python dependencies for reproduction",
    "run.sh": "Original data, pipeline and scoring command runner",
    "docs/final_report.pdf": "Typeset research report",
    "docs/final_report.tex": "Editable LaTeX paper",
    "docs/neurips_2026.sty": "Official NeurIPS 2026 style file",
    "docs/final_report.md": "Reviewed findings, denominators, limitations and judge decision",
    "docs/annotation_guidelines.md": "Full-document annotation protocol and quote-support distinction",
    "docs/test_freeze.json": "Frozen TEST files, checksums, evaluation settings and extractor fingerprint",
    "schema/schema.json": "Frozen TRAIN-derived schema",
    "prompts/extract_v1.txt": "Frozen extraction prompt",
    "prompts/judge_v1.txt": "Legacy judge prompt recorded in the frozen configuration",
    "annotation/proposal_test/annotator1.csv": "Original blank primary template, including displayed claim and citation",
    "annotation/proposal_test/annotator2.csv": "Original blank overlap template",
    "annotation/proposal_test/docs.txt": "Document text shown to proposal annotators",
    "annotation/proposal_test/key.json": "Original proposal assignment, stages, raw IDs, seed membership and retention flags",
    "outputs/reviewer_inputs/annotator1_final_review.csv": "Archived primary sheet, AI-assisted origin and human verification confirmed by project owner",
    "outputs/reviewer_inputs/annotator2_rewiev.csv": "Archived overlap sheet, human verification confirmed by project owner",
    "outputs/reviewer_inputs/original_proposal_manual_summary.csv": "Original archived score used to verify the regeneration",
    "outputs/raw/test.jsonl": "Frozen full TEST extraction cache, one final response per document",
    "outputs/raw/dev_smoke.jsonl": "Shared five-document DEV extraction used in the three exploratory judge runs",
    "data/Re-DocRED/test_revised.json": "Pinned TEST text, entity mentions and gold labels",
    "data/Re-DocRED/dev_revised.json": "Pinned DEV text, entity mentions and gold labels",
    "results/proposal_manual_summary.csv": "Regenerated proposal summary with explicit label provenance",
    "results/pilot_metrics.csv": "Saved historical TRAIN aggregate with no raw cache available",
    "scripts/CHECKSUMS.sha256": "Checksums for the pinned upstream dataset",
    "scripts/download_data.sh": "Pinned dataset download command and attribution",
    "scripts/review_evidence.py": "Offline TEST response audit, provenance joins and proposal scoring",
    "scripts/review_dev_evidence.py": "Offline replay of the fixed five-document DEV judge comparisons",
    "scripts/plot_review_tradeoff.py": "Draws scope-specific precision–retention plots from the tables",
    "scripts/package_review_evidence.py": "Builds the archive and verifies inventory, checksums, links and derived outputs",
    "evidence/reproduction_guide.md": "Reproduction commands, source provenance and evidence index",
    "evidence/quote_support_review.csv": "Codex citation spot-check ratings and rationales, generated separately from the archived annotations",
}

TABLES = {
    "automatic_tradeoff": "Primary automatic TEST precision and retention, bootstrap intervals and frontier",
    "automatic_recovery_sensitivity": "Class-stratified automatic TEST counts and exclusion analysis",
    "review_label_tradeoff": "Proposal TEST review-label precision and retention, Wilson intervals and frontier",
    "review_label_recovery_sensitivity": "Proposal review scores stratified by final raw response status",
    "response_audit": "Per-document response class, parser outcomes, cap and duplicate signals",
    "response_quality": "Response class and cap cross-tabulation with completeness and discard counts",
    "raw_quote_existence": "Raw-source normalized quote existence and frozen P-rule results",
    "proposal_quote_items": "Proposal item-level citation scan joined to saved document labels",
    "proposal_provenance": "Proposal citation and document-support rates and quote-support coverage",
    "test_quote_support_spot_check": "Fixed TEST spot-check quote-existence, semantic support and joined document-support rates",
    "dev_judge_tradeoff": "Five-document DEV replay, baselines, gold removals, ranges and frontier",
    "dev_judge_provenance": "Fixed DEV source-level quote-existence and model support verdict counts",
}

SAVED = {
    "auto_metrics.csv": "Original automatic TEST scores per seed and size",
    "auto_summary.csv": "Original automatic TEST summaries over seeds",
    "per_doc.csv": "Original evaluation counts by document and configuration",
    "rejections.jsonl": "Original rejected source IDs, stages and reasons",
    "run_metadata.json": "Original run fingerprint, provenance mode and parse counts",
}

DEV = {
    "automatic_summary.csv": "Original DEV automatic scores and operational totals",
    "per_doc.csv": "Original DEV per-document counts used to verify replay",
    "claims.csv": "Original source-level quote rule, support verdicts and decisions",
    "paired_cache.jsonl": "Saved raw judge requests, responses, retries and validated verdicts",
    "manifest.json": "Original DEV input hashes, fixed settings, selected documents and prompt",
    "runner_snapshot.py": "Original DEV code snapshot for this prompt revision",
    "human_review.csv": "Original blind review template with blank quote and document labels",
}


def inventory():
    entries = {name: ("project checkout", desc) for name, desc in DESCRIPTIONS.items()}
    new_files = {
        "prompts/judge_compare_v3.txt": "Paired protocol prompt",
        "prompts/judge_document_single.txt": "Document support prompt",
        "prompts/judge_quote_single.txt": "Citation support prompt",
        "outputs/raw/dev_protocol_fresh.jsonl": "New fixed extraction for DEV IDs 5–7",
        "scripts/compare_judge_options.py": "Live and offline protocol comparison runner",
        "scripts/plot_dev_protocol.py": "Build comparable DEV frontier tables and plots",
        "scripts/score_dev_protocol.py": "Measure decisions against the provisional reference",
        "scripts/reproduce_dev_protocol.py": "Replay saved verdicts and verify derived evidence",
        "evidence/dev_provisional_reference.csv": "Codex provisional five-document DEV reference",
        "evidence/dev_fresh_provisional_reference.csv": "Codex provisional fresh DEV reference",
        "evidence/grounded_validation_protocol.md": "Protocol recorded before inspecting the validation batch",
        "evidence/grounded_validation_freeze.json": "Hashes of frozen validation prompts and policy",
        "evidence/grounded_validation_inputs.json": "Hashes of extraction and provisional labels before judging",
        "evidence/dev_grounded_validation_reference.csv": "Provisional labels recorded before running the judge",
        "evidence/grounded_validation_scores.json": "Grounded acceptance decisions against provisional validation labels",
        "outputs/raw/dev_grounded_validation.jsonl": "Fixed raw extraction for unseen DEV documents 8–11",
        "scripts/evaluate_grounded_veto.py": "Replay grounded consensus rejection",
        "prompts/judge_document_grounded.txt": "Grounded document support prompt",
        "prompts/judge_quote_grounded.txt": "Grounded quote support prompt",
    }
    entries.update({name: ("protocol comparison", role) for name, role in new_files.items()})
    for name in entries.copy():
        desc = entries[name][1]
        if name.startswith("data/Re-DocRED/"):
            entries[name] = ("pinned upstream Re-DocRED snapshot", desc)
        elif name.startswith("outputs/reviewer_inputs/"):
            entries[name] = ("second local KG-construction-final checkout, exact archived file", desc)
        elif name == "outputs/raw/dev_smoke.jsonl":
            entries[name] = ("second local KG-construction-final checkout, archived DEV cache", desc)
    for stage in ("test", "test_verified"):
        for name, desc in SAVED.items():
            if stage == "test_verified" or name.endswith(".csv"):
                entries[f"results/{stage}/{name}"] = ("preserved TEST result file", desc)
    for stage in ("dev_judge_smoke", "dev_judge_smoke_v2", "dev_judge_smoke_v3"):
        for name, desc in DEV.items():
            entries[f"results/{stage}/{name}"] = ("second local checkout, original DEV run directory", desc)
    for name, desc in TABLES.items():
        entries[f"evidence/tables/{name}.csv"] = ("offline analysis", desc)
    for protocol, cohort in (("separate", "pilot"), ("paired", "fresh"), ("separate", "fresh")):
        folder = f"results/dev_protocol_{protocol}_{cohort}"
        caches = ("paired_cache.jsonl",) if protocol == "paired" else ("document_cache.jsonl", "quote_cache.jsonl")
        for name in ("automatic_summary.csv", "per_doc.csv", "claims.csv", "manifest.json", "human_review.csv", *caches):
            entries[f"{folder}/{name}"] = ("local Ollama DEV comparison", DEV.get(name, "Saved single-question requests and responses"))
    for cohort in ("pilot", "fresh"):
        for name in ("frontier.csv", "frontier.svg", "scores.json"):
            entries[f"evidence/dev_protocol/{cohort}/{name}"] = ("offline DEV analysis", "Frontier or provisional-reference scores")
    for cohort in ("pilot", "fresh", "validation"):
        for name in ("automatic_summary.csv", "per_doc.csv", "claims.csv", "human_review.csv",
                     "manifest.json", "document_cache.jsonl", "quote_cache.jsonl"):
            entries[f"results/dev_grounded_{cohort}/{name}"] = (
                "grounded DEV judge", DEV.get(name, "Saved requests, verdicts, evidence excerpts and errors"))
        for name in ("summary.json", "sources.csv"):
            entries[f"results/dev_grounded_veto_{cohort}/{name}"] = (
                "offline consensus analysis", "Consensus rejection metrics or source dispositions")
    for name in ("automatic", "review_label", "dev_judge"):
        entries[f"evidence/{name}_tradeoff.svg"] = ("offline analysis", f"Precision–retention figure for {name}")
    for path in Path("src/kgrepair").glob("*.py"):
        entries[path.as_posix()] = ("project checkout", f"Existing pipeline module {path.stem}")
    for path in Path("tests").glob("test_*.py"):
        entries[path.as_posix()] = ("project checkout", "Core pipeline regression tests")
    return entries


def build(output):
    entries = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=8) as archive:
        for name, (origin, role) in sorted(inventory().items()):
            data = Path(name).read_bytes()
            entries.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                            "origin": origin, "role": role})
            archive.writestr(name, data)
        manifest = json.dumps({"format": 1, "files": entries}, ensure_ascii=False, indent=2) + "\n"
        archive.writestr("MANIFEST.json", manifest)
    output.with_name(output.stem + "-manifest.json").write_text(manifest, encoding="utf-8")
    print(f"Packed {len(entries)} files into {output}")


def headings(text):
    for line in text.splitlines():
        if re.match(r"^#{1,6} ", line):
            title = line.lstrip("# ").lower()
            yield re.sub(r"[^\w\- ]", "", title).replace(" ", "-")


def verify_links(entries):
    count = 0
    for name in entries:
        path = Path(name)
        if path.suffix != ".md":
            continue
        contents = path.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)]+)\)", contents):
            url = urlsplit(target)
            if url.scheme or url.netloc:
                continue
            destination = path.parent / unquote(url.path) if url.path else path
            relative = destination.resolve().relative_to(Path.cwd().resolve()).as_posix()
            if relative not in entries:
                raise ValueError(f"{path}: missing packaged link target {target}")
            if url.fragment and unquote(url.fragment) not in set(headings(destination.read_text(encoding="utf-8"))):
                raise ValueError(f"{path}: missing section {target}")
            count += 1
    return count


def verify(reproduced):
    manifest = json.loads(Path("MANIFEST.json").read_text(encoding="utf-8"))
    entries = {row["path"]: row for row in manifest["files"]}
    if len(entries) != len(manifest["files"]) or set(entries) != set(inventory()):
        raise ValueError("Manifest inventory differs from expected package contents")
    for name, row in entries.items():
        data = Path(name).read_bytes()
        if (len(data), hashlib.sha256(data).hexdigest()) != (row["bytes"], row["sha256"]):
            raise ValueError(f"Checksum or size differs for {name}")
        if name.endswith(".svg"):
            ElementTree.fromstring(data)
    links = verify_links(entries)
    print(f"Verified {len(entries)} manifest files and {links} local Markdown links")
    if reproduced:
        paths = {"results/proposal_manual_summary.csv": "tables/proposal_manual_summary.csv"}
        paths.update({f"evidence/tables/{name}.csv": f"tables/{name}.csv" for name in TABLES})
        paths.update({name: f"plots/{Path(name).name}" for name in entries
                      if name.endswith(".svg") and "/dev_protocol/" not in name})
        for reference, target in paths.items():
            if Path(reference).read_text(encoding="utf-8") != (reproduced / target).read_text(encoding="utf-8"):
                raise ValueError(f"Reproduced result differs for {reference}")
        print(f"Verified {len(paths)} regenerated tables and plots")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    cmds.add_parser("build").add_argument("--out", type=Path, default=Path("outputs/review-package.zip"))
    cmds.add_parser("verify").add_argument("--reproduced", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.out)
    else:
        verify(args.reproduced)


if __name__ == "__main__":
    main()
