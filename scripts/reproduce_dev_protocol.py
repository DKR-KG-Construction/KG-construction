"""Verify DEV protocol tables and scores from saved local model responses."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from score_dev_protocol import score


RUNS = {
    "dev_protocol_separate_pilot": ("separate", "dev_smoke", 5),
    "dev_protocol_paired_fresh": ("paired", "dev_protocol_fresh", 3),
    "dev_protocol_separate_fresh": ("separate", "dev_protocol_fresh", 3),
}


def run(script, *args):
    subprocess.run([sys.executable, f"scripts/{script}.py", *map(str, args)], check=True)


def verify(out):
    out.mkdir(exist_ok=False, parents=True)
    for name, (protocol, raw, count) in RUNS.items():
        original = Path("results") / name
        replay = out / name
        replay.mkdir()
        for path in [original / "manifest.json", *original.glob("*_cache.jsonl")]:
            shutil.copyfile(path, replay / path.name)
        run("compare_judge_options", "--protocol", protocol, "--raw", f"outputs/raw/{raw}.jsonl",
            "--n-docs", count, "--out", replay.resolve(), "--offline")
        for name in ("automatic_summary.csv", "per_doc.csv", "claims.csv", "human_review.csv"):
            if (replay / name).read_bytes() != (original / name).read_bytes():
                raise ValueError(f"Replay differs: {original / name}")
    for cohort, paired, separate, scope, reference in (
            ("pilot", Path("results/dev_judge_smoke_v3"), out / "dev_protocol_separate_pilot",
             "Five inspected DEV documents (IDs 0–4)", "dev_provisional_reference.csv"),
            ("fresh", out / "dev_protocol_paired_fresh", out / "dev_protocol_separate_fresh",
             "Three fresh DEV documents (IDs 5–7)", "dev_fresh_provisional_reference.csv")):
        dest = out / cohort
        run("plot_dev_protocol", paired, separate, "--out", dest, "--scope", scope)
        scores = {"paired": score(paired, Path("evidence") / reference),
                  "separate": score(separate, Path("evidence") / reference)}
        (dest / "scores.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
        for name in ("frontier.csv", "frontier.svg", "scores.json"):
            expected = Path("evidence/dev_protocol") / cohort / name
            if (dest / name).read_text(encoding="utf-8") != expected.read_text(encoding="utf-8"):
                raise ValueError(f"Reproduced DEV evidence differs: {expected}")
    print("Verified all new DEV verdicts, counts, frontiers and provisional scores")

    freeze = json.loads(Path("evidence/grounded_validation_freeze.json").read_text(encoding="utf-8"))
    inputs = json.loads(Path("evidence/grounded_validation_inputs.json").read_text(encoding="utf-8"))
    for file, digest in {**freeze["files"], **inputs}.items():
        if hashlib.sha256(Path(file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Grounded validation freeze differs: {file}")
    for cohort, raw, count, reference in (
            ("pilot", "dev_smoke", 5, "dev_provisional_reference.csv"),
            ("fresh", "dev_protocol_fresh", 3, "dev_fresh_provisional_reference.csv"),
            ("validation", "dev_grounded_validation", 4, "dev_grounded_validation_reference.csv")):
        original = Path("results") / f"dev_grounded_{cohort}"
        replay = out / original.name
        replay.mkdir()
        for name in ("manifest.json", "document_cache.jsonl", "quote_cache.jsonl"):
            shutil.copyfile(original / name, replay / name)
        raw_path = Path("outputs/raw") / f"{raw}.jsonl"
        run("compare_judge_options", "--protocol", "grounded", "--raw", raw_path,
            "--n-docs", count, "--out", replay.resolve(), "--offline")
        for name in ("automatic_summary.csv", "per_doc.csv", "claims.csv", "human_review.csv"):
            if (replay / name).read_bytes() != (original / name).read_bytes():
                raise ValueError(f"Grounded replay differs: {original / name}")
        veto = out / f"dev_grounded_veto_{cohort}"
        run("evaluate_grounded_veto", replay, raw_path, Path("evidence") / reference, veto)
        for name in ("summary.json", "sources.csv"):
            if (veto / name).read_text(encoding="utf-8") != (Path("results") / veto.name / name).read_text(encoding="utf-8"):
                raise ValueError(f"Consensus replay differs: {veto.name}/{name}")
        if cohort == "validation":
            scored = score(replay, Path("evidence") / reference)
            if scored != json.loads(Path("evidence/grounded_validation_scores.json").read_text(encoding="utf-8")):
                raise ValueError("Grounded validation reference scores differ")
    print("Verified the grounded validation freeze and all grounded and consensus results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    verify(parser.parse_args().out)
