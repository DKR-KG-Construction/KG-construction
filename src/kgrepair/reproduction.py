"""Recompute the archived benchmark without Ollama or new human labels."""

from collections import Counter
import csv
import importlib.metadata
import json
import math
from pathlib import Path
from zipfile import ZipFile

from . import workflow as w
from .extract import export_triples
from .workflow_cli import project_release


EXPERIMENT = Path('outputs/tuning/full')
FINAL_RUN = EXPERIMENT / 'candidates/top_10/evidence_fewshot/full'
EVIDENCE_DIRS = (EXPERIMENT, Path('data/runs/tuning/full'), Path('data/Re-DocRED'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def unpack_evidence(root):
    package = root / 'data/evidence/final_run.zip'
    expected = package.with_suffix('.sha256').read_text(encoding='ascii').strip()
    if w.sha256_file(package) != expected:
        raise ValueError(f'Checksum mismatch for {package}. Restore it from the repository.')
    with ZipFile(package) as archive:
        for item in archive.infolist():
            path = Path(item.filename)
            if path.anchor or '..' in path.parts or '\\' in item.filename or not any(
                parent in path.parents for parent in EVIDENCE_DIRS
            ):
                raise ValueError(f'Invalid path in evidence archive: {item.filename}')
            destination = root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            w.save_input(destination, archive.read(item))


def verify_table(expected, actual):
    baseline, replay = read_csv(expected), read_csv(actual)
    if len(baseline) != len(replay) or not baseline:
        raise ValueError(f'Result row count differs from {expected}.')
    for saved, calculated in zip(baseline, replay):
        for key, value in saved.items():
            actual_value = calculated[key]
            if value == actual_value:
                continue
            try:
                matched = math.isclose(float(value), float(actual_value), abs_tol=1e-12)
            except ValueError:
                matched = False
            if not matched:
                raise ValueError(f'Replay differs in {expected.name}/{key}: {value} vs {actual_value}')


def parsing_impact(results):
    """Join parsing with actual graph coverage, including documents with zero outputs."""
    counts = {int(row['doc_id']): row for row in read_csv(results / 'per_doc.csv') if row['config'] == 'raw'}
    statuses = read_csv(results / 'parsing_by_doc.csv')
    for row in read_csv(results / 'parsing_summary.csv'):
        selected = [counts[int(doc['doc_id'])] for doc in statuses if doc['parse_status'] == row['parse_status']]
        matched = sum(int(doc['tp_unique']) for doc in selected)
        eligible = sum(int(doc['gold']) for doc in selected)
        yield dict(**row, raw_edges=sum(int(doc['edges']) for doc in selected),
                   raw_gold_matches=matched, raw_recall=matched / eligible if eligible else None)


def paired_manual(sample):
    key = json.loads((sample / 'key.json').read_text(encoding='utf-8'))
    labels = {row['item_id']: row['label'] for row in read_csv(sample / 'annotator1.csv')}
    for before, after in (('C', 'C+S'), ('C+S', 'C+S+P')):
        pool = [item for item in key['items'] if before in item['sampled_for_stages']]
        initial = Counter(labels[item['item_id']] for item in pool)
        kept = Counter(labels[item['item_id']] for item in pool if item['kept_by_stage'][after])
        yield dict(before=before, after=after, sample_size=len(pool),
                   initial_correct=initial['correct'], initial_incorrect=initial['incorrect'],
                   initial_uncertain=initial['uncertain'], kept_correct=kept['correct'],
                   kept_incorrect=kept['incorrect'], kept_uncertain=kept['uncertain'],
                   removed_correct=initial['correct'] - kept['correct'],
                   removed_incorrect=initial['incorrect'] - kept['incorrect'])


def run(root):
    source_id, pins, _ = project_release()
    for pin in pins:
        name, version = pin.split('==', 1)
        if importlib.metadata.version(name) != version:
            raise ValueError(f'Expected {pin}. Install requirements.txt or remove --no-install.')
    unpack_evidence(root)
    run_dir = root / FINAL_RUN
    w.SOURCE_ID = source_id
    w.record_runtime(run_dir, 'reproduction', python_pins=pins)
    cfg, raw, sample, report = w.test_setup(run_dir, 'full', allow_generation=False)
    export_triples(raw)
    w.evaluate_test(cfg, raw, sample, report, prepare_reviews=False)
    _, support, manifest = w.score_outputs(cfg, raw, sample, report)
    if support is None:
        raise ValueError('The retained TEST citation audit is incomplete.')
    results = report / 'results'
    w.write_csv(results / 'test_parse_quality.csv', list(parsing_impact(results)))
    w.write_csv(results / 'test_paired_manual.csv', list(paired_manual(sample)))
    w.evidence_manifest(cfg, raw, sample, report)

    published = root / 'results'
    verify_table(published / 'proposal_manual_summary.csv', results / 'proposal_manual_summary.csv')
    for name in ('auto_metrics.csv', 'auto_summary.csv', 'test_parse_quality.csv', 'test_paired_manual.csv'):
        verify_table(published / 'test' / name, results / name)
    verify_table(published / 'test/support_metrics.csv', report / 'provenance/support_metrics.csv')
    print(f'Verified the final s_relaxed TEST tables. Results: {results}', flush=True)
    print(f'Evidence manifest: {manifest}', flush=True)


def main():
    try:
        run(Path(__file__).resolve().parents[2])
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == '__main__':
    main()
