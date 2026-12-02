"""Separate experiment data from its reports while supporting frozen legacy runs."""

import json


VERSION = 2


def legacy_layout(run):
    lock = run / 'run_lock.json'
    return lock.is_file() and json.loads(lock.read_text(encoding='utf-8')).get('layout', 1) == 1


def report_root(run):
    return next((parent for parent in run.parents if parent.name == 'outputs'), None)


def run_data(run):
    root = report_root(run)
    if root is None:
        return run.parent / 'data' / run.name
    return root.parent / 'data' / 'runs' / run.relative_to(root)


def split_file(run, mode, split):
    if split not in {'train', 'dev', 'test'}:
        raise ValueError(f'Unknown dataset split: {split}')
    filename = f'{split}.json' if mode == 'smoke' else f'{split}_revised.json'
    if legacy_layout(run):
        return run / 'data' / filename
    root = report_root(run)
    if mode == 'full' and root is not None:
        return root.parent / 'data' / 'Re-DocRED' / filename
    return run_data(run) / 'datasets' / filename


def training_raw(run, directory, filename='train.jsonl'):
    if legacy_layout(run):
        return directory / filename
    return run_data(run) / 'raw' / directory.relative_to(run) / filename
