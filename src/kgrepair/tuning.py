"""Paired TRAIN model-selection runs for schema size and extractor prompts."""

import copy
import json
import math
import os
import random
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from . import workflow as w
from .data import load_split, sentences
from .evaluate import aggregate
from .extract import load_raw, relation_groups, run_extract
from .prompt_audit import raw_claims, review_citations
from .schema import load_schema
from .stats import mean_std

SCHEMA_SIZES = (10, 12, 16, 20, 30)
SEEDS = (0, 1, 2, 3, 4)
# Manually written demonstration answers based on the cited TRAIN text.
# The gold labels of these documents are never used to build the demonstrations.
TRAIN_EXAMPLES = (
    (1300, (0,), (('Sanford', 'LOC'), ('York County', 'LOC'), ('United States', 'LOC')),
     ((1, 'P131', 2, (0,)), (1, 'P17', 3, (0,)))),
    (1342, (6,), (('Jeffery', 'PER'), ('U.S.', 'LOC'), ('Sweden', 'LOC')),
     ((1, 'P27', 2, (0,)), (1, 'P27', 3, (0,)))),
    (94, (0, 1), (("Sorry I 'm Late", 'MISC'), ('27 May 2014', 'TIME')),
     ((1, 'P577', 2, (1, 0)),)),
)


def smoke_docs():
    """Keep the wider synthetic schema confined to the tuning smoke."""
    for i, doc in enumerate(w.synthetic_docs()):
        person, country, year = f'Person{i}', f'Country{i}', str(1900 + i)
        doc['sents'].extend([[person, 'was', 'a', 'citizen', 'of', country, '.'],
                             [person, 'was', 'born', 'in', year, '.']])
        doc['vertexSet'].extend([[dict(name=country, type='LOC', sent_id=1, pos=[5, 6])],
                                 [dict(name=year, type='TIME', sent_id=2, pos=[4, 5])]])
        doc['labels'].extend([dict(r='P27', h=0, t=2, evidence=[1]),
                              dict(r='P569', h=0, t=3, evidence=[2])])
        yield doc


def make_samples(doc_count, per_seed, excluded):
    remaining = set(range(doc_count)) - set(excluded)
    if per_seed < 1 or per_seed * len(SEEDS) > len(remaining):
        raise ValueError(f'Cannot draw {len(SEEDS)} disjoint blocks of {per_seed} TRAIN documents.')
    samples = {}
    for seed in SEEDS:
        selected = sorted(random.Random(seed).sample(sorted(remaining), per_seed))
        samples[seed] = selected
        remaining.difference_update(selected)
    return samples


def demonstration_prompt(docs, relations, mode):
    if mode == 'smoke':
        return ('\n\nExample\n[0] Alex was born in Delta .\n'
                'Illustrated output\n{"entities":[{"id":"e1","name":"Alex","type":"PER","mentions":["Alex"]},'
                '{"id":"e2","name":"Delta","type":"LOC","mentions":["Delta"]}],'
                '"triples":[{"head":"e1","relation":"P19","tail":"e2","evidence_ids":[0]}]}\n')

    examples = []
    for doc_id, sentence_ids, entities, triples in TRAIN_EXAMPLES:
        selected = [triple for triple in triples if triple[1] in relations]
        if not selected:
            continue
        source = sentences(docs[doc_id])
        passage = '\n'.join(f'[{i}] {source[sid]}' for i, sid in enumerate(sentence_ids))
        wanted = {endpoint for h, _, t, _ in selected for endpoint in (h, t)}
        if any(entities[i - 1][0] not in passage for i in wanted):
            raise ValueError(f'TRAIN demonstration {doc_id} does not match the pinned text.')
        output = dict(entities=[dict(id=f'e{i}', name=name, type=kind, mentions=[name])
                                for i, (name, kind) in enumerate(entities, 1) if i in wanted],
                      triples=[dict(head=f'e{h}', relation=r, tail=f'e{t}', evidence_ids=ids)
                               for h, r, t, ids in selected])
        examples.append(f'Example passage\n{passage}\nIllustrated output\n{json.dumps(output, ensure_ascii=False)}')
    return ('\n\nThese TRAIN excerpts illustrate selected claims. Extract all supported allowed facts '
            'from the actual input. Sentence IDs are local to each passage.\n\n' + '\n\n'.join(examples) + '\n')


def share_train_data(source, target, checksum):
    """Snapshot the checked corpus at the location used by ordinary workflow runs."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            os.link(source, target)
        except OSError:
            with tempfile.TemporaryDirectory(dir=target.parent) as folder:
                staged = Path(folder) / target.name
                shutil.copyfile(source, staged)
                staged.replace(target)
    if w.sha256_file(target) != checksum:
        raise ValueError(f'TRAIN data checksum mismatch for {target}.')


def prepare_variant(project, experiment, mode, variant, settings, specs, docs, train, checksum, release):
    source_id, pins, dataset = release
    size = len(specs)
    parent = experiment / 'candidates' / f'top_{size}' / variant
    run = parent / mode
    w.save_run_settings(run, mode, settings, dataset, source_id, python_pins=pins)
    w.configure_workflow(settings, dataset, source_id, project)
    share_train_data(train, w.split_path(run, mode, 'train'), checksum)
    directory = run / 'train' / f'top_{size}'
    cfg = w.prepare_candidate(run, mode, directory, docs, specs)
    schema = load_schema(cfg)
    selection = run / 'train' / 'selection.json'
    w.save_input(selection, json.dumps(dict(relations=size, selection_rule='fixed_train_tuning_candidate')).encode())
    return parent, run, cfg, schema, directory / 'tuning_raw.jsonl'


def scores(counts, records, quotes_found):
    cap_reached = sum(r['at_output_cap'] for r in records)
    totals = aggregate(counts)
    raw = totals['edges']
    return dict(raw_predictions=raw, tp_unique=totals['tp_unique'], gold=totals['gold'],
                precision=totals['precision'], recall=totals['recall'], f1=totals['f1'],
                recovered=totals['parse_recovered'], failed=totals['parse_fail'], docs_at_output_cap=cap_reached,
                quotes_found=quotes_found, quote_exists_rate=quotes_found / raw if raw else None,
                request_count=sum(r['request_count'] for r in records),
                outside_group=sum(r['outside_group'] for r in records))


def request_stats(record, output_cap):
    calls = record.get('groups') or [record]
    return dict(request_count=len(calls), outside_group=record.get('group_outside_schema', 0),
                at_output_cap=any(((call.get('usage') or {}).get('completion_tokens') or 0) >= output_cap
                                  for call in calls))


def measure(cfg, schema, docs, ranked, samples, records):
    counts = w.raw_counts_by_doc(cfg, schema, records, docs, set(ranked), restrict_matches=True)
    diagnostics = {i: request_stats(record, cfg['extractor']['max_tokens']) for i, record in records.items()}
    per_seed, population = [], []
    for seed, ids in samples.items():
        claims, quotes = raw_claims(cfg, {i: records[i] for i in ids}, docs)
        population.extend(claims)
        per_seed.append(dict(seed=seed, n_docs=len(ids),
                             **scores([counts[i] for i in ids], [diagnostics[i] for i in ids], quotes)))
    pooled = scores(list(counts.values()), list(diagnostics.values()), sum(row['quotes_found'] for row in per_seed))
    summary = dict(n_seeds=len(samples), n_docs=len(records), **pooled)
    for metric in ('precision', 'recall', 'f1'):
        values = [row[metric] for row in per_seed if math.isfinite(row[metric])]
        summary[f'{metric}_mean'], summary[f'{metric}_sd'] = mean_std(values)
        summary[f'{metric}_defined_seeds'] = len(values)
    return per_seed, summary, population


@contextmanager
def tuning_lock(experiment):
    with (experiment / '.tune.lock').open('a+b') as lock:
        try:
            if os.name == 'nt':
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'Could not lock {experiment}. Check for another tuning process.') from exc
        yield


def tune(args, project, home, model_store, release, prompt_settings):
    experiment = home / args.mode
    experiment.mkdir(parents=True, exist_ok=True)
    with tuning_lock(experiment):
        run_tuning(args, project, experiment, model_store, release, prompt_settings)


def run_tuning(args, project, experiment, model_store, release, prompt_settings):
    mode = args.mode
    sizes = (2, 3) if mode == 'smoke' else SCHEMA_SIZES
    if args.schema_size is not None and args.schema_size not in sizes:
        raise ValueError(f'Choose --schema-size from {sizes} for {mode} tuning.')
    if args.schema_size is not None and args.tune_phase == 'schemas':
        raise ValueError('--schema-size controls the prompt comparison. Use --tune-phase prompts or all.')

    source_id, pins, dataset = release
    w.configure_workflow(prompt_settings['baseline'], dataset, source_id, project)
    train = w.split_path(experiment, mode, 'train')
    if mode == 'smoke' and not train.exists():
        train.parent.mkdir(parents=True, exist_ok=True)
        w.write_json(train, list(smoke_docs()))
    train = w.prepare_split(experiment, mode, 'train')
    checksum = w.sha256_file(train)
    docs = load_split(train)
    per_seed = 2 if mode == 'smoke' else args.train_docs
    excluded = set() if mode == 'smoke' else set(range(25)) | {example[0] for example in TRAIN_EXAMPLES}
    samples = make_samples(len(docs), per_seed, excluded)
    ids = {i for block in samples.values() for i in block}
    ranked, frequencies = w.rank_train_relations(docs)
    available = w.relation_specs(ranked[:max(sizes)])
    if len(available) < max(sizes):
        raise ValueError('The pinned TRAIN corpus has too few ranked relation types.')
    variants = [*prompt_settings, 'evidence_fewshot', 'evidence_grouped']
    plan = dict(source_id=source_id, python_pins=pins, data_sha256=checksum, model=w.MODEL_DIGESTS,
                schema_sizes=sizes, schema_prompt='baseline', prompt_variants=variants,
                docs_by_seed=samples, excluded_doc_ids=sorted(excluded),
                base_settings=prompt_settings['baseline']['base_config'],
                prompts={name: cfg['prompts'] for name, cfg in prompt_settings.items()},
                dev_profiles=prompt_settings['baseline']['dev_profiles'])
    w.save_input(experiment / 'tuning_plan.json', json.dumps(plan, ensure_ascii=False, indent=2).encode())
    w.record_runtime(experiment, 'tune', python_pins=pins)

    models_ready = False

    def run_phase(candidates, report, variant_field, title, *, prepare_profiles=False):
        nonlocal models_ready
        report.mkdir(parents=True, exist_ok=True)
        metrics, summaries, claims = [], [], {}
        progress = w.Progress(title, 'document runs')
        cached_by_candidate = {}
        total = len(candidates) * len(ids)
        for index, (name, variant, size) in enumerate(candidates):
            specs = available[:size]
            relation_ids = {spec['id'] for spec in specs}
            settings = copy.deepcopy(prompt_settings.get(variant, prompt_settings['evidence']))
            settings.update(prompt_variant=variant, train=dict(relation_counts=[size], docs=per_seed, fixed_schema=True))
            if variant == 'evidence_fewshot':
                key = settings['base_config']['extractor']['prompt_file']
                settings['prompts'][key] += demonstration_prompt(docs, relation_ids, mode)
            elif variant == 'evidence_grouped':
                settings['base_config']['extractor']['relation_groups'] = 2
            parent, run, cfg, schema, raw = prepare_variant(
                project, experiment, mode, variant, settings, specs, docs, train, checksum, release
            )
            group_ids = [list(group['relations']) for group in relation_groups(cfg, schema)]
            w.save_input(raw.parent / 'relation_groups.json', json.dumps(group_ids, indent=2).encode())
            cached = load_raw(raw) if raw.is_file() else {}
            if set(cached) - ids:
                raise ValueError(f'{raw} contains records outside the fixed TRAIN selection.')
            if not models_ready and any(i not in cached or cached[i].get('error') or cached[i].get('raw') is None
                                        for i in ids):
                w.start_models(mode, model_store, cfg['extractor']['model'], run=experiment, stage='tune')
                models_ready = True
            w.print_step(f'{title} {index + 1}/{len(candidates)}: {name}')

            def update(done, _, n_cached):
                cached_by_candidate[name] = n_cached
                progress(index * len(ids) + done, total, sum(cached_by_candidate.values()), detail=str(name))

            run_extract(cfg, 'train', None, 0, raw, log=w.print_step, progress=update, doc_ids=ids)
            records = load_raw(raw)
            if set(records) != ids or any(r.get('error') or r.get('raw') is None for r in records.values()):
                raise RuntimeError(f'Incomplete model requests in {raw}. Repeat the command to resume.')
            per_seed_metrics, summary, claims[name] = measure(cfg, schema, docs, ranked, samples, records)
            metadata = {variant_field: name}
            if variant_field != 'relations':
                metadata['relations'] = size
            metadata['schema_coverage_train'] = sum(frequencies[r] for r in relation_ids) / frequencies.total()
            metrics.extend({**metadata, **row} for row in per_seed_metrics)
            summaries.append({**metadata, **summary, 'run_dir': parent.relative_to(experiment).as_posix()})
            if prepare_profiles:
                w.prepare_dev_profiles(run, docs)
        w.write_csv(report / 'by_seed.csv', metrics)
        w.write_csv(report / 'summary.csv', summaries)
        review_citations(report, claims, len(ids), variant_field=variant_field)
        w.print_step('TRAIN metrics:', report / 'summary.csv')
        return [row for row in summaries if math.isfinite(row['f1'])]

    schema_report = experiment / 'schemas'
    pointer = schema_report / 'selection.json'
    if args.tune_phase in ('all', 'schemas'):
        results = run_phase([(n, 'baseline', n) for n in sizes], schema_report, 'relations', 'Schema comparison')
        eligible = [row for row in results if row['relations'] <= 20]
        if not eligible:
            raise RuntimeError('No proposal-range schema has a measurable F1.')

        def schema_rank(row):
            return row['f1'], -row['relations']

        chosen = max(eligible, key=schema_rank)
        best = max(results, key=schema_rank)
        w.write_json(pointer, dict(selected_schema_size=chosen['relations'], best_overall_schema_size=best['relations'],
                                   rule='Highest pooled raw F1 in the proposal range; smaller schema breaks ties.'))
        w.print_step(f"Selected schema: {chosen['relations']} (best over all sizes: {best['relations']}).")
    if args.tune_phase == 'schemas':
        return

    size = args.schema_size
    if size is None:
        if not pointer.is_file():
            raise FileNotFoundError('Run the schema phase first or supply --schema-size.')
        size = json.loads(pointer.read_text(encoding='utf-8'))['selected_schema_size']
    report = experiment / 'prompts' / f'top_{size}'
    results = run_phase([(name, name, size) for name in variants], report, 'prompt', 'Prompt comparison',
                        prepare_profiles=True)
    if not results:
        raise RuntimeError('No prompt has a measurable F1.')
    best = max(results, key=lambda row: (row['f1'], row['f1_mean']))
    w.write_json(report / 'selection.json', dict(recommended_prompt=best['prompt'], schema_size=size,
                                                run_dir=best['run_dir'], rule='Highest pooled raw F1, then mean F1.'))
    w.print_step('Best prompt by automatic TRAIN scores:', best['prompt'])
    w.print_step('Candidate workflow --run-dir:', experiment / best['run_dir'])
