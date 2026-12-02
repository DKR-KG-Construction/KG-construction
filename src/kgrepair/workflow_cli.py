"""Command line access to the experiment workflow."""

import hashlib
import json
import shutil
import tempfile
from importlib import metadata
from pathlib import Path

from . import workflow as w
from .config import load_config, rpath
from .data import load_split
from .extract import load_raw
from .layout import training_raw

PROJECT = Path(__file__).resolve().parents[2]
# These releases use the same extractor fingerprints, dataset pins and evaluation rules.
RESUMABLE_SOURCES = (
    'b28f5c1724ae525a0446bc4856c7d1568d5471c881b5ed385bb0fcf6b9766502',  # frozen final evidence
    '9f95102c4fc9b4ff2ab7a87bd173f336a1b4d71fc88396720e3ad709eed94a6c',  # a380a9e final workflow
    '21a2e52aa8970c73daf355b1b2652a3729c93b0f400c165f983291355eefed3b',  # e706f5b five-block tuning
    'b821945a32909cbcc34a1a20a25d27e55dd52e9aadf7c179e5ed590b746bc482',  # 42074a3 raw TRAIN citation audit
    '530a83ad9166895498e67be0619eafa8e7ee9962ec06fe1d9224769772f8b289',  # a90b6b6 raw TEST extraction
    'b3a96aaf5899f3ec29286d3e841c5fe7a29d9e89f19806027ec73fce7025b5a2',  # 9ad677c fixed schema
    'd9a1c7fd44c0b5045ea3d2cf34ad4f05e2805f051bf70d6012da88f3297d79db',  # d6c4399 prompt comparison
)


def add_arguments(parser):
    parser.add_argument('--stage', required=True, choices=(
        'doctor', 'smoke', 'setup', 'data', 'pilot', 'train', 'compare-prompts', 'tune', 'extract', 'evaluate',
        'freeze', 'score', 'replay'))
    parser.add_argument('--mode', choices=('smoke', 'full'), default='full')
    parser.add_argument('--with-ollama', action='store_true',
                        help='With --stage smoke, also check live Ollama extraction on three fixture documents.')
    parser.add_argument('--run-dir', type=Path,
                        help='Directory for the run. Defaults to outputs/workflow, or outputs/tuning for tune.')
    parser.add_argument('--split', choices=('train', 'dev', 'test'),
                        help='Choose the data split for data, extract or evaluate.')
    parser.add_argument('--prompt', choices=w.PROMPT_VARIANTS, default='baseline', help='Extractor prompt for setup.')
    parser.add_argument('--train-docs', type=int, default=w.DEFAULT_TRAIN_DOCS,
                        help='Leading TRAIN documents per candidate, or documents per seed in tune (default: %(default)s).')
    parser.add_argument('--relation-counts', type=int, nargs='+', default=list(w.DEFAULT_RELATION_COUNTS),
                        help='Candidate sizes for setup (default: %(default)s). Supply one size for compare-prompts.')
    parser.add_argument('--fixed-schema', action='store_true',
                        help='At full setup, prepare the specified single schema size without TRAIN inference.')
    parser.add_argument('--tune-phase', choices=('all', 'schemas', 'prompts'), default='all',
                        help='TRAIN tuning phase to run with --stage tune.')
    parser.add_argument('--schema-size', type=int,
                        help='Schema size for the prompt phase of tune. Defaults to the automatic schema selection.')
    parser.add_argument('--dev-mode', choices=('compare', 'single'), default='compare')
    parser.add_argument('--profile', default='default', help='Profile to evaluate in DEV single mode.')
    parser.add_argument('--combination', default='C+S', help='C/S/P combination in DEV single mode.')
    parser.add_argument('--cached-only', action='store_true',
                        help='Evaluate TEST from its existing raw and judge caches, without Ollama.')
    parser.add_argument('--archive', type=Path, help='Unpacked historical package or complete portable run for replay.')


def project_release():
    requirements = PROJECT / 'requirements.txt'
    sources = sorted((PROJECT / 'src/kgrepair').glob('*.py')) + [requirements, PROJECT / 'scripts/CHECKSUMS.sha256',
                                                             PROJECT / 'scripts/download_data.sh']
    sources.extend(path for path in (PROJECT / 'prompts').rglob('*') if path.suffix in {'.txt', '.json'})
    inventory = {p.relative_to(PROJECT).as_posix(): p.read_text(encoding='utf-8') for p in sources}
    source_id = hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
    pins = [line for line in requirements.read_text(encoding='utf-8').splitlines() if line and not line.startswith('#')]
    return source_id, pins, w.dataset_release(PROJECT)


def doctor(pins):
    print('NVIDIA GPU (name, total VRAM, free VRAM, driver):', w.gpu_details() or 'unavailable')
    print('Ollama executable:', shutil.which('ollama') or 'unavailable')
    print('Required Ollama version:', w.OLLAMA_VERSION)
    if w.ollama_ready():
        print('Active Ollama:', w.ollama_api('version')['version'])
        tags = {item['name']: item['digest'].removeprefix('sha256:') for item in w.ollama_api('tags')['models']}
        for model, expected in w.MODEL_DIGESTS.items():
            print(model, 'verified' if tags.get(model) == expected else 'missing' if model not in tags else 'digest mismatch')
    else:
        print('Ollama service: unavailable at 127.0.0.1:11434')
    print('Python:', w.platform.python_version())
    mismatches = []
    for pin in pins:
        name, expected = pin.split('==', 1)
        try:
            current = metadata.version(name)
        except metadata.PackageNotFoundError:
            current = 'missing'
        if current != expected:
            mismatches.append(f'{name}: {current}, expected {expected}')
    print('Python package lock:', '\n'.join(mismatches) if mismatches else 'all pinned versions match')


def build_run_settings(args, variants):
    base = load_config(args.config)
    extractor_file = base['extractor']['prompt_file']
    extractor = rpath(base, extractor_file).read_text(encoding='utf-8')
    judge = {base['judge'][field]: rpath(base, base['judge'][field]).read_text(encoding='utf-8')
             for field in ('prompt_file', 'claim_prompt_file') if field in base['judge']}
    settings = {}
    for variant in variants:
        if variant == 'baseline':
            prompt = extractor
        else:
            template = PROJECT / 'prompts/extraction' / f'{variant}.txt'
            prompt = template.read_text(encoding='utf-8').replace('{{BASELINE}}', extractor)
        settings[variant] = w.build_settings(base, {extractor_file: prompt, **judge}, variant,
                                             args.relation_counts, args.train_docs, w.DEV_PROFILES)
    return settings


def train_run(run, mode, docs=None):
    if docs is None:
        docs = load_split(w.prepare_split(run, mode, 'train'))
    rows = w.select_train(run, mode, docs=docs)
    w.prepare_dev_profiles(run, docs)
    return rows


def compare_prompts(args, home, release):
    from .prompt_audit import raw_claims, review_citations

    if args.mode != 'full':
        raise ValueError('Use full mode to compare extractor prompts on Re-DocRED.')
    if len(args.relation_counts) != 1 or not 1 <= args.relation_counts[0] <= 20:
        raise ValueError('Supply one relation count from 1 to 20, for example --relation-counts 12.')
    source_id, pins, data_release = release
    settings_by_prompt = build_run_settings(args, w.PROMPT_VARIANTS)
    runs = {prompt: home / prompt / 'full' for prompt in settings_by_prompt}
    for prompt, settings in settings_by_prompt.items():
        run = runs[prompt]
        if (run / 'run_lock.json').is_file():
            saved, _ = w.load_run_settings(run, 'full', source_id, compatible_sources=RESUMABLE_SOURCES)
            if saved != settings:
                raise ValueError(f'Saved settings differ in {run}. Use the original size and document count or a new run directory.')
        else:
            w.save_run_settings(run, 'full', settings, data_release, source_id, python_pins=pins)

    w.configure_workflow(settings_by_prompt['baseline'], data_release, source_id, PROJECT)
    train_path = w.prepare_split(runs['baseline'], 'full', 'train')
    docs = load_split(train_path)
    rows, claims = [], {}
    request_failed = False
    for index, (prompt, settings) in enumerate(settings_by_prompt.items(), 1):
        run = runs[prompt]
        w.print_step(f'Prompt {index}/{len(runs)} ({prompt}): {run}')
        w.configure_workflow(settings, data_release, source_id, PROJECT)
        if prompt != 'baseline':
            path = w.split_path(run, 'full', 'train')
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=path.parent) as directory:
                    staged = Path(directory) / path.name
                    shutil.copyfile(train_path, staged)
                    staged.replace(path)
            w.prepare_split(run, 'full', 'train')
        w.record_runtime(run, 'train')
        row, = train_run(run, 'full', docs)
        cfg = w.selected_config(run)
        records = load_raw(training_raw(run, Path(cfg['_root'])))
        if set(records) != set(range(args.train_docs)):
            raise ValueError(f'{run} has raw records outside the shared TRAIN sample or is incomplete.')
        request_failed |= any(record.get('error') for record in records.values())
        claims[prompt], quote_count = raw_claims(cfg, records, docs)
        n_predictions = len(claims[prompt])
        rows.append(dict(prompt=prompt, train_docs=args.train_docs, **row, raw_predictions=n_predictions,
                         quotes_found=quote_count, quote_exists_rate=quote_count / n_predictions if n_predictions else None))

    report = home / 'full' / 'prompt_comparison.csv'
    w.write_csv(report, rows)
    print('Prompt comparison:', report)
    if request_failed:
        print('Some model requests failed. Repeat the command to retry those documents before the citation audit.')
    else:
        review_citations(report.parent, claims, args.train_docs)


def run_workflow(args):
    if args.with_ollama and args.stage != 'smoke':
        raise ValueError('--with-ollama requires --stage smoke.')
    if args.stage != 'tune' and (args.schema_size is not None or args.tune_phase != 'all'):
        raise ValueError('--schema-size and --tune-phase apply to --stage tune.')
    if args.fixed_schema and (args.stage != 'setup' or args.mode != 'full' or len(args.relation_counts) != 1
                              or not 1 <= args.relation_counts[0] <= 20):
        raise ValueError('--fixed-schema requires full setup and one relation count from 1 to 20.')
    release = project_release()
    source_id, pins, data_release = release
    if args.stage == 'doctor':
        doctor(pins)
        return
    mode = 'smoke' if args.stage == 'smoke' else args.mode
    home = (args.run_dir or Path('outputs/tuning' if args.stage == 'tune' else 'outputs/workflow')).resolve()
    run = home / mode
    if args.stage == 'tune':
        from .tuning import tune
        tune(args, PROJECT, home, release, build_run_settings(args, w.PROMPT_VARIANTS))
        return
    if args.stage == 'compare-prompts':
        compare_prompts(args, home, release)
        return
    if args.stage in {'setup', 'smoke'}:
        settings = build_run_settings(args, (args.prompt,))[args.prompt]
        if args.fixed_schema:
            settings['train']['fixed_schema'] = True
        w.save_run_settings(run, mode, settings, data_release, source_id, python_pins=pins)
    elif args.stage == 'replay':
        if args.archive is None:
            raise ValueError('--stage replay requires --archive pointing to the original files.')
        run.mkdir(parents=True, exist_ok=True)
        w.SOURCE_ID = source_id
        w.record_runtime(run, 'replay', python_pins=pins)
        cfg, raw, sample, output = w.test_setup(run, 'full', args.archive.resolve())
        w.evaluate_test(cfg, raw, sample, output)
        _, _, manifest = w.score_outputs(cfg, raw, sample, output)
        print('Evidence:', manifest)
        return
    else:
        settings, _ = w.load_run_settings(run, mode, source_id, compatible_sources=RESUMABLE_SOURCES)

    w.configure_workflow(settings, data_release, source_id, PROJECT)
    w.record_runtime(run, args.stage)
    print('Run:', run)

    def evaluate_test(cache_only=False):
        cfg, raw, sample, output = w.test_setup(run, mode, allow_generation=not cache_only)
        w.evaluate_test(cfg, raw, sample, output)
        if mode == 'smoke':
            w.fill_smoke_labels(cfg, sample, output)
        _, _, manifest = w.score_outputs(cfg, raw, sample, output)
        print('Evidence:', manifest)

    if args.stage == 'setup':
        if args.fixed_schema:
            w.prepare_fixed_schema(run, args.relation_counts[0])
        return
    if args.stage == 'data':
        for split in (args.split,) if args.split else ('train', 'dev', 'test'):
            print(w.prepare_split(run, mode, split))
    elif args.stage == 'pilot':
        w.pilot(run, mode)
    elif args.stage == 'train':
        train_run(run, mode)
    elif args.stage == 'extract':
        if args.split == 'dev':
            w.extract_dev(run, mode)
        elif args.split == 'test':
            _, raw = w.extract_test_baseline(run, mode, allow_early=True)
            print('TEST raw cache:', raw)
        else:
            raise ValueError('Choose --split dev or --split test. Use pilot or train for TRAIN extraction.')
    elif args.stage == 'evaluate':
        if args.split == 'dev':
            if args.cached_only:
                raise ValueError('--cached-only applies to TEST evaluation. For CPU DEV evaluation select a profile without the judge.')
            job = w.evaluate_dev(run, mode, args.dev_mode, args.profile, args.combination)
            print('DEV comparison:', job / 'comparison.csv')
        elif args.split == 'test':
            evaluate_test(args.cached_only)
        else:
            raise ValueError('Choose --split dev or --split test.')
    elif args.stage == 'freeze':
        w.freeze_decision(run, mode)
    elif args.stage == 'score':
        cfg, raw, sample, output = w.test_setup(run, mode, allow_generation=False)
        _, _, manifest = w.score_outputs(cfg, raw, sample, output)
        print('Evidence:', manifest)
    elif args.stage == 'smoke':
        if args.with_ollama:
            w.ollama_smoke(run)
        w.pilot(run, mode)
        train_run(run, mode)
        w.extract_dev(run, mode)
        if not (run / 'test_selection.json').exists():
            w.evaluate_dev(run, mode)
            w.freeze_decision(run, mode)
        evaluate_test()
