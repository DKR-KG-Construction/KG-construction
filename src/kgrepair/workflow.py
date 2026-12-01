"""Shared experiment stages for the command line and the Colab notebooks."""

import copy
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from html import escape
from importlib import metadata
from pathlib import Path
from statistics import mean, median, quantiles
from urllib.error import URLError
from urllib.request import urlopen

import yaml

from .annotate import sample_proposal_annotation, score_proposal_annotation
from .config import load_config, rpath
from .data import gold_triples, load_split, sentences
from .evaluate import aggregate, eval_doc, evaluate_all, raw_correct
from .extract import fingerprint, load_raw, run_extract, validate_test_raw
from .freeze import assert_test_frozen, freeze_test_configuration
from .judge import Judge
from .matching import map_entities
from .pipeline import FLAGS_BY_NAME, DocRun
from .repair import provenance_rule
from .schema import build_schema, load_schema

REPO = Path(__file__).resolve().parents[2]
SOURCE_ID = None
COLAB_RUNTIME = False

OLLAMA_VERSION = '0.13.5'
OLLAMA_RELEASE_SHA256 = '41fb93ff8be35e4d2d22bafd1c42b487efb15b766076d976766bd1ee4db3f8e2'
MODEL_DIGESTS = {
    'qwen2.5:3b': '357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b',
    'llama3.2:3b': 'a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72',
}
DEFAULT_RELATION_COUNTS = tuple(range(10, 21, 2))
DEFAULT_TRAIN_DOCS = 25
PROMPT_VARIANTS = ('baseline', 'compact', 'context', 'evidence')
EXTRA_RELATIONS = {
    'P527': ('has part', 'head includes tail as a part'),
    'P361': ('part of', 'head is a part of tail'),
    'P1001': ('applies to jurisdiction', 'head applies in the jurisdiction tail'),
    'P1344': ('participant in', 'head took part in event tail'),
    'P710': ('participant', 'event head involved participant tail'),
    'P571': ('inception', 'head was established or began on date tail'),
    'P30': ('continent', 'head is located on continent tail'),
    'P3373': ('sibling', 'person head and person tail share at least one parent'),
    'P40': ('child', 'person head is a parent of person tail'),
    'P1441': ('present in work', 'character, fictionalized person, or place head appears in the narrative of work tail'),
    'P26': ('spouse', 'person head is or was married to person tail'),
    'P607': ('conflict', 'person, group, or country head participated in military conflict tail'),
    'P155': ('follows', 'head comes immediately after tail in the same series'),
    'P156': ('followed by', 'tail comes immediately after head in the same series'),
    'P69': ('educated at', 'person head attended educational institution tail'),
    'P50': ('author', 'written work head was authored by person or organization tail'),
}
DEV_PROFILES = {
    'default': {'config': 'all', 'overrides': {}},
    'c_exact': {'config': 'C+S', 'overrides': {'c': {'containment': False}}},
    'c_same_type': {'config': 'C+S', 'overrides': {'c': {'exact_same_type': True}}},
    's_structure': {'config': 'C+S', 'overrides': {'s': {'check_type_pairs': False}}},
    's_relaxed': {'config': 'C+S', 'overrides': {'schema': {'min_pair_count': 2, 'min_pair_share': 0.0}}},
    's_strict': {'config': 'C+S', 'overrides': {'schema': {'min_pair_count': 10}}},
    'p_sentence': {'config': 'C+S+P', 'overrides': {'p': {'require_claimed_sentence': True}}},
    'p_endpoints': {'config': 'C+S+P', 'overrides': {'p': {'require_endpoints_in_quote': True}}},
    'p_semantic': {'config': 'C+S+P', 'overrides': {'judge': {'enabled': True}}},
}


def configure_workflow(settings, data_release, source_id, runtime_root, *, colab=False):
    global REPO, SOURCE_ID, NOTEBOOK_DATA_RELEASE, COLAB_RUNTIME
    global NOTEBOOK_BASE_CONFIG, NOTEBOOK_PROMPTS, NOTEBOOK_TRAIN, NOTEBOOK_DEV_PROFILES
    REPO = Path(runtime_root)
    REPO.mkdir(parents=True, exist_ok=True)
    SOURCE_ID = source_id
    NOTEBOOK_DATA_RELEASE = data_release
    COLAB_RUNTIME = colab
    NOTEBOOK_BASE_CONFIG = settings['base_config']
    NOTEBOOK_PROMPTS = settings['prompts']
    NOTEBOOK_TRAIN = settings['train']
    NOTEBOOK_DEV_PROFILES = settings['dev_profiles']


def check_mode(mode):
    if mode not in {'smoke', 'full'}:
        raise ValueError("MODE must be 'smoke' or 'full'.")


def print_step(*args):
    print(*args, flush=True)


def format_duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours}h {minutes:02d}m {seconds:02d}s' if hours else f'{minutes}m {seconds:02d}s'


class Progress:
    """Show one live progress bar per phase, with a console fallback."""

    def __init__(self, label, unit='documents'):
        self.label = label
        self.unit = unit
        self.started = None
        self.last_update = None
        self.last_detail = None
        self.handle = None
        self.display = None
        try:
            from IPython import get_ipython
            from IPython.display import HTML, display
        except ImportError:
            return
        if getattr(get_ipython(), 'kernel', None) is not None:
            self.display = display
            self.html = HTML

    def __call__(self, done, total, cached=0, *, detail=''):
        now = time.monotonic()
        if self.started is None:
            self.started = now
        if (self.last_update is not None and now - self.last_update < 0.5
                and detail == self.last_detail and done < total):
            return
        self.last_update, self.last_detail = now, detail
        elapsed = now - self.started
        percent = 100 * done / total if total else 100
        status = f'{percent:.1f}% · {done}/{total} {self.unit} · Elapsed {format_duration(elapsed)}'
        if cached:
            status += f' · {cached} cached'
        if done >= total:
            status += ' · Complete'
        elif done > cached:
            eta = elapsed / (done - cached) * (total - done)
            status += f' · ETA ~{format_duration(eta)}'
        else:
            status += ' · ETA pending first result'
        label = f'{self.label} · {detail}' if detail else self.label
        if self.display is None:
            print_step(f'{label}: {status}'.replace(' · ', ' | '))
            return
        content = self.html(f'<div><strong>{escape(label)}</strong> · {escape(status)}<br>'
                            f'<progress value="{done if total else 1}" max="{total or 1}" '
                            f'style="width: min(100%, 44em);"></progress></div>')
        if self.handle is None:
            self.handle = self.display(content, display_id=True)
        else:
            self.handle.update(content)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    temporary.replace(path)


def save_input(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f'{path} already belongs to a different experiment. Use a new run folder.')
    else:
        path.write_bytes(content)


def sha256_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dataset_release(project):
    download_script = (project / 'scripts/download_data.sh').read_text(encoding='utf-8')
    commit = next(line.removeprefix('COMMIT=') for line in download_script.splitlines() if line.startswith('COMMIT='))
    hashes = (project / 'scripts/CHECKSUMS.sha256').read_text(encoding='utf-8').splitlines()
    return commit, dict(line.split()[::-1] for line in hashes)


def record_runtime(run, stage, **extra):
    directory = run / 'runtime'
    directory.mkdir(parents=True, exist_ok=True)
    lock = run / 'run_lock.json'
    pins = extra.pop('python_pins', None)
    if pins is None and lock.is_file():
        pins = json.loads(lock.read_text(encoding='utf-8'))['python_pins']
    packages = [pin.split('==', 1)[0] for pin in (pins or ())]
    installed = {dist.metadata['Name'].lower(): dist.version for dist in metadata.distributions()
                 if dist.metadata['Name']}
    modules = {'PyYAML': 'yaml', 'pillow': 'PIL', 'python-dateutil': 'dateutil'}
    versions = {name: getattr(sys.modules.get(modules.get(name, name.replace('-', '_'))),
                              '__version__', installed.get(name.lower()))
                for name in packages}
    record = dict(source_id=SOURCE_ID, python=platform.python_version(), platform=platform.platform(),
                  packages=versions, **extra)
    path = directory / f'{stage}.json'
    history = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    if record not in history:
        write_json(path, [*history, record])


def show_rows(rows, columns=None):
    from IPython.display import HTML, display

    if not rows:
        return
    columns = columns or list(rows[0])
    heading = ''.join(f'<th>{escape(name)}</th>' for name in columns)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(str(row[name]))}</td>' for name in columns) + '</tr>'
                   for row in rows)
    display(HTML(f'<table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table>'))


def show_csv(path, columns=None, largest_sample=False):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if largest_sample and rows:
        largest = max(int(row['n_docs']) for row in rows)
        rows = [row for row in rows if int(row['n_docs']) == largest]
    show_rows(rows, columns)


def synthetic_docs():
    for i in range(10):
        person, place = f'Person{i}', f'City{i}'
        yield {
            'title': f'Smoke document {i}',
            'sents': [[person, 'was', 'born', 'in', place, '.']],
            'vertexSet': [[{'name': person, 'type': 'PER', 'sent_id': 0, 'pos': [0, 1]}],
                          [{'name': place, 'type': 'LOC', 'sent_id': 0, 'pos': [4, 5]}]],
            'labels': [{'r': 'P19', 'h': 0, 't': 1, 'evidence': [0]}],
        }


def split_path(run, mode, split):
    if split not in {'train', 'dev', 'test'}:
        raise ValueError(f'Unknown dataset split: {split}')
    return run / 'data' / (f'{split}.json' if mode == 'smoke' else f'{split}_revised.json')


def prepare_split(run, mode, split):
    path = split_path(run, mode, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == 'smoke':
        if not path.exists():
            write_json(path, list(synthetic_docs()))
        return path
    print_step(f'Checking Re-DocRED {split.upper()} data…')
    release = globals().get('NOTEBOOK_DATA_RELEASE')
    commit, checksums = release if release is not None else dataset_release(REPO)
    checksum = checksums[path.name]
    if not path.exists():
        url = f'https://raw.githubusercontent.com/tonytan48/Re-DocRED/{commit}/data/{path.name}'
        with tempfile.TemporaryDirectory(prefix='redocred-', dir=path.parent) as directory:
            download = Path(directory) / path.name
            if shutil.which('curl'):
                subprocess.run(['curl', '--fail', '--location', '--progress-bar', '--retry', '3',
                                '--output', str(download), url], check=True)
            else:
                with urlopen(url, timeout=120) as response, download.open('wb') as out:
                    shutil.copyfileobj(response, out)
            if sha256_file(download) != checksum:
                raise ValueError(f'Re-DocRED checksum mismatch for {path.name}.')
            download.replace(path)
    elif sha256_file(path) != checksum:
        raise ValueError(f'Re-DocRED checksum mismatch for {path}.')
    return path


def base_config():
    if 'NOTEBOOK_BASE_CONFIG' in globals():
        return copy.deepcopy(NOTEBOOK_BASE_CONFIG)
    return yaml.safe_load((REPO / 'config.yaml').read_text(encoding='utf-8'))


def prompt_bytes(name):
    if 'NOTEBOOK_PROMPTS' in globals():
        return NOTEBOOK_PROMPTS[name].encode('utf-8')
    return (REPO / name).read_bytes()


def new_config(run, mode, directory, *, live_extractor=False):
    cfg = base_config()
    set_run_paths(cfg, run, mode, directory)
    for role, name in (('extractor', 'extract.txt'), ('judge', 'judge.txt')):
        save_input(directory / name, prompt_bytes(cfg[role]['prompt_file']))
        cfg[role]['prompt_file'] = name
    cfg['judge']['enabled'] = False
    if mode == 'smoke':
        cfg['judge'].update(backend='mock', model='mock')
        if not live_extractor:
            cfg['extractor'].update(backend='mock', model='mock')
        cfg['eval'].update(sizes=[5, 10], primary_seed=0, primary_n=10)
        cfg['annotation'].update(n_sample=3, bootstrap=100)
    return cfg


def set_run_paths(cfg, run, mode, directory):
    """Keep every referenced experiment input under the portable run directory."""
    paths = {split: split_path(run, mode, split) for split in ('train', 'dev', 'test')}
    paths.update(raw_dir=run / 'raw', results_dir=run / 'test/results',
                 annotation_dir=run / 'test/annotation', judge_cache=run / 'judge/cache.jsonl')
    cfg['paths'].update({key: Path(os.path.relpath(path, directory)).as_posix() for key, path in paths.items()})
    cfg['paths'].update(schema='schema.json', test_freeze='test_freeze.json')


def save_config(directory, cfg):
    path = directory / 'config.yaml'
    save_input(path, yaml.safe_dump(cfg, sort_keys=False).encode('utf-8'))
    return load_config(path)


def build_settings(base, extractor_prompt, judge_prompt, prompt_variant, relation_counts, train_docs, dev_profiles):
    if prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(f"Use one of these prompt variants: {', '.join(PROMPT_VARIANTS)}.")
    base = copy.deepcopy({key: value for key, value in base.items() if not key.startswith('_')})
    if prompt_variant == 'compact':
        extractor_prompt += '\nKeep the JSON concise. Merge repeated mentions and omit unsupported or ambiguous claims.\n'
    elif prompt_variant == 'context':
        extractor_prompt += ('\nInclude distinct supported relations even when their entities are referenced indirectly. '
                             'When a sentence expresses a relation, use the immediately preceding or following sentence '
                             'to resolve an unambiguous pronoun or shortened name. Cite the sentence that expresses '
                             'the relation and copy the quote exactly from that sentence.\n')
    elif prompt_variant == 'evidence':
        base['extractor']['evidence_ids'] = True
    return dict(base_config=base, prompts={base['extractor']['prompt_file']: extractor_prompt,
                                           base['judge']['prompt_file']: judge_prompt},
                prompt_variant=prompt_variant, train=dict(relation_counts=relation_counts, docs=train_docs),
                dev_profiles=dev_profiles)


def save_run_settings(run, mode, settings, data_release, source_id, **release_info):
    run.mkdir(parents=True, exist_ok=True)
    path = run / 'settings.json'
    save_input(path, (json.dumps(settings, indent=2, ensure_ascii=False) + '\n').encode('utf-8'))
    commit, checksums = data_release
    lock = dict(source_id=source_id, settings_sha256=sha256_file(path), mode=mode,
                redocred_commit=commit, redocred_sha256=checksums,
                ollama_version=OLLAMA_VERSION, ollama_linux_sha256=OLLAMA_RELEASE_SHA256,
                ollama_model_digests=MODEL_DIGESTS, **release_info)
    save_input(run / 'run_lock.json', (json.dumps(lock, indent=2) + '\n').encode('utf-8'))
    return lock


def load_run_settings(run, mode, source_id, *, compatible_sources=()):
    path = run / 'settings.json'
    lock_path = run / 'run_lock.json'
    if not path.is_file() or not lock_path.is_file():
        raise FileNotFoundError('Run setup for this run and mode first.')
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if (lock['settings_sha256'] != sha256_file(path) or lock['mode'] != mode
            or lock['source_id'] not in (source_id, *compatible_sources)):
        raise ValueError('Run settings or source version changed. Use the original checkout or start a new run.')
    return json.loads(path.read_text(encoding='utf-8')), lock


def ollama_api(endpoint):
    with urlopen(f'http://127.0.0.1:11434/api/{endpoint}', timeout=5) as response:
        return json.load(response)


def ollama_ready():
    try:
        return bool(ollama_api('version').get('version'))
    except (OSError, URLError):
        return False


def pinned_ollama(model_store):
    if platform.system() != 'Linux' or platform.machine().lower() not in {'x86_64', 'amd64'}:
        raise RuntimeError('The pinned Ollama binary requires a Linux x86-64 runtime. Use Colab T4 in full mode.')
    install = REPO.parent / f'ollama-{OLLAMA_VERSION}'
    binary = install / 'bin' / 'ollama'
    verified = install / '.release-sha256'
    if binary.is_file() and verified.is_file() and verified.read_text().strip() == OLLAMA_RELEASE_SHA256:
        return binary
    filename = 'ollama-linux-amd64.tgz'
    cache = model_store.parent / 'ollama_runtime' / OLLAMA_VERSION
    cache.mkdir(parents=True, exist_ok=True)
    package = cache / filename
    if not package.exists():
        print_step(f'Downloading Ollama {OLLAMA_VERSION} to the Drive runtime cache…')
        url = f'https://github.com/ollama/ollama/releases/download/v{OLLAMA_VERSION}/{filename}'
        with tempfile.TemporaryDirectory(prefix='download-', dir=cache) as directory:
            staging = Path(directory) / filename
            subprocess.run(['curl', '--fail', '--location', '--progress-bar', '--retry', '3',
                            '--output', str(staging), url], check=True)
            if sha256_file(staging) != OLLAMA_RELEASE_SHA256:
                raise ValueError('The downloaded Ollama release has the wrong SHA-256.')
            staging.replace(package)
    elif sha256_file(package) != OLLAMA_RELEASE_SHA256:
        raise ValueError(f'Ollama archive checksum mismatch. Move {package} out of the runtime cache and rerun.')
    print_step(f'Extracting pinned Ollama {OLLAMA_VERSION}…')
    install.mkdir(parents=True, exist_ok=True)
    subprocess.run(['tar', '-xzf', str(package), '-C', str(install)], check=True)
    if not binary.is_file():
        raise FileNotFoundError(f'Pinned Ollama binary missing from {package}.')
    verified.write_text(OLLAMA_RELEASE_SHA256 + '\n', encoding='utf-8')
    return binary


def start_models(mode, model_store, *models, run=None, stage=None):
    if mode == 'smoke':
        return
    gpu = gpu_details()
    print_step(f'NVIDIA device report: {gpu or "unavailable"}')
    if COLAB_RUNTIME:
        binary = str(pinned_ollama(model_store))
        model_store.mkdir(parents=True, exist_ok=True)
        os.environ['OLLAMA_MODELS'] = str(model_store)
        os.environ['OLLAMA_HOST'] = '127.0.0.1:11434'
    else:
        binary = shutil.which('ollama')
        if not binary or not ollama_ready():
            raise RuntimeError(f'Install Ollama {OLLAMA_VERSION} and start it at 127.0.0.1:11434; see README.md.')
    if not ollama_ready():
        log = REPO.parent / f'ollama-{OLLAMA_VERSION}.log'
        with log.open('ab', buffering=0) as stream:
            subprocess.Popen([str(binary), 'serve'], stdout=stream, stderr=subprocess.STDOUT)
        for _ in range(60):
            if ollama_ready():
                break
            time.sleep(1)
        else:
            raise RuntimeError(f'Ollama did not start. See {log}.')
    actual_version = ollama_api('version')['version']
    if actual_version != OLLAMA_VERSION:
        raise RuntimeError(f'Ollama {actual_version} is active. Restart the runtime to use {OLLAMA_VERSION}.')
    tags = {item['name']: item['digest'] for item in ollama_api('tags')['models']}
    model_digests = {}
    for model in dict.fromkeys(models):
        expected = MODEL_DIGESTS[model]
        if model not in tags:
            print_step(f'Downloading {model}…')
            subprocess.run([str(binary), 'pull', model], check=True)
            tags = {item['name']: item['digest'] for item in ollama_api('tags')['models']}
        actual = tags.get(model, '').removeprefix('sha256:')
        if actual != expected:
            raise ValueError(f'{model} digest mismatch. Expected {expected}, received {actual or "no exact tag"}.')
        model_digests[model] = actual
    if run is not None and stage is not None:
        record_runtime(run, stage, gpu=gpu, ollama=actual_version,
                       ollama_release_sha256=OLLAMA_RELEASE_SHA256 if COLAB_RUNTIME else None,
                       model_digests=model_digests)


def gpu_details():
    command = shutil.which('nvidia-smi')
    if not command:
        return None
    result = subprocess.run([command, '--query-gpu=name,memory.total,memory.free,driver_version',
                             '--format=csv,noheader'], text=True, capture_output=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def write_diagnostics(cfg, raw, output):
    schema = load_schema(cfg)
    records = load_raw(raw)
    if not records:
        raise ValueError(f'No extraction records in {raw}.')
    split = next(iter(records.values()))['split']
    docs = load_split(rpath(cfg, cfg['paths'][split]))
    cap = cfg['extractor']['max_tokens']
    rows = []
    for doc_id, rec in sorted(records.items()):
        kind = ('failed' if rec['parsed'] is None else 'recovered' if rec.get('parse_error') else 'normal')
        usage = rec.get('usage') or {}
        completion_tokens = usage.get('completion_tokens')
        rows.append(dict(doc_id=doc_id, parse_status=kind, request_error=rec.get('error'),
                         parse_error=rec.get('parse_error'), latency_s=rec.get('latency'),
                         completion_tokens=completion_tokens, at_output_cap=(completion_tokens or 0) >= cap,
                         raw_triples=len(rec['parsed']['triples']) if rec['parsed'] else 0,
                         gold_triples=len(gold_triples(docs[doc_id], schema['relations']))))
    write_csv(output / 'parsing_by_doc.csv', rows)
    summary = []
    for kind in ('normal', 'recovered', 'failed'):
        group = [row for row in rows if row['parse_status'] == kind]
        latencies = [row['latency_s'] for row in group if row['latency_s'] is not None]
        summary.append(dict(parse_status=kind, documents=len(group), document_share=len(group) / len(rows),
                            raw_triples=sum(row['raw_triples'] for row in group),
                            gold_triples=sum(row['gold_triples'] for row in group),
                            at_output_cap=sum(row['at_output_cap'] for row in group),
                            mean_latency_s=mean(latencies) if latencies else None,
                            p50_latency_s=median(latencies) if latencies else None,
                            p90_latency_s=quantiles(latencies, n=10, method='inclusive')[8]
                            if len(latencies) > 1 else next(iter(latencies), None)))
    write_csv(output / 'parsing_summary.csv', summary)
    print_step('Parsing:', {row['parse_status']: row['documents'] for row in summary})
    return summary


def fill_smoke_labels(cfg, sample, output):
    if cfg['extractor']['backend'] != 'mock':
        return
    for path in (*sample.glob('annotator*.csv'), output / 'provenance' / 'labels.csv'):
        if not path.is_file():
            continue
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            index = row['title'].split()[-1]
            fact = (row['head'], row['relation'], row['tail']) == (f'Person{index}', 'P19', f'City{index}')
            if 'label' in row:
                row['label'] = 'correct' if fact else 'incorrect'
            else:
                quote = f'Person{index} was born in City{index}'
                row['fact_correct'] = 'yes' if fact else 'no'
                row['quote_supports_relation'] = 'yes' if fact and quote in row['quote'] else 'no'
        if rows:
            write_csv(path, rows)


def prepare_candidate(run, mode, directory, docs, relations=None, *, live_extractor=False):
    directory.mkdir(parents=True, exist_ok=True)
    cfg = new_config(run, mode, directory, live_extractor=live_extractor)
    if relations is not None:
        cfg['schema']['relations'] = relations
    elif mode == 'smoke':
        cfg['schema']['relations'] = [rel for rel in cfg['schema']['relations'] if rel['id'] == 'P19']
    active = save_config(directory, cfg)
    schema = build_schema(active, docs)
    save_input(directory / 'schema.json', json.dumps(schema, indent=2, ensure_ascii=False).encode('utf-8'))
    return active


def pilot(run, mode, model_store):
    docs = load_split(prepare_split(run, mode, 'train'))
    directory = run / 'pilot'
    cfg = prepare_candidate(run, mode, directory, docs)
    start_models(mode, model_store, cfg['extractor']['model'], run=run, stage='01')
    raw = directory / 'train.jsonl'
    run_extract(cfg, 'train', 10, 0, raw, log=print_step, progress=Progress('TRAIN pilot extraction'))
    diagnostics = write_diagnostics(cfg, raw, directory)
    if diagnostics[0]['documents'] + diagnostics[1]['documents'] == 0:
        raise RuntimeError(f'No usable pilot response. See the logs and {directory / "parsing_by_doc.csv"}.')
    metrics = common_scope_raw(cfg, raw, docs, set(load_schema(cfg)['relations']))
    write_csv(directory / 'raw_metrics.csv', [metrics])


def ollama_smoke(run, model_store):
    """Verify live extraction on three short fixture documents, with a fresh cache per check."""
    extractor = base_config()['extractor']
    if extractor['backend'] != 'ollama' or extractor['model'] not in MODEL_DIGESTS:
        raise ValueError('The Ollama smoke check requires an Ollama extractor with a pinned model.')
    docs = load_split(prepare_split(run, 'smoke', 'train'))
    attempts = run / 'ollama_smoke'
    attempts.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='check-', dir=attempts))
    print_step('Live Ollama smoke artifacts:', directory)
    cfg = prepare_candidate(run, 'smoke', directory, docs, live_extractor=True)
    start_models('full', model_store, cfg['extractor']['model'], run=run, stage='ollama_smoke')
    raw = directory / 'train.jsonl'
    run_extract(cfg, 'train', 3, 0, raw, log=print_step, progress=Progress('Live Ollama extraction'))
    diagnostics = write_diagnostics(cfg, raw, directory)
    metrics = common_scope_raw(cfg, raw, docs, {'P19'})
    write_csv(directory / 'raw_metrics.csv', [metrics])
    parsed = diagnostics[0]['documents'] + diagnostics[1]['documents']
    if parsed != 3 or diagnostics[2]['documents'] or metrics['tp_unique'] == 0:
        raise RuntimeError(f'Ollama smoke failed. Require three parseable responses and at least one expected '
                           f'fact. See {directory / "parsing_by_doc.csv"} and {raw}.')
    print_step(f'Ollama smoke passed: 3 parseable responses, {metrics["tp_unique"]} expected facts extracted.')
    return directory


def relation_specs(ids):
    configured = base_config()['schema']['relations']
    catalog = {rel['id']: rel for rel in configured}
    for rid, (name, description) in EXTRA_RELATIONS.items():
        catalog.setdefault(rid, dict(id=rid, name=name, description=description))
    return [catalog[rid] for rid in ids]


def rank_train_relations(docs):
    frequencies = Counter(label['r'] for doc in docs for label in doc['labels'])
    ranked = sorted(frequencies, key=lambda rid: (-frequencies[rid], rid))
    return ranked, frequencies


def raw_counts_by_doc(cfg, schema, records, docs, common_relations, *, restrict_matches=False):
    counts = {}
    for doc_id, record in sorted(records.items()):
        doc = docs[doc_id]
        graph = DocRun(doc, record['parsed'], schema, cfg)
        entity_map = map_entities(doc, graph.entities, cfg['matching'])
        gold = gold_triples(doc, common_relations)
        matchable = {t for t in gold if t[1] in schema['relations']} if restrict_matches else gold
        count = eval_doc(graph, graph.run(0, 0, 0), entity_map, matchable, raw_correct(graph, entity_map, matchable))
        count['gold'] = len(gold)
        count['parse_fail'] = int(record['parsed'] is None)
        count['parse_recovered'] = int(record.get('parse_error') == 'partial_json_recovered')
        counts[doc_id] = count
    return counts


def common_scope_raw(cfg, raw, docs, common_relations):
    return aggregate(raw_counts_by_doc(cfg, load_schema(cfg), load_raw(raw), docs, common_relations).values())


def select_train(run, mode, model_store, docs=None):
    if docs is None:
        docs = load_split(prepare_split(run, mode, 'train'))
    ranked, frequencies = rank_train_relations(docs)
    train_settings = globals().get('NOTEBOOK_TRAIN', {'relation_counts': DEFAULT_RELATION_COUNTS,
                                                     'docs': DEFAULT_TRAIN_DOCS})
    sizes = [1] if mode == 'smoke' else train_settings['relation_counts']
    n_docs = 10 if mode == 'smoke' else train_settings['docs']
    if not sizes or not all(type(n) is int and 1 <= n <= 20 for n in sizes) or not 1 <= n_docs <= len(docs):
        raise ValueError('Use relation counts from 1 to 20 and a valid TRAIN document count.')
    specs = relation_specs(ranked[:max(sizes)])
    comparisons = []
    cached_by_size = {}
    progress = Progress('TRAIN schema comparison', 'document runs')
    models_ready = False
    for index, size in enumerate(sizes):
        directory = run / 'train' / f'top_{size}'
        cfg = prepare_candidate(run, mode, directory, docs, specs[:size])
        raw = directory / 'train.jsonl'
        if not models_ready:
            cached = load_raw(raw) if raw.is_file() else {}
            if any(i not in cached or cached[i].get('error') or cached[i].get('raw') is None for i in range(n_docs)):
                start_models(mode, model_store, cfg['extractor']['model'], run=run, stage='02')
                models_ready = True
        started = time.monotonic()

        def update(done, total, cached):
            cached_by_size[size] = cached
            progress(index * total + done, len(sizes) * total, sum(cached_by_size.values()),
                     detail=f'Schema {index + 1}/{len(sizes)} (top {size})')

        run_extract(cfg, 'train', n_docs, 0, raw, log=print_step, progress=update)
        diagnostics = write_diagnostics(cfg, raw, directory)
        metrics = common_scope_raw(cfg, raw, docs, set(ranked))
        comparisons.append(dict(relations=size, coverage_train=sum(frequencies[x] for x in ranked[:size]) /
                                frequencies.total(), precision=metrics['precision'], recall=metrics['recall'],
                                f1=metrics['f1'], failed=diagnostics[2]['documents'],
                                current_run_wall_s=round(time.monotonic() - started, 2),
                                tp_unique=metrics['tp_unique'], gold=metrics['gold'],
                                recovered=diagnostics[1]['documents'],
                                at_output_cap=sum(row['at_output_cap'] for row in diagnostics)))
    write_csv(run / 'train' / 'schema_comparison.csv', comparisons)
    usable = [row for row in comparisons if math.isfinite(row['f1'])]
    if not usable:
        raise RuntimeError('No TRAIN candidate produced a measurable graph. Review the parsing CSVs.')
    winner = max(usable, key=lambda row: (row['f1'], -row['relations']))
    selection = run / 'train' / 'selection.json'
    if selection.exists() and json.loads(selection.read_text(encoding='utf-8'))['relations'] != winner['relations']:
        raise ValueError('The saved TRAIN selection differs. Use a new run folder for a new experiment.')
    write_json(selection, winner)
    print_step(f"Selected top {winner['relations']} by common-scope TRAIN F1.")
    return comparisons


def prepare_fixed_schema(run, size):
    docs = load_split(prepare_split(run, 'full', 'train'))
    ranked, frequencies = rank_train_relations(docs)
    if size > len(ranked):
        raise ValueError('The fixed schema size exceeds the number of relations in TRAIN.')
    selection = run / 'train' / 'selection.json'
    if selection.exists() and json.loads(selection.read_text(encoding='utf-8'))['relations'] != size:
        raise ValueError('The saved TRAIN selection differs. Use a new run folder for a new experiment.')
    relations = ranked[:size]
    prepare_candidate(run, 'full', run / 'train' / f'top_{size}', docs, relation_specs(relations))
    if not selection.exists():
        write_json(selection, dict(relations=size, selection_rule='fixed_top_train_frequency',
                                   coverage_train=sum(frequencies[r] for r in relations) / frequencies.total()))
    prepare_dev_profiles(run, docs)
    print_step(f'Prepared the fixed top-{size} TRAIN schema for DEV extraction.')


def selected_config(run):
    selection = run / 'train' / 'selection.json'
    if not selection.exists():
        raise FileNotFoundError('Run TRAIN schema selection in the same mode first.')
    size = json.loads(selection.read_text(encoding='utf-8'))['relations']
    return load_config(run / 'train' / f'top_{size}' / 'config.yaml')


def profile_specs():
    return globals().get('NOTEBOOK_DEV_PROFILES', DEV_PROFILES)


def profile_dir(run, name):
    if not name or not name[0].isalnum() or not all(char.isalnum() or char == '_' for char in name):
        raise ValueError(f'Invalid DEV profile name: {name!r}')
    return run / 'train' / 'profiles' / name


def prepare_dev_profiles(run, train_docs):
    """Build repair candidates from TRAIN while preserving the extractor shown in notebook 02."""
    base = selected_config(run)
    base_schema = load_schema(base)
    expected = fingerprint(base, base_schema, 'dev')
    allowed = {'c': {'containment', 'min_tokens', 'containment_types', 'exact_same_type'},
               'schema': {'min_pair_count', 'min_pair_share'},
               's': {'drop_self_loops', 'check_type_pairs'},
               'p': {'min_quote_chars', 'require_claimed_sentence', 'require_endpoints_in_quote'},
               'judge': {'enabled', 'context_sentences', 'on_error'}}
    specs = profile_specs()
    if 'default' not in specs or specs['default']['overrides']:
        raise ValueError('Keep a default profile with unchanged repair rules.')
    for name, spec in specs.items():
        if spec['config'] not in FLAGS_BY_NAME and spec['config'] not in {'all', 'main'}:
            raise ValueError(f'{name} has an unknown repair combination: {spec["config"]!r}.')
        directory = profile_dir(run, name)
        directory.mkdir(parents=True, exist_ok=True)
        cfg = copy.deepcopy({key: value for key, value in base.items() if not key.startswith('_')})
        set_run_paths(cfg, run, 'smoke' if cfg['extractor']['backend'] == 'mock' else 'full', directory)
        for block, changes in spec['overrides'].items():
            if block not in allowed or not set(changes) <= allowed[block]:
                raise ValueError(f'{name} includes an unsupported repair setting in {block!r}.')
            cfg[block].update(changes)
        for role in ('extractor', 'judge'):
            prompt = base[role]['prompt_file']
            save_input(directory / prompt, rpath(base, prompt).read_bytes())
        schema = build_schema(cfg, train_docs)
        active = save_config(directory, cfg)
        if fingerprint(active, schema, 'dev') != expected:
            raise ValueError(f'{name} changes inputs to the extractor. It cannot reuse DEV raw outputs.')
        save_input(directory / 'schema.json', json.dumps(schema, indent=2, ensure_ascii=False).encode('utf-8'))
    print_step('Prepared DEV profiles:', ', '.join(specs))


def load_profile(run, name):
    path = profile_dir(run, name) / 'config.yaml'
    if not path.is_file():
        raise FileNotFoundError('Run TRAIN schema selection to prepare the DEV profiles.')
    return load_config(path)


def extract_dev(run, mode, model_store):
    cfg = selected_config(run)
    prepare_split(run, mode, 'dev')
    start_models(mode, model_store, cfg['extractor']['model'], run=run, stage='03')
    raw = run / 'raw' / 'dev.jsonl'
    run_extract(cfg, 'dev', None, 0, raw, log=print_step, progress=Progress('DEV extraction'))
    write_diagnostics(cfg, raw, run / 'dev')


def check_cache(cfg, raw_path, split):
    if not raw_path.exists():
        raise FileNotFoundError(f'Missing cache {raw_path}. Run the extraction step first.')
    raw = load_raw(raw_path)
    docs = load_split(rpath(cfg, cfg['paths'][split]))
    expected = fingerprint(cfg, load_schema(cfg), split)
    if set(raw) != set(range(len(docs))) or any(
        rec['split'] != split or rec['fingerprint'] != expected for rec in raw.values()
    ):
        raise ValueError(f'{raw_path} is incomplete or belongs to another configuration.')
    return docs, raw


def provenance_audit(cfg, raw_path, split, output, n, judge=None, *, quote_rules=None):
    """Export a blind claim sample and score presence and support against human labels."""
    docs, raw = check_cache(cfg, raw_path, split)
    schema = load_schema(cfg)
    output.mkdir(parents=True, exist_ok=True)
    sheet, key_path = output / 'labels.csv', output / 'predictions.json'
    if sheet.exists() != key_path.exists():
        raise ValueError(f'Incomplete audit package in {output}. Restore its missing file from backup.')
    if not sheet.exists():
        rules = {'quote_exists': dict(cfg['p'], require_claimed_sentence=False, require_endpoints_in_quote=False)}
        rules.update(quote_rules or {})
        if cfg['p'] not in rules.values():
            rules['configured_quote_rule'] = cfg['p']
        candidates = []
        for doc_id, record in sorted(raw.items()):
            graph = DocRun(docs[doc_id], record['parsed'], schema, cfg)
            triples = {t['raw_id']: t for t in graph.triples}
            candidates.extend((doc_id, triples[edge['src'][0]]) for edge in graph.run(1, 1, 0)['edges'])
        if not candidates:
            print_step('No valid C+S claims available for the provenance audit.')
            return None
        sample = random.Random(cfg['annotation']['seed']).sample(candidates, min(n, len(candidates)))
        rows, predictions = [], {}
        progress = Progress(f'{split.upper()} provenance sample', 'claims')
        progress(0, len(sample))
        for index, (doc_id, triple) in enumerate(sample, 1):
            doc = docs[doc_id]
            graph = DocRun(doc, raw[doc_id]['parsed'], schema, cfg)
            head, tail = (graph.ent_by_id[triple[key]] for key in ('head', 'tail'))
            head_names = [head['name'], *head['mentions']]
            tail_names = [tail['name'], *tail['mentions']]
            rel = triple['relation']
            item_id = triple['raw_id']
            outcomes = {name: provenance_rule(triple, graph.sent_norms, graph.doc_norm, rule, head_names, tail_names)[0]
                        for name, rule in rules.items()}
            supporting_graph = DocRun(doc, raw[doc_id]['parsed'], schema, cfg, judge) if judge else None
            supported, reason = supporting_graph.p_ok(triple) if supporting_graph else (None, None)
            predictions[item_id] = dict(outcomes, support_filter=supported, judge_error=reason == 'judge_error')
            rows.append(dict(item_id=item_id, title=doc['title'], head=head['name'], relation=rel,
                             relation_description=schema['relations'][rel]['description'], tail=tail['name'],
                             sent_id=triple['sent_id'], quote=triple['quote'], document='\n'.join(sentences(doc)),
                             fact_correct='', quote_supports_relation='', notes=''))
            progress(index, len(sample))
        write_json(key_path, dict(raw_sha256=sha256_file(raw_path), quote_rules=list(rules), items=predictions))
        write_csv(sheet, rows)
    key = json.loads(key_path.read_text(encoding='utf-8'))
    if key['raw_sha256'] != hashlib.sha256(raw_path.read_bytes()).hexdigest():
        raise ValueError('The extraction changed after this provenance sample was generated. Preserve the original sample and start a new run folder.')
    predictions = key['items']
    with sheet.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if sorted(row['item_id'] for row in rows) != sorted(predictions):
        raise ValueError(f'Audit item IDs no longer match {key_path}.')
    labels = {'yes', 'no', 'uncertain'}
    if not all(row['fact_correct'] in labels and row['quote_supports_relation'] in labels for row in rows):
        print_step(f'Fill the two audit labels with yes, no or uncertain in {sheet}, then rerun this cell.')
        return None
    summary = []
    for field in (*key.get('quote_rules', ['quote_exists']), 'support_filter'):
        if all(pred[field] is None for pred in predictions.values()):
            continue
        counts = Counter()
        for row in rows:
            pred = predictions[row['item_id']]
            gold = row['quote_supports_relation']
            if pred[field] and row['fact_correct'] in {'yes', 'no'}:
                counts['accepted_fact_determinate'] += 1
                counts['accepted_fact_correct'] += row['fact_correct'] == 'yes'
            if gold == 'uncertain':
                counts['uncertain'] += 1
                continue
            counts['tp' if gold == 'yes' and pred[field] else 'fp' if pred[field] else
                   'fn' if gold == 'yes' else 'tn'] += 1
        determined = counts['tp'] + counts['fp'] + counts['fn'] + counts['tn']
        accepted = counts['tp'] + counts['fp']
        supported = counts['tp'] + counts['fn']
        summary.append(dict(filter=field, sample_size=len(rows), determinate=determined,
                            uncertain=counts['uncertain'], tp=counts['tp'], fp=counts['fp'],
                            fn=counts['fn'], tn=counts['tn'],
                            retention=sum(bool(p[field]) for p in predictions.values()) / len(rows),
                            support_precision=counts['tp'] / accepted if accepted else None,
                            support_recall=counts['tp'] / supported if supported else None,
                            fact_precision=counts['accepted_fact_correct'] / counts['accepted_fact_determinate']
                            if counts['accepted_fact_determinate'] else None,
                            judge_errors=sum(p['judge_error'] for p in predictions.values()) if field == 'support_filter' else 0))
    write_csv(output / 'support_metrics.csv', summary)
    return summary


def evaluate_dev(run, mode, model_store, dev_mode='compare', single_profile='default', single_config='C+S'):
    if dev_mode not in {'compare', 'single'}:
        raise ValueError("DEV_MODE must be 'compare' or 'single'.")
    if (run / 'test_selection.json').exists():
        raise ValueError('TEST is already frozen for this run. Choose a new RUN_NAME to compare other DEV options.')
    specs = profile_specs()
    if dev_mode == 'single' and (single_profile not in specs or single_config not in FLAGS_BY_NAME):
        raise ValueError('Choose a known DEV profile and one C/S/P combination for single mode.')
    plan = ([(name, spec['config']) for name, spec in specs.items()] if dev_mode == 'compare'
            else [(single_profile, single_config)])
    job = run / 'dev' / ('compare' if dev_mode == 'compare' else f'single_{single_profile}_{single_config.replace("+", "_")}')
    prepare_split(run, mode, 'dev')
    raw = run / 'raw' / 'dev.jsonl'
    check_cache(selected_config(run), raw, 'dev')
    comparison, quote_rules = [], {}
    audit_profile, judge_started = plan[0][0], False
    for name, configs in plan:
        cfg = load_profile(run, name)
        check_cache(cfg, raw, 'dev')
        uses_p = 'P' in configs.split('+') or configs in {'all', 'main'}
        judge_enabled = uses_p and cfg['judge']['enabled']
        if uses_p and 'p' in specs[name]['overrides'] and not judge_enabled:
            quote_rules[f'rule_{name}'] = cfg['p']
        if judge_enabled:
            audit_profile = name
            if not judge_started:
                start_models(mode, model_store, cfg['judge']['model'], run=run, stage='04')
                judge_started = True
        _, summary = evaluate_all(cfg, raw, 'dev', configs=configs, use_judge=judge_enabled,
                                  results_dir=job / name, log=print_step, progress=Progress(f'DEV evaluation ({name})'))
        provenance_mode = 'quote_and_judge' if judge_enabled else 'quote_only'
        comparison.extend(dict(profile=name, provenance_mode=provenance_mode, **row)
                          for row in summary if row['n_docs'] == cfg['eval']['primary_n'])
    if not comparison:
        raise RuntimeError('No rows match the configured primary DEV sample size.')
    write_csv(job / 'comparison.csv', comparison)
    audit_cfg = load_profile(run, audit_profile)
    judge = Judge(audit_cfg, load_schema(audit_cfg)) if judge_started else None
    provenance_audit(audit_cfg, raw, 'dev', job / 'provenance', 5 if mode == 'smoke' else 40, judge,
                     quote_rules=quote_rules)
    write_json(run / 'dev' / 'last_evaluation.json', dict(job=job.name, audit_profile=audit_profile, mode=dev_mode))
    return job


def freeze_decision(run, mode):
    evaluation = run / 'dev' / 'last_evaluation.json'
    if not evaluation.is_file():
        raise FileNotFoundError('Run DEV evaluation first.')
    record = json.loads(evaluation.read_text(encoding='utf-8'))
    job = run / 'dev' / record['job']
    raw = run / 'raw' / 'dev.jsonl'
    evidence = provenance_audit(load_profile(run, record['audit_profile']), raw, 'dev', job / 'provenance',
                                5 if mode == 'smoke' else 40)
    if mode == 'full' and evidence is None:
        print_step('Complete the DEV provenance labels before freezing the TEST experiment.')
        return None
    summary = job / 'comparison.csv'
    with summary.open(encoding='utf-8-sig', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['f1_mean'] and math.isfinite(float(row['f1_mean']))]
    if not rows:
        raise ValueError('DEV has no comparable F1 results.')
    winner = max(rows, key=lambda row: (float(row['f1_mean']), float(row['retention_raw_mean'] or 0)))
    cfg = load_profile(run, winner['profile'])
    freeze = rpath(cfg, cfg['paths']['test_freeze'])
    decision = Path(cfg['_root']) / 'dev_decision.json'
    prepare_split(run, mode, 'test')
    selected = dict(profile=winner['profile'], config=winner['config'], dev_f1_mean=float(winner['f1_mean']),
                    dev_retention_raw_mean=float(winner['retention_raw_mean']),
                    dev_mode=record['mode'], comparison_sha256=sha256_file(summary),
                    provenance_mode='quote_and_judge' if cfg['judge']['enabled'] else 'quote_only',
                    selection_rule=('Highest mean DEV F1 at the primary size, then highest raw retention.'
                                    if record['mode'] == 'compare' else 'Single user-selected profile and combination.'))
    pointer = run / 'test_selection.json'
    if pointer.exists() and json.loads(pointer.read_text(encoding='utf-8')) != selected:
        raise ValueError('The TEST selection already exists. Use a new run for another selection.')
    if freeze.exists():
        assert_test_frozen(cfg)
        if not decision.exists() or json.loads(decision.read_text(encoding='utf-8')) != selected:
            raise ValueError('The saved DEV decision differs. Start a new experiment with an unseen holdout.')
    else:
        write_json(decision, selected)
        freeze_test_configuration(cfg)
        manifest = json.loads(freeze.read_text(encoding='utf-8'))
        manifest['dev_decision_sha256'] = hashlib.sha256(decision.read_bytes()).hexdigest()
        write_json(freeze, manifest)
    write_json(pointer, selected)
    print_step(f"Selected {selected['profile']} / {selected['config']} on DEV. TEST is frozen in {freeze}.")
    return selected


def frozen_run_config(run):
    selection = run / 'test_selection.json'
    if not selection.is_file():
        raise FileNotFoundError('Complete DEV selection and freeze first.')
    selected = json.loads(selection.read_text(encoding='utf-8'))
    cfg = load_profile(run, selected['profile'])
    decision = Path(cfg['_root']) / 'dev_decision.json'
    freeze = rpath(cfg, cfg['paths']['test_freeze'])
    manifest = json.loads(freeze.read_text(encoding='utf-8'))
    if (manifest.get('dev_decision_sha256') != sha256_file(decision)
            or json.loads(decision.read_text(encoding='utf-8')) != selected):
        raise ValueError('The saved DEV decision no longer matches the TEST freeze.')
    return cfg


def extract_test_baseline(run, mode, model_store, stage='03', *, allow_early=False):
    prefetch = allow_early and not (run / 'test_selection.json').exists()
    cfg = selected_config(run) if prefetch else frozen_run_config(run)
    prepare_split(run, mode, 'test')
    if prefetch:
        print_step('Caching raw TEST responses using the selected TRAIN extractor. TEST evaluation requires freeze.')
    else:
        assert_test_frozen(cfg)
    raw = run / 'raw' / 'test.jsonl'
    docs = load_split(rpath(cfg, cfg['paths']['test']))
    records = load_raw(raw) if raw.exists() else {}
    needs_extraction = not (run / 'test' / 'inputs.json').exists() and (
        len(records) != len(docs) or any(r.get('error') for r in records.values())
    )
    if needs_extraction:
        if records and any(r['fingerprint'] != fingerprint(cfg, load_schema(cfg), 'test') for r in records.values()):
            raise ValueError(f'TEST cache {raw} belongs to a different experiment.')
        start_models(mode, model_store, cfg['extractor']['model'], run=run,
                     stage='test_prefetch' if prefetch else stage)
        run_extract(cfg, 'test', None, 0, raw, log=print_step, progress=Progress('TEST extraction'),
                    allow_unfrozen_test=prefetch)
    validate_test_raw(cfg, load_raw(raw), load_schema(cfg), docs)
    if not needs_extraction:
        Progress('TEST extraction')(len(docs), len(docs), len(docs))
    return cfg, raw


def test_setup(run, mode, model_store, archive=None, *, allow_generation=True):
    output = run / ('historical_test' if archive else 'test')
    output.mkdir(parents=True, exist_ok=True)
    sample = output / 'annotation'
    if archive:
        if mode != 'full':
            raise ValueError('Use full mode to replay the historical package.')
        if (archive / 'test_selection.json').is_file():
            cfg = frozen_run_config(archive)
            raw = archive / 'raw/test.jsonl'
            original = archive / 'test/annotation'
            original_review = archive / 'test/provenance'
        else:
            cfg = load_config(archive / 'config.yaml')
            raw = archive / 'outputs/raw/test.jsonl'
            original = archive / 'annotation/proposal_test'
            original_review = archive / 'provenance'
        assert_test_frozen(cfg)
        docs = load_split(rpath(cfg, cfg['paths']['test']))
        validate_test_raw(cfg, load_raw(raw), load_schema(cfg), docs)
        if original.is_dir() and not sample.exists():
            shutil.copytree(original, sample)
        if original_review.is_dir() and not (output / 'provenance').exists():
            shutil.copytree(original_review, output / 'provenance')
        cfg['_judge_cache_only'] = True
        Progress('TEST extraction')(len(docs), len(docs), len(docs))
    elif not allow_generation:
        cfg = frozen_run_config(run)
        raw = run / 'raw/test.jsonl'
        assert_test_frozen(cfg)
        check_cache(cfg, raw, 'test')
        cfg['_judge_cache_only'] = True
    else:
        cfg, raw = extract_test_baseline(run, mode, model_store, stage='05')
    if cfg['judge']['enabled'] and not cfg.get('_judge_cache_only'):
        start_models(mode, model_store, cfg['judge']['model'], run=run, stage='05')
    cfg['paths']['results_dir'] = str(output / 'results')
    return cfg, raw, sample, output


def evaluate_test(cfg, raw, sample, output):
    freeze = rpath(cfg, cfg['paths']['test_freeze'])
    inputs = dict(test_cache_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                  freeze_sha256=hashlib.sha256(freeze.read_bytes()).hexdigest())
    save_input(output / 'inputs.json', (json.dumps(inputs, indent=2) + '\n').encode('utf-8'))
    results = output / 'results'
    evaluate_all(cfg, raw, 'test', results_dir=results, log=print_step,
                 progress=Progress('TEST evaluation'))
    write_diagnostics(cfg, raw, results)
    if not any((sample / name).exists() for name in ('key.json', 'annotator1.csv', 'annotator2.csv')):
        sample_proposal_annotation(cfg, raw, out_dir=sample, log=print_step,
                                   progress=Progress('TEST annotation sample'))
    judge = Judge(cfg, load_schema(cfg)) if cfg['judge']['enabled'] else None
    return provenance_audit(cfg, raw, 'test', output / 'provenance',
                            5 if cfg['extractor']['backend'] == 'mock' else 40, judge)


def score_test(cfg, sample, output):
    key = json.loads((sample / 'key.json').read_text(encoding='utf-8'))
    labels = [sample / 'annotator1.csv', sample / 'annotator2.csv']
    required = labels if key['overlap_item_ids'] else labels[:1]
    for path in required:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            if any(not row.get('label', '').strip() for row in csv.DictReader(stream)):
                print_step(f'Complete {path.name} before scoring.')
                return None
    rows = score_proposal_annotation(cfg, sample, labels[0], labels[1], log=print_step)
    import matplotlib.pyplot as plt
    offsets = {'raw': (-44, 7), 'C': (-30, 3), 'C+S': (7, -12), 'C+S+P': (7, 3)}
    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    for row in rows:
        if row['precision'] is None or row['precision'] != row['precision']:
            continue
        x, y = row['sample_retention_vs_raw'] * 100, row['precision'] * 100
        ax.errorbar(x, y, yerr=[[y - row['wilson_lo'] * 100], [row['wilson_hi'] * 100 - y]],
                    fmt='o', color='#175E77', capsize=4)
        ax.annotate(row['config'], (x, y), textcoords='offset points', xytext=offsets[row['config']])
    ax.set(xlim=(-4, 107), ylim=(0, 105), xlabel='Raw-sample retention (%)',
           ylabel='Manual precision (%)', title=f"TEST precision and retention ({rows[0]['provenance_mode']})")
    ax.grid(axis='y', alpha=0.25)
    figure = output / 'results' / 'precision_retention.png'
    fig.savefig(figure, dpi=180)
    plt.close(fig)
    return figure


def score_outputs(cfg, raw, sample, output):
    if not (sample / 'key.json').is_file():
        raise FileNotFoundError('Run TEST evaluation to create the annotation package before scoring.')
    figure = score_test(cfg, sample, output)
    support = None
    if (output / 'provenance/labels.csv').is_file():
        support = provenance_audit(cfg, raw, 'test', output / 'provenance',
                                   5 if cfg['extractor']['backend'] == 'mock' else 40)
    return figure, support, evidence_manifest(cfg, raw, sample, output)


def evidence_manifest(cfg, raw, sample, output):
    inputs = [Path(cfg['_config_file']), rpath(cfg, cfg['paths']['schema']),
              rpath(cfg, cfg['paths']['test_freeze']), rpath(cfg, cfg['extractor']['prompt_file']),
              rpath(cfg, cfg['judge']['prompt_file']), raw, rpath(cfg, cfg['paths']['test'])]
    run = output.parent
    companion_inputs = (run / 'run_lock.json', run / 'settings.json', run / 'test_selection.json',
                        Path(cfg['_root']) / 'dev_decision.json', rpath(cfg, cfg['paths']['judge_cache']))
    inputs.extend(p for p in companion_inputs if p.is_file())
    inputs.extend(sorted((run / 'runtime').glob('*.json')))
    files = [*inputs, *sorted(p for p in output.rglob('*') if p.is_file() and p.name != 'evidence_manifest.json')]
    files.extend(sorted(p for p in sample.glob('*') if p.is_file() and p not in files))
    file_hashes = []
    for item in files:
        try:
            label = Path(os.path.relpath(item, output)).as_posix()
        except ValueError:
            label = item.resolve().as_posix()
        file_hashes.append(dict(path=label, bytes=item.stat().st_size, sha256=sha256_file(item)))
    metadata = dict(workflow_source_id=SOURCE_ID,
                    extraction_fingerprint=fingerprint(cfg, load_schema(cfg), 'test'),
                    extractor_model=cfg['extractor']['model'], judge_enabled=cfg['judge']['enabled'],
                    files=file_hashes)
    path = output / 'evidence_manifest.json'
    write_json(path, metadata)
    return path
