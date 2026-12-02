"""Offline tests (no LLM, no dataset download): synthetic Re-DocRED-format data + the test-only mock backend."""
import copy
import csv
import json
import math
import pathlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from kgrepair import workflow, workflow_cli
from kgrepair.__main__ import main
from kgrepair.annotate import (sample_annotation, sample_proposal_annotation, score_annotation,
                               score_proposal_annotation)
from kgrepair.config import load_config, rpath
from kgrepair.evaluate import COUNT_KEYS, aggregate, evaluate_all, sample_docs
from kgrepair.extract import attach_ids, load_raw, parse_extraction, run_extract
from kgrepair.freeze import assert_test_frozen, freeze_test_configuration
from kgrepair.matching import match_names
from kgrepair.llm import MockBackend
from kgrepair.layout import run_data, training_raw
from kgrepair.report import pilot_report
from kgrepair.repair import canonicalize, find_quote, provenance_rule, schema_check
from kgrepair.judge import Judge
from kgrepair.schema import build_schema, load_schema, save_schema
from kgrepair.stats import cohen_kappa, wilson
from kgrepair.textutil import norm_alnum, norm_tokens

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_context_prompt_changes_only_extractor_instructions():
    base = load_config(ROOT / 'config.yaml')
    prompt_file = base['extractor']['prompt_file']
    extractor_prompt = (ROOT / prompt_file).read_text(encoding='utf-8')
    args = SimpleNamespace(config=ROOT / 'config.yaml', relation_counts=[12], train_docs=25)
    settings = workflow_cli.build_run_settings(args, ('baseline', 'context'))
    baseline, context = settings['baseline'], settings['context']

    assert context['prompt_variant'] == 'context'
    assert baseline['prompts'][prompt_file] == extractor_prompt
    context_prompt = context['prompts'][prompt_file]
    assert context_prompt.startswith(extractor_prompt)
    suffix = context_prompt[len(extractor_prompt):]
    assert 'immediately preceding or following sentence' in suffix
    assert 'copy the quote exactly from that sentence' in suffix
    context['prompt_variant'] = 'baseline'
    context['prompts'][prompt_file] = extractor_prompt
    assert context == baseline


def test_test_cache_generated_before_freeze_is_reused_after_freeze(tmp_path, monkeypatch):
    home = tmp_path / 'outputs' / 'experiment'
    run = home / 'smoke'

    def cli(stage, *flags):
        return main(['--config', str(ROOT / 'config.yaml'), 'workflow', '--mode', 'smoke',
                     '--run-dir', str(home), '--stage', stage, *flags])

    _, pins, data_release = workflow_cli.project_release()
    with patch.dict(workflow.__dict__):
        with monkeypatch.context() as previous:
            previous.setattr(workflow_cli, 'project_release',
                             lambda: (workflow_cli.RESUMABLE_SOURCES[0], pins, data_release))
            cli('setup', '--prompt', 'context')
            cli('train')
        lock = (run / 'run_lock.json').read_bytes()
        assert cli('extract', '--split', 'test') == 0
        cache = run_data(run) / 'raw/test.jsonl'
        assert cache == tmp_path / 'data/runs/experiment/smoke/raw/test.jsonl'
        cfg = workflow.selected_config(run)
        assert rpath(cfg, cfg['paths']['raw_dir']) == cache.parent
        assert len(load_raw(cache)) == 10
        assert not (run / 'raw').exists()
        graphs = [json.loads(line) for line in (cache.parent / 'test.triples.jsonl').read_text(encoding='utf-8').splitlines()]
        assert [graph['doc_id'] for graph in graphs] == list(range(10))
        assert any(graph['triples'] for graph in graphs)
        before = cache.read_bytes()
        assert (run / 'run_lock.json').read_bytes() == lock
        assert not (run / 'test_selection.json').exists()
        with pytest.raises(SystemExit) as denied:
            cli('evaluate', '--split', 'test')
        assert denied.value.code == 1
        assert not (run / 'test/results/auto_metrics.csv').exists()

        cli('extract', '--split', 'dev')
        cli('evaluate', '--split', 'dev', '--dev-mode', 'single')
        review = run / 'dev/single_default_C_S'
        workflow.fill_smoke_labels(workflow.selected_config(run), review / 'annotation', review)
        assert cli('freeze') == 0
        assert (run / 'test_selection.json').exists()
        profile = run / 'train/profiles/default'
        manifest = json.loads((profile / 'test_freeze.json').read_text(encoding='utf-8'))
        assert manifest['files']['judge_claim_prompt']['sha256'] == workflow.sha256_file(profile / 'judge_claim.txt')
        with patch('kgrepair.workflow.run_extract') as generation:
            assert cli('evaluate', '--split', 'test') == 0
            generation.assert_not_called()
        assert cache.read_bytes() == before
        assert (run / 'test/results/auto_metrics.csv').is_file()


def test_train_prompt_comparison_reuses_legacy_cache_and_scores_raw_audit(tmp_path):
    baseline = tmp_path / 'baseline' / 'full'
    data = workflow.split_path(baseline, 'full', 'train')
    data.parent.mkdir(parents=True)
    workflow.write_json(data, list(workflow.synthetic_docs()))
    source_id, pins, (commit, _) = workflow_cli.project_release()
    release = (commit, {data.name: workflow.sha256_file(data)})
    args = ['--config', str(ROOT / 'config.yaml'), 'workflow', '--stage', 'compare-prompts',
            '--relation-counts', '1', '--train-docs', '10', '--run-dir', str(tmp_path)]
    backend_calls = []

    class TestBackend(MockBackend):
        def generate(self, *args, **kwargs):
            backend_calls.append(self.cfg.get('evidence_ids', False))
            return super().generate(*args, **kwargs)

    with patch.dict(workflow.__dict__):
        with (patch.object(workflow_cli, 'project_release',
                           return_value=(workflow_cli.RESUMABLE_SOURCES[-1], pins, release)),
              patch.object(workflow, 'PROMPT_VARIANTS', ('baseline', 'compact', 'context')),
              patch.object(workflow, 'start_models'),
              patch('kgrepair.extract.make_backend', TestBackend),
              patch('kgrepair.prompt_audit.review_citations')):
            assert main(args) == 0
        previous_runs = [tmp_path / prompt / 'full' for prompt in ('baseline', 'compact', 'context')]
        legacy = [baseline / 'run_lock.json', *(training_raw(run, run / 'train/top_1') for run in previous_runs)]
        before = [path.read_bytes() for path in legacy]
        backend_calls.clear()
        with (patch.object(workflow_cli, 'project_release', return_value=(source_id, pins, release)),
              patch.object(workflow, 'start_models'),
              patch('kgrepair.extract.make_backend', TestBackend)):
            assert main(args) == 0
        assert backend_calls == [True] * 10
        report = tmp_path / 'full'
        with (report / 'prompt_comparison.csv').open(encoding='utf-8-sig', newline='') as stream:
            automatic = list(csv.DictReader(stream))
        assert [row['prompt'] for row in automatic] == list(workflow.PROMPT_VARIANTS)
        assert len({row['gold'] for row in automatic}) == 1

        sheet = report / 'citation_labels.csv'
        with sheet.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert 0 < len(rows) <= 60 and 'prompt' not in rows[0]
        for row in rows:
            row.update(fact_correct='yes', quote_supports_relation='yes')
        workflow.write_csv(sheet, rows)

        with (patch.object(workflow_cli, 'project_release', return_value=(source_id, pins, release)),
              patch.object(workflow, 'start_models') as ollama,
              patch('kgrepair.llm.OllamaBackend.generate') as generation):
            assert main(args) == 0
            ollama.assert_not_called()
            generation.assert_not_called()
        with (report / 'citation_summary.csv').open(encoding='utf-8-sig', newline='') as stream:
            summary = list(csv.DictReader(stream))
        assert [row['prompt'] for row in summary] == list(workflow.PROMPT_VARIANTS)
        assert all(row['audited'] == row['correct_and_supported'] for row in summary)
        assert [path.read_bytes() for path in legacy] == before


def test_evidence_ids_copy_source_and_keep_invalid_claims_in_raw():
    source = ['Ada Lovelace lived in England.', 'She was born in London.']
    base = dict(head='e1', relation='P19', tail='e2', quote='invented text')
    raw = json.dumps(dict(entities=[], triples=[dict(base, evidence_ids=ids)
                                              for ids in ([1, 0], [1, 4], [True], [0, 0])]))
    parsed, error, _ = parse_extraction(raw, source_sentences=source)
    assert error is None
    valid, out_of_range, boolean, repeated = parsed['triples']
    assert valid['quote'] == '\n'.join(reversed(source))
    assert valid['sent_id'] == 1
    assert out_of_range['quote'] == boolean['quote'] == ''
    assert repeated['evidence_ids'] == [0]
    legacy, _, _ = parse_extraction(raw)
    assert legacy['triples'][0]['quote'] == 'invented text'
    norm = [norm_alnum(s) for s in source]
    assert provenance_rule(valid, norm, ''.join(norm), {'require_claimed_sentence': True}) == (True, None, 1)


def test_tuning_uses_shared_disjoint_samples_and_scores_blinded_reviews(tmp_path):
    args = ['workflow', '--stage', 'tune', '--mode', 'smoke', '--run-dir', str(tmp_path)]
    with patch.dict(workflow.__dict__):
        assert main(args) == 0
        root = tmp_path / 'smoke'
        plan = json.loads((root / 'tuning_plan.json').read_text(encoding='utf-8'))
        blocks = plan['docs_by_seed']
        assert list(blocks) == ['0', '1', '2', '3', '4']
        assert all(len(ids) == 2 for ids in blocks.values())
        assert len({i for ids in blocks.values() for i in ids}) == 10
        size = json.loads((root / 'schemas/selection.json').read_text(encoding='utf-8'))['selected_schema_size']
        schema_report = root / 'schemas'
        prompt_report = root / 'prompts' / f'top_{size}'
        grouped_run = root / 'candidates' / f'top_{size}' / 'evidence_grouped' / 'smoke'
        grouped = grouped_run / 'train' / f'top_{size}'
        groups = json.loads((grouped / 'relation_groups.json').read_text(encoding='utf-8'))
        assert len(groups) == 2
        assert len(set(groups[0]) | set(groups[1])) == size == sum(map(len, groups))
        raw = load_raw(training_raw(grouped_run, grouped, 'tuning_raw.jsonl'))
        assert set(raw) == {i for ids in blocks.values() for i in ids}
        assert all(len(row['groups']) == 2 for row in raw.values())

        for report, n_rows in ((schema_report, 10), (prompt_report, 30)):
            with (report / 'by_seed.csv').open(encoding='utf-8-sig', newline='') as stream:
                scores = list(csv.DictReader(stream))
            assert len(scores) == n_rows
            assert all(row['n_docs'] == '2' for row in scores)
            sheet = report / 'citation_labels.csv'
            with sheet.open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            assert rows and 'prompt' not in rows[0] and 'relations' not in rows[0]
            for row in rows:
                row.update(fact_correct='yes', quote_supports_relation='no')
            workflow.write_csv(sheet, rows)

        with patch.object(MockBackend, 'generate', side_effect=AssertionError('The cache should be complete')):
            assert main(args) == 0
        assert (schema_report / 'citation_summary.csv').is_file()
        assert (prompt_report / 'citation_summary.csv').is_file()


def make_doc(i):
    sents = [["Ada", "Lovelace", "was", "born", "in", "London", "."],
             ["She", "was", "a", "citizen", "of", "England", "."],
             ["Ada", "was", "born", "on", "10", "December", "1815", "."]]
    vs = [[{"name": "Ada Lovelace", "type": "PER", "sent_id": 0, "pos": [0, 2]},
           {"name": "Ada", "type": "PER", "sent_id": 2, "pos": [0, 1]}],
          [{"name": "London", "type": "LOC", "sent_id": 0, "pos": [5, 6]}],
          [{"name": "England", "type": "LOC", "sent_id": 1, "pos": [5, 6]}],
          [{"name": "10 December 1815", "type": "TIME", "sent_id": 2, "pos": [4, 7]}]]
    labels = [{"r": "P19", "h": 0, "t": 1, "evidence": [0]}, {"r": "P27", "h": 0, "t": 2, "evidence": [1]},
              {"r": "P569", "h": 0, "t": 3, "evidence": [2]}]
    return {"title": f"Doc {i}", "sents": sents, "vertexSet": vs, "labels": labels}


@pytest.fixture
def cfg(tmp_path):
    base = yaml.safe_load((ROOT / "config.yaml").read_text())
    for split in ("train", "dev", "test"):
        (tmp_path / f"{split}.json").write_text(json.dumps([make_doc(i) for i in range(30)]))
    base["paths"].update(train=str(tmp_path / "train.json"), dev=str(tmp_path / "dev.json"),
                         test=str(tmp_path / "test.json"),
                         schema=str(tmp_path / "schema.json"), raw_dir=str(tmp_path / "raw"),
                         results_dir=str(tmp_path / "results"), annotation_dir=str(tmp_path / "ann"),
                         judge_cache=str(tmp_path / "judge.jsonl"),
                         test_freeze=str(tmp_path / "test_freeze.json"))
    base["extractor"].update(backend="mock", model="mock")
    base["judge"].update(backend="mock", model="mock")
    base["eval"].update(sizes=[5, 10], seeds=[0, 1, 2, 3, 4], primary_n=10, primary_seed=0)
    base["annotation"].update(n_sample=20, bootstrap=100)
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(base))
    c = load_config(p)
    c["_root"] = str(ROOT)  # prompts/ live in the repo
    from kgrepair.data import load_split
    save_schema(build_schema(c, load_split(c["paths"]["train"])), c["paths"]["schema"])
    freeze_test_configuration(c)
    return c


def test_grouped_extractor_retries_only_the_failed_request(cfg, tmp_path):
    cfg['extractor'].update(evidence_ids=True, relation_groups=2, retries=0)
    calls = []

    class FlakyBackend(MockBackend):
        def generate(self, system, user, schema=None, meta=None):
            calls.append(tuple(meta['schema']['relations']))
            if len(calls) == 2:
                raise RuntimeError('transient failure')
            return super().generate(system, user, schema, meta)

    raw = tmp_path / 'grouped.jsonl'
    with patch('kgrepair.extract.make_backend', FlakyBackend), patch('kgrepair.extract.time.sleep'):
        run_extract(cfg, 'train', 1, 0, raw)
        first = load_raw(raw)[0]
        assert first['error'] and first['parse_error'] == 'partial_json_recovered'
        run_extract(cfg, 'train', 1, 0, raw)
    final = load_raw(raw)[0]
    assert final['error'] is None
    assert calls == [calls[0], calls[1], calls[1]]
    assert final['groups'][0] == first['groups'][0]
    assert all(t['relation'] in {rid for group in final['groups'] for rid in group['relations']}
               for t in final['parsed']['triples'])


# ---- text utilities -------------------------------------------------------------------------
def test_quote_normalisation_ignores_spacing_and_punctuation():
    assert norm_alnum("Schneider ( born") == norm_alnum("Schneider (born")
    assert norm_tokens("The  Hague") == norm_tokens("hague")


def test_find_quote_claimed_vs_elsewhere():
    sents = [norm_alnum(s) for s in ["Ada was born in London .", "She was a citizen of England ."]]
    doc = "".join(sents)
    assert find_quote("was born in London", sents, doc, 0) == (0, True)
    assert find_quote("was born in London", sents, doc, 1) == (0, False)
    assert find_quote("London She was", sents, doc, 0) == (-1, False)  # spans a sentence boundary
    assert find_quote("not in the text", sents, doc, 0) == (None, False)


def test_provenance_rule_reasons():
    sents = [norm_alnum("Ada was born in London .")]
    doc = sents[0]
    pc = {"min_quote_chars": 8}
    t = {"quote": "", "sent_id": 0}
    assert provenance_rule(t, sents, doc, pc)[1] == "empty_quote"
    assert provenance_rule({"quote": "Ada", "sent_id": 0}, sents, doc, pc)[1] == "quote_too_short"
    assert provenance_rule({"quote": "born in Paris", "sent_id": 0}, sents, doc, pc)[1] == "quote_not_found"
    assert provenance_rule({"quote": "born in London", "sent_id": 0}, sents, doc, pc)[0] is True
    endpoint_rule = {**pc, "require_endpoints_in_quote": True}
    assert provenance_rule({"quote": "born in London", "sent_id": 0}, sents, doc, endpoint_rule,
                           ["Ada"], ["London"])[1] == "endpoints_not_in_quote"
    assert provenance_rule({"quote": "Ada was born in London", "sent_id": 0}, sents, doc, endpoint_rule,
                           ["Ada"], ["London"])[0] is True


def test_judge_context_prefers_sentence_containing_quote():
    judge = Judge.__new__(Judge)
    judge.jcfg = {"context_sentences": 0}
    doc = {"sents": [["The", "claim", "sentence", "."],
                     ["Evidence", "for", "the", "claim", "."]]}
    assert judge._context(doc, sent_id=0, quote_sent=1) == "[1] Evidence for the claim ."
    assert judge._context(doc, sent_id=0, quote_sent=None) == "[0] The claim sentence ."


# ---- C -----------------------------------------------------------------------------------------
def E(i, name, typ, mentions=None):
    return {"id": i, "name": name, "type": typ, "mentions": mentions or [name]}


def test_canonicalize_merges_exact_and_unambiguous_person_alias():
    ents = [E("e1", "Ada Lovelace", "PER"), E("e2", "Lovelace", "PER"), E("e3", "London", "LOC"),
            E("e4", "the London", "LOC")]
    node_of, nodes = canonicalize(ents, {"containment": True, "containment_types": ["PER"]})
    assert node_of["e1"] == node_of["e2"]          # unambiguous containment (PER)
    assert node_of["e3"] == node_of["e4"]          # exact after dropping the article
    assert len(nodes) == 2


def test_canonicalize_leaves_ambiguous_and_non_person_alone():
    ents = [E("e1", "Ross Alger", "PER"), E("e2", "Harry Alger", "PER"), E("e3", "Alger", "PER"),
            E("e4", "Albany County", "LOC"), E("e5", "Albany", "LOC")]
    node_of, _ = canonicalize(ents, {"containment": True, "containment_types": ["PER"]})
    assert len({node_of["e1"], node_of["e2"], node_of["e3"]}) == 3   # 'Alger' ambiguous -> untouched
    assert node_of["e4"] != node_of["e5"]                             # LOC containment is off


def test_canonicalize_can_require_same_type_for_exact_matches():
    ents = [E("e1", "Washington", "PER"), E("e2", "Washington", "LOC"),
            E("e3", "George Washington", "PER")]
    default, _ = canonicalize(ents, {})
    same_type, _ = canonicalize(ents, {"exact_same_type": True})
    assert default["e1"] == default["e2"]
    assert same_type["e1"] == same_type["e3"] != same_type["e2"]


# ---- S -----------------------------------------------------------------------------------------
def test_schema_check_reasons(cfg):
    from kgrepair.schema import load_schema
    schema = load_schema(cfg)
    nodes = {"a": {"types": {"PER"}}, "b": {"types": {"LOC"}}, "c": {"types": {"TIME"}}, "d": {"types": {"PERSON"}}}
    sc = {"drop_self_loops": True}
    ck = lambda h, r, t: schema_check({"head": h, "rel": r, "tail": t}, nodes, schema, sc)
    assert ck("a", "P19", "b") is None
    assert ck("b", "P19", "a") == "wrong_direction"
    assert ck("a", "P19", "c") == "type_incompatible"
    assert ck("a", "P9999", "b") == "unknown_relation"
    assert ck("a", "P19", "zzz") == "missing_entity"
    assert ck("a", "P19", "a") == "self_loop"
    assert ck("d", "P19", "b") == "unknown_entity_type"
    sc["check_type_pairs"] = False
    assert ck("b", "P19", "a") is None
    assert ck("a", "P19", "c") is None
    assert ck("a", "P9999", "b") == "unknown_relation"
    assert ck("a", "P19", "zzz") == "missing_entity"
    assert ck("a", "P19", "a") == "self_loop"
    assert ck("d", "P19", "b") == "unknown_entity_type"


# ---- parsing / sampling / stats -------------------------------------------------------------
def test_parse_extraction_handles_fences_and_malformed():
    txt = '```json\n{"entities":[{"id":"e1","name":"A","type":"per","mentions":["A","A","a"]},{"name":"no id"}],' \
          '"triples":[{"head":"e1","relation":"P19","tail":"e1","sent_id":0,"quote":"q"},{"head":"e1"}]}\n```'
    parsed, err, bad = parse_extraction(txt)
    assert err is None and bad == 2
    assert parsed["entities"][0]["type"] == "PER"
    assert parsed["entities"][0]["mentions"] == ["A", "a"]
    assert attach_ids(7, parsed)["triples"][0]["raw_id"] == "7:0"
    assert parse_extraction("not json")[0] is None


def test_parse_extraction_recovers_only_complete_triples_from_truncation():
    txt = (
        '{"entities":[{"id":"e1","name":"Ada","type":"PER","mentions":["Ada"]},'
        '{"id":"e2","name":"London","type":"LOC","mentions":["London"]}],'
        '"triples":[{"head":"e1","relation":"P19","tail":"e2","sent_id":0,'
        '"quote":"born in London"},{"head":"e1","relation":"P27"'
    )
    parsed, error, malformed = parse_extraction(txt)
    assert error == "partial_json_recovered"
    assert malformed == 0
    assert len(parsed["entities"]) == 2
    assert len(parsed["triples"]) == 1
    assert parsed["triples"][0]["relation"] == "P19"

    entities_truncated = '{"entities":[{"id":"e1","name":"Ada","type":"PER","mentions":["Ada"]}'
    assert parse_extraction(entities_truncated)[0] is None


def test_sample_docs_are_nested_and_deterministic():
    pool = list(range(100))
    a, b = sample_docs(pool, 10, 3), sample_docs(pool, 25, 3)
    assert b[:10] == a and a == sample_docs(pool, 10, 3) and a != sample_docs(pool, 10, 4)


def test_held_out_test_requires_unchanged_freeze(cfg, tmp_path):
    assert_test_frozen(cfg)
    original = pathlib.Path(cfg["paths"]["test"]).read_text()
    pathlib.Path(cfg["paths"]["test"]).write_text(original + " ")
    with pytest.raises(ValueError, match="test_data"):
        assert_test_frozen(cfg)
    pathlib.Path(cfg["paths"]["test"]).write_text(original)


def test_exact_matching_requires_a_shared_normalized_mention():
    gold_index = [[norm_tokens("Ada Lovelace")], [norm_tokens("London")]]
    assert match_names(["Ada Lovelace"], gold_index, "exact") == 0
    assert match_names(["Ada"], gold_index, "exact") is None


def test_wilson_and_kappa():
    p, lo, hi = wilson(80, 100)
    assert 0.70 < lo < p < hi < 0.88
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert abs(cohen_kappa(list("aabb"), list("abab"))) < 1e-9


# ---- end to end -----------------------------------------------------------------------------------
def test_end_to_end_with_mock(cfg, tmp_path):
    raw = tmp_path / "raw" / "dev.jsonl"
    run_extract(cfg, "dev", 8, 0, raw, log=lambda *_: None)
    progress = []
    run_extract(cfg, "dev", 20, 0, raw, log=lambda *_: None, progress=lambda *args: progress.append(args))
    assert progress == [(done, 20, 8) for done in range(8, 21)]
    n_lines = len(raw.read_text().splitlines())
    progress.clear()
    run_extract(cfg, "dev", 20, 0, raw, log=lambda *_: None, progress=lambda *args: progress.append(args))
    assert progress == [(20, 20, 20)]
    assert len(raw.read_text().splitlines()) == n_lines == 20
    cfg["extractor"]["max_tokens"] += 1
    with pytest.raises(ValueError, match="different extractor configuration"):
        run_extract(cfg, "dev", 20, 0, raw, log=lambda *_: None)
    cfg["extractor"]["max_tokens"] -= 1
    recs = load_raw(raw)
    assert all(r["parsed"] is not None for r in recs.values())

    progress.clear()
    rows, _ = evaluate_all(cfg, raw, "dev", "all", log=lambda *_: None, progress=lambda *args: progress.append(args))
    assert progress == [(done, 20) for done in range(21)]
    by = {(r["config"], r["n_docs"], r["seed"]): r for r in rows}
    names = {r["config"] for r in rows}
    assert names == {"raw", "C", "S", "P", "C+S", "C+P", "S+P", "C+S+P"}
    for n in (5, 10):
        assert by[("raw", n, 0)]["retention_raw"] == 1.0
        # Adding S or P can only remove raw triples, never add them.
        kr = lambda c: by[(c, n, 0)]["kept_raw"]
        assert kr("C+S+P") <= kr("C+S") <= kr("C") and kr("C+S+P") <= kr("C+P") <= kr("C")
        assert kr("S+P") <= kr("S") <= kr("raw") and kr("S+P") <= kr("P") <= kr("raw")
        # NOT an invariant: C+S+P <= S+P. C unions node types, so it can rescue a triple whose
        # endpoint got a wrong type from the LLM (the C -> S interaction the 8-way ablation measures).
    assert (tmp_path / "results" / "auto_metrics.csv").exists()

    train_rows, _ = evaluate_all(cfg, raw, "train", "main", log=lambda *_: None, use_judge=False,
                                 results_dir=tmp_path / "results" / "train")
    assert {r["config"] for r in train_rows} == {"raw", "C", "C+S", "C+S+P"}
    assert (tmp_path / "results" / "train" / "auto_metrics.csv").exists()

    single, _ = evaluate_all(cfg, raw, "dev", "C+S", log=lambda *_: None,
                             results_dir=tmp_path / "results" / "single")
    assert len(single) == 10 and all(row["config"] == "C+S" for row in single)
    with pytest.raises(ValueError, match="Unknown or empty repair combination"):
        evaluate_all(cfg, raw, "dev", "invalid", log=lambda *_: None)

    pilot_report(cfg, raw, "train", log=lambda *_: None)
    pilot_rows = list(csv.DictReader(open(tmp_path / "results" / "pilot_metrics.csv", encoding="utf-8")))
    assert {r["config"] for r in pilot_rows} == {"raw", "C", "C+S", "P", "C+S+P"}
    assert all(r["n_docs"] == "20" for r in pilot_rows)

    sample_annotation(cfg, raw, "dev", log=lambda *_: None)
    d = pathlib.Path(tmp_path / "ann")
    key = json.loads((d / "key.json").read_text())
    assert len(key["sampled"]) == 20 and set(key["overlap"]) <= set(key["sampled"])
    header = (d / "annotator1.csv").read_text(encoding="utf-8-sig").splitlines()[0]
    assert "kept" not in header and "gold" not in header          # annotators must not see stage info
    for fn in ("annotator1.csv", "annotator2.csv", "annotator3.csv"):
        rows_ = list(csv.DictReader(open(d / fn, encoding="utf-8-sig")))
        for k, r in enumerate(rows_):
            r["label"] = "correct" if k % 3 else "incorrect"
        with open(d / fn, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_[0]))
            w.writeheader()
            w.writerows(rows_)
    out = score_annotation(cfg, d / "annotator1.csv", d / "annotator2.csv", d / "annotator3.csv",
                           log=lambda *_: None)
    assert {r["config"] for r in out} >= {"raw", "C", "C+S", "C+S+P"}
    with pytest.raises(ValueError):                              # unlabelled rows must be rejected
        bad = list(csv.DictReader(open(d / "annotator1.csv", encoding="utf-8-sig")))
        bad[0]["label"] = ""
        with open(d / "bad.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(bad[0]))
            w.writeheader()
            w.writerows(bad)
        score_annotation(cfg, d / "bad.csv", None, log=lambda *_: None)

    sample_annotation(cfg, raw, "train", log=lambda *_: None, n_sample=7, overlap_frac=1.0,
                      use_judge=False)
    key = json.loads((d / "key.json").read_text())
    assert len(key["sampled"]) == len(key["overlap"]) == 7
    calibration_dir = d / "calibration"
    sample_annotation(cfg, raw, "train", log=lambda *_: None, n_sample=3, overlap_frac=1.0,
                      use_judge=False, out_dir=calibration_dir, exclude_key=d / "key.json")
    calibration_key = json.loads((calibration_dir / "key.json").read_text())
    assert len(calibration_key["sampled"]) == 3
    assert set(calibration_key["sampled"]).isdisjoint(key["sampled"])

    proposal_raw = tmp_path / "raw" / "test.jsonl"
    run_extract(cfg, "test", 30, 0, proposal_raw, log=lambda *_: None)
    proposal_dir = tmp_path / "proposal"
    progress.clear()
    sample_proposal_annotation(cfg, proposal_raw, log=lambda *_: None, n_per_stage=2,
                               overlap_frac=0.5, use_judge=False, out_dir=proposal_dir,
                               progress=lambda *args: progress.append(args))
    sampled_docs = len(set().union(*(sample_docs(range(30), 10, seed) for seed in range(5))))
    assert progress == [(done, sampled_docs) for done in range(sampled_docs + 1)]
    proposal_key = json.loads((proposal_dir / "key.json").read_text())
    assert proposal_key["split"] == "test"
    assert proposal_key["stage_sample_sizes"] == {"raw": 2, "C": 2, "C+S": 2, "C+S+P": 2}
    proposal_rows = list(csv.DictReader(open(proposal_dir / "annotator1.csv", encoding="utf-8-sig")))
    proposal_rows2 = list(csv.DictReader(open(proposal_dir / "annotator2.csv", encoding="utf-8-sig")))
    assert len(proposal_rows) == len(proposal_key["items"])
    assert len(proposal_rows2) == len(proposal_key["overlap_item_ids"])
    assert "sampled_for_stages" not in proposal_rows[0]  # blind item sheet has no stage status
    for i, row in enumerate(proposal_rows):
        row["label"] = "correct" if i % 2 else "incorrect"
    with open(proposal_dir / "annotator1.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(proposal_rows[0]))
        w.writeheader()
        w.writerows(proposal_rows)
    overlap_ids = set(proposal_key["overlap_item_ids"])
    proposal_rows2 = [dict(row, label=row["label"] or "correct") for row in proposal_rows
                      if row["item_id"] in overlap_ids]
    with open(proposal_dir / "annotator2.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(proposal_rows2[0]))
        w.writeheader()
        w.writerows(proposal_rows2)
    scored = score_proposal_annotation(cfg, proposal_dir, proposal_dir / "annotator1.csv",
                                       proposal_dir / "annotator2.csv", log=lambda *_: None)
    assert {row["config"] for row in scored} == {"raw", "C", "C+S", "C+S+P"}


@pytest.mark.parametrize("problem", ["blank", "duplicate", "extra", "missing", "missing_second", "blank_second"])
def test_proposal_rejects_incomplete_or_ambiguous_labels(cfg, tmp_path, problem):
    directory = tmp_path / "labels"
    directory.mkdir()
    key = {"items": [{"item_id": "a"}], "overlap_item_ids": ["a"]}
    (directory / "key.json").write_text(json.dumps(key))
    first = [{"item_id": "a", "label": "correct"}]
    second = [{"item_id": "a", "label": "correct"}]
    if problem == "blank": first[0]["label"] = ""
    if problem == "duplicate": first.append(dict(first[0]))
    if problem == "extra": first.append({"item_id": "b", "label": "correct"})
    if problem == "missing": first = []
    if problem == "blank_second": second[0]["label"] = ""
    for name, rows in [("first.csv", first), ("second.csv", second)]:
        with (directory / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["item_id", "label"])
            writer.writeheader()
            writer.writerows(rows)
    with pytest.raises(ValueError):
        score_proposal_annotation(cfg, directory, directory / "first.csv",
                                  None if problem == "missing_second" else directory / "second.csv")
    assert not (tmp_path / "results" / "proposal_manual_summary.csv").exists()


def test_retention_includes_uncertain_items(cfg, tmp_path):
    directory = tmp_path / "labels"
    directory.mkdir()
    stages = ["raw", "C", "C+S", "C+S+P"]
    items = [{"item_id": i, "sampled_for_stages": stages,
              "kept_by_stage": {s: (s == "raw" or i == "a") for s in stages}}
             for i in ["a", "b"]]
    key = {"items": items, "overlap_item_ids": [],
           "automatic_retention_across_seed_runs": {s: 1 for s in stages}}
    (directory / "key.json").write_text(json.dumps(key))
    (directory / "first.csv").write_text("item_id,label\na,correct\nb,uncertain\n")
    result = score_proposal_annotation(cfg, directory, directory / "first.csv", None, log=lambda *_: None)
    assert result[1]["sample_retention_vs_raw"] == 0.5
    assert result[1]["correct_raw_facts_removed_share"] == 0
    assert result[1]["uncertain"] == 1


def test_test_raw_requires_complete_frozen_extraction(cfg):
    from kgrepair.extract import validate_test_raw, fingerprint
    schema = load_schema(cfg)
    records = {i: {"split": "test", "fingerprint": fingerprint(cfg, schema, "test")} for i in range(30)}
    validate_test_raw(cfg, records, schema, list(range(30)))
    records[0]["split"] = "dev"
    with pytest.raises(ValueError, match="split or extractor"):
        validate_test_raw(cfg, records, schema, list(range(30)))
    del records[0]
    with pytest.raises(ValueError, match="every TEST document"):
        validate_test_raw(cfg, records, schema, list(range(30)))


@pytest.mark.parametrize("edges", [0, 3])
def test_f1_is_zero_when_gold_has_facts_but_no_predictions_match(edges):
    counts = dict.fromkeys(COUNT_KEYS, 0)
    counts.update(edges=edges, gold=4, raw_total=3)
    metrics = aggregate([counts])
    assert metrics["recall"] == metrics["f1"] == 0.0
    if edges == 0:
        assert math.isnan(metrics["precision"])
    else:
        assert metrics["precision"] == 0.0


@pytest.mark.parametrize("value", ["false", 0, None])
def test_judge_rejects_non_boolean_support(cfg, value):
    judge = Judge(cfg, load_schema(cfg))
    judge.backend.generate = lambda *args, **kwargs: {
        "text": json.dumps({"supported": value, "reason": "bad"}), "usage": {}}
    ok, reason = judge.check(make_doc(0), {"relation": "P19", "sent_id": 0,
                             "quote": "born in London", "raw_id": "0:0"}, ["Ada"], ["London"])
    assert not ok and reason.startswith("judge_error")


def test_grounded_judge_request_locates_full_quote_and_includes_aliases(cfg):
    cfg["judge"].update(grounded_context=True, context_sentences=0,
                        claim_prompt_file=str(ROOT / "prompts/judge/grounded_claim.txt"))
    judge = Judge(cfg, load_schema(cfg))
    doc = {"sents": [["Unrelated", "sentence"], ["Ada", "was", "born"], ["in", "London"]]}
    triple = {"relation": "P19", "sent_id": 0, "quote": "Ada was born in London"}
    key, request, context = judge.request(doc, triple, ["Ada", "Ada Lovelace"], ["London"])
    assert context == "[1] Ada was born\n[2] in London"
    assert "Ada Lovelace" in request
    assert key != judge.request(doc, triple, ["Ada"], ["London"])[0]


def test_judge_logs_truncation_and_retries_on_next_check(cfg):
    cfg["judge"]["retries"] = 0
    judge = Judge(cfg, load_schema(cfg))
    good = {"text": '{"supported":true,"reason":"yes"}'}
    replies = iter([dict(good, finish_reason="length"), good])
    judge.backend.generate = lambda *args, **kwargs: next(replies)
    triple = {"relation": "P19", "sent_id": 0, "quote": "born in London", "raw_id": "0:0"}
    params = (make_doc(0), triple, ["Ada"], ["London"])

    ok, reason = judge.check(*params)
    assert not ok and "truncated" in reason
    error = json.loads(judge.path.with_suffix(".errors.jsonl").read_text(encoding="utf-8"))
    assert error["attempts"][0]["response"]["finish_reason"] == "length"
    assert not judge.path.exists()
    assert judge.check(*params) == (True, "yes")
    assert judge.check(*params) == (True, "yes")
    assert judge.calls == 2


def test_freeze_rejects_changed_annotation_policy(cfg):
    cfg["annotation"]["uncertain"] = "incorrect"
    with pytest.raises(ValueError, match="annotation"):
        assert_test_frozen(cfg)
