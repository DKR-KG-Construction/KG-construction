import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "compare_judge_options", Path(__file__).resolve().parents[1] / "scripts" / "compare_judge_options.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def verdict(document="yes", quote="no"):
    return dict(document_support=document, quote_support=quote,
                document_reason="document evidence", quote_reason="quote evidence")


def test_correct_fact_bad_quote_is_kept_only_by_document_option():
    assert compare.decisions(verdict(), True) == {"document": True, "quote": False}
    assert compare.decisions(verdict("yes", "yes"), False) == {"document": True, "quote": False}


def test_errors_and_ambiguity_are_not_false_verdicts():
    assert compare.decisions({}, True) == {"document": None, "quote": None}
    assert compare.decisions(verdict("uncertain", "uncertain"), True) == {
        "document": None, "quote": None}


@pytest.mark.parametrize("obj", [verdict("false"), verdict("no", "yes"), [],
                                     {"document_support": True}])
def test_reject_malformed_or_inconsistent_responses(obj):
    with pytest.raises(ValueError):
        compare.validate_response(obj)


def test_merged_edge_survives_any_supported_source():
    base = {"edges": [{"key": "edge", "src": ["a", "b"]}], "nodes": {}}
    result, pending = compare.filter_edges(base, {
        "a": {"quote": None}, "b": {"quote": True}}, "quote")
    assert result["kept"] == {"b": "edge"} and pending == 0
    result, pending = compare.filter_edges(base, {
        "a": {"quote": None}, "b": {"quote": False}}, "quote")
    assert not result["edges"] and pending == 1


def test_cache_reuses_success_but_retries_errors(tmp_path, monkeypatch):
    class Backend:
        calls = 0
        def generate(self, *args):
            self.calls += 1
            return {"text": "bad" if self.calls == 1 else json.dumps(verdict()),
                    "usage": {"prompt_tokens": 30}}
    backend = Backend()
    monkeypatch.setattr(compare, "make_backend", lambda settings: backend)
    settings = dict(backend="ollama", model="test", retries=0, num_ctx=4096, max_tokens=400)
    cache = tmp_path / "cache.jsonl"
    judge = compare.PairedJudge(settings, "prompt", cache)
    assert judge.check("request", 1, "1:0")["status"] == "error"
    assert judge.check("request", 1, "1:0")["status"] == "ok"
    judge = compare.PairedJudge(settings, "prompt", cache)
    assert judge.check("request", 1, "1:0")["status"] == "ok"
    assert backend.calls == 2
    changed = compare.PairedJudge(settings, "new prompt", cache)
    changed.check("request", 1, "1:0")
    assert backend.calls == 3


def test_exhausted_context_is_technical_error(tmp_path, monkeypatch):
    class Backend:
        def generate(self, *args):
            return {"text": json.dumps(verdict()), "usage": {"prompt_tokens": 4000}}
    monkeypatch.setattr(compare, "make_backend", lambda settings: Backend())
    judge = compare.PairedJudge(dict(backend="ollama", retries=0, num_ctx=4096,
                                    max_tokens=400), "prompt", tmp_path / "cache.jsonl")
    result = judge.check("request", 1, "1:0")
    assert result["status"] == "error"
    assert "context budget" in result["attempts"][0]["error"]


def test_main_saves_both_options_and_preserves_human_labels(tmp_path, monkeypatch):
    import csv
    cfg = compare.load_config(compare.ROOT / "config.yaml")
    doc = {"title": "Synthetic", "sents": [["Ada", "was", "born", "in", "London"]],
           "vertexSet": [[{"name": "Ada", "type": "PER"}], [{"name": "London", "type": "LOC"}]],
           "labels": [{"h": 0, "t": 1, "r": "P19", "evidence": [0]}]}
    data = tmp_path / "dev.json"
    data.write_text(json.dumps([doc]))
    cfg["paths"]["dev"] = str(data)
    schema = compare.load_schema(cfg)
    parsed = {"entities": [
        {"id": "a", "name": "Ada", "type": "PER", "mentions": ["Ada"]},
        {"id": "b", "name": "London", "type": "LOC", "mentions": ["London"]}],
        "triples": [{"head": "a", "tail": "b", "relation": "P19", "sent_id": 0,
                     "quote": "Ada was born in London"}]}
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps({"doc_id": 0, "title": "Synthetic", "split": "dev",
        "fingerprint": compare.fingerprint(cfg, schema, "dev"), "raw": json.dumps(parsed)}))
    monkeypatch.setattr(compare, "load_config", lambda path: cfg)
    class Backend:
        def generate(self, *args):
            return {"text": json.dumps(verdict()), "usage": {"prompt_tokens": 50}}
    monkeypatch.setattr(compare, "make_backend", lambda settings: Backend())
    out = tmp_path / "result"
    args = ["--raw", str(raw), "--out", str(out), "--n-docs", "1"]
    compare.main(args)
    with (out / "automatic_summary.csv").open(encoding="utf-8-sig") as f:
        rows = {r["option"]: r for r in csv.DictReader(f)}
    assert rows["document"]["edges"] == "1"
    assert rows["quote"]["edges"] == "0"
    review = out / "human_review.csv"
    review.write_text("human edits must survive")
    compare.main(args)
    assert review.read_text() == "human edits must survive"
    bad = json.loads(raw.read_text())
    bad["split"] = "test"
    raw.write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        compare.main(args)
