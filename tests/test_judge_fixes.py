import importlib.util
import json
from pathlib import Path

import pytest

from kgrepair.judge import Judge


def test_cross_sentence_quote_uses_actual_span_and_not_claimed_sentence():
    judge = Judge.__new__(Judge)
    judge.jcfg = {"context_sentences": 0}
    doc = {"sents": [["Unrelated", "sentence"], ["Ada", "was", "born"], ["in", "London"]]}
    assert judge._context(doc, 0, None, "Ada was born in London") == (
        "[1] Ada was born\n[2] in London")


def test_aliases_are_visible_and_change_cache_identity():
    judge = Judge.__new__(Judge)
    judge.jcfg = {"context_sentences": 0}
    judge.system = "system"
    judge.schema = {"relations": {"P19": {"name": "birthplace", "description": "born in"}}}
    doc = {"sents": [["Ada", "was", "born", "in", "London"]]}
    triple = {"relation": "P19", "quote": "Ada was born in London", "sent_id": 0}
    key, request, _ = judge.request(doc, triple, ["Ada", "Ada Lovelace"], ["London"])
    assert "Ada Lovelace" in request
    assert key != judge.request(doc, triple, ["Ada"], ["London"])[0]


def test_audit_uses_current_key_and_refuses_missing_verdict():
    path = Path(__file__).resolve().parents[1] / "scripts" / "audit_dev_judge_rejections.py"
    spec = importlib.util.spec_from_file_location("audit", path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    class ExistingJudge:
        cache = {"sha256-current": {"supported": False, "reason": "unsupported"}}
        def request(self, *args):
            return "sha256-current", "request", "context"
    judge = ExistingJudge()
    cached = audit.CachedJudge(judge)
    assert cached.check({}, {}, [], []) == (False, "unsupported")
    judge.cache = {}
    with pytest.raises(ValueError, match="Incomplete"):
        cached.check({}, {}, [], [])


def test_truncated_response_is_logged_as_error(tmp_path, monkeypatch):
    import kgrepair.judge as module
    class Backend:
        def generate(self, *args, **kwargs):
            return {"text": '{"supported":true,"reason":"yes"}', "finish_reason": "length"}
    monkeypatch.setattr(module, "make_backend", lambda settings: Backend())
    (tmp_path / "prompt.txt").write_text("system")
    cfg = {"_root": str(tmp_path), "judge": {"prompt_file": "prompt.txt", "model": "fake",
             "retries": 0}, "paths": {"judge_cache": "cache.jsonl"}}
    judge = Judge(cfg, {"relations": {}})
    ok, reason = judge.check({"doc_id": 1, "sents": [["claim"]]},
                            {"relation": "R", "quote": "claim", "raw_id": "1:0"}, ["A"], ["B"])
    assert not ok and "truncated" in reason
    error = json.loads((tmp_path / "cache.errors.jsonl").read_text())
    assert error["attempts"][0]["response"]["finish_reason"] == "length"
    assert not judge.cache
