import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from recall_experiment import DocRun, merge_window, recover, windows


def test_overlapping_windows_preserve_document_ids_and_deduplicate():
    source = ["She visited Paris.", "Ada was born in London.", "They met in Rome."]
    graph = {"entities": [], "triples": []}
    parsed = {"entities": [{"id": "1", "name": "Ada", "type": "PER", "mentions": []},
                           {"id": "2", "name": "London", "type": "LOC", "mentions": []}],
              "triples": [{"head": "1", "tail": "2", "relation": "P19", "quote": source[1], "sent_id": 0}]}
    seen = set()
    assert list(windows(3, 2, 1)) == [(0, 2), (1, 3)]
    merge_window(graph, parsed, (0, 2), source, seen)
    assert graph["triples"][0]["sent_id"] == 1
    assert merge_window(graph, parsed, (1, 3), source, seen)["duplicate_sources"] == 1
    parsed["triples"][0]["quote"] = source[0]
    assert merge_window(graph, parsed, (1, 3), source, seen)["citation_unverified"] == 1
    assert graph["triples"][-1]["sent_id"] is None and graph["triples"][-1]["quote"] == ""
    with pytest.raises(ValueError):
        list(windows(3, 2, 2))


class Stub:
    def __init__(self, support="yes", excerpt="Ada was born in London"):
        self.support, self.excerpt, self.calls = support, excerpt, 0

    def check(self, *_):
        self.calls += 1
        return {"status": "ok", "key": str(self.calls), "verdict": {
            "support": self.support, "reason": "relation check", "evidence": [{"sentence": 0, "excerpt": self.excerpt}]}}


@pytest.mark.parametrize("head_type,quote_support,excerpt,expected", [
    ("MISC", "yes", "Ada was born in London", (0, 0, 1, 1)),
    ("PER", "yes", "Ada was born in London", (1, 0, 1, 1)),
    ("MISC", "no", "Ada was born in London", (0, 0, 0, 0)),
    ("MISC", "yes", "Ada was born in Paris", (0, 0, 0, 0)),
])
def test_only_confirmed_source_evidence_restores_a_candidate(head_type, quote_support, excerpt, expected):
    schema = {"entity_types": ["PER", "LOC", "MISC"], "relations": {"P19": {
        "description": "person head was born in tail", "allowed_pairs": [["PER", "LOC"]]}}}
    cfg = {"s": {}, "p": {}, "c": {}}
    doc = {"doc_id": 0, "sents": [["Ada", "was", "born", "in", "London", "."]]}
    parsed = {"entities": [{"id": "a", "name": "Ada", "type": head_type, "mentions": []},
                           {"id": "l", "name": "London", "type": "LOC", "mentions": []}],
              "triples": [{"head": "a", "tail": "l", "relation": "P19", "sent_id": 0,
                           "quote": "invented citation", "raw_id": "0:0"},
                          {"head": "a", "tail": "l", "relation": "P_UNKNOWN", "sent_id": 0,
                           "quote": "", "raw_id": "0:1"}]}
    judged = {"document": Stub(excerpt=excerpt), "quote": Stub(support=quote_support)}
    options, audit = recover(DocRun(doc, parsed, schema, cfg), cfg, schema, judged)
    assert tuple(len(option["edges"]) for option in options[1:]) == expected
    assert len(audit) == 1
    assert parsed["triples"][0]["quote"] == "invented citation"
    if expected[-1]:
        assert audit[0]["citation"] == {"sent_id": 0, "quote": "Ada was born in London ."}
