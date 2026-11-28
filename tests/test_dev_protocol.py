import importlib.util
import json
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "compare_judge_options", Path(__file__).resolve().parents[1] / "scripts/compare_judge_options.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class StubJudge:
    def __init__(self, record):
        self.record = record
        self.requests = []

    def check(self, payload, *_):
        self.requests.append(json.loads(payload))
        return self.record


def test_document_call_cannot_see_quote_and_survives_quote_error():
    document = StubJudge({"status": "ok", "verdict": {"support": "yes", "reason": "[0]"}})
    quote = StubJudge({"status": "error"})
    payload = dict(head="Ada", tail="London", claim_in_words="Ada was born in London",
                   relation={}, document="[0] Ada was born in London", quote="Ada was born",
                   quote_valid=True, candidate_head_aliases=["unrelated"])
    judges = {"document": document, "quote": quote}
    verdict, _, contradiction = runner.separate_request(payload, judges, 0, "0:0")
    assert "quote" not in document.requests[0] and "candidate_head_aliases" not in document.requests[0]
    assert quote.requests[0]["quote"] == payload["quote"]
    assert runner.decisions(verdict, True) == {"document": True, "quote": None}
    assert not contradiction
    payload["quote_valid"] = False
    verdict, records, _ = runner.separate_request(payload, judges, 0, "0:0")
    assert set(records) == {"document"} and len(quote.requests) == 1
    assert runner.decisions(verdict, False)["quote"] is False


def test_split_call_reports_contradiction_without_changing_raw_verdicts():
    payload = dict(head="London", tail="Ada", claim_in_words="London was born in Ada",
                   relation={}, document="[0] Ada was born in London", quote="Ada was born in London",
                   quote_valid=True)
    judges = {option: StubJudge({"status": "ok", "verdict": {"support": answer, "reason": "[0]"}})
              for option, answer in (("document", "no"), ("quote", "yes"))}
    verdict, _, contradiction = runner.separate_request(payload, judges, 0, "0:0")
    assert contradiction
    assert (verdict["document_support"], verdict["quote_support"]) == ("no", "yes")


def test_grounded_acceptance_requires_matching_source_and_quote():
    payload = {"document": "[0] Ada was born in London .\n[1] She worked elsewhere .",
               "quote": "Ada was born"}
    verdict = {"support": "yes", "reason": "Sentence 0 supplies the birthplace", "evidence": [
        {"sentence": 0, "excerpt": "born in London"}]}
    assert runner.effective_evidence_label(verdict, payload, "document") == ("yes", "")
    assert runner.effective_evidence_label(verdict, payload, "quote")[0] == "uncertain"
    verdict["evidence"][0]["sentence"] = 1
    assert runner.effective_evidence_label(verdict, payload, "document")[0] == "uncertain"
    verdict["evidence"] = []
    assert runner.effective_evidence_label(verdict, payload, "document")[0] == "uncertain"
    verdict["support"] = "no"
    assert runner.effective_evidence_label(verdict, payload, "document") == ("no", "")


def test_rejection_requires_consensus_and_matching_excerpt(monkeypatch):
    import sys
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    monkeypatch.setitem(sys.modules, "compare_judge_options", runner)
    from evaluate_grounded_veto import disposition
    claim = {"status": "ok", "document_support": "no", "quote_support": "no",
             "document_accept": "False", "quote_accept": "False"}
    reply = {"evidence": [{"sentence": 0, "excerpt": "produced by"}]}
    text = ["wasproducedbythecompany"]
    assert disposition(claim, reply, text) == "reject_consensus"
    assert disposition({**claim, "quote_support": "yes"}, reply, text) == "retained_for_review"
    assert disposition({**claim, "status": "error"}, reply, text) == "retained_for_review"
    assert disposition(claim, reply, ["performedbythecompany"]) == "retained_for_review"
