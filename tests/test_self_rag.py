from dataclasses import replace
import pytest
from app.self_rag import NOT_FOUND
from app.service import DocQuery

GOOD = '{"supported": true, "useful": true}'
BAD = '{"supported": false, "useful": true}'


class ScriptedGemini:
    """Fake Gemini whose grades and checks are chosen by each test."""
    def __init__(self, relevant='{"relevant": [1]}', checks=(GOOD,), answer="Three days [1]."):
        self.relevant, self.checks, self.text = relevant, list(checks), answer
        self.calls, self.queries = [], []

    def embed(self, texts, *, task_type):
        if task_type == "RETRIEVAL_QUERY":
            self.queries += texts
        return [[0.01] * 3072 for _ in texts]

    def answer(self, question, matches):
        self.calls.append("answer")
        return self.text

    def generate(self, prompt, *, json_mode=False):
        if prompt.startswith("Decide which"):
            self.calls.append("grade")
            return self.relevant
        if prompt.startswith("Check the answer"):
            self.calls.append("check")
            return self.checks.pop(0) if len(self.checks) > 1 else self.checks[0]
        self.calls.append("rewrite")
        return "work from home policy"


@pytest.fixture
def ask(sample_pdf, fake_repo, settings):
    def run(gemini):
        service = DocQuery(replace(settings, self_rag=True), fake_repo, gemini)
        service.ingest("book.pdf", sample_pdf)
        return service.ask("How many remote days?")
    return run


def test_good_answer_needs_one_attempt(ask):
    gemini = ScriptedGemini()
    result = ask(gemini)
    assert result["answer"] == "Three days [1]."
    assert [s["ref"] for s in result["sources"]] == [1]
    assert gemini.calls == ["grade", "answer", "check"]


def test_unsupported_answer_rewrites_and_retries(ask):
    gemini = ScriptedGemini(checks=[BAD, GOOD])
    result = ask(gemini)
    assert gemini.queries == ["How many remote days?", "work from home policy"]
    assert len(result["trace"]) == 2 and result["sources"]


def test_no_relevant_passages_refuses_at_limit(ask):
    gemini = ScriptedGemini(relevant='{"relevant": []}')
    result = ask(gemini)
    assert result["answer"] == NOT_FOUND and result["sources"] == []
    assert len(result["trace"]) == 3 and "answer" not in gemini.calls


def test_unreadable_check_is_not_trusted(ask):
    assert ask(ScriptedGemini(checks=["looks good!"]))["answer"] == NOT_FOUND


def test_unreadable_grade_keeps_all_passages(ask):
    assert len(ask(ScriptedGemini(relevant="all fine"))["sources"]) == 2


def test_model_refusal_is_retried_without_a_check(ask):
    gemini = ScriptedGemini(answer=NOT_FOUND)
    assert ask(gemini)["sources"] == []
    assert "check" not in gemini.calls and gemini.calls.count("answer") == 3


def test_worst_case_is_eleven_generation_calls(ask):
    gemini = ScriptedGemini(checks=[BAD])
    ask(gemini)
    assert len(gemini.calls) == 11
