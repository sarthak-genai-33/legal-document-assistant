from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel

from agents.legal_agent import NOT_FOUND, ask, build_agent
from app import create_app
from evaluation.legal_eval import main as run_eval
from guardrails.legal_guardrails import check_question, citations_valid
from rag.legal_rag import LegalRAG

SAMPLE = Path(__file__).parent.parent / "data/sample_docs/employment_agreement.txt"
QUESTION = "How many days of paid leave are there?"


@pytest.fixture
def rag():
    rag = LegalRAG()
    rag.add_file(SAMPLE)
    return rag


def test_search_finds_the_right_clause(rag):
    assert "24 days of paid leave" in rag.search(QUESTION)[0].text


def test_search_returns_nothing_for_unrelated_questions(rag):
    assert rag.search("What is the capital of France?") == []


def test_empty_index_and_empty_document():
    rag = LegalRAG()
    assert rag.search(QUESTION) == []
    with pytest.raises(ValueError):
        rag.add_text("   ", "blank.txt")


def test_vector_search_can_replace_bm25():
    rag = LegalRAG(embeddings=DeterministicFakeEmbedding(size=32))
    rag.add_text("Notice is 60 days.", "a.txt")
    assert rag.search("Notice is 60 days.")[0].source == "a.txt"


@pytest.mark.parametrize(
    "text, word",
    [
        ("My card is 4111 1111 1111 1111", "payment card"),
        ("My Aadhaar is 1234 5678 9012", "Aadhaar"),
        ("My PAN is ABCDE1234F", "PAN"),
        ("Will I win this case?", "predict"),
    ],
)
def test_risky_questions_are_blocked(text, word):
    assert word in check_question(text)


def test_normal_question_is_allowed():
    assert check_question(QUESTION) is None


def test_citations_must_point_to_retrieved_chunks():
    assert citations_valid("Sixty days [2].", {1, 2})
    assert not citations_valid("Sixty days [9].", {1, 2})
    assert not citations_valid("Sixty days.", {1, 2})


def test_agent_retries_after_a_bad_citation(rag):
    chunk = rag.search(QUESTION)[0]
    llm = FakeListChatModel(responses=["24 days [99].", f"24 days [{chunk.id}]."])
    result = ask(build_agent(rag, llm), QUESTION)
    assert result["status"] == "answered"
    assert [s["id"] for s in result["sources"]] == [chunk.id]


def test_agent_refuses_when_citations_stay_wrong(rag):
    llm = FakeListChatModel(responses=["24 days.", "Still no citation."])
    result = ask(build_agent(rag, llm), QUESTION)
    assert result == {"status": "not_found", "answer": NOT_FOUND, "sources": []}


def test_api_upload_then_ask():
    client = TestClient(create_app())
    with SAMPLE.open("rb") as f:
        assert client.post("/documents", files={"file": ("a.txt", f)}).status_code == 201
    body = client.post("/ask", json={"question": QUESTION}).json()
    assert body["status"] == "answered"
    assert body["sources"][0]["document"] == "a.txt"


def test_api_rejects_bad_files():
    client = TestClient(create_app())
    assert client.post("/documents", files={"file": ("a.exe", b"x")}).status_code == 415
    assert client.post("/documents", files={"file": ("a.pdf", b"not a pdf")}).status_code == 422
    big = b"x" * (5 * 1024 * 1024 + 1)
    assert client.post("/documents", files={"file": ("a.txt", big)}).status_code == 413


def test_evaluation_meets_threshold():
    assert run_eval() == 0
