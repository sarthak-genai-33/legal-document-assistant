"""Offline evaluation. Run: python -m evaluation.legal_eval"""

import json
import sys
from pathlib import Path

from agents.legal_agent import ask, build_agent
from rag.legal_rag import LegalRAG

ROOT = Path(__file__).resolve().parent.parent


def evaluate(rag: LegalRAG, cases: list[dict], llm=None) -> dict:
    agent = build_agent(rag, llm)
    answerable = [c for c in cases if c["expected"]]
    unanswerable = [c for c in cases if not c["expected"]]
    hits = correct = refused = 0
    failures = []
    for case in answerable:
        found = any(case["expected"] in c.text for c in rag.search(case["question"]))
        right = case["expected"] in ask(agent, case["question"])["answer"]
        hits += found
        correct += right
        if not right:
            failures.append(case["question"])
    for case in unanswerable:
        ok = ask(agent, case["question"])["status"] == "not_found"
        refused += ok
        if not ok:
            failures.append(case["question"])
    return {
        "retrieval_hit_at_3": hits / len(answerable),
        "answer_accuracy": correct / len(answerable),
        "refusal_accuracy": refused / len(unanswerable),
        "failures": failures,
    }


def main() -> int:
    rag = LegalRAG()
    rag.add_file(ROOT / "data/sample_docs/employment_agreement.txt")
    cases = json.loads((ROOT / "data/eval_cases.json").read_text())
    result = evaluate(rag, cases)
    print(json.dumps(result, indent=2))
    return 0 if min(result["retrieval_hit_at_3"], result["refusal_accuracy"]) >= 0.8 else 1


if __name__ == "__main__":
    sys.exit(main())
