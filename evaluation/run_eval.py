"""Evaluation harness for the Campus Placement AI Copilot.

Runs the sample Q&A set in eval_set.json against the sample notices and
reports:
  * answer-found rate   - expected keywords present in the answer
  * citation accuracy   - top citation points at the expected document
  * not-found accuracy  - unanswerable questions correctly return no answer

Run from the repo root:
    python -m evaluation.run_eval
Writes evaluation/results.json and prints a summary table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.copilot import Copilot, chunk_text  # noqa: E402

BASE = Path(__file__).resolve().parent.parent


def build_copilot() -> Copilot:
    chunks = []
    for path in sorted((BASE / "sample_data").glob("*.txt")):
        chunks.extend(chunk_text(path.name,
                                 path.read_text(encoding="utf-8")))
    return Copilot(chunks)


def run() -> dict:
    copilot = build_copilot()
    cases = json.loads((BASE / "evaluation" / "eval_set.json")
                       .read_text(encoding="utf-8"))
    rows = []
    for case in cases:
        result = copilot.ask(case["question"])
        if case["expected_doc"] is None:
            ok = not result["found"]
            rows.append({"question": case["question"], "type": "unanswerable",
                         "passed": ok, "answer": result["answer"][:120]})
        else:
            keywords_ok = all(k.lower() in result["answer"].lower()
                              for k in case["expected_keywords"])
            citation_ok = bool(result["citations"]) and \
                result["citations"][0]["doc"] == case["expected_doc"]
            rows.append({"question": case["question"], "type": "answerable",
                         "keywords_ok": keywords_ok,
                         "citation_ok": citation_ok,
                         "passed": keywords_ok and citation_ok,
                         "answer": result["answer"][:120],
                         "citations": result["citations"]})
    answerable = [r for r in rows if r["type"] == "answerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]

    def pct(part: int, total: int) -> float:
        return round(100.0 * part / total, 1) if total else 0.0

    summary = {
        "total_questions": len(rows),
        "answerable_questions": len(answerable),
        "answer_found_rate_pct": pct(
            sum(r["keywords_ok"] for r in answerable), len(answerable)),
        "citation_accuracy_pct": pct(
            sum(r["citation_ok"] for r in answerable), len(answerable)),
        "unanswerable_questions": len(unanswerable),
        "not_found_accuracy_pct": pct(
            sum(r["passed"] for r in unanswerable), len(unanswerable)),
        "overall_pass_rate_pct": pct(
            sum(r["passed"] for r in rows), len(rows)),
    }
    output = {"summary": summary, "rows": rows}
    (BASE / "evaluation" / "results.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Campus Placement AI Copilot - evaluation")
    print("-" * 52)
    for key, value in summary.items():
        print(f"{key:28s} {value}")
    failed = [r for r in rows if not r["passed"]]
    if failed:
        print("\nFailed cases:")
        for row in failed:
            print(f"  - {row['question']}")
    return summary


if __name__ == "__main__":
    run()
