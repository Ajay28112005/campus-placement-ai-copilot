"""Unit tests for retrieval, eligibility, deadlines and mock interviews.

Run:  python -m pytest -q     (or: python tests/test_copilot.py)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.copilot import (  # noqa: E402
    Copilot,
    check_eligibility,
    chunk_text,
    extract_deadlines,
    extract_eligibility_rules,
    mock_interview_questions,
    tokens,
)

NOTICE = (
    "Company: ExampleTech. Role: AI Engineer Intern, Chennai. "
    "Eligible batches: 2027 batch only. Minimum CGPA 6.0. "
    "No active backlogs. Skills: Python, REST APIs, SQL, Git. "
    "Apply by 30 December 2026. Stipend: Rs 25,000 per month."
)


def make_copilot() -> Copilot:
    return Copilot(chunk_text("notice.txt", NOTICE))


def test_answer_has_citation():
    result = make_copilot().ask("What is the minimum CGPA?")
    assert result["found"]
    assert "6.0" in result["answer"]
    assert result["citations"][0]["doc"] == "notice.txt"
    assert result["citations"][0]["page"] == 1


def test_unanswerable_question_returns_not_found():
    result = make_copilot().ask("What is the hostel fee for first years?")
    assert result["found"] is False
    assert result["citations"] == []


def test_tamil_tokenisation():
    assert "மாணவர்கள்" in tokens("மாணவர்கள் விண்ணப்பிக்கவும் 2027")
    assert "2027" in tokens("batch 2027")


def test_eligibility_pass_and_fail():
    rule = {"batches": [2027], "min_cgpa": 6.0, "max_backlogs": 0}
    assert check_eligibility(2027, 7.5, 0, rule)["eligible"]
    assert not check_eligibility(2026, 7.5, 0, rule)["eligible"]
    assert not check_eligibility(2027, 5.5, 0, rule)["eligible"]
    assert not check_eligibility(2027, 7.5, 2, rule)["eligible"]


def test_extract_eligibility_rules_from_notice():
    rule = extract_eligibility_rules(NOTICE)
    assert rule["batches"] == [2027]
    assert rule["min_cgpa"] == 6.0
    assert rule["max_backlogs"] == 0
    assert rule["quotes"]


def test_deadline_extraction_formats():
    cases = [
        ("Apply by 30 December 2026.", "2026-12-30"),
        ("Last date to apply: 15 January 2027.", "2027-01-15"),
        ("Deadline: 2027-02-05 for registration.", "2027-02-05"),
        ("Apply before 05/03/2027.", "2027-03-05"),
        ("மாணவர்கள் விண்ணப்பிக்க கடைசி தேதி 20 ஜனவரி 2027.", "2027-01-20"),
    ]
    for text, expected in cases:
        found = extract_deadlines("Company: X. Role: Y. " + text)
        assert found and found[0]["deadline"] == expected, (text, found)
        assert found[0]["company"] == "X"


def test_non_deadline_dates_are_ignored():
    assert extract_deadlines("The company was founded on 10 May 2015.") == []


def test_mock_interview_detects_skills():
    result = mock_interview_questions(
        "We need Python, FastAPI, SQL, Docker and RAG experience.")
    for skill in ("python", "fastapi", "sql", "docker", "rag"):
        assert skill in result["detected_skills"]
    assert result["questions"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("All core tests passed.")
