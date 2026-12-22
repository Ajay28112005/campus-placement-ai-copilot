"""Core logic for the Campus Placement AI Copilot.

v1 retrieval is a hybrid of TF-IDF cosine similarity and keyword overlap.
It needs no API key and no external service, which makes the project easy
to run and explain. The ``Copilot.ask`` interface is deliberately small so
the TF-IDF index can later be replaced with embeddings + Qdrant/pgvector
without changing the API layer.

Tamil and English text are both tokenised (Unicode range U+0B80-U+0BFF
covers Tamil script).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime

# ---------------------------------------------------------------------------
# Chunking and tokenisation
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    doc: str
    page: int
    text: str


def chunk_text(doc: str, text: str, page: int = 1, size: int = 700,
               overlap: int = 120) -> list[Chunk]:
    """Split one page of text into overlapping chunks for retrieval."""
    text = re.sub(r"\s+", " ", text or "").strip()
    chunks: list[Chunk] = []
    i = 0
    while i < len(text):
        chunks.append(Chunk(doc=doc, page=page, text=text[i:i + size]))
        i += max(1, size - overlap)
    return chunks


def tokens(text: str) -> list[str]:
    """Lowercase word tokens for English, numbers and Tamil script."""
    return re.findall(r"[a-z0-9\u0B80-\u0BFF]+", (text or "").lower())


STOPWORDS = {
    "the", "a", "an", "is", "are", "what", "when", "where", "who", "how",
    "for", "of", "to", "in", "on", "and", "or", "me", "tell", "please",
    "enna", "eppo", "eppadi", "yaar", "evlo",
}


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS]


# Small synonym map so natural questions ("where is it located?",
# "skills needed?") match notice wording ("Location:", "Skills required:").
SYNONYMS = {
    "located": ["location"], "where": ["location"],
    "needed": ["required"], "need": ["required"],
    "pay": ["stipend", "salary"], "paid": ["stipend", "salary"],
    "long": ["duration"], "venue": ["venue", "location"],
    "rounds": ["process"], "apply": ["apply", "date"],
    "deadline": ["date", "apply"], "eligible": ["eligible", "batches"],
}


def expanded_tokens(text: str) -> list[str]:
    result = content_tokens(text)
    for token in tokens(text):  # raw tokens, so "where" still expands
        result.extend(SYNONYMS.get(token, []))
    return result


# ---------------------------------------------------------------------------
# Retrieval (hybrid TF-IDF + keyword overlap)
# ---------------------------------------------------------------------------


class Copilot:
    """Extractive question answering over uploaded notices, with citations.

    The answer is built only from sentences found in the uploaded
    documents. If nothing relevant is found, the system says so instead
    of inventing an answer -- this is the anti-hallucination guardrail.
    """

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._tf = [Counter(content_tokens(c.text)) for c in chunks]
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = max(1, len(chunks))
        self._idf = {w: math.log((n + 1) / (c + 1)) + 1.0
                     for w, c in df.items()}

    def _vector(self, counter: Counter) -> dict[str, float]:
        return {w: (1 + math.log(c)) * self._idf.get(w, 1.0)
                for w, c in counter.items()}

    def search(self, question: str, top_k: int = 3) -> list[tuple[float, Chunk]]:
        q_tokens = expanded_tokens(question)
        if not q_tokens or not self.chunks:
            return []
        q = self._vector(Counter(q_tokens))
        q_norm = math.sqrt(sum(v * v for v in q.values())) or 1.0
        q_set = set(q_tokens)
        scored: list[tuple[float, Chunk]] = []
        for chunk, tf in zip(self.chunks, self._tf):
            vec = self._vector(tf)
            v_norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            cosine = sum(q[w] * vec.get(w, 0.0) for w in q) / (q_norm * v_norm)
            # Keyword bonus: fraction of question words present in the chunk.
            overlap = len(q_set & set(tf.keys())) / len(q_set)
            scored.append((0.7 * cosine + 0.3 * overlap, chunk))
        scored.sort(key=lambda item: -item[0])
        return [(s, c) for s, c in scored[:top_k] if s > 0.05]

    def ask(self, question: str, top_k: int = 3) -> dict:
        hits = self.search(question, top_k=top_k)
        # Guardrail: if less than half of the question's content words
        # appear in the best chunk, treat it as unanswerable instead of
        # returning a loosely related sentence.
        q_content = set(content_tokens(question))
        best_overlap = 0.0
        if hits and q_content:
            best_words = set(content_tokens(hits[0][1].text))
            best_overlap = len(q_content & best_words) / len(q_content)
        if not hits or best_overlap < 0.5:
            return {
                "answer": ("Indha kelvi-ku document-la answer kedakala. "
                           "Vera notice upload pannunga, illa kelvi-a "
                           "maathi kelunga. (No answer found in the "
                           "uploaded documents.)"),
                "citations": [],
                "found": False,
            }
        q_set = set(expanded_tokens(question))
        # Pick the most relevant sentences from the top chunks so the
        # answer is short and every claim can be traced to a citation.
        # Sentences are scored by IDF-weighted keyword hits, with a boost
        # when a sentence carries the label the question asks about
        # (Location:, Skills required:, Stipend:, ...).
        intent_labels = ("location", "skills", "stipend", "salary", "cgpa",
                         "duration", "venue", "batches", "backlog")
        asked_labels = [label for label in intent_labels if label in q_set]
        sentences: list[tuple[float, str]] = []
        seen: set[str] = set()
        # Answer sentences come from the single best chunk only, so an
        # answer about one company never mixes in another company's rules.
        # The other hits are still returned as supporting citations.
        for score, chunk in hits[:1]:
            for sentence in re.split(r"(?<=[.!?])\s+", chunk.text):
                sentence = sentence.strip()
                if not sentence or sentence in seen:
                    continue
                seen.add(sentence)
                words = set(content_tokens(sentence))
                weight = sum(self._idf.get(w, 1.0) for w in q_set & words)
                if any(label in words for label in asked_labels):
                    weight += 3.0
                if weight:
                    sentences.append((weight, sentence))
        sentences.sort(key=lambda item: -item[0])
        answer = " ".join(s for _, s in sentences[:3]) or hits[0][1].text
        return {
            "answer": answer,
            "citations": [
                {"doc": c.doc, "page": c.page, "score": round(s, 3)}
                for s, c in hits
            ],
            "found": True,
        }


# ---------------------------------------------------------------------------
# Eligibility rules: extraction from notice text + checking a student
# ---------------------------------------------------------------------------

_BATCH_RE = re.compile(r"\b(20\d{2})\b")
_CGPA_RE = re.compile(r"(?:minimum|min\.?|at least)?\s*cgpa\s*(?:of\s*)?(\d(?:\.\d+)?)",
                      re.IGNORECASE)
_CGPA_RE2 = re.compile(r"(\d(?:\.\d+)?)\s*(?:cgpa|gpa)", re.IGNORECASE)


def _sentences_with(text: str, keywords: tuple[str, ...]) -> list[str]:
    flat = re.sub(r"\s+", " ", text or "")
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", flat)
            if any(k in s.lower() for k in keywords)][:3]


def extract_eligibility_rules(text: str) -> dict:
    """Pull batch / CGPA / backlog rules out of a notice, with quotes."""
    flat = re.sub(r"\s+", " ", text or "")
    rules: dict = {"batches": [], "min_cgpa": None, "max_backlogs": None,
                   "quotes": []}

    for sentence in re.split(r"(?<=[.!?])\s+", flat):
        low = sentence.lower()
        if "batch" in low or "passing year" in low or "eligible" in low:
            years = [int(y) for y in _BATCH_RE.findall(sentence)]
            # Ignore years that are clearly dates (e.g. "apply by 2026").
            if years and ("batch" in low or "passing" in low):
                rules["batches"] = sorted(set(rules["batches"] + years))

    match = _CGPA_RE.search(flat) or _CGPA_RE2.search(flat)
    if match:
        rules["min_cgpa"] = float(match.group(1))

    low = flat.lower()
    if "no active backlog" in low or "no backlogs" in low or \
            "without any backlog" in low or "zero backlog" in low:
        rules["max_backlogs"] = 0
    else:
        m = re.search(r"(?:maximum|max\.?|up to|at most)\s*(\d+)\s*(?:active\s*)?backlog",
                      low)
        if m:
            rules["max_backlogs"] = int(m.group(1))

    rules["quotes"] = _sentences_with(
        flat, ("batch", "cgpa", "backlog", "eligible"))
    return rules


def check_eligibility(batch: int, cgpa: float, backlogs: int,
                      rule: dict) -> dict:
    """Compare a student profile with a rule dict.

    Returns eligible / not eligible plus a human-readable reason for every
    rule, so the student can see exactly which condition passed or failed.
    Missing rules are reported as "not stated" instead of guessed.
    """
    reasons: list[str] = []
    unclear: list[str] = []

    batches = rule.get("batches") or []
    if batches:
        if batch in batches:
            reasons.append(f"Batch {batch} is in the eligible list {batches}.")
        else:
            reasons.append(f"Batch {batch} is NOT eligible; allowed: {batches}.")
    else:
        unclear.append("Eligible batches are not stated in the notice.")

    min_cgpa = rule.get("min_cgpa")
    if min_cgpa is not None:
        if cgpa >= min_cgpa:
            reasons.append(f"CGPA {cgpa} meets the minimum {min_cgpa}.")
        else:
            reasons.append(f"CGPA {cgpa} is below the minimum {min_cgpa}.")
    else:
        unclear.append("Minimum CGPA is not stated in the notice.")

    max_backlogs = rule.get("max_backlogs")
    if max_backlogs is not None:
        if backlogs <= max_backlogs:
            reasons.append(f"Backlogs {backlogs} within the allowed {max_backlogs}.")
        else:
            reasons.append(
                f"Backlogs {backlogs} exceed the allowed {max_backlogs}.")
    else:
        unclear.append("Backlog rule is not stated in the notice.")

    failed = any("NOT eligible" in r or "below" in r or "exceed" in r
                 for r in reasons)
    return {
        "eligible": not failed,
        "status": "not_eligible" if failed else
                  ("unclear" if unclear and not reasons else "eligible"),
        "reasons": reasons,
        "unclear": unclear,
        "quotes": rule.get("quotes", []),
    }


# ---------------------------------------------------------------------------
# Deadline extraction
# ---------------------------------------------------------------------------

_MONTHS = {name: i for i, name in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], start=1)}
_MONTHS.update({name[:3]: i for name, i in list(_MONTHS.items())})
# Tamil month names used in some college circulars.
_MONTHS.update({
    "ஜனவரி": 1, "பிப்ரவரி": 2, "மார்ச்": 3, "ஏப்ரல்": 4, "மே": 5,
    "ஜூன்": 6, "ஜூலை": 7, "ஆகஸ்ட்": 8, "செப்டம்பர்": 9,
    "அக்டோபர்": 10, "நவம்பர்": 11, "டிசம்பர்": 12,
})

_DATE_PATTERNS = [
    # 30 December 2026 / 30 Dec 2026 / 15 ஜனவரி 2027
    re.compile(r"(\d{1,2})\s+([A-Za-z\u0B80-\u0BFF]+)\s+(20\d{2})"),
    # December 30, 2026
    re.compile(r"([A-Za-z]+)\s+(\d{1,2}),?\s+(20\d{2})"),
    # 2027-01-05
    re.compile(r"(20\d{2})-(\d{1,2})-(\d{1,2})"),
    # 05/01/2027 or 05-01-2027 (day first, Indian format)
    re.compile(r"(\d{1,2})[/-](\d{1,2})[/-](20\d{2})"),
]
_DEADLINE_HINTS = ("apply by", "last date", "deadline", "apply before",
                   "registration closes", "கடைசி தேதி", "விண்ணப்பிக்க")


def _parse_date_match(pattern_index: int, m: re.Match) -> date | None:
    try:
        if pattern_index == 0:
            month = _MONTHS.get(m.group(2).lower())
            if not month:
                return None
            return date(int(m.group(3)), month, int(m.group(1)))
        if pattern_index == 1:
            month = _MONTHS.get(m.group(1).lower())
            if not month:
                return None
            return date(int(m.group(3)), month, int(m.group(2)))
        if pattern_index == 2:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    except ValueError:
        return None


def extract_deadlines(text: str) -> list[dict]:
    """Find application deadlines: dates near words like "apply by"."""
    flat = re.sub(r"\s+", " ", text or "")
    company = _label_value(flat, "Company")
    role = _label_value(flat, "Role")
    found: dict[str, dict] = {}
    for idx, pattern in enumerate(_DATE_PATTERNS):
        for m in pattern.finditer(flat):
            parsed = _parse_date_match(idx, m)
            if not parsed:
                continue
            window = flat[max(0, m.start() - 80):m.start()].lower()
            if not any(hint in window for hint in _DEADLINE_HINTS):
                continue
            key = parsed.isoformat()
            found[key] = {
                "company": company,
                "role": role,
                "deadline": key,
                "raw_text": flat[max(0, m.start() - 60):m.end()].strip(),
            }
    return sorted(found.values(), key=lambda d: d["deadline"])


def _label_value(text: str, label: str) -> str | None:
    m = re.search(rf"{label}\s*:\s*([^.;]+)", text, re.IGNORECASE)
    return m.group(1).strip() if m else None


# ---------------------------------------------------------------------------
# Mock interview questions from a job description
# ---------------------------------------------------------------------------

SKILL_QUESTIONS: dict[str, list[str]] = {
    "python": [
        "Explain list vs tuple vs set in Python, with one use case each.",
        "How do you handle exceptions and logging in a Python service?",
    ],
    "sql": [
        "Write a query to find the second-highest salary in an employee table.",
        "What is the difference between INNER JOIN and LEFT JOIN?",
    ],
    "rest api": [
        "Design REST endpoints for a job application tracker.",
        "How do you handle errors and status codes in an API?",
    ],
    "fastapi": [
        "Why FastAPI over Flask? Explain dependency injection in FastAPI.",
        "How do you validate request data with Pydantic?",
    ],
    "react": [
        "Explain useState and useEffect with an example from your project.",
        "How do you manage state in a medium-size React app?",
    ],
    "javascript": [
        "Explain closures and the event loop in JavaScript.",
        "Difference between == and ===, and var/let/const.",
    ],
    "machine learning": [
        "Explain bias vs variance and how you reduced overfitting in a project.",
        "How do you evaluate a classification model beyond accuracy?",
    ],
    "rag": [
        "Explain your RAG pipeline: chunking, embeddings, retrieval, citations.",
        "How do you measure hallucination in a RAG system?",
    ],
    "llm": [
        "How do you control LLM cost and latency in production?",
        "When would you fine-tune instead of using RAG?",
    ],
    "docker": [
        "Explain image vs container. Walk through your Dockerfile.",
        "How do you pass secrets to a container safely?",
    ],
    "git": [
        "Explain your Git workflow: branches, pull requests, merge conflicts.",
    ],
    "aws": [
        "Which AWS services have you used, and for what?",
        "Explain S3 vs EBS vs EFS in one line each.",
    ],
    "java": [
        "Explain OOP pillars with examples from your own code.",
        "HashMap internals: how does it handle collisions?",
    ],
    "data structures": [
        "Given an array, find two numbers that sum to a target. Complexity?",
        "When would you use a hash map instead of sorting?",
    ],
}

_GENERIC_QUESTIONS = [
    "Tell me about yourself and why this role.",
    "Explain your best project: problem, architecture, your contribution, result.",
    "What was the hardest bug you fixed, and how did you find it?",
    "Why should we hire a 2027 fresher for this role?",
]


def mock_interview_questions(jd_text: str, max_questions: int = 12) -> dict:
    """Detect skills in a JD and return targeted interview questions."""
    low = (jd_text or "").lower()
    aliases = {
        "rest api": ("rest api", "restful", "api development"),
        "machine learning": ("machine learning", "ml engineer", "scikit"),
        "rag": ("rag", "retrieval-augmented", "retrieval augmented"),
        "data structures": ("data structures", "dsa", "algorithms"),
    }
    detected: list[str] = []
    questions: list[dict] = []
    for skill, skill_questions in SKILL_QUESTIONS.items():
        needles = aliases.get(skill, (skill,))
        if any(n in low for n in needles):
            detected.append(skill)
            for q in skill_questions:
                questions.append({"skill": skill, "question": q})
    for q in _GENERIC_QUESTIONS:
        questions.append({"skill": "general", "question": q})
    return {
        "detected_skills": detected,
        "questions": questions[:max_questions],
        "tip": ("Ovvoru kelvi-kum unga project-la irundhu example oda "
                "answer ready pannunga. (Answer every question with an "
                "example from your own project.)"),
    }


def days_left(deadline_iso: str, today: date | None = None) -> int:
    today = today or datetime.now().date()
    return (date.fromisoformat(deadline_iso) - today).days
