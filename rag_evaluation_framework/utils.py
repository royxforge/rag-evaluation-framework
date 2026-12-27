"""Utility functions for RAG Evaluation Framework."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = float(np.dot(a, b))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def clamp_score(value: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """Clamp a score to [min_val, max_val]."""
    return max(min_val, min(max_val, value))


def extract_claims(text: str) -> list[str]:
    """Extract atomic factual claims from text using sentence splitting.

    Args:
        text: Input text.

    Returns:
        List of atomic claim strings.
    """
    # Split by sentence boundaries
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    claims = []
    for s in sentences:
        s = s.strip()
        if s and len(s) > 5:
            claims.append(s)
    return claims


def compute_rouge_l(reference: str, hypothesis: str) -> float:
    """Compute ROUGE-L F1 score (simplified LCS-based)."""
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    # LCS length
    m, n = len(ref_tokens), len(hyp_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs = dp[m][n]
    if lcs == 0:
        return 0.0

    precision = lcs / n
    recall = lcs / m
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_bleu(reference: str, hypothesis: str, max_n: int = 4) -> float:
    """Compute a simplified corpus-style BLEU score for a single sentence pair.

    Uses the standard exponential brevity penalty and epsilon smoothing for
    zero n-gram precisions (short sentences otherwise collapse to 0).
    """
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()
    if not hyp_tokens or not ref_tokens:
        return 0.0

    # Standard brevity penalty: exp(1 - r/c) when hypothesis is shorter.
    if len(hyp_tokens) >= len(ref_tokens):
        bp = 1.0
    else:
        bp = math.exp(1.0 - len(ref_tokens) / len(hyp_tokens))

    # N-gram precision
    scores: list[float] = []
    for n in range(1, min(max_n, len(hyp_tokens)) + 1):
        hyp_ngrams: dict[str, int] = {}
        for i in range(len(hyp_tokens) - n + 1):
            gram = " ".join(hyp_tokens[i: i + n])
            hyp_ngrams[gram] = hyp_ngrams.get(gram, 0) + 1

        ref_ngrams: dict[str, int] = {}
        for i in range(len(ref_tokens) - n + 1):
            gram = " ".join(ref_tokens[i: i + n])
            ref_ngrams[gram] = ref_ngrams.get(gram, 0) + 1

        matches = 0
        total = 0
        for gram, count in hyp_ngrams.items():
            ref_count = ref_ngrams.get(gram, 0)
            matches += min(count, ref_count)
            total += count

        if total > 0:
            scores.append(matches / total)

    if not scores:
        return 0.0

    # Epsilon smoothing so a single missing higher-order n-gram does not zero
    # out the whole score for short answers.
    eps = 1e-9
    log_sum = sum(math.log(s) if s > 0 else math.log(eps) for s in scores)
    geo_mean = math.exp(log_sum / len(scores))
    return float(min(1.0, bp * geo_mean))


def find_json_value(
    text: str,
    *,
    expected_type: type | tuple[type, ...] | None = None,
    required_key: str | None = None,
) -> Any | None:
    """Return the first JSON value embedded in ``text`` matching constraints.

    Handles nested arrays/objects and surrounding prose; returns ``None`` if
    no matching JSON value can be decoded.
    """
    if not isinstance(text, str) or not text.strip():
        return None

    def _matches(value: Any) -> bool:
        if expected_type is not None and not isinstance(value, expected_type):
            return False
        if required_key is not None and (
            not isinstance(value, dict) or required_key not in value
        ):
            return False
        return True

    stripped = text.strip()
    try:
        value = json.loads(stripped)
        if _matches(value):
            return value
    except (json.JSONDecodeError, ValueError):
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(text, idx)
        except (json.JSONDecodeError, ValueError):
            continue
        if _matches(value):
            return value
    return None


def parse_json_list(text: str) -> list[str]:
    """Parse a JSON array of strings from an LLM response.

    Falls back to non-JSON, non-empty lines only when no JSON array can be
    decoded; structural JSON fragments are never returned as claims.
    """
    value = find_json_value(text, expected_type=list)
    if value is not None:
        return [str(item) for item in value if item]

    lines: list[str] = []
    for line in text.split("\n"):
        line = line.strip().strip('"').strip("-").strip("*").strip()
        if not line or len(line) <= 5:
            continue
        if line[0] in "[{]}," or line.endswith((",", "[", "{")):
            continue
        lines.append(line)
    return lines


def _normalize_llm_number(value: float) -> float | None:
    """Normalize a parsed numeric score onto the 0-1 scale.

    Returns None for non-finite or ambiguous out-of-range values instead of
    fabricating a score.
    """
    if not math.isfinite(value):
        return None
    if 0.0 <= value <= 1.0:
        return clamp_score(value)
    if float(value).is_integer():
        if 1 < value <= 10:
            return clamp_score(value / 10.0)
        if 10 < value <= 100:
            return clamp_score(value / 100.0)
    return None


def parse_llm_score(text: str) -> float | None:
    """Parse a 0-1 score from an LLM grading response.

    Recognises plain numbers, fractions ("8/10", "8 out of 10"), percentages,
    and labelled scores ("Score: 0.8"). Returns None when no unambiguous score
    is present rather than grabbing an unrelated number (e.g. a year).
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None

    try:
        return _normalize_llm_number(float(stripped))
    except ValueError:
        pass

    match = re.search(
        r"(-?\d+(?:\.\d+)?)\s*(?:/|out\s+of)\s*(\d+(?:\.\d+)?)",
        stripped,
        re.IGNORECASE,
    )
    if match:
        denom = float(match.group(2))
        if denom > 0:
            return _normalize_llm_number(float(match.group(1)) / denom)

    match = re.search(r"(-?\d+(?:\.\d+)?)\s*%", stripped)
    if match:
        return _normalize_llm_number(float(match.group(1)) / 100.0)

    match = re.search(
        r"(?:score|rating|relevance|coverage|grade)\s*(?:is|of|:|=)?\s*(-?\d+(?:\.\d+)?)",
        stripped,
        re.IGNORECASE,
    )
    if match:
        return _normalize_llm_number(float(match.group(1)))

    # Fall back to a single unambiguous number only (avoids picking years or
    # counts out of prose).
    numbers = re.findall(r"-?\d+(?:\.\d+)?", stripped)
    if len(numbers) == 1:
        return _normalize_llm_number(float(numbers[0]))
    return None


def jaccard_similarity(set_a: set[Any], set_b: set[Any]) -> float:
    """Compute Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    if union == 0:
        return 0.0
    return intersection / union


def generate_cache_key(
    question: str,
    context: list[str],
    answer: str,
    llm: str,
    metrics: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """Generate a deterministic cache key for an evaluation.

    The key includes the resolved metric set (and any extra scoring
    options) so a ``score(metrics=["faithfulness"])`` result can never be
    returned for a later ``score(metrics=["all"])`` call on the same text.
    """
    payload: dict[str, Any] = {
        "question": question,
        "context": sorted(context),
        "answer": answer,
        "llm": llm,
    }
    if metrics is not None:
        payload["metrics"] = sorted(metrics)
    if extra:
        payload["extra"] = extra
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()
