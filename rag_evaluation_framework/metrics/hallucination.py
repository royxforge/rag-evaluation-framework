"""Hallucination rate metric measures unsupported or fabricated claims in the answer."""

from __future__ import annotations

import re
from typing import Any

from rag_evaluation_framework.adapters.base import LLMAdapter
from rag_evaluation_framework.models import MetricScore
from rag_evaluation_framework.prompts import HALLUCINATION_VERIFY_PROMPT
from rag_evaluation_framework.utils import clamp_score, extract_claims, find_json_value


async def score_hallucination(
    question: str,
    context: list[str],
    answer: str,
    adapter: LLMAdapter,
) -> MetricScore:
    """Score the hallucination rate of an answer.

    Distinguishes between:
        - Context hallucination: contradicts the provided context
        - Factual hallucination: makes claims not verifiable from context

    Returns:
        MetricScore where score = hallucination_rate
        (0.0 = no hallucination, 1.0 = full hallucination).
    """
    context_str = "\n".join(context)
    claims = extract_claims(answer)

    if not claims:
        return MetricScore(
            score=0.0,
            explanation="No claims found in answer no hallucination detected.",
            confidence=0.5,
            details={
                "claims": [],
                "total_claims": 0,
                "context_hallucinations": 0,
                "factual_hallucinations": 0,
            },
        )

    supported_claims = []
    context_hallucinations = []
    factual_hallucinations = []
    claim_details: list[dict[str, Any]] = []

    unverified_claims: list[str] = []

    for claim in claims:
        verify_prompt = HALLUCINATION_VERIFY_PROMPT.format(context=context_str, claim=claim)
        try:
            verify_response = await adapter.complete(verify_prompt, temperature=0.0)
            result: dict[str, Any] | None = _parse_verification(verify_response)
        except Exception:
            # An unverifiable claim is unknown, not hallucinated. Treating it as
            # a factual hallucination inflates the rate on provider errors.
            result = None

        if result is None:
            unverified_claims.append(claim)
            claim_details.append(
                {
                    "claim": claim,
                    "grounded": None,
                    "factual": None,
                    "hallucination_type": "unknown",
                    "reason": "Verification failed",
                }
            )
            continue

        is_grounded = _coerce_bool(result.get("grounded")) is True
        is_factual = _coerce_bool(result.get("factual")) is True
        reason = result.get("reason", "")

        if is_grounded:
            supported_claims.append(claim)
        elif is_factual:
            # Factual claim not grounded = factual hallucination
            factual_hallucinations.append(claim)
        else:
            # Claim contradicts context = context hallucination
            context_hallucinations.append(claim)

        claim_details.append(
            {
                "claim": claim,
                "grounded": is_grounded,
                "factual": is_factual,
                "hallucination_type": "none"
                if is_grounded
                else ("factual" if is_factual else "context"),
                "reason": reason,
            }
        )

    total = len(supported_claims) + len(context_hallucinations) + len(factual_hallucinations)
    if total == 0:
        return MetricScore(
            score=None,
            explanation="Hallucination rate could not be computed: no claim could be verified.",
            confidence=0.0,
            details={
                "failed": True,
                "claims": claim_details,
                "unverified_claims": len(unverified_claims),
            },
        )

    total_hallucinations = len(context_hallucinations) + len(factual_hallucinations)
    rate = clamp_score(total_hallucinations / total)

    explanation_parts = []
    if total_hallucinations == 0:
        explanation_parts.append(f"No hallucination detected all {total} claims are grounded.")
    else:
        explanation_parts.append(
            f"Hallucination rate {rate:.3f}: {total_hallucinations}/{total} claims unsupported."
        )
        if context_hallucinations:
            explanation_parts.append(
                f"{len(context_hallucinations)} context hallucination(s) contradicts context."
            )
        if factual_hallucinations:
            explanation_parts.append(
                f"{len(factual_hallucinations)} factual hallucination(s) not in context."
            )

    explanation = " ".join(explanation_parts)

    details = {
        "claims": claim_details,
        "total_claims": total,
        "unverified_claims": len(unverified_claims),
        "unverified_list": unverified_claims[:5],
        "supported_claims": len(supported_claims),
        "context_hallucinations": len(context_hallucinations),
        "context_hallucination_list": context_hallucinations[:5],
        "factual_hallucinations": len(factual_hallucinations),
        "factual_hallucination_list": factual_hallucinations[:5],
    }

    confidence = clamp_score(min(1.0, total / 5.0))

    return MetricScore(
        score=rate,  # Note: higher = worse hallucination
        explanation=explanation,
        confidence=confidence,
        details=details,
    )


def _coerce_bool(value: Any) -> bool | None:
    """Strictly coerce a parsed JSON/text boolean value.

    Strings are a common LLM response shape; Python truthiness would treat
    ``"false"`` as True, so only explicit representations are accepted.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "1"):
            return True
        if lowered in ("false", "no", "0"):
            return False
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
    return None


def _parse_verification(text: str) -> dict[str, Any] | None:
    """Parse the LLM verification response.

    Returns a dict with boolean ``grounded``/``factual`` values, or None when
    the response cannot be interpreted (which leaves the claim unverified
    instead of fabricating a hallucination verdict).
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None

    result = find_json_value(
        stripped, expected_type=dict, required_key="grounded"
    )
    if isinstance(result, dict):
        grounded = _coerce_bool(result.get("grounded"))
        if grounded is None:
            return None
        factual = _coerce_bool(result.get("factual"))
        if factual is None:
            factual = False
        reason = result.get("reason", "")
        return {
            "grounded": grounded,
            "factual": factual,
            "reason": reason if isinstance(reason, str) else str(reason),
        }

    # Fallback: key/value text such as "grounded: false, factual: true".
    grounded_match = re.search(
        r"grounded\s*[:=]\s*(true|false|yes|no|1|0)\b", stripped, re.IGNORECASE
    )
    if not grounded_match:
        return None
    grounded = _coerce_bool(grounded_match.group(1))
    if grounded is None:
        return None
    factual_match = re.search(
        r"factual\s*[:=]\s*(true|false|yes|no|1|0)\b", stripped, re.IGNORECASE
    )
    factual_val = _coerce_bool(factual_match.group(1)) if factual_match else None
    return {
        "grounded": grounded,
        "factual": factual_val if factual_val is not None else False,
        "reason": stripped[:100],
    }
