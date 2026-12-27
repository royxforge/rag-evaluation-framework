"""REST endpoints for single evaluation.

POST /v1/evaluate run a single evaluation
"""

from __future__ import annotations

import uuid
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.database import EvalResultDB, get_db
from api.deps import get_owner_id, require_rate_limit
from api.validation import (  # noqa: F401  (re-exported for compatibility)
    ALLOWED_PROVIDERS,
    MAX_OPTION_STRING_LENGTH,
    SCORING_OPTION_BOUNDS,
    parse_evaluate_options,
    validate_llm_string,
)
from rag_evaluation_framework import Evaluator
from rag_evaluation_framework.metrics import METRIC_REGISTRY

logger = structlog.get_logger()
router = APIRouter()


@router.post("/v1/evaluate")
async def evaluate(
    body: dict[str, Any],
    db: AsyncSession = Depends(get_db),
    api_key_data: dict = Depends(require_rate_limit),
) -> dict[str, Any]:
    """Run a single evaluation.

    Request body:
        question: str
        context: list[str]
        answer: str
        metrics: list[str] = ["all"]
        llm: str = "openai/gpt-4o"
        options: dict = {}
    """
    if not isinstance(body, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body must be a JSON object",
        )

    question = body.get("question")
    context = body.get("context", [])
    answer = body.get("answer")
    metrics = body.get("metrics", ["all"])
    llm = body.get("llm", "openai/gpt-4o")
    options = body.get("options", {})

    if (
        not isinstance(question, str)
        or not question.strip()
        or not isinstance(answer, str)
        or not answer.strip()
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="'question' and 'answer' are required strings",
        )
    if not isinstance(context, list) or not all(isinstance(c, str) for c in context):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="'context' must be a list of strings",
        )
    if not isinstance(metrics, list) or not metrics or not all(
        isinstance(m, str) for m in metrics
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="'metrics' must be a non-empty list of metric names",
        )
    invalid_metrics = [
        m for m in metrics if m != "all" and m not in METRIC_REGISTRY
    ]
    if invalid_metrics:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unknown metric(s): {invalid_metrics}. "
                f"Available: {sorted(METRIC_REGISTRY.keys())}"
            ),
        )

    try:
        llm_string = validate_llm_string(llm)
        adapter_config, scoring_options = parse_evaluate_options(llm_string, options)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from None

    evaluator: Evaluator | None = None
    try:
        try:
            evaluator = Evaluator(
                llm=llm_string,
                model_config=adapter_config or None,
                cache=True,
            )
        except ModuleNotFoundError:
            logger.exception("LLM provider dependency missing", llm=llm_string)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Configured LLM provider dependency is not installed on the server",
            ) from None
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from None

        try:
            result = await evaluator.async_score(
                question=question,
                context=context,
                answer=answer,
                metrics=metrics,
                **scoring_options,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from None
        except Exception:
            logger.exception("Evaluation failed", llm=llm_string)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Evaluation failed",
            ) from None
    finally:
        if evaluator is not None:
            aclose = getattr(evaluator.adapter, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception:
                    pass

    # Persist to database
    db_result = EvalResultDB(
        id=uuid.UUID(result.id),
        question=result.question,
        context=result.context,
        answer=result.answer,
        overall_score=result.overall_score,
        faithfulness_score=result.faithfulness.score,
        faithfulness_details=result.faithfulness.details,
        hallucination_rate=result.hallucination_rate.score,
        hallucination_details=result.hallucination_rate.details,
        retrieval_precision=result.retrieval_precision.score,
        retrieval_details=result.retrieval_precision.details,
        answer_relevance=result.answer_relevance.score,
        relevance_details=result.answer_relevance.details,
        context_coverage=result.context_coverage.score,
        coverage_details=result.context_coverage.details,
        ucm_score=result.ucm_confidence.score,
        ucm_details=result.ucm_confidence.details,
        llm_used=llm_string[:100],
        latency_ms=result.latency_ms,
        api_key_id=get_owner_id(api_key_data),
    )
    db.add(db_result)
    await db.commit()

    return result.model_dump()
