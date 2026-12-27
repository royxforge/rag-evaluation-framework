"""Celery task definitions for batch evaluation processing."""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

import structlog
from celery import Celery
from sqlalchemy import select

from api.security import validate_outbound_url

if TYPE_CHECKING:  # pragma: no cover - typing only
    from sqlalchemy.ext.asyncio import AsyncSession

logger = structlog.get_logger()

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")


def _derive_result_backend(url: str) -> str:
    """Derive a Celery result-backend URL that uses a different Redis DB.

    Celery cannot share one Redis database between broker and result backend.
    Naively appending ``"/1"`` to ``redis://host:6379/0`` produced the invalid
    URL ``redis://host:6379/0/1``. This parses the URL and bumps the numeric
    database index by one (defaulting to 1 when no DB is specified).
    """
    if not isinstance(url, str) or not url:
        return url
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    if parts.scheme not in ("redis", "rediss"):
        return url
    path = parts.path or ""
    if path in ("", "/"):
        db = 0
    else:
        segment = path.lstrip("/")
        try:
            db = int(segment)
        except ValueError:
            # Non-numeric path: leave the URL as-is rather than corrupting it.
            return url
    return urlunsplit((parts.scheme, parts.netloc, f"/{db + 1}", parts.query, parts.fragment))


_BROKER_URL = os.environ.get("CELERY_BROKER_URL") or REDIS_URL
_RESULT_BACKEND = os.environ.get("CELERY_RESULT_BACKEND") or _derive_result_backend(_BROKER_URL)

celery_app = Celery(
    "rag-evaluation-framework",
    broker=_BROKER_URL,
    backend=_RESULT_BACKEND,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_max_retries=3,
)


@celery_app.task(bind=True, max_retries=3)
def run_batch_evaluation(
    self,
    job_id: str,
    items: list[dict],
    llm: str,
    webhook_url: str | None = None,
) -> dict[str, Any]:
    """Process a batch of evaluation items.

    Celery task runs each item through the Evaluator, persists results,
    and calls webhook URL on completion.

    Args:
        job_id: UUID string for the batch job.
        items: List of dicts with question, context, answer.
        llm: Model string for evaluation.
        webhook_url: Optional URL to POST results to on completion.

    Returns:
        Dict with job_id, status, result_ids.
    """
    # Run async processing in sync Celery task
    return asyncio.run(_run_batch_async(self, job_id, items, llm, webhook_url))


async def _run_batch_async(
    task,
    job_id: str,
    items: list[dict],
    llm: str,
    webhook_url: str | None,
) -> dict[str, Any]:
    """Async batch processing logic."""
    from api.database import async_session_factory
    from rag_evaluation_framework import Evaluator

    evaluator = Evaluator(llm=llm, cache=True)
    result_ids: list[str] = []
    failures: list[str] = []
    final_status = "failed"
    final_error: str | None = None

    try:
        async with async_session_factory() as session:
            # Update job status to running
            job = await _get_job(session, job_id)
            if job is None:
                return {"job_id": job_id, "status": "failed", "error": "Job not found"}
            job.status = "running"
            await session.commit()

            owner_id = getattr(job, "api_key_id", None)

            for idx, item in enumerate(items):
                try:
                    result = await evaluator.async_score(
                        question=item["question"],
                        context=item.get("context", []),
                        answer=item["answer"],
                    )
                    result_ids.append(result.id)

                    # Persist to DB
                    await _persist_result(
                        session,
                        result,
                        api_key_id=owner_id,
                        llm_used=llm,
                    )

                    # Update progress
                    job.completed_items = idx + 1
                    job.result_ids = list(result_ids)
                    await session.commit()

                    # Update task state
                    task.update_state(
                        state="PROGRESS",
                        meta={
                            "current": idx + 1,
                            "total": len(items),
                            "result_ids": list(result_ids),
                        },
                    )
                except Exception as exc:
                    # A single bad item must not abort the whole batch. Log
                    # details server-side (never expose raw exception text to
                    # the API client) and continue with the remaining items.
                    logger.exception(
                        "Batch item failed",
                        job_id=job_id,
                        item_index=idx,
                        error_type=type(exc).__name__,
                    )
                    failures.append(f"item {idx}: {type(exc).__name__}")
                    await session.rollback()
                    # Re-fetch the job after rollback so the instance is valid.
                    job = await _get_job(session, job_id)
                    if job is None:
                        return {
                            "job_id": job_id,
                            "status": "failed",
                            "error": "Job not found",
                            "result_ids": list(result_ids),
                        }
                    job.status = "running"
                    job.completed_items = len(result_ids)
                    job.result_ids = list(result_ids)
                    await session.commit()

            # Finalize job state
            final_status = "completed" if result_ids else "failed"
            final_error = "; ".join(failures[:20]) if failures else None
            if len(failures) > 20:
                final_error = f"{final_error}; ... and {len(failures) - 20} more failures"
            if final_status == "failed" and final_error is None:
                final_error = "No items were evaluated"

            job.status = final_status
            job.completed_at = datetime.now(timezone.utc)
            job.result_ids = list(result_ids)
            job.error = final_error
            await session.commit()
    finally:
        aclose = getattr(evaluator.adapter, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception:
                pass

    # Call webhook if provided (re-validated: never trust a stored URL blindly)
    if webhook_url:
        try:
            safe_url = validate_outbound_url(webhook_url)
        except ValueError:
            logger.warning("Skipping webhook with invalid URL", job_id=job_id)
            safe_url = None
        if safe_url:
            try:
                import httpx

                async with httpx.AsyncClient(timeout=30.0, follow_redirects=False) as client:
                    response = await client.post(
                        safe_url,
                        json={
                            "job_id": job_id,
                            "status": final_status,
                            "result_ids": list(result_ids),
                        },
                    )
                    if response.status_code >= 400:
                        logger.warning(
                            "Batch webhook returned error status",
                            job_id=job_id,
                            status_code=response.status_code,
                        )
            except Exception:
                logger.exception("Batch webhook delivery failed", job_id=job_id)

    payload: dict[str, Any] = {
        "job_id": job_id,
        "status": final_status,
        "result_ids": list(result_ids),
    }
    if final_error:
        payload["error"] = final_error
    return payload


async def _get_job(session: AsyncSession, job_id: str) -> Any | None:
    """Get a batch job by ID."""
    from api.database import BatchJob

    try:
        uid = uuid.UUID(job_id)
    except ValueError:
        return None

    result = await session.execute(select(BatchJob).where(BatchJob.id == uid))
    return result.scalar_one_or_none()


async def _persist_result(
    session: AsyncSession,
    result,
    *,
    api_key_id: uuid.UUID | None = None,
    llm_used: str | None = None,
) -> None:
    """Persist an EvalResult to the database."""
    from api.database import EvalResultDB

    try:
        result_uuid = uuid.UUID(str(result.id))
    except (ValueError, TypeError, AttributeError):
        result_uuid = uuid.uuid4()

    db_result = EvalResultDB(
        id=result_uuid,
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
        llm_used=(llm_used or result.metadata.get("llm", ""))[:100],
        latency_ms=result.latency_ms,
        api_key_id=api_key_id,
    )
    session.add(db_result)
