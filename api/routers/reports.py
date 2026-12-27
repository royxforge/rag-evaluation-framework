"""REST endpoints for retrieving and listing reports.

GET /v1/reports list recent evaluation results
GET /v1/reports/{result_id} retrieve a stored evaluation result
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.database import EvalResultDB, get_db
from api.deps import caller_can_access, get_api_key, get_owner_id, is_admin_caller
from rag_evaluation_framework import EvalResult
from rag_evaluation_framework.models import MetricScore

logger = structlog.get_logger()
router = APIRouter()


@router.get("/v1/reports")
async def list_reports(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
    api_key_data: dict = Depends(get_api_key),
) -> list[dict[str, Any]]:
    """List recent evaluation results with summary scores.

    Results are ordered by creation date (newest first) and scoped to the
    caller's API key unless the caller is an administrator.
    """
    stmt = select(EvalResultDB).order_by(EvalResultDB.created_at.desc())
    if not is_admin_caller(api_key_data):
        owner_id = get_owner_id(api_key_data)
        if owner_id is None:
            return []
        stmt = stmt.where(EvalResultDB.api_key_id == owner_id)
    result = await db.execute(stmt.offset(offset).limit(limit))
    rows = result.scalars().all()
    return [
        {
            "id": str(row.id),
            "question": row.question,
            "overall_score": row.overall_score,
            "latency_ms": row.latency_ms,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "faithfulness_score": row.faithfulness_score,
            "hallucination_rate": row.hallucination_rate,
            "retrieval_precision": row.retrieval_precision,
            "answer_relevance": row.answer_relevance,
            "context_coverage": row.context_coverage,
            "ucm_score": row.ucm_score,
        }
        for row in rows
    ]


@router.get("/v1/reports/{result_id}")
async def get_report(
    result_id: str,
    background_tasks: BackgroundTasks,
    format: str = Query("json", pattern="^(json|html|markdown|pdf)$"),
    db: AsyncSession = Depends(get_db),
    api_key_data: dict = Depends(get_api_key),
) -> Any:
    """Retrieve a stored evaluation result.

    Args:
        result_id: UUID of the evaluation result.
        format: Output format: 'json', 'html', or 'pdf'.

    Returns:
        Report in the requested format.
    """
    try:
        uid = UUID(result_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid result ID format",
        )

    result = await db.execute(select(EvalResultDB).where(EvalResultDB.id == uid))
    db_row = result.scalar_one_or_none()

    if db_row is None or not caller_can_access(
        api_key_data, cast(UUID | None, db_row.api_key_id)
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Result not found",
        )

    # Preserve None for metrics that failed: never reconstruct a failed
    # metric as a plausible numeric 0.0.
    faithfulness = MetricScore(
        score=cast(float | None, db_row.faithfulness_score),
        details=(
            cast(dict[str, Any], db_row.faithfulness_details)
            if db_row.faithfulness_details is not None
            else {}
        ),
    )
    hallucination_rate = MetricScore(
        score=cast(float | None, db_row.hallucination_rate),
        details=cast(dict[str, Any], db_row.hallucination_details)
        if db_row.hallucination_details is not None
        else {},
    )
    retrieval_precision = MetricScore(
        score=cast(float | None, db_row.retrieval_precision),
        details=(
            cast(dict[str, Any], db_row.retrieval_details)
            if db_row.retrieval_details is not None
            else {}
        ),
    )
    answer_relevance = MetricScore(
        score=cast(float | None, db_row.answer_relevance),
        details=(
            cast(dict[str, Any], db_row.relevance_details)
            if db_row.relevance_details is not None
            else {}
        ),
    )
    context_coverage = MetricScore(
        score=cast(float | None, db_row.context_coverage),
        details=(
            cast(dict[str, Any], db_row.coverage_details)
            if db_row.coverage_details is not None
            else {}
        ),
    )
    ucm_confidence = MetricScore(
        score=cast(float | None, db_row.ucm_score),
        details=(
            cast(dict[str, Any], db_row.ucm_details) if db_row.ucm_details is not None else {}
        ),
    )

    def _v(value, default=None):
        return value if value is not None else default

    eval_result = EvalResult(
        id=str(db_row.id),
        question=_v(db_row.question, ""),
        context=_v(db_row.context, []),
        answer=_v(db_row.answer, ""),
        overall_score=_v(db_row.overall_score, 0.0),
        faithfulness=faithfulness,
        hallucination_rate=hallucination_rate,
        retrieval_precision=retrieval_precision,
        answer_relevance=answer_relevance,
        context_coverage=context_coverage,
        ucm_confidence=ucm_confidence,
        metadata=_v(db_row.extra_metadata, {}),
        latency_ms=_v(db_row.latency_ms, 0),
    )

    if format == "json":
        return eval_result.model_dump()
    if format == "html":
        return HTMLResponse(content=eval_result.report(format="html"))
    if format == "markdown":
        return PlainTextResponse(
            content=eval_result.report(format="markdown"),
            media_type="text/markdown; charset=utf-8",
        )

    # format == "pdf"
    from rag_evaluation_framework.report import ReportBuilder

    builder = ReportBuilder(eval_result)
    tmpdir = tempfile.mkdtemp(prefix="rag_eval_report_")
    pdf_path = os.path.join(tmpdir, "report.pdf")
    try:
        path = builder.to_pdf(pdf_path)
        if str(path).lower().endswith(".html"):
            # WeasyPrint unavailable: to_pdf wrote an HTML fallback. Serve it
            # as HTML (not as application/pdf) and clean up the temp dir.
            content = Path(path).read_text(encoding="utf-8")
            shutil.rmtree(tmpdir, ignore_errors=True)
            return HTMLResponse(content=content)
        background_tasks.add_task(shutil.rmtree, tmpdir, ignore_errors=True)
        return FileResponse(
            path, media_type="application/pdf", filename=f"report_{result_id[:8]}.pdf"
        )
    except Exception:
        logger.exception("PDF report generation failed", result_id=result_id)
        shutil.rmtree(tmpdir, ignore_errors=True)
        return HTMLResponse(content=eval_result.report(format="html"))
