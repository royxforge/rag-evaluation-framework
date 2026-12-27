"""Main Evaluator class the public API for RAG Evaluation Framework."""

from __future__ import annotations

import asyncio
import inspect
import os
import time
from collections import OrderedDict
from typing import Any

from rag_evaluation_framework.adapters import get_adapter
from rag_evaluation_framework.adapters.base import LLMAdapter
from rag_evaluation_framework.metrics import METRIC_REGISTRY
from rag_evaluation_framework.models import ComparisonReport, EvalResult, MetricScore
from rag_evaluation_framework.utils import clamp_score, generate_cache_key

DEFAULT_MAX_CACHE_ENTRIES = 2048
DEFAULT_CACHE_TTL_SECONDS = 3600
DEFAULT_BATCH_CONCURRENCY = 10


def _scorer_kwargs(scorer: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return only the kwargs accepted by a metric scorer.

    Scoring options such as ``num_samples`` or ``relevance_threshold`` are
    forwarded to the scorer that declares them; unrelated options are ignored
    instead of being silently dropped for every metric.
    """
    if not kwargs:
        return {}
    try:
        signature = inspect.signature(scorer)
    except (TypeError, ValueError):
        return dict(kwargs)
    parameters = signature.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return dict(kwargs)
    allowed = {
        name
        for name, param in parameters.items()
        if param.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    allowed -= {"question", "context", "answer", "adapter"}
    return {k: v for k, v in kwargs.items() if k in allowed}


class Evaluator:
    """RAG Evaluation Framework main evaluation interface.

    Usage:
        evaluator = Evaluator(llm="openai/gpt-4o")
        result = evaluator.score(
            question="What is the capital of France?",
            context=["France is in Europe. Its capital is Paris."],
            answer="Paris is the capital of France."
        )
        print(result.overall_score)
    """

    def __init__(
        self,
        llm: str = "openai/gpt-4o",
        model_config: dict | None = None,
        cache: bool = True,
        cache_backend: str = "memory",
    ):
        """Initialize the evaluator.

        Args:
            llm: Model string in 'provider/model' format.
            model_config: Optional config dict passed to the LLM adapter.
            cache: Whether to cache results.
            cache_backend: Cache backend: 'memory' or 'redis'.
            Redis requires optional 'redis' package.
        """
        if cache_backend not in ("memory", "redis"):
            raise ValueError("cache_backend must be 'memory' or 'redis'")
        self._llm_string: str = llm
        self._model_config: dict = model_config or {}
        self._adapter: LLMAdapter = get_adapter(llm, config=model_config)
        self._cache_enabled: bool = cache
        self._cache: OrderedDict[str, EvalResult] = OrderedDict()
        self._cache_max_entries: int = DEFAULT_MAX_CACHE_ENTRIES
        self._cache_backend: str = cache_backend
        self._redis_client: Any | None = None
        self._redis_unavailable: bool = False

    def _cache_put(self, key: str, value: EvalResult) -> None:
        """Store in the bounded in-memory LRU cache."""
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_max_entries:
            self._cache.popitem(last=False)

    def _cache_get(self, key: str) -> EvalResult | None:
        value = self._cache.get(key)
        if value is not None:
            self._cache.move_to_end(key)
        return value

    @staticmethod
    def _redis_key(cache_key: str) -> str:
        return f"rag_eval:cache:{cache_key}"

    def _get_redis_client(self) -> Any:
        if self._redis_client is None:
            import redis.asyncio as aioredis

            url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
            self._redis_client = aioredis.from_url(url, decode_responses=True)
        return self._redis_client

    async def _redis_cache_get(self, cache_key: str) -> EvalResult | None:
        if self._cache_backend != "redis" or self._redis_unavailable:
            return None
        try:
            client = self._get_redis_client()
            raw = await client.get(self._redis_key(cache_key))
            if raw is None:
                return None
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            return EvalResult.model_validate_json(raw)
        except Exception:
            # Redis is an optional acceleration backend; degrade to memory.
            self._redis_unavailable = True
            return None

    async def _redis_cache_put(self, cache_key: str, value: EvalResult) -> None:
        if self._cache_backend != "redis" or self._redis_unavailable:
            return
        try:
            client = self._get_redis_client()
            await client.set(
                self._redis_key(cache_key),
                value.model_dump_json(),
                ex=DEFAULT_CACHE_TTL_SECONDS,
            )
        except Exception:
            self._redis_unavailable = True

    @property
    def adapter(self) -> LLMAdapter:
        """Return the underlying LLM adapter."""
        return self._adapter

    def score(
        self,
        question: str,
        context: list[str],
        answer: str,
        metrics: list[str] | None = None,
        **kwargs: Any,
    ) -> EvalResult:
        """Run a synchronous evaluation.

        Args:
            question: The user's question.
            context: Retrieved context chunks.
            answer: The generated answer.
            metrics: List of metrics to compute (default: all).
            **kwargs: Additional options.

        Returns:
            EvalResult with all metric scores.

        Raises:
            RuntimeError: If called while an event loop is already running
                (use ``await evaluator.async_score(...)`` instead).
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.async_score(question, context, answer, metrics=metrics, **kwargs)
            )
        raise RuntimeError(
            "Evaluator.score() cannot be called from a running event loop; "
            "use 'await evaluator.async_score(...)' instead."
        )

    async def async_score(
        self,
        question: str,
        context: list[str],
        answer: str,
        metrics: list[str] | None = None,
        **kwargs: Any,
    ) -> EvalResult:
        """Run an async evaluation.

        Args:
            question: The user's question.
            context: Retrieved context chunks.
            answer: The generated answer.
            metrics: List of metrics to compute (default: all).
            **kwargs: Additional options.

        Returns:
            EvalResult with all metric scores.
        """
        metrics = metrics or ["all"]

        # Determine which metrics to run first so the cache key can include
        # the resolved set: a single-metric result must never satisfy an
        # "all metrics" lookup (or vice versa).
        if "all" in metrics:
            metric_names = list(METRIC_REGISTRY.keys())
        else:
            metric_names = [m for m in metrics if m in METRIC_REGISTRY]

        if not metric_names:
            raise ValueError(
                f"No valid metrics specified. Available: {list(METRIC_REGISTRY.keys())}"
            )

        # Check cache (key includes metric set + scoring options)
        extra_opts = {k: v for k, v in kwargs.items() if k != "cache_backend"}
        cache_key = generate_cache_key(
            question,
            context,
            answer,
            self._llm_string,
            metrics=metric_names,
            extra=extra_opts or None,
        )
        if self._cache_enabled:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached
            redis_cached = await self._redis_cache_get(cache_key)
            if redis_cached is not None:
                self._cache_put(cache_key, redis_cached)
                return redis_cached

        start_time = time.time()

        # Run all selected metrics in parallel, forwarding only the scoring
        # options each scorer actually accepts.
        tasks = {}
        for name in metric_names:
            scorer = METRIC_REGISTRY[name]
            scorer_options = _scorer_kwargs(scorer, kwargs)
            tasks[name] = scorer(question, context, answer, self._adapter, **scorer_options)

        results = await asyncio.gather(*tasks.values(), return_exceptions=True)

        # Collect results
        metric_scores: dict[str, MetricScore] = {}
        for name, result in zip(tasks.keys(), results):
            # ``gather(return_exceptions=True)`` may yield BaseException.
            if isinstance(result, BaseException):
                # A failed metric carries no score: `None` keeps it out of the
                # aggregate instead of contributing a fabricated 0.0.
                metric_scores[name] = MetricScore(
                    score=None,
                    explanation=f"Metric {name} failed: {result}",
                    confidence=0.0,
                    details={"error": str(result), "failed": True},
                )
            else:
                metric_scores[name] = result

        # Build EvalResult
        faithfulness = metric_scores.get("faithfulness", MetricScore())
        hallucination = metric_scores.get("hallucination", MetricScore())
        retrieval_precision = metric_scores.get("retrieval_precision", MetricScore())
        answer_relevance = metric_scores.get("answer_relevance", MetricScore())
        context_coverage = metric_scores.get("context_coverage", MetricScore())
        ucm_confidence = metric_scores.get("ucm_confidence", MetricScore())

        # Overall score: average over the metrics actually computed, so a
        # single-metric evaluation does not divide by 6 (yielding ~0.16 for a
        # perfect score). Hallucination is inverted: lower rate = better.
        computed: list[float] = []
        if "faithfulness" in metric_scores and faithfulness.score is not None:
            computed.append(faithfulness.score)
        if "hallucination" in metric_scores and hallucination.score is not None:
            computed.append(1.0 - hallucination.score)
        if "retrieval_precision" in metric_scores and retrieval_precision.score is not None:
            computed.append(retrieval_precision.score)
        if "answer_relevance" in metric_scores and answer_relevance.score is not None:
            computed.append(answer_relevance.score)
        if "context_coverage" in metric_scores and context_coverage.score is not None:
            computed.append(context_coverage.score)
        if "ucm_confidence" in metric_scores and ucm_confidence.score is not None:
            computed.append(ucm_confidence.score)
        overall = clamp_score(sum(computed) / len(computed)) if computed else 0.0

        latency_ms = int((time.time() - start_time) * 1000)

        eval_result = EvalResult(
            question=question,
            context=context,
            answer=answer,
            overall_score=overall,
            faithfulness=faithfulness,
            hallucination_rate=hallucination,
            retrieval_precision=retrieval_precision,
            answer_relevance=answer_relevance,
            context_coverage=context_coverage,
            ucm_confidence=ucm_confidence,
            metadata={"llm": self._llm_string, "metrics_computed": metric_names},
            latency_ms=latency_ms,
        )

        # Cache result
        if self._cache_enabled:
            self._cache_put(cache_key, eval_result)
            await self._redis_cache_put(cache_key, eval_result)

        return eval_result

    def batch_score(
        self,
        items: list[dict],
        metrics: list[str] | None = None,
        **kwargs: Any,
    ) -> list[EvalResult]:
        """Run evaluations for multiple items.

        Args:
            items: List of dicts with 'question', 'context', 'answer' keys.
            metrics: List of metrics to compute.
            **kwargs: Additional options.

        Returns:
            List of EvalResult objects.

        Raises:
            RuntimeError: If called while an event loop is already running
                (use ``await evaluator.async_batch_score(...)`` instead).
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.async_batch_score(items, metrics=metrics, **kwargs)
            )
        raise RuntimeError(
            "Evaluator.batch_score() cannot be called from a running event loop; "
            "use 'await evaluator.async_batch_score(...)' instead."
        )

    async def async_batch_score(
        self,
        items: list[dict],
        metrics: list[str] | None = None,
        **kwargs: Any,
    ) -> list[EvalResult]:
        """Async batch evaluation with bounded concurrency."""
        max_concurrency = kwargs.pop("max_concurrency", DEFAULT_BATCH_CONCURRENCY)
        try:
            limit = max(1, int(max_concurrency))
        except (TypeError, ValueError):
            raise ValueError("max_concurrency must be a positive integer") from None
        semaphore = asyncio.Semaphore(limit)

        async def _one(item: dict) -> EvalResult:
            async with semaphore:
                return await self.async_score(
                    item["question"],
                    item["context"],
                    item["answer"],
                    metrics=metrics,
                    **kwargs,
                )

        if not items:
            return []
        return list(await asyncio.gather(*(_one(item) for item in items)))

    async def _batch_score_async(
        self,
        items: list[dict],
        metrics: list[str] | None = None,
        **kwargs: Any,
    ) -> list[EvalResult]:
        """Async batch evaluation (kept for backwards compatibility)."""
        return await self.async_batch_score(items, metrics=metrics, **kwargs)

    def compare(self, result_a: EvalResult, result_b: EvalResult) -> ComparisonReport:
        """Compare two evaluation results.

        Args:
            result_a: First evaluation result.
            result_b: Second evaluation result.

        Returns:
            ComparisonReport with score deltas and verdict.
        """
        score_deltas: dict[str, float] = {}
        metrics_to_compare = [
            ("overall_score", "overall"),
            ("faithfulness", "faithfulness"),
            ("hallucination_rate", "hallucination rate"),
            ("retrieval_precision", "retrieval precision"),
            ("answer_relevance", "answer relevance"),
            ("context_coverage", "context coverage"),
            ("ucm_confidence", "UCM confidence"),
        ]

        for attr, label in metrics_to_compare:
            val_a = getattr(result_a, attr)
            val_b = getattr(result_b, attr)
            if isinstance(val_a, MetricScore):
                if val_a.score is None or val_b.score is None:
                    continue
                delta = val_b.score - val_a.score
                # Hallucination rate is lower-is-better: invert so that a
                # positive delta always means "B improved".
                if attr == "hallucination_rate":
                    delta = -delta
            else:
                delta = float(val_b) - float(val_a)
            score_deltas[label] = round(delta, 4)

        improved = sum(1 for d in score_deltas.values() if d > 0)
        declined = sum(1 for d in score_deltas.values() if d < 0)
        total = len(score_deltas)
        unchanged = total - improved - declined
        decided = improved + declined

        if decided == 0:
            verdict = "Results are comparable: no metric changed."
        elif improved > declined:
            verdict = (
                f"Result B is better: improved on {improved}/{decided} changed metrics "
                f"({unchanged} unchanged)."
            )
        elif declined > improved:
            verdict = (
                f"Result A is better: declined on {declined}/{decided} changed metrics "
                f"({unchanged} unchanged)."
            )
        else:
            verdict = (
                f"Results are comparable: {improved} improved and {declined} declined "
                f"({unchanged} unchanged)."
            )

        return ComparisonReport(
            result_a=result_a,
            result_b=result_b,
            score_deltas=score_deltas,
            verdict=verdict,
        )

    def clear_cache(self) -> None:
        """Clear the in-memory evaluation cache."""
        self._cache.clear()

    async def aclear_cache(self) -> None:
        """Clear both in-memory and Redis-backed cache entries."""
        self._cache.clear()
        if self._cache_backend != "redis" or self._redis_unavailable:
            return
        try:
            client = self._get_redis_client()
            async for key in client.scan_iter(match="rag_eval:cache:*"):
                await client.delete(key)
        except Exception:
            self._redis_unavailable = True
