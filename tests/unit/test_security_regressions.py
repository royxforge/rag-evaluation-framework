"""Regression tests for security, correctness, and robustness fixes."""

from __future__ import annotations

import asyncio
import sys
import time
import types
import uuid
from pathlib import Path

import pytest
from fastapi import HTTPException

from rag_evaluation_framework import Evaluator
from rag_evaluation_framework.metrics import METRIC_REGISTRY
from rag_evaluation_framework.metrics.faithfulness import _is_supported_verdict
from rag_evaluation_framework.metrics.hallucination import (
    _coerce_bool,
    _parse_verification,
    score_hallucination,
)
from rag_evaluation_framework.models import EvalResult, MetricScore
from rag_evaluation_framework.report import ReportBuilder, _html_fallback_path
from rag_evaluation_framework.utils import (
    compute_bleu,
    find_json_value,
    parse_json_list,
    parse_llm_score,
)

# ---------------------------------------------------------------------------
# HTML escaping / badge direction / report formatting
# ---------------------------------------------------------------------------


def test_html_report_escapes_user_content():
    result = EvalResult(
        question="<script>alert('q')</script>",
        context=["<b>ctx</b>"],
        answer="<img src=x onerror=alert(1)>",
        overall_score=0.5,
        faithfulness=MetricScore(
            score=0.5,
            explanation="<script>alert('expl')</script>",
        ),
    )
    report = result.report(format="html")
    assert "<script>" not in report
    assert "&lt;script&gt;" in report
    assert "<img src=x" not in report
    assert "&lt;img src=x" in report


def test_hallucination_badges_use_inverted_quality():
    clean = EvalResult(
        question="q",
        context=["c"],
        answer="a",
        hallucination_rate=MetricScore(score=0.0),
    )
    bad = EvalResult(
        question="q",
        context=["c"],
        answer="a",
        hallucination_rate=MetricScore(score=1.0),
    )
    clean_html = clean.report(format="html")
    bad_html = bad.report(format="html")

    assert "Hallucination Rate</td><td><span class='badge badge-green'>" in clean_html
    assert "Hallucination Rate</td><td><span class='badge badge-red'>" in bad_html

    assert "hallucination rate-0%25-green" in ReportBuilder(clean).to_ci_badge(
        "hallucination_rate"
    )
    assert "hallucination rate-100%25-red" in ReportBuilder(bad).to_ci_badge(
        "hallucination_rate"
    )


def test_unknown_report_format_raises():
    result = EvalResult(question="q", context=[], answer="a")
    with pytest.raises(ValueError):
        result.report(format="xml")


def test_pdf_fallback_path_only_changes_final_suffix(tmp_path):
    pdf_dir = tmp_path / "dir.pdf"
    out = str(pdf_dir / "report.pdf")
    fallback = Path(_html_fallback_path(out))
    assert fallback == pdf_dir / "report.html"
    assert ".pdf" in str(fallback.parent)

    other = Path(_html_fallback_path(str(tmp_path / "report.txt")))
    assert other.name.endswith(".html")


# ---------------------------------------------------------------------------
# LLM response parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0.8", 0.8),
        ("8/10", 0.8),
        ("8.5/10", 0.85),
        ("8 out of 10", 0.8),
        ("85%", 0.85),
        ("Score: 8", 0.8),
        ("The relevance is 0.9", 0.9),
        ("1.5", None),
        ("-0.2", None),
        ("2024", None),
        ("Published in 2024 and rated 7.", None),
        ("", None),
        ("no numbers here", None),
    ],
)
def test_parse_llm_score(text, expected):
    value = parse_llm_score(text)
    if expected is None:
        assert value is None
    else:
        assert value == pytest.approx(expected)


def test_find_json_value_handles_nested_structures_and_prose():
    text = (
        'Sure! Here is the result: {"claims": ["claim one", "claim two"], '
        '"meta": {"n": 2}} thanks'
    )
    assert find_json_value(text, expected_type=list) == ["claim one", "claim two"]
    nested = 'noise {"a": {"b": [1, {"c": 2}]}} tail'
    assert find_json_value(nested, expected_type=dict) == {"a": {"b": [1, {"c": 2}]}}
    assert find_json_value("no json at all", expected_type=list) is None


def test_parse_json_list_does_not_return_json_fragments():
    parsed = parse_json_list('{"claims": ["First claim", "Second claim"]}')
    assert parsed == ["First claim", "Second claim"]

    fallback = parse_json_list(
        '[\n "unterminated claim\n{"key": "value"}\n- Real standalone claim here'
    )
    assert "Real standalone claim here" in fallback
    assert all(not line.startswith(("{", "[", "}", "]")) for line in fallback)


def test_coerce_bool_is_strict():
    assert _coerce_bool("false") is False
    assert _coerce_bool("False") is False
    assert _coerce_bool("0") is False
    assert _coerce_bool("true") is True
    assert _coerce_bool(1) is True
    assert _coerce_bool(0) is False
    assert _coerce_bool("maybe") is None
    assert _coerce_bool(None) is None


def test_parse_verification_strict_booleans_and_malformed():
    parsed = _parse_verification('{"grounded": "false", "factual": "true", "reason": "no"}')
    assert parsed == {"grounded": False, "factual": True, "reason": "no"}

    nested = _parse_verification(
        'Extra {"x": 1} then {"grounded": true, "factual": false, "reason": "ok"}'
    )
    assert nested is not None
    assert nested["grounded"] is True
    assert nested["factual"] is False

    text_form = _parse_verification("grounded: no, factual: yes")
    assert text_form is not None
    assert text_form["grounded"] is False
    assert text_form["factual"] is True

    assert _parse_verification("I am not sure") is None
    assert _parse_verification("") is None
    # Strict boolean parsing: "false" must not be truthy.
    assert _coerce_bool("false") is False


@pytest.mark.asyncio
async def test_hallucination_uses_strict_booleans_and_unverified_not_hallucination():
    class FalseStringAdapter:
        async def complete(self, prompt, temperature=0.0, **kwargs):
            return '{"grounded": "false", "factual": "true", "reason": "not supported"}'

    class BrokenAdapter:
        async def complete(self, prompt, temperature=0.0, **kwargs):
            return "unparseable nonsense"

    answer = "Paris is the capital of Germany."
    res = await score_hallucination("q", ["ctx"], answer, FalseStringAdapter())
    # "false" must be treated as False (grounded) and factual "true" -> hallucination
    assert res.score == pytest.approx(1.0)
    assert res.details["factual_hallucinations"] == 1

    unknown = await score_hallucination("q", ["ctx"], answer, BrokenAdapter())
    assert unknown.score is None
    assert unknown.details.get("failed") is True


def test_faithfulness_verdict_rejects_negative_tokens():
    assert _is_supported_verdict("SUPPORTED") is True
    assert _is_supported_verdict("The claim is SUPPORTED by the context.") is True
    assert _is_supported_verdict("NOT_SUPPORTED") is False
    assert _is_supported_verdict("UNSUPPORTED") is False
    assert _is_supported_verdict("This claim is not supported") is False
    assert _is_supported_verdict("NOT SUPPORTED") is False


def test_compute_bleu_brevity_penalty_and_empty():
    ref = "the cat sat on the mat"
    assert compute_bleu(ref, ref) == pytest.approx(1.0)
    short = compute_bleu(ref, "the cat sat")
    assert 0.0 < short < 1.0
    assert compute_bleu("", "hello") == 0.0
    assert compute_bleu("hello", "") == 0.0


# ---------------------------------------------------------------------------
# Evaluator behavior
# ---------------------------------------------------------------------------


def test_evaluator_forwards_only_accepted_scorer_kwargs(monkeypatch):
    from tests.conftest import MockLLMAdapter

    captured: dict[str, float] = {}

    async def scorer_with_temp(question, context, answer, adapter, temperature=0.0):
        captured["temperature"] = temperature
        return MetricScore(score=0.5)

    async def scorer_plain(question, context, answer, adapter):
        return MetricScore(score=0.25)

    monkeypatch.setitem(METRIC_REGISTRY, "faithfulness", scorer_with_temp)
    monkeypatch.setitem(METRIC_REGISTRY, "answer_relevance", scorer_plain)

    evaluator = Evaluator(llm="openai/gpt-4o", cache=True, model_config={"api_key": "test"})
    evaluator._adapter = MockLLMAdapter()
    result = evaluator.score(
        question="kwargs forwarding?",
        context=["ctx"],
        answer="ans",
        metrics=["faithfulness", "answer_relevance"],
        temperature=0.3,
    )
    assert captured == {"temperature": 0.3}
    assert result.overall_score == pytest.approx(0.375)


def test_evaluator_rejects_unknown_cache_backend():
    with pytest.raises(ValueError):
        Evaluator(llm="ollama/llama3", cache_backend="bogus")


@pytest.mark.asyncio
async def test_evaluator_sync_score_rejects_running_event_loop():
    evaluator = Evaluator(llm="ollama/llama3")
    with pytest.raises(RuntimeError, match="running event loop"):
        evaluator.score(question="q", context=["c"], answer="a")
    with pytest.raises(RuntimeError, match="running event loop"):
        evaluator.batch_score([{"question": "q", "context": ["c"], "answer": "a"}])


@pytest.mark.asyncio
async def test_async_batch_score_respects_concurrency_and_empty():
    from tests.conftest import MockLLMAdapter

    evaluator = Evaluator(llm="ollama/llama3", cache=True)
    evaluator._adapter = MockLLMAdapter()
    assert await evaluator.async_batch_score([]) == []

    items = [
        {"question": f"Q{i}?", "context": [f"C{i}"], "answer": f"A{i}"}
        for i in range(3)
    ]
    results = await evaluator.async_batch_score(items, metrics=["faithfulness"], max_concurrency=2)
    assert len(results) == 3


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


def test_redis_rate_limit_retry_after_uses_oldest_entry():
    import api.rate_limit as rl

    oldest = time.time() - 3000

    class FakeRedis:
        async def zremrangebyscore(self, key, low, high):
            return 0

        async def zcard(self, key):
            return 5

        async def zrange(self, key, start, end, withscores=False):
            return [("entry", oldest)]

        async def zadd(self, *args, **kwargs):  # pragma: no cover - should not be called
            raise AssertionError("limit exceeded; zadd must not be called")

        async def expire(self, *args, **kwargs):  # pragma: no cover
            return True

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(rl._check_redis_rate_limit(FakeRedis(), "key", 5, 3600))
    retry_after = int(exc_info.value.headers["Retry-After"])
    assert 598 <= retry_after <= 601


def test_memory_rate_limit_retry_after_uses_oldest_entry():
    import api.rate_limit as rl

    key = "test-retry-after-key"
    rl._in_memory_rates.pop(key, None)
    try:
        oldest = time.time() - 3000
        rl._in_memory_rates[key] = [oldest]
        with pytest.raises(HTTPException) as exc_info:
            rl._check_memory_rate_limit(key, 1, 3600)
        retry_after = int(exc_info.value.headers["Retry-After"])
        assert 598 <= retry_after <= 601
        assert rl._in_memory_rates[key][0] == oldest
    finally:
        rl._in_memory_rates.pop(key, None)


# ---------------------------------------------------------------------------
# SSRF validation
# ---------------------------------------------------------------------------


def test_validate_outbound_url_accepts_public_https_ip():
    from api.security import validate_outbound_url

    assert validate_outbound_url("https://1.1.1.1/hook") == "https://1.1.1.1/hook"


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/hook",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.1/internal",
        "http://192.168.1.10/x",
        "http://0.0.0.0/x",
        "http://localhost/x",
        "http://[::1]/x",
        "file:///etc/passwd",
        "ftp://1.1.1.1/x",
        "http://user:pass@1.1.1.1/x",
        "http://1.1.1.1:22/x",
        "",
        "not a url",
    ],
)
def test_validate_outbound_url_rejects_unsafe(url):
    from api.security import validate_outbound_url

    with pytest.raises(ValueError):
        validate_outbound_url(url)


# ---------------------------------------------------------------------------
# API helper functions (no async DB stack required)
# ---------------------------------------------------------------------------


def test_derive_result_backend():
    import api.tasks as tasks

    assert tasks._derive_result_backend("redis://localhost:6379/0") == "redis://localhost:6379/1"
    assert tasks._derive_result_backend("redis://localhost:6379") == "redis://localhost:6379/1"
    assert tasks._derive_result_backend("redis://localhost:6379/2") == "redis://localhost:6379/3"
    assert (
        tasks._derive_result_backend("rediss://host:6380/0?ssl_cert_reqs=none")
        == "rediss://host:6380/1?ssl_cert_reqs=none"
    )
    # Broker and backend must not be the broken double-slashed URL.
    assert "/0/1" not in tasks.celery_app.conf.result_backend


def test_identity_helpers():
    from api.security import (
        caller_can_access,
        get_owner_id,
        is_admin_caller,
        is_admin_claims,
    )

    assert is_admin_claims({"role": "admin"}) is True
    assert is_admin_claims({"scope": "read admin"}) is True
    assert is_admin_claims({"scopes": ["read", "write"]}) is False
    assert is_admin_claims({"is_admin": "true"}) is False
    assert is_admin_claims(None) is False

    owner = uuid.uuid4()
    api_key_caller = {"auth_type": "api_key", "id": str(owner), "is_admin": False}
    jwt_caller = {"auth_type": "jwt", "id": str(uuid.uuid4()), "api_key_id": str(owner)}
    jwt_no_owner = {"auth_type": "jwt", "id": "jwt:abc"}
    admin = {"auth_type": "api_key", "id": str(uuid.uuid4()), "is_admin": True}

    assert get_owner_id(api_key_caller) == owner
    assert get_owner_id(jwt_caller) == owner
    assert get_owner_id(jwt_no_owner) is None
    assert get_owner_id({"auth_type": "env_admin", "id": "env-admin"}) is None

    assert is_admin_caller(admin) is True
    assert is_admin_caller(api_key_caller) is False

    assert caller_can_access(admin, uuid.uuid4()) is True
    assert caller_can_access(api_key_caller, owner) is True
    assert caller_can_access(api_key_caller, uuid.uuid4()) is False
    assert caller_can_access(api_key_caller, None) is False
    assert caller_can_access(jwt_caller, owner) is True
    assert caller_can_access(jwt_no_owner, owner) is False


def test_parse_evaluate_options_validation(monkeypatch):
    from api.validation import parse_evaluate_options, validate_llm_string

    monkeypatch.delenv("OLLAMA_ALLOWED_BASE_URLS", raising=False)

    adapter_cfg, scoring = parse_evaluate_options(
        "openai/gpt-4o", {"num_samples": 3, "temperature": 0.5, "api_key": "sk-test"}
    )
    assert adapter_cfg == {"api_key": "sk-test"}
    assert scoring == {"num_samples": 3, "temperature": 0.5}

    with pytest.raises(ValueError):
        parse_evaluate_options("openai/gpt-4o", {"base_url": "http://127.0.0.1:11434"})
    with pytest.raises(ValueError):
        parse_evaluate_options("ollama/llama3", {"base_url": "http://169.254.169.254"})
    with pytest.raises(ValueError):
        parse_evaluate_options("ollama/llama3", {"unknown_option": 1})
    with pytest.raises(ValueError):
        parse_evaluate_options("ollama/llama3", {"num_samples": True})
    with pytest.raises(ValueError):
        parse_evaluate_options("ollama/llama3", {"num_samples": 1.5})
    with pytest.raises(ValueError):
        parse_evaluate_options("ollama/llama3", {"temperature": 5})
    with pytest.raises(ValueError):
        parse_evaluate_options("ollama/llama3", [])

    monkeypatch.setenv("OLLAMA_ALLOWED_BASE_URLS", "http://localhost:11434")
    adapter_cfg, _ = parse_evaluate_options(
        "ollama/llama3", {"base_url": "http://localhost:11434/"}
    )
    assert adapter_cfg == {"base_url": "http://localhost:11434"}

    assert validate_llm_string(" OpenAI/gpt-4o ") == "openai/gpt-4o"
    for bad in ("no-slash", "unknown/model", "openai/", "openai/bad model", 123):
        with pytest.raises(ValueError):
            validate_llm_string(bad)


def test_validate_batch_items():
    from api.validation import validate_batch_items

    valid = validate_batch_items([{"question": "q", "context": ["c"], "answer": "a", "extra": 1}])
    assert valid == [{"question": "q", "context": ["c"], "answer": "a"}]

    for bad in (
        [],
        "nope",
        ["not-a-dict"],
        [{"question": "", "answer": "a"}],
        [{"question": "q", "answer": ""}],
        [{"question": "q", "answer": "a", "context": [1]}],
        [{"question": "q", "answer": "a", "context": "not-list"}],
    ):
        with pytest.raises(ValueError):
            validate_batch_items(bad)

    with pytest.raises(ValueError):
        validate_batch_items([{"question": "q", "answer": "a"}] * 1001)


def test_persist_result_sets_uuid_and_owner(monkeypatch):
    import api.tasks as tasks

    created: dict = {}

    class FakeDB:
        def __init__(self, **kwargs):
            created.update(kwargs)

    monkeypatch.setitem(sys.modules, "api.database", types.SimpleNamespace(EvalResultDB=FakeDB))

    class FakeSession:
        def add(self, obj):
            self.obj = obj

    result = EvalResult(
        question="q",
        context=["c"],
        answer="a",
        overall_score=0.5,
        metadata={"llm": "openai/gpt-4o"},
    )
    owner = uuid.uuid4()
    session = FakeSession()
    asyncio.run(
        tasks._persist_result(
            session, result, api_key_id=owner, llm_used="ollama/llama3"
        )
    )
    assert created["id"] == uuid.UUID(result.id)
    assert created["api_key_id"] == owner
    assert created["llm_used"] == "ollama/llama3"
    assert created["faithfulness_score"] is None
    assert isinstance(session.obj, FakeDB)

    # Non-UUID result ids are replaced rather than crashing the batch task.
    result.id = "not-a-uuid"
    created.clear()
    asyncio.run(tasks._persist_result(session, result))
    assert isinstance(created["id"], uuid.UUID)
    assert created["api_key_id"] is None


def test_cli_find_regressions_skips_none_scores():
    from cli.main import find_regressions

    regressed = find_regressions(
        [
            ("Faithfulness", None, 0.5),
            ("Overall", 0.8, 0.5),
            ("Hallucination Rate", 0.1, 0.4),
        ],
        0.05,
    )
    names = [entry[0] for entry in regressed]
    assert names == ["Overall", "Hallucination Rate"]
    for entry in regressed:
        assert isinstance(entry[3], float)
