"""Request lists: unique ids, counted tokens, bounds, and bodies checked against their plan."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from raglab.ledger import Pricing
from raglab.plan4 import as_request, count_all, line_for, read_plan, total_bound, write_plan

STAGE = Path(__file__).resolve().parents[1]
BODY = {"model": "claude-haiku-5-5", "max_tokens": 16000, "messages": [{"role": "user", "content": "q"}]}


def test_identical_bodies_in_two_conditions_get_two_lines_and_one_count(tmp_path: Path) -> None:
    pricing = Pricing.load(STAGE / "pricing.json")
    a, b = line_for("hhr-2.4k-med", "q022", 0, BODY), line_for("oracle-4.8k-med", "q022", 0, BODY)
    assert a.custom_id != b.custom_id and a.body_sha256 == b.body_sha256
    calls = []
    lines = count_all([a, b], {a.custom_id: BODY, b.custom_id: BODY}, lambda body: calls.append(1) or 1000, pricing)
    assert len(calls) == 1
    assert lines[0].input_tokens == 1114  # 1000 * 1.05 + 64
    # (1114 * 0.10 + 16000 * 0.50) / 1e6, halved for a batch
    assert Decimal(lines[0].bound) == (1114 * Decimal("0.10") + 16000 * Decimal("0.50")) / 10**6 / 2 * Decimal("1.1")
    assert total_bound(lines) == 2 * Decimal(lines[0].bound)
    write_plan(tmp_path / "requests.jsonl", lines)
    assert read_plan(tmp_path / "requests.jsonl") == lines
    with pytest.raises(ValueError, match="share a custom_id"):
        write_plan(tmp_path / "dupes.jsonl", [lines[0], lines[0]])


def test_counting_waits_out_rate_limits_and_transient_errors_since_a_count_is_free() -> None:
    # the pilot's first `gen submit` began counting the 120 distinct bodies of its 132 requests back to back,
    # and the 100-a-minute limit refused it (HTTP 429)
    from raglab.llm import ApiError
    from raglab.plan4 import count_one
    from raglab.runner import MAX_RATE_LIMIT_WAITS, MAX_SERVER_RETRIES

    pricing = Pricing.load(STAGE / "pricing.json")
    a, b = line_for("hhr-4.8k-med", "q001", 0, BODY), line_for("hhr-4.8k-med", "q002", 0, {**BODY, "max_tokens": 9})
    failures = [ApiError("rate_limited", 429, retry_after=13.0), ApiError("rate_limited", 429),
                ApiError("server", 529), ApiError("connection")]
    calls, waits, reports = [], [], []

    def flaky(body):
        calls.append(body)
        if failures:
            raise failures.pop(0)
        return 1000

    lines = count_all([a, b], {a.custom_id: BODY, b.custom_id: {**BODY, "max_tokens": 9}}, flaky, pricing,
                      sleep=waits.append, report=reports.append)
    assert [line.input_tokens for line in lines] == [1114, 1114]  # the same counts, fetched more slowly
    assert waits == [13.0, 60.0, 2, 4]  # retry-after when given, else a minute; then the runner's backoff
    assert len(calls) == 6
    assert reports == ["counting tokens: rate-limited (1 of 10); waiting 13 s",
                       "counting tokens: rate-limited (2 of 10); waiting 60 s",
                       "counting tokens: server error (1 of 5); waiting 2 s",
                       "counting tokens: connection error (2 of 5); waiting 4 s"]  # every wait is said aloud

    reports.clear()  # a long count says how far it has got
    many = {line_for("hhr-4.8k-med", f"q{n:03d}", 0, {**BODY, "max_tokens": n + 1}): {**BODY, "max_tokens": n + 1}
            for n in range(150)}
    count_all(list(many), {line.custom_id: body for line, body in many.items()}, lambda body: 10, pricing,
              report=reports.append)
    assert reports == ["counted 100 of 150 distinct requests", "counted 150 of 150 distinct requests"]

    def refuse(kind, status=None):
        def call(body):
            raise ApiError(kind, status)
        return call

    waits.clear()
    with pytest.raises(ApiError, match="rate_limited"):
        count_one(refuse("rate_limited", 429), BODY, sleep=waits.append)
    assert len(waits) == MAX_RATE_LIMIT_WAITS  # then it stops (test_cli4 checks nothing was reserved)
    waits.clear()
    with pytest.raises(ApiError, match="server"):
        count_one(refuse("server", 500), BODY, sleep=waits.append)
    assert len(waits) == MAX_SERVER_RETRIES
    waits.clear()
    with pytest.raises(ApiError, match="client"):
        count_one(refuse("client", 400), BODY, sleep=waits.append)
    assert waits == []  # a malformed request isn't transient


def test_a_body_that_changed_since_planning_is_refused() -> None:
    pricing = Pricing.load(STAGE / "pricing.json")
    planned = line_for("hhr-4.8k-med", "q001", 1, BODY)
    (counted_line,) = count_all([planned], {planned.custom_id: BODY}, lambda body: 10, pricing)
    req = as_request(counted_line, BODY)
    assert req.custom_id == planned.custom_id and req.sample == 1
    with pytest.raises(ValueError, match="differs from the planned one"):
        as_request(counted_line, {**BODY, "max_tokens": 1})
    with pytest.raises(ValueError, match="never counted"):
        as_request(planned, BODY)
