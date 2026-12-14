"""The load-test helpers, run against a fake API (no server, no database)."""

import httpx

from bank_recsys.pipelines.load_test import run_level, summarise

FAILING_ID = 13


def fake_api(request: httpx.Request) -> httpx.Response:
    customer_id = int(request.url.path.rsplit("/", 1)[1])
    return httpx.Response(500 if customer_id == FAILING_ID else 200, json={})


def test_summarise_percentiles_and_throughput() -> None:
    latencies = [float(ms) for ms in range(1, 101)]  # 1..100 ms
    row = summarise(latencies, errors=0, seconds=2.0, concurrency=4)
    assert row["requests"] == 100
    assert row["requests_per_second"] == 50.0
    assert row["latency_ms_p50"] == 50.5
    assert row["latency_ms_p95"] < row["latency_ms_p99"] <= 100.0


def test_summarise_counts_errors_as_requests() -> None:
    row = summarise([10.0, 20.0], errors=2, seconds=1.0, concurrency=1)
    assert row["requests"] == 4
    assert row["errors"] == 2


def test_summarise_with_no_successes_has_no_percentiles() -> None:
    row = summarise([], errors=3, seconds=1.0, concurrency=1)
    assert row["latency_ms_p50"] is None


def test_run_level_sends_every_request_once() -> None:
    seen: list[int] = []

    def recording_api(request: httpx.Request) -> httpx.Response:
        seen.append(int(request.url.path.rsplit("/", 1)[1]))
        return fake_api(request)

    ids = list(range(1, 21))  # includes FAILING_ID
    transport = httpx.MockTransport(recording_api)
    with httpx.Client(base_url="http://test", transport=transport) as client:
        row = run_level(client, ids, concurrency=4)
    assert sorted(seen) == ids
    assert row["requests"] == 20
    assert row["errors"] == 1
    assert row["concurrency"] == 4
