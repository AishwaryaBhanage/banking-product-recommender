"""Load test for GET /recommend: latency and throughput at several concurrency levels.

Run with:  python -m bank_recsys.pipelines.load_test      (the API must be running)

Each level runs a fixed number of "virtual users". A user sends one request,
waits for the answer, then sends the next (a closed loop). Latency is measured
on the client, so it includes HTTP and the log write, unlike `latency_ms` in
the log. Every request is a real one: it writes a row to recommendation_log.

Needs httpx, which is in the dev extras.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl

from bank_recsys.config import load_config

PERCENTILES = (50, 95, 99)


def summarise(
    latencies_ms: list[float], errors: int, seconds: float, concurrency: int
) -> dict[str, Any]:
    """One row of the results table. Percentiles cover successful requests only."""
    row: dict[str, Any] = {
        "concurrency": concurrency,
        "requests": len(latencies_ms) + errors,
        "errors": errors,
        "seconds": round(seconds, 2),
        "requests_per_second": round((len(latencies_ms) + errors) / seconds, 1),
    }
    for p in PERCENTILES:
        value = float(np.percentile(latencies_ms, p)) if latencies_ms else None
        row[f"latency_ms_p{p}"] = None if value is None else round(value, 1)
    return row


def one_user(client: httpx.Client, customer_ids: list[int]) -> tuple[list[float], int]:
    """Send the requests one after another. Returns the latencies (ms) and the error count."""
    latencies, errors = [], 0
    for customer_id in customer_ids:
        started = time.perf_counter()
        try:
            ok = client.get(f"/recommend/{customer_id}").status_code == 200
        except httpx.HTTPError:
            ok = False
        if ok:
            latencies.append((time.perf_counter() - started) * 1000)
        else:
            errors += 1
    return latencies, errors


def run_level(client: httpx.Client, customer_ids: list[int], concurrency: int) -> dict[str, Any]:
    """Share `customer_ids` between `concurrency` users and run them at the same time."""
    shares = [customer_ids[user::concurrency] for user in range(concurrency)]
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda share: one_user(client, share), shares))
    seconds = time.perf_counter() - started
    latencies = [ms for user_latencies, _ in results for ms in user_latencies]
    return summarise(latencies, sum(errors for _, errors in results), seconds, concurrency)


def main() -> None:
    cfg = load_config()
    test = cfg["load_test"]
    ids = (
        pl.read_parquet(cfg["api"]["features_file"], columns=["customer_id"])
        .sample(test["n_customers"], seed=cfg["seed"])["customer_id"]
        .to_list()
    )
    # The same customers are reused in every level, so the levels are comparable.
    requests = [ids[i % len(ids)] for i in range(test["requests_per_level"])]
    limits = httpx.Limits(max_connections=max(test["concurrency"]))
    with httpx.Client(base_url=test["base_url"], limits=limits, timeout=30) as client:
        one_user(client, requests[: test["warmup_requests"]])  # not measured
        levels = [run_level(client, requests, c) for c in test["concurrency"]]

    for row in levels:
        print(
            f"{row['concurrency']:>3} users  {row['requests_per_second']:>7} req/s  "
            f"p50 {row['latency_ms_p50']} ms  p95 {row['latency_ms_p95']} ms  "
            f"p99 {row['latency_ms_p99']} ms  errors {row['errors']}"
        )
    out = Path(test["results_file"])
    out.write_text(
        json.dumps(
            {
                "endpoint": "GET /recommend/{customer_id}",
                "distinct_customers": len(ids),
                "warmup_requests": test["warmup_requests"],
                "levels": levels,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
