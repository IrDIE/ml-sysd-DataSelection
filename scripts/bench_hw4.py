"""Exercise the actual HTTP service in a separate process, over loopback."""

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from http.client import HTTPConnection, HTTPException
from pathlib import Path

SERVICE = Path(__file__).with_name("serve_hw4.py")
SCENARIOS = [(100, 1), (1000, 1), (1000, 4), (1000, 8), (10000, 4)]
WARMUP = 8
METRICS = (
    "rows",
    "budget",
    "clients",
    "requests",
    "errors",
    "seconds",
    "req_s",
    "p50_ms",
    "p95_ms",
    "p99_ms",
)


def request_body(n, seed):
    rows = [
        {"id": f"s{i}", "ride": f"r{i // 3}", "group": f"G{1 + i % 3}", "context": f"c{i % 7}"}
        for i in range(n)
    ]
    return json.dumps(
        {"snapshot": "load-demo", "budget": n // 5, "seed": seed, "candidates": rows},
        separators=(",", ":"),
    ).encode()


def post(port, body, budget):
    start = time.perf_counter()
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", "/v1/select", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        result = json.loads(response.read())
        ids = result.get("selected_ids", [])
        ok = (
            response.status == 200
            and result.get("shortfall") == 0
            and len(ids) == len(set(ids)) == budget
            and sum(result["selected_by_group"].values()) == budget
        )
    except (OSError, ValueError, KeyError, HTTPException):
        ok = False
    finally:
        conn.close()
    return ok, 1000 * (time.perf_counter() - start)


def measure(port, rows, clients, requests):
    bodies = [request_body(rows, seed) for seed in range(WARMUP)]
    budget = rows // 5

    def once(i):
        return post(port, bodies[i % len(bodies)], budget)

    with ThreadPoolExecutor(max_workers=clients) as workers:
        if not all(ok for ok, _ in workers.map(once, range(WARMUP))):
            raise RuntimeError("Warm-up failed")
        start = time.perf_counter()
        samples = list(workers.map(once, range(requests)))
        elapsed = time.perf_counter() - start
    latency = sorted(ms for ok, ms in samples if ok)

    def percentile(q):
        return round(latency[math.ceil(q * len(latency)) - 1], 3) if latency else None

    return dict(
        rows=rows,
        budget=budget,
        clients=clients,
        requests=requests,
        errors=requests - len(latency),
        seconds=round(elapsed, 4),
        req_s=round(len(latency) / elapsed, 2),
        p50_ms=percentile(0.5),
        p95_ms=percentile(0.95),
        p99_ms=percentile(0.99),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requests", type=int, default=200, help="measured requests per scenario")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.requests < 1:
        p.error("--requests must be positive")
    proc = subprocess.Popen(
        [sys.executable, "-B", str(SERVICE), "--port", "0"], stdout=subprocess.PIPE, text=True
    )
    try:
        ready = json.loads(proc.stdout.readline())
        results = []
        for rows, clients in SCENARIOS:
            result = measure(ready["port"], rows, clients, args.requests)
            results.append(result)
            print(result, flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "load.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    environment = dict(
        utc=datetime.now(UTC).isoformat(timespec="seconds"),
        os=platform.system(),
        os_release=platform.release(),
        architecture=platform.machine(),
        python=platform.python_version(),
        model_version=ready["model_version"],
        warmup_per_scenario=WARMUP,
    )
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    if any(row["errors"] for row in results):
        raise SystemExit("Responses failed validation; see load.csv")


if __name__ == "__main__":
    main()
