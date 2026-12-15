"""Batch inference for the cluster allocation policy fitted in HW3 (standard library)."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

CURVES = Path(__file__).resolve().parents[1] / "reports" / "hw3" / "pilot_curves.csv"
GROUPS = ("G1", "G2", "G3")
STEP = 24
PILOT = 48
MAX_ROWS = 10_000
MAX_BODY = 2 * 1024**2
TOKEN = re.compile(r"[A-Za-z0-9._:-]{1,128}")


def load_policy(path=CURVES, fit_seed=11):
    raw = path.read_bytes()
    slopes = {}
    # The 48-row entry contains the coefficient fitted on both the 24- and 48-scene probes.
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        if int(row["seed"]) != fit_seed or int(row["added"]) != PILOT:
            continue
        group, slope = row["group"], float(row["slope"])
        if group in slopes or not math.isfinite(slope) or slope < 0:
            raise ValueError("Invalid pilot coefficients")
        slopes[group] = slope
    if set(slopes) != set(GROUPS):
        raise ValueError("Incomplete pilot groups")
    version = f"adaptive-v1-s{fit_seed}-{hashlib.sha256(raw).hexdigest()[:16]}"
    return version, slopes


def integer(value, maximum):
    return type(value) is int and 0 <= value <= maximum


def token(value):
    return isinstance(value, str) and TOKEN.fullmatch(value) is not None


def select(payload, policy):
    version, slopes = policy
    required = {"snapshot", "budget", "candidates"}
    optional = {"seed", "added_by_group"}
    if not isinstance(payload, dict) or not required <= payload.keys() <= required | optional:
        raise ValueError("Expected snapshot, budget, candidates; optional seed, added_by_group")
    snapshot, budget, rows = (payload[k] for k in ("snapshot", "budget", "candidates"))
    seed = payload.get("seed", 0)
    if not token(snapshot) or not integer(seed, 2**32 - 1) or not integer(budget, MAX_ROWS):
        raise ValueError("Invalid snapshot, seed or scene budget")
    if not isinstance(rows, list) or len(rows) > MAX_ROWS:
        raise ValueError("Invalid candidate list")
    previous = payload.get("added_by_group", {})
    if (
        not isinstance(previous, dict)
        or previous.keys() - set(GROUPS)
        or not all(integer(n, 2**32 - 1) for n in previous.values())
    ):
        raise ValueError("Invalid post-pilot group counts")

    ordered = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"id", "ride", "context", "group"}:
            raise ValueError("Expected candidate id, ride, context and group")
        sid, ride, context, group = (row[k] for k in ("id", "ride", "context", "group"))
        if not all(token(v) for v in (sid, ride, context, group)) or group not in GROUPS:
            raise ValueError("Invalid candidate or uncalibrated group")
        if sid in seen:
            raise ValueError("Duplicate candidate id")
        seen.add(sid)
        rank = hashlib.sha256(f"{seed}/{sid}".encode()).digest()
        ordered.append((rank, sid, group, ride, context))

    queues = {g: [] for g in GROUPS}
    ride_counts = Counter()
    for _, sid, group, ride, context in sorted(ordered):
        cell = (ride, group, context)
        if ride_counts[cell] < 3:
            queues[group].append(sid)
            ride_counts[cell] += 1

    selected = []
    taken = dict.fromkeys(GROUPS, 0)
    while len(selected) < budget:
        left = {g: len(queues[g]) - taken[g] for g in GROUPS if len(queues[g]) > taken[g]}
        if not left:
            break
        step = min(STEP, budget - len(selected), max(left.values()))
        available = [g for g in left if left[g] >= step]

        priority = {}
        for g in available:
            n = previous.get(g, 0) + taken[g]
            priority[g] = (slopes[g] * math.log1p(step / (STEP + PILOT + n)), -n)
        group = max(available, key=priority.__getitem__)
        start = taken[group]
        selected.extend(queues[group][start : start + step])
        taken[group] += step
    return {
        "snapshot": snapshot,
        "model_version": version,
        "seed": seed,
        "budget": budget,
        "selected_ids": selected,
        "selected_by_group": taken,
        "shortfall": budget - len(selected),
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # The local demo never logs identifiers or request bodies.

    def respond(self, code, payload):
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/healthz":
            self.respond(200, {"ready": True, "model_version": self.server.policy[0]})
        else:
            self.respond(404, {"error": "Unknown route"})

    def do_POST(self):
        if self.path != "/v1/select":
            return self.respond(404, {"error": "Unknown route"})
        if self.headers.get_content_type() != "application/json":
            return self.respond(415, {"error": "Expected application/json"})
        if self.headers.get("Transfer-Encoding") or not self.headers.get("Content-Length"):
            return self.respond(411, {"error": "Content-Length required"})
        try:
            size = int(self.headers["Content-Length"])
            if size > MAX_BODY:
                return self.respond(413, {"error": "Payload exceeds 2 MiB"})
            if size <= 0:
                raise ValueError("Empty body")
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError("Incomplete body")
            payload = json.loads(body)
        except (ValueError, RecursionError):
            return self.respond(400, {"error": "Invalid JSON body or length"})
        try:
            manifest = select(payload, self.server.policy)
        except ValueError as exc:
            return self.respond(400, {"error": str(exc)})
        self.respond(200, manifest)


class SelectorServer(HTTPServer):
    request_queue_size = 128

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(5)
        return sock, addr


def make_server(port, policy):
    server = SelectorServer(("127.0.0.1", port), Handler)
    server.policy = policy
    return server


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--curves", type=Path, default=CURVES)
    p.add_argument("--fit-seed", type=int, default=11)
    args = p.parse_args()
    with make_server(args.port, load_policy(args.curves, args.fit_seed)) as server:
        print(
            json.dumps({"port": server.server_port, "model_version": server.policy[0]}), flush=True
        )
        server.serve_forever()


if __name__ == "__main__":
    main()
