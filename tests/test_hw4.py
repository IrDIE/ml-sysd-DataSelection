import csv
import json
import threading
import unittest
from http.client import HTTPConnection

from scripts.serve_hw4 import CURVES, MAX_BODY, load_policy, make_server, select


def candidate(n, group="G3", ride=None):
    return {"id": f"s{n}", "ride": ride or f"r{n}", "context": "turn", "group": group}


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = load_policy()

    def test_same_allocations_as_measured_hw3_run(self):
        rows = [candidate(i, f"G{1 + i % 3}") for i in range(1200)]
        with (CURVES.parent / "runs.csv").open() as f:
            measured = [
                r for r in csv.DictReader(f) if r["seed"] == "11" and r["policy"] == "adaptive"
            ]
        self.assertEqual(len(measured), 3)
        for r in measured:
            request = dict(snapshot="parity", budget=int(r["budget"]) - 400, candidates=rows)
            result = select(request, self.policy)
            self.assertEqual(
                result["selected_by_group"], {g: int(r["extra_" + g]) for g in self.policy[1]}
            )

    def test_retry_permutation_and_ride_cap(self):
        rows = [candidate(i, ride="same") for i in range(8)]
        payload = dict(snapshot="test", budget=5, candidates=rows)
        result = select(payload, self.policy)
        self.assertEqual(result, select(dict(payload, candidates=rows[::-1]), self.policy))
        self.assertEqual(len(set(result["selected_ids"])), 3)
        self.assertEqual(result["shortfall"], 2)

    def test_serves_tail_and_uses_history(self):
        rows = [candidate(1, "G1"), candidate(2, "G2"), candidate(3, "G3")]
        request = dict(snapshot="test", budget=1, candidates=rows)
        self.assertEqual(select(request, self.policy)["selected_ids"], ["s3"])
        request["added_by_group"] = {"G3": 500}
        self.assertEqual(select(request, self.policy)["selected_ids"], ["s2"])
        request["budget"] = 0
        self.assertEqual(select(request, self.policy)["selected_ids"], [])

    def test_invalid_candidate_or_model(self):
        for rows in ([candidate(1), candidate(1)], [candidate(1, "G4")]):
            with self.assertRaises(ValueError):
                select(dict(snapshot="v", budget=1, candidates=rows), self.policy)
        with self.assertRaises(ValueError):
            load_policy(fit_seed=123)


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server(0, load_policy())
        cls.thread = threading.Thread(target=cls.server.serve_forever)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def request(self, method, path, body=b"", headers=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            conn.request(method, path, body, headers or {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_public_example(self):
        example = CURVES.parents[2] / "examples" / "hw4_request.json"
        status, result = self.request("POST", "/v1/select", example.read_bytes())
        self.assertEqual(status, 200)
        self.assertEqual(set(result["selected_ids"]), {"s2", "s3"})
        self.assertEqual(
            self.request("GET", "/healthz")[1]["model_version"], result["model_version"]
        )

    def test_protocol_errors(self):
        self.assertEqual(self.request("POST", "/v1/select", b"{bad")[0], 400)
        self.assertEqual(self.request("POST", "/v1/select", b'{"budget":1}')[0], 400)
        self.assertEqual(self.request("GET", "/missing")[0], 404)
        self.assertEqual(
            self.request("POST", "/v1/select", b"{}", {"Content-Type": "text/plain"})[0], 415
        )
        headers = {"Content-Type": "application/json", "Content-Length": str(MAX_BODY + 1)}
        self.assertEqual(self.request("POST", "/v1/select", b"", headers)[0], 413)
