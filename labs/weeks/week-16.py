"""Local HTTP capstone profile with an optional local Ollama backend."""
import argparse
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from threading import Thread
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# Fixed identities for loopback-only lab. Production uses verified issuer claims.
KEYS = {"demo-alpha": "alpha", "demo-beta": "beta"}


def model(prompt, ollama_model):
    if ollama_model is None:
        return "[fixture] " + prompt[:30]
    request = Request("http://127.0.0.1:11434/api/generate",
                      json.dumps({
                          "model": ollama_model,
                          "prompt": prompt,
                          "stream": False,
                          "think": False,
                          "options": {"num_ctx": 2048, "num_predict": 64},
                      }).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)["response"]


class Gateway(HTTPServer):
    def __init__(self, port, backend):
        super().__init__(("127.0.0.1", port), Handler)
        self.backend = backend
        self.requests = defaultdict(deque)
        self.counts = Counter()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"gateway": "alive"})
        elif self.path == "/metrics":
            self.send_json(200, dict(self.server.counts))
        else:
            self.send_json(404, {"error": "not found"})

    def inference(self):
        tenant = KEYS.get(self.headers.get("Authorization", "").removeprefix("Bearer "))
        if tenant is None:
            return 401, {"error": "invalid demo identity"}
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 8192:
                return 400, {"error": "invalid request length"}
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict) or not isinstance(payload.get("prompt"), str):
                return 400, {"error": "prompt must be a string"}
        except (ValueError, UnicodeError):
            return 400, {"error": "invalid JSON"}
        if payload.get("tenant") != tenant:
            return 403, {"error": "tenant mismatch"}
        now = time.monotonic()
        admissions = self.server.requests[tenant]
        while admissions and now - admissions[0] >= 60:
            admissions.popleft()
        if len(admissions) >= 2:
            return 429, {"error": "demo request budget exhausted"}
        admissions.append(now)
        try:
            return 200, {"text": self.server.backend(payload["prompt"])}
        except (OSError, ValueError, KeyError):
            return 503, {"error": "local backend unavailable"}

    def do_POST(self):
        if self.path != "/infer":
            self.send_json(404, {"error": "not found"})
            return
        status, payload = self.inference()
        self.server.counts[f"infer_{status}"] += 1
        self.send_json(status, payload)


@contextmanager
def running(backend):
    with Gateway(0, backend) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()


def call(base, path="/infer", key="demo-alpha", tenant="alpha"):
    body = None if path != "/infer" else json.dumps({"tenant": tenant, "prompt": "local sample"}).encode()
    req = Request(base + path, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=35) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


def offline(prompt):
    return model(prompt, None)


def unavailable(_):
    raise URLError("synthetic backend outage")


def scenario(day, backend):
    with running(unavailable if day == 110 else backend) as base:
        if day == 106:
            assert call(base, "/health") == (200, {"gateway": "alive"})
            status, payload = call(base)
            assert status == 200 and payload["text"].strip(), (status, payload)
            print(status, payload)
        if day in (107, 112):
            assert [call(base, key="invalid")[0], call(base, tenant="beta")[0]] == [401, 403]
            print("401 invalid identity, 403 tenant mismatch")
        if day in (108, 112):
            assert [call(base)[0] for _ in range(3)] == [200, 200, 429]
            assert call(base, key="demo-beta", tenant="beta")[0] == 200
            print("alpha: 200, 200, 429; beta: 200")
        if day in (109, 112):
            call(base, key="invalid")
            _, metrics = call(base, "/metrics")
            assert metrics["infer_401"] >= 1 and "prompt" not in metrics
            print(metrics)
        if day == 110:
            assert call(base)[0] == 503 and call(base, "/health")[0] == 200
            print("503 on inference, 200 on gateway liveness")
    if day == 111:
        with running(unavailable) as bad, running(backend) as good:
            assert call(bad)[0] == 503 and call(good)[0] == 200
            print("candidate smoke=503, stable smoke=200, decision=hold")
    if day == 112:
        scenario(110, backend)
        scenario(111, backend)
        print("PASS: local capstone acceptance profile")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=int, choices=range(106, 113))
    parser.add_argument("--ollama-model", help="Name of a model already installed in local Ollama")
    options = parser.parse_args()
    scenario(options.day, offline if options.ollama_model is None else lambda prompt: model(prompt, options.ollama_model))
