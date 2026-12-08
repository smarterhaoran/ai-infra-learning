"""Local gateway exercises. Synthetic keys and usage, no provider calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from threading import Lock, Thread
from urllib.request import Request, urlopen


def completion(model):
    return {
        "id": "chatcmpl-lab",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13},
    }


class Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400)
            return
        if not 0 < length <= 65536:
            self.send_error(400)
            return
        try:
            request = json.loads(self.rfile.read(length))
            model = request["model"]
        except (ValueError, TypeError, KeyError):
            self.send_error(400)
            return
        if not isinstance(model, str) or not model:
            self.send_error(400)
            return
        data = json.dumps(completion(model)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


def contract():
    with HTTPServer(("127.0.0.1", 0), Stub) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            body = {"model": "fixture", "messages": [{"role": "user", "content": "hello"}]}
            request = Request(
                f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=3) as result:
                response = json.load(result)
        finally:
            server.shutdown()
            thread.join()
    assert sum(response["usage"][k] for k in ("prompt_tokens", "completion_tokens")) == 13
    assert response["choices"][0]["message"]["content"] == "ok"
    print(f"model={response['model']} total_tokens={response['usage']['total_tokens']}")


@dataclass(frozen=True)
class VirtualKey:
    team: str
    models: frozenset[str]
    enabled: bool = True


def authorize(key, model):
    if key is None or not key.enabled:
        return 401
    return 200 if model in key.models else 403


def keys():
    red = VirtualKey("red", frozenset({"small"}))
    blue = VirtualKey("blue", frozenset({"small", "large"}))
    revoked = VirtualKey("red", red.models, enabled=False)
    results = (authorize(red, "small"), authorize(red, "large"),
               authorize(blue, "large"), authorize(revoked, "small"))
    assert results == (200, 403, 200, 401)
    print("red small, red large, blue large, revoked:", *results)


@dataclass
class Budget:
    available: int
    lock: Lock = field(default_factory=Lock, repr=False)

    def reserve(self, estimate):
        with self.lock:
            if estimate > self.available:
                return False
            self.available -= estimate
            return True

    def settle(self, reserved, actual):
        with self.lock:
            self.available += reserved - actual


def budget():
    ledger = Budget(100)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(ledger.reserve, (70, 70)))
    assert sum(results) == 1
    ledger.settle(reserved=70, actual=45)
    assert ledger.available == 55
    print(f"accepted={sum(results)}/2 remaining={ledger.available}")


def fallback(status, emitted_tokens, remaining_ms, target_timeout_ms):
    return status in (429, 502, 503, 504) and not emitted_tokens and remaining_ms >= target_timeout_ms


def routes():
    cases = ((503, 0, 200, 150), (503, 1, 200, 150),
             (503, 0, 50, 150), (400, 0, 200, 150))
    results = [fallback(*case) for case in cases]
    assert results == [True, False, False, False]
    print("pre-stream, mid-stream, deadline, invalid request:", *results)


def audit_record(context):
    allowed = ("request_id", "team", "model", "status", "total_tokens")
    return {key: context[key] for key in allowed}


def audit():
    context = {"request_id": "r1", "team": "red", "model": "small", "status": 200,
               "total_tokens": 13, "prompt": "synthetic", "authorization": "lab-key"}
    log = audit_record(context)
    assert set(log) == {"request_id", "team", "model", "status", "total_tokens"}
    print(json.dumps(log))


def rpm_tpm():
    demand = [20, 20, 180]
    request_cap, token_cap = 10, 200
    rpm_ok = len(demand) <= request_cap
    tpm_ok = sum(demand) <= token_cap
    assert rpm_ok and not tpm_ok
    print(f"rpm_ok={rpm_ok} tpm_ok={tpm_ok}")


def review():
    contract()
    keys()
    budget()
    routes()
    audit()
    rpm_tpm()
    print("gateway regression scenarios passed")


def serve():
    with HTTPServer(("127.0.0.1", 8019), Stub) as server:
        print("synthetic backend: http://127.0.0.1:8019/v1", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    labs = {run.__name__: run for run in (contract, keys, budget, routes, audit, rpm_tpm, review, serve)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", choices=labs)
    labs[parser.parse_args().lab]()
