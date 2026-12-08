"""Run KServe control-plane fixtures and a genuine HTTP request on loopback."""
import argparse
import hashlib
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from secrets import compare_digest
from threading import Thread
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


def inference_service():
    # Illustrative manifest for a KServe installation with kserve-sklearnserver.
    # The URI points at public example artifacts maintained by KServe.
    obj = {
        "apiVersion": "serving.kserve.io/v1beta1",
        "kind": "InferenceService",
        "metadata": {
            "name": "sklearn-iris",
            "annotations": {"serving.kserve.io/deploymentMode": "Standard"},
        },
        "spec": {"predictor": {"model": {
            "runtime": "kserve-sklearnserver",
            "modelFormat": {"name": "sklearn"},
            "protocolVersion": "v2",
            "storageUri": "gs://kfserving-examples/models/sklearn/1.0/model",
        }}},
    }
    return obj


def object_contract():
    obj = inference_service()
    print(obj["kind"], obj["metadata"]["annotations"]["serving.kserve.io/deploymentMode"],
          obj["spec"]["predictor"]["model"]["modelFormat"]["name"])


def runtime_contract():
    model = inference_service()["spec"]["predictor"]["model"]
    for format_name, bound_protocol in [("sklearn", "v2"), ("onnx", "v2"), ("sklearn", "v1")]:
        format_ok = model["modelFormat"]["name"] == format_name
        protocol_ok = model["protocolVersion"] == bound_protocol
        print(f"format={format_name} protocol={bound_protocol} usable={format_ok and protocol_ok}")


def storage_gate():
    expected = hashlib.sha256(b"academy-example-artifact-v1").hexdigest()
    for artifact in (b"academy-example-artifact-v1", b"academy-example-artifact-v2"):
        digest = hashlib.sha256(artifact).hexdigest()
        print(f"artifact={artifact.decode()} sha256_matches={compare_digest(digest, expected)}")


class Predictor(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def respond(self, status, body):
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.respond(200 if self.path == "/v2/health/ready" else 404, {})

    def do_POST(self):
        if self.path != "/v2/models/academy-sum/infer":
            self.respond(404, {"error": "unknown model"})
            return
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or not 0 < int(length) <= 1024:
            self.respond(400, {"error": "invalid payload length"})
            return
        try:
            tensor, = json.loads(self.rfile.read(int(length)))["inputs"]
            values = tensor["data"]
            valid = (tensor["name"] == "features" and tensor["datatype"] == "FP32"
                     and tensor["shape"] == [2] and isinstance(values, list)
                     and len(values) == 2 and all(type(value) in (int, float) for value in values))
        except (ValueError, KeyError, TypeError):
            valid = False
        if not valid:
            self.respond(400, {"error": "expected FP32 features, shape [2]"})
            return
        self.respond(200, {"model_name": "academy-sum", "outputs": [
            {"name": "sum", "shape": [1], "datatype": "FP32", "data": [sum(values)]},
        ]})


def http_smoke():
    with HTTPServer(("127.0.0.1", 0), Predictor) as server:
        runner = Thread(target=server.serve_forever, daemon=True)
        runner.start()
        try:
            origin = f"http://127.0.0.1:{server.server_port}"
            opener = build_opener(ProxyHandler({}))
            with opener.open(origin + "/v2/health/ready", timeout=3) as response:
                print(f"readiness={response.status}")
            for model, dtype, expected_status in [
                ("academy-sum", "FP32", 200),
                ("academy-sum", "INT32", 400),
                ("missing", "FP32", 404),
            ]:
                data = json.dumps({"inputs": [{"name": "features", "shape": [2],
                                              "datatype": dtype, "data": [1.5, 2.5]}]}).encode()
                req = Request(f"{origin}/v2/models/{model}/infer", data=data,
                              headers={"Content-Type": "application/json"})
                try:
                    response = opener.open(req, timeout=3)
                except HTTPError as error:
                    response = error
                with response:
                    if response.status != expected_status:
                        raise RuntimeError(f"expected HTTP {expected_status}, got {response.status}")
                    body = json.load(response)
                    result = body["outputs"][0]["data"][0] if response.status == 200 else body["error"]
                    print(f"{model} {dtype} HTTP={response.status} result={result}")
        finally:
            server.shutdown()
            runner.join()


def rollout():
    baseline, canary = (3, 900), (4, 100)
    for name, (failures, total) in [("stable", baseline), ("canary", canary)]:
        rate = failures / total
        print(f"{name} errors={rate:.2%} release_gate={'pass' if rate <= 0.01 else 'hold'}")
    blended = (baseline[0] + canary[0]) / (baseline[1] + canary[1])
    print(f"blended={blended:.2%}")


def openshift_inventory():
    for label, inventory in [
        ("namespace A", {"inferenceservices.serving.kserve.io", "servingruntimes.serving.kserve.io"}),
        ("namespace B", {"inferenceservices.serving.kserve.io", "llminferenceservices.serving.kserve.io"}),
    ]:
        available = "llminferenceservices.serving.kserve.io" in inventory
        print(f"{label} LLMInferenceService discoverable={available}")


def review():
    for ready, http, metric in [(False, None, None), (True, 404, None), (True, 200, 0.008)]:
        next_step = ("inspect status + child events" if not ready else
                     "check route, protocol and model name" if http != 200 else
                     "record smoke result and align SLIs")
        print(f"Ready={ready} HTTP={http} error_rate={metric} -> {next_step}")


EXERCISES = [object_contract, runtime_contract, storage_gate, http_smoke, rollout, openshift_inventory, review]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=int, choices=range(50, 57))
    parser.add_argument("--isvc-json", action="store_true")
    args = parser.parse_args()
    if args.isvc_json:
        print(json.dumps(inference_service(), indent=2))
    else:
        EXERCISES[args.day - 50]()
