import json
import os
import time
import urllib.request

URL = "http://127.0.0.1:11434/api/chat"
MODEL = os.getenv("MODEL", "qwen3:0.6b")

PROMPT = (
    "Explain Kubernetes container orchestration "
    "in approximately 80 words."
)

def benchmark(label, keep_alive="5m"):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": PROMPT}
        ],
        "stream": False,
        "think": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": 0,
            "num_predict": 128,
            "num_ctx": 2048,
        },
    }

    request = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    start = time.perf_counter()

    with urllib.request.urlopen(
        request, timeout=180
    ) as response:
        result = json.load(response)

    elapsed = time.perf_counter() - start

    assert result["done"] is True
    assert result["message"]["content"].strip()

    total_s = result.get("total_duration", 0) / 1e9
    load_s = result.get("load_duration", 0) / 1e9
    prefill_s = result.get("prompt_eval_duration", 0) / 1e9
    decode_s = result.get("eval_duration", 0) / 1e9

    input_tokens = result.get("prompt_eval_count", 0)
    output_tokens = result.get("eval_count", 0)

    tokens_per_second = (
        output_tokens / decode_s if decode_s else 0
    )

    metrics = {
        "test": label,
        "model": MODEL,
        "client_latency_s": round(elapsed, 3),
        "server_total_s": round(total_s, 3),
        "model_load_s": round(load_s, 3),
        "prompt_eval_s": round(prefill_s, 3),
        "decode_s": round(decode_s, 3),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "decode_tokens_per_second": round(
            tokens_per_second, 2
        ),
    }

    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    benchmark("first_request")
    benchmark("second_request")
    benchmark("third_request")
