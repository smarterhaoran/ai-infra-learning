import json
import time

from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL,
    trust_remote_code=False,
)

samples = {
    "english": "Kubernetes manages containerized applications.",
    "chinese": "Kubernetes 管理容器化应用程序。",
    "python": "def add(a, b):\n    return a + b",
    "yaml": (
        "apiVersion: apps/v1\n"
        "kind: Deployment\n"
        "metadata:\n"
        "  name: inference"
    ),
    "log": (
        "2026-12-08 ERROR "
        "inference request timeout"
    ),
    "emoji": "Hello 🚀🔥",
}

print("Tokenizer:", type(tokenizer).__name__)
print("Vocabulary size:", tokenizer.vocab_size)
print("Total token entries:", len(tokenizer))

for name, text in samples.items():
    start = time.perf_counter()

    ids = tokenizer.encode(
        text,
        add_special_tokens=False,
    )

    elapsed = time.perf_counter() - start

    result = {
        "sample": name,
        "text": text,
        "characters": len(text),
        "utf8_bytes": len(text.encode("utf-8")),
        "token_count": len(ids),
        "token_ids": ids,
        "tokens": tokenizer.convert_ids_to_tokens(ids),
        "encoding_ms": round(elapsed * 1000, 3),
    }

    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
    ))

    decoded = tokenizer.decode(
        ids,
        clean_up_tokenization_spaces=False,
    )

    assert decoded == text, (name, decoded)

print("PASS: all round-trip tests")
