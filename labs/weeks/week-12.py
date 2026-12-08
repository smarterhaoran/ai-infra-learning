"""Deterministic models of request routing and disaggregated inference."""
import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class Endpoint:
    name: str
    cache_blocks: int
    queue_ms: int
    ready: bool = True
    pool: str = "shared"


def eligible(endpoints, pool):
    return [endpoint for endpoint in endpoints if endpoint.ready and endpoint.pool == pool]


def pool():
    endpoints = (Endpoint("a", 0, 20), Endpoint("b", 30, 0, ready=False),
                 Endpoint("c", 50, 0, pool="restricted"))
    names = [endpoint.name for endpoint in eligible(endpoints, "shared")]
    assert names == ["a"]
    print(f"eligible={names}")


def estimated_ttft(endpoint, prompt_blocks, prefill_ms_per_block):
    uncached = max(0, prompt_blocks - endpoint.cache_blocks)
    return endpoint.queue_ms + uncached * prefill_ms_per_block


def score():
    endpoints = (Endpoint("a", 9, 40), Endpoint("b", 2, 10))
    for prefill_ms in (2, 7):
        costs = {ep.name: estimated_ttft(ep, 10, prefill_ms) for ep in endpoints}
        print(f"prefill_ms_per_block={prefill_ms} scores={costs} pick={min(costs, key=costs.get)}")


def cache():
    def identity(tenant, model_revision, tokens):
        return tenant, model_revision, tuple(tokens)

    warm = {identity("red", "qwen-r1", [41, 42, 43])}
    cases = (identity("red", "qwen-r1", [41, 42, 43]),
             identity("blue", "qwen-r1", [41, 42, 43]),
             identity("red", "qwen-r2", [41, 42, 43]))
    results = [case in warm for case in cases]
    assert results == [True, False, False]
    print("same request, different tenant, different revision:", *results)


def disaggregation():
    # Whole-sequence uncompressed KV transfer, all layers combined.
    layers, kv_heads, head_size, dtype_bytes, tokens = 32, 8, 128, 2, 8192
    kv_bytes = 2 * layers * kv_heads * head_size * dtype_bytes * tokens
    assert kv_bytes == 1024 ** 3
    for bandwidth in (10, 40):
        elapsed = 1e3 * kv_bytes / (bandwidth * 1024**3)
        print(f"kv_gib=1 link_gib_per_s={bandwidth} lower_bound_ms={elapsed:g}")


def fairness():
    demand = ["batch"] * 8 + ["interactive"] * 2
    tokens = {"batch": 2, "interactive": 2}
    admitted = []
    for tenant in demand:
        if tokens[tenant] > 0:
            admitted.append(tenant)
            tokens[tenant] -= 1
    assert admitted.count("interactive") == 2
    print(f"unpartitioned={demand[:4]} reserved={admitted}")


def benchmark():
    endpoints = (Endpoint("warm", 9, 40), Endpoint("cold", 2, 10))
    for workload in ([10, 10, 6, 2], [2, 3, 2, 3]):
        policies = {
            "queue_only": lambda ep, blocks: ep.queue_ms,
            "cache_only": lambda ep, blocks: -min(ep.cache_blocks, blocks),
            "weighted": lambda ep, blocks: estimated_ttft(ep, blocks, 7),
        }
        for name, ranking in policies.items():
            results = []
            for blocks in workload:
                chosen = min(endpoints, key=lambda ep: ranking(ep, blocks))
                results.append(estimated_ttft(chosen, blocks, 7))
            print(f"workload={workload} policy={name} mean_ms={sum(results) / len(results):g} max_ms={max(results)}")


def review():
    for lab in (pool, score, cache, disaggregation, fairness, benchmark):
        lab()
    print("routing model checks passed")


if __name__ == "__main__":
    labs = {run.__name__: run for run in (
        pool, score, cache, disaggregation, fairness, benchmark, review)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", choices=labs)
    labs[parser.parse_args().lab]()
