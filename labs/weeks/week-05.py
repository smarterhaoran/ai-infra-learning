"""Reproducible benchmark calculations. Synthetic durations are in ms."""
import argparse
import math
from collections import Counter
from heapq import heapify, heapreplace
from statistics import mean


def percentile(values, fraction):
    """Nearest-rank percentile."""
    return sorted(values)[math.ceil(fraction * len(values)) - 1]


def streaming():
    send = 100
    chunks = [180, 200, 223, 250]
    gaps = [end - start for start, end in zip(chunks, chunks[1:])]
    print(f"TTFT={chunks[0] - send}ms ITL={gaps}ms TPOT={mean(gaps):.2f}ms E2E={chunks[-1] - send}ms")


def cold_warm():
    cold = dict(load=720, prefill=140, decode=400, other=40)
    warm = {**cold, "load": 0}
    for label, durations in [("cold", cold), ("warm", warm)]:
        print(label, "total_ms", sum(durations.values()), "decode_tok/s", 12 / (durations["decode"] / 1000))


def load_curve():
    for interval in [80, 50, 35]:
        clock = 0
        waits = []
        for arrival in range(0, interval * 30, interval):
            waits.append(max(0, clock - arrival))
            clock = max(clock, arrival) + 50
        print(f"arrival={1000 / interval:.2f} req/s p95_queue={percentile(waits, .95)}ms")


def goodput():
    # (TTFT, TPOT, success); both latency bounds must pass.
    requests = [(80, 20, True), (110, 18, True), (95, 35, True), (90, 0, False), (70, 25, True)]
    good = sum(ok and first <= 100 and token <= 30 for first, token, ok in requests)
    success = sum(ok for _, _, ok in requests)
    print(f"accepted/s={len(requests) / 2:.1f} success/s={success / 2:.1f} goodput/s={good / 2:.1f}")


def kv_budget():
    layers, kv_heads, head_dim, bytes_per_value = 32, 8, 128, 2
    per_token = 2 * layers * kv_heads * head_dim * bytes_per_value
    page = 16
    pool = 4 * 2**30
    print(f"per_token={per_token} bytes token_slots={pool // per_token}")
    for length in [2048, 2049, 4096]:
        reserved = math.ceil(length / page) * page * per_token
        print(f"context={length} reserved={reserved // 2**20}MiB max_sessions={pool // reserved}")


def workload_mix():
    jobs = [("chat", 420, 150), ("chat", 480, 160), ("rag", 4200, 120), ("chat", 500, 200)]
    for name in sorted({row[0] for row in jobs}):
        rows = [row for row in jobs if row[0] == name]
        print(name, "requests", len(rows), "prefill_tokens", sum(row[1] for row in rows), "decode_tokens", sum(row[2] for row in rows))


def review():
    arrivals = range(0, 40 * 30, 30)
    for replicas in (1, 2):
        free = [0] * replicas
        heapify(free)
        waits = []
        for arrival in arrivals:
            start = max(free[0], arrival)
            waits.append(start - arrival)
            heapreplace(free, start + 50)
        outcome = Counter("pass" if wait + 35 <= 100 else "fail" for wait in waits)
        print(f"replicas={replicas} p95_wait={percentile(waits, .95)}ms pass={outcome['pass']}/40")


EXERCISES = [streaming, cold_warm, load_curve, goodput, kv_budget, workload_mix, review]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=int, choices=range(29, 36))
    EXERCISES[parser.parse_args().day - 29]()
