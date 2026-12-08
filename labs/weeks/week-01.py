"""Small deterministic CPU examples of causal inference."""
import argparse
from math import cos, exp, isclose, sin, sqrt


def attention(query, keys, values):
    scores = [sum(q * k for q, k in zip(query, key)) / sqrt(len(query)) for key in keys]
    maximum = max(scores)
    weights = [exp(score - maximum) for score in scores]
    return [
        sum(weight * value[channel] for weight, value in zip(weights, values)) / sum(weights)
        for channel in range(len(values[0]))
    ]


def causal_attention(sequence):
    return [
        attention(row, sequence[: end + 1], sequence[: end + 1])
        for end, row in enumerate(sequence)
    ]


def rotate(vector, position):
    x, y = vector
    return (x * cos(position) - y * sin(position), x * sin(position) + y * cos(position))


def inner(left, right):
    return sum(a * b for a, b in zip(left, right))


def kv_mib(tokens, layers=32, heads=8, dimension=128, bytes_per_element=2):
    return 2 * layers * tokens * heads * dimension * bytes_per_element / 2**20


def mask():
    sequence = [(1, 0), (0, 1), (1, 1)]
    prefix = causal_attention(sequence)
    extended = causal_attention(sequence + [(100, 100)])[: len(sequence)]
    assert prefix == extended
    assert attention(sequence[0], sequence, sequence) != prefix[0]
    print("causal prefix unchanged; unmasked output changes")


def rope():
    query, key = (2, 1), (1, 3)
    a = inner(rotate(query, 2), rotate(key, 5))
    b = inner(rotate(query, 12), rotate(key, 15))
    assert isclose(a, b)
    assert isclose(inner(rotate(query, 5), rotate(query, 5)), inner(query, query))
    print(f"relative score={a:.6f}, shifted={b:.6f}; norm preserved")


def decode():
    cached_rows = [(1, 0), (0, 1), (1, 1)]
    next_row = (2, 0)
    incremental = attention(next_row, cached_rows + [next_row], cached_rows + [next_row])
    assert incremental == causal_attention(cached_rows + [next_row])[-1]
    length = len(cached_rows) + 1
    all_pairs = length * (length + 1) // 2
    print(f"new query pairs: {length}; recomputing all causal rows: {all_pairs}; outputs match")


def cache():
    for tokens in (1024, 4096, 8192):
        print(f"tokens={tokens:5} GQA={kv_mib(tokens):.0f} MiB MHA={kv_mib(tokens, heads=32):.0f} MiB")
    assert kv_mib(4096) == 512


def review():
    mask()
    rope()
    decode()
    cache()
    budget = 2048
    tokens = 6144
    per_request = kv_mib(tokens)
    print(f"ideal simultaneous requests={int(budget // per_request)}")
    assert budget // per_request == 2


if __name__ == "__main__":
    tasks = {3: mask, 4: rope, 5: decode, 6: cache, 7: review}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=int, choices=tasks)
    tasks[parser.parse_args().day]()
