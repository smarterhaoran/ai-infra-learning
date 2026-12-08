"""CPU analogues for inference optimization. No GPU benchmark is implied."""
import argparse
from math import ceil
from statistics import mean


def quantize(values, bits):
    bound = (1 << (bits - 1)) - 1
    scale = max(map(abs, values)) / bound or 1.0
    codes = [max(-bound, min(bound, round(value / scale))) for value in values]
    return codes, scale


def restore(codes, scale):
    return [code * scale for code in codes]


def mae(values, restored):
    return mean(abs(x - y) for x, y in zip(values, restored))


def memory():
    parameters = 7_000_000_000
    for bits in (16, 8, 4):
        scales = ceil(parameters / 128) * 2 if bits < 16 else 0
        print(f"W{bits} {(parameters * bits / 8 + scales) / 2**30:.2f} GiB weights+scales")


def round_trip():
    weights = [-1, -0.67, -0.2, 0.02, 0.4, 1]
    for bits in (4, 8):
        codes, scale = quantize(weights, bits)
        print(f"W{bits} codes={codes} scale={scale:.5f} MAE={mae(weights, restore(codes, scale)):.5f}")


def groups():
    groups = [[-10, 0.23, 0.6, 1.2], [-0.12, -0.06, 0.02, 0.1]]
    full = groups[0] + groups[1]
    global_restore = restore(*quantize(full, 4))
    group_restore = restore(*quantize(groups[1], 4))
    print(f"small_group_error global={mae(groups[1], global_restore[4:]):.5f} local={mae(groups[1], group_restore):.5f}")


def kv_dtype():
    tokens, layers, kv_heads, head_dim = 8192, 32, 8, 128
    for bytes_per_value in (2, 1):
        needed = tokens * 2 * layers * kv_heads * head_dim * bytes_per_value
        print(f"{bytes_per_value * 8}-bit KV tensor={needed / 2**30:.2f}GiB per sequence")


def speculation():
    # Four proposal steps; a target verification cost is held fixed in this model.
    for accepted in ([4, 4, 3, 4], [1, 0, 1, 0]):
        emitted = sum(prefix + 1 for prefix in accepted)
        baseline_ms = emitted * 5
        assisted_ms = len(accepted) * (4 * 0.4 + 7)
        print(f"acceptance={sum(accepted) / 16:.3f} emitted={emitted} speedup={baseline_ms / assisted_ms:.2f}x")


def prefixes():
    trie = {}
    prompts = [(1, 2, 3, 4), (1, 2, 8, 9), (1, 2, 3, 5), (9, 2, 3, 4)]
    for prompt in prompts:
        node = trie
        hit = 0
        for token in prompt:
            if token in node:
                hit += 1
            node = node.setdefault(token, {})
        print(f"prompt={prompt} cached_prefix={hit} uncached={len(prompt) - hit}")


def review():
    reference = [1, 1, 0, 1, 0, 1, 1, 0]
    for name, result, p95, gib in [
        ("BF16", reference, 240, 13.1),
        ("W8", reference, 210, 6.7),
        ("W4", [1, 0, 0, 1, 0, 1, 1, 0], 190, 3.4),
    ]:
        agreement = mean(a == b for a, b in zip(reference, result))
        eligible = agreement >= 0.95 and p95 <= 220 and gib <= 8
        print(f"{name} agreement={agreement:.3f} p95={p95}ms memory={gib}GiB eligible={eligible}")


EXERCISES = [memory, round_trip, groups, kv_dtype, speculation, prefixes, review]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=int, choices=range(36, 43))
    EXERCISES[parser.parse_args().day - 36]()
