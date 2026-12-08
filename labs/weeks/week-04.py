"""Deterministic models of scheduling and cache accounting in serving engines."""
import argparse
from math import ceil
from statistics import median


def request():
    timestamps = {"accepted": 0, "scheduled": 20, "prefill_finished": 50,
                  "first_token": 53, "last_token": 83}
    output_tokens = 7
    print(f"queue={timestamps['scheduled']}ms TTFT={timestamps['first_token']}ms "
          f"TPOT={(timestamps['last_token'] - timestamps['first_token']) / (output_tokens - 1):.1f}ms")


def sliding_slots():
    # All arrive together. Each decode iteration emits one token per active item.
    lengths = [2, 7, 3, 3]
    batch_size = 2
    fixed = sum(max(lengths[i : i + batch_size]) for i in range(0, len(lengths), batch_size))
    slots = [0] * batch_size
    for length in lengths:
        i = slots.index(min(slots))
        slots[i] += length
    print(f"static={fixed} ticks continuous={max(slots)} ticks slot_loads={slots}")
    assert fixed == 10 and max(slots) == 8


def paged():
    block_size = 16
    actual = [17, 63, 128]
    reservations = [ceil(tokens / block_size) * block_size for tokens in actual]
    print("logical token lengths:", actual)
    print("paged reserved tokens:", reservations)
    print("paged waste:", sum(reservations) - sum(actual))
    print("static waste:", len(actual) * 128 - sum(actual))
    assert sum(reservations) - sum(actual) == 16


def chunked():
    # One active decoder and one prefill of 12 tokens. One token = one cost unit.
    prompt = 12
    budget = 5
    prefills = []
    while prompt:
        chunk = min(prompt, budget - 1)
        prompt -= chunk
        prefills.append(chunk)
    print(f"prefill chunks={prefills}; decode tokens emitted while prefill runs={len(prefills)}")
    assert prefills == [4, 4, 4]


def common_prefix(left, right):
    common = 0
    for token_a, token_b in zip(left, right):
        if token_a != token_b:
            break
        common += 1
    return common


def prefix():
    cached = ["sys", "answer", "in", "zh", "q", "alpha"]
    for label, request_tokens in {
        "exact": cached,
        "different query": cached[:5] + ["beta"],
        "different template": ["sys", "reply"] + cached[2:],
    }.items():
        shared = common_prefix(cached, request_tokens)
        print(f"{label}: shared={shared} reusable full 2-token blocks={shared // 2}")


class PrefixTrie:
    def __init__(self):
        self.root = {}

    def add(self, tokens):
        node = self.root
        for token in tokens:
            node = node.setdefault(token, {})

    def match(self, tokens):
        node = self.root
        length = 0
        for token in tokens:
            if token not in node:
                break
            node = node[token]
            length += 1
        return length


def radix():
    trie = PrefixTrie()
    trie.add([1, 2, 3, 4])
    trie.add([1, 2, 9])
    for tokens, expected in [([1, 2, 3, 5], 3), ([1, 2, 9, 8], 3), ([1, 3], 1)]:
        assert trie.match(tokens) == expected
        print(f"query={tokens} shared={trie.match(tokens)}")


def review():
    request()
    sliding_slots()
    paged()
    chunked()
    prefix()
    radix()
    baseline = [50, 60, 90]
    candidate = [60, 65, 70]
    print(f"baseline p50={median(baseline)}ms max={max(baseline)}ms")
    print(f"candidate p50={median(candidate)}ms max={max(candidate)}ms")


if __name__ == "__main__":
    tasks = {22: request, 23: sliding_slots, 24: paged, 25: chunked, 26: prefix,
             27: radix, 28: review}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=int, choices=tasks)
    tasks[parser.parse_args().day]()
