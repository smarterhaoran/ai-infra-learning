from collections import Counter

def get_stats(ids):
    return Counter(zip(ids, ids[1:]))

def merge(ids, pair, new_id):
    result = []
    i = 0

    while i < len(ids):
        if (
            i + 1 < len(ids)
            and (ids[i], ids[i + 1]) == pair
        ):
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1

    return result

text = "aaabdaaabac"
ids = list(text.encode("utf-8"))

vocab = {i: bytes([i]) for i in range(256)}
merges = {}

print("Original:", ids)

# Learn three merge rules
for new_id in range(256, 259):
    stats = get_stats(ids)

    if not stats:
        break

    pair = max(stats, key=stats.get)
    ids = merge(ids, pair, new_id)

    merges[pair] = new_id
    vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]

    print(
        f"Merge {pair} -> {new_id}",
        f"token={vocab[new_id]!r}",
        f"sequence={ids}",
    )

def encode(text):
    ids = list(text.encode("utf-8"))

    for pair, new_id in merges.items():
        ids = merge(ids, pair, new_id)

    return ids

def decode(ids):
    return b"".join(
        vocab[i] for i in ids
    ).decode("utf-8")

encoded = encode(text)
decoded = decode(encoded)

print("Encoded:", encoded)
print("Decoded:", decoded)
print("Vocabulary size:", len(vocab))

assert decoded == text
assert encoded == [258, 100, 258, 97, 99]

# Verify Unicode round-trip
for sample in ["Hello", "你好", "🚀"]:
    assert decode(encode(sample)) == sample

print("PASS: round-trip tests")
