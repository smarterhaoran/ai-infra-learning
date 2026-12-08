"""Deterministic RAG retrieval lab over synthetic operating notes."""
from collections import Counter
from math import log
import re
import sys

DOCS = {
    "runtime": "latency latency latency throughput prefill decode",
    "memory": "attention kv cache memory prefix eviction",
    "gateway": "gateway quota tenant retry throttling",
    "queue": "queue latency autoscaling concurrency backlog",
}
QUERIES = [("tenant quota", "gateway"), ("latency queue", "queue"), ("kv cache", "memory")]


def terms(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def rank(query, use_idf=False):
    query_terms = set(terms(query))
    indexed = {doc: Counter(terms(text)) for doc, text in DOCS.items()}
    scores = {}
    for doc, counts in indexed.items():
        if use_idf:
            scores[doc] = sum(bool(counts[token]) * log(1 + len(indexed) / (
                1 + sum(token in other for other in indexed.values()))) for token in query_terms)
        else:
            scores[doc] = sum(counts[token] for token in query_terms)
    return sorted((key for key in scores if scores[key]), key=lambda key: (-scores[key], key))


def chunk():
    units = terms("prefill loads prompt tokens decode emits generated tokens")
    windows = [units[i:i+4] for i in range(0, len(units) - 1, 3)]
    assert windows[0][-1] == windows[1][0]
    print(windows)


def lexical():
    print(rank("latency queue"))
    assert rank("latency queue")[0] == "runtime"


def compare():
    print("frequency:", rank("latency queue"), "IDF:", rank("latency queue", True))
    assert rank("latency queue", True)[0] == "queue"


def pack():
    remaining = 8
    picked = []
    for doc in rank("attention prefix memory latency", True):
        cost = 1 + len(terms(DOCS[doc]))  # One toy unit for a source identifier.
        if cost <= remaining:
            picked.append(doc)
            remaining -= cost
    print(f"sources={picked} remaining_units={remaining}")
    assert picked == ["memory"]


def evaluate():
    for use_idf in (False, True):
        hit = sum(rank(query, use_idf)[:1] == [expected] for query, expected in QUERIES)
        print(f"idf={use_idf} recall@1={hit}/{len(QUERIES)}")


def abstain():
    def lookup(query):
        docs = rank(query, use_idf=True)
        return ("retrieved excerpt", docs[0], DOCS[docs[0]]) if docs else ("insufficient evidence",)
    print(lookup("gateway quota"))
    print(lookup("expense reimbursement"))
    assert lookup("expense reimbursement") == ("insufficient evidence",)


def review():
    chunk()
    compare()
    pack()
    evaluate()
    abstain()
    print("PASS: synthetic retrieval regression")


EXERCISES = dict(zip(range(92, 99), (chunk, lexical, compare, pack, evaluate, abstain, review)))
if __name__ == "__main__":
    EXERCISES[int(sys.argv[1])]()
