"""Local observability exercises with deterministic synthetic inference telemetry."""
import argparse
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Event:
    ttft_ms: int
    total_ms: int
    output_tokens: int
    status: int = 200

    @property
    def tpot_ms(self):
        return (self.total_ms - self.ttft_ms) / (self.output_tokens - 1)


EVENTS = (Event(70, 170, 6), Event(90, 210, 5), Event(420, 570, 6),
          Event(55, 58, 0, status=503))
BUCKETS = (50, 100, 250, 500, 1000)


def pctl(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def latency():
    successes = [event for event in EVENTS if event.status == 200]
    ttft = pctl([event.ttft_ms for event in successes], .95)
    tpot = pctl([event.tpot_ms for event in successes], .95)
    assert (ttft, tpot) == (420, 30)
    print(f"successful_requests={len(successes)} ttft_p95_ms={ttft} tpot_p95_ms={tpot:g}")


def histogram():
    first, second = EVENTS[:2], EVENTS[2:3]
    pod_buckets = [[sum(event.ttft_ms <= bound for event in pod) for bound in BUCKETS]
                   for pod in (first, second)]
    merged = [sum(counts) for counts in zip(*pod_buckets)]
    assert merged == [0, 2, 2, 3, 3]
    print("merged upper bounds:", dict(zip(BUCKETS, merged)))
    print("SLO <=250ms good=2/3")


def trace():
    arrival, admitted, tokenized, first, last = 0, 40, 55, 135, 255
    segments = dict(queue=admitted-arrival, tokenize=tokenized-admitted,
                    prefill_to_first=first-tokenized, stream=last-first)
    assert sum(segments.values()) == last - arrival
    print(segments)


def slo():
    # 99% target, synthetic windows with 4% and 8% bad requests.
    bad_allowance = .01
    six_hour = (40 / 1000) / bad_allowance
    thirty_min = (80 / 1000) / bad_allowance
    threshold = 6
    assert six_hour == 4 and thirty_min == 8
    print(f"long_burn={six_hour:g} short_burn={thirty_min:g}")
    print(f"fire={six_hour > threshold and thirty_min > threshold}")


def labels():
    samples = [(tenant, model, f"r-{i}") for model in ("small", "large")
               for tenant in ("red", "blue", "green") for i in range(100)]
    without_id = len({(name, model) for name, model, _ in samples})
    assert len(set(samples)) == 600 and without_id == 6
    print(f"request_id_label={len(set(samples))} stable_labels={without_id}")


def incident():
    snapshots = [(22, 100, 35, 3), (180, 100, 35, 40), (175, 98, 34, 39)]
    # queue_ms, model_prefill_ms, token_gap_ms, waiting_requests
    for i, (queue, prefill, gap, waiting) in enumerate(snapshots):
        print(f"window={i} queue={queue} prefill={prefill} gap={gap} waiting={waiting}")
    assert snapshots[1][0] > 5 * snapshots[0][0] and snapshots[1][1] == snapshots[0][1]
    print("classification=queue_saturation")


def review():
    for lab in (latency, histogram, trace, slo, labels, incident):
        lab()
    print("telemetry regression scenarios passed")


if __name__ == "__main__":
    labs = {run.__name__: run for run in (latency, histogram, trace, slo, labels, incident, review)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", choices=labs)
    labs[parser.parse_args().lab]()
