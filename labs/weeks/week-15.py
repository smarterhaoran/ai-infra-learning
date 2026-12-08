"""Defensive policy checks and planning models with synthetic data."""
import math
import sys


def allowed(authenticated_tenant, resource_tenant, role, action):
    return authenticated_tenant == resource_tenant and action in {
        "reader": {"infer"}, "operator": {"infer", "inspect"},
    }.get(role, set())


def authorization():
    cases = [("alpha", "alpha", "reader", "infer"), ("alpha", "beta", "reader", "infer"),
             ("alpha", "alpha", "reader", "inspect")]
    results = [allowed(*case) for case in cases]
    assert results == [True, False, False]
    print(results)


def claims_contract():
    # Input is assumed to come from a trusted signature verifier.
    now = 100
    items = [(110, "llm-gateway"), (99, "llm-gateway"), (110, "other")]
    results = [exp > now and audience == "llm-gateway" for exp, audience in items]
    assert results == [True, False, False]
    print(results)


def telemetry():
    record = {"tenant_tier": "trial", "status": 200, "duration_ms": 38,
              "prompt": "synthetic prompt", "authorization": "synthetic-secret"}
    safe = {key: record[key] for key in ("tenant_tier", "status", "duration_ms")}
    assert len(safe) == 3
    print(safe)


def saturation():
    ready = 3
    target = 10
    bounds = (2, 8)
    for observed in (4, 10, 22, 40):
        desired = math.ceil(ready * observed / target)
        print(f"observed={observed} desired={min(bounds[1], max(bounds[0], desired))}")


def unit_cost():
    for tokens_per_second in (50, 100):
        hourly_cost, useful_fraction = 1.20, 0.70
        served = 3600 * tokens_per_second * useful_fraction
        print(f"{tokens_per_second} t/s -> hypothetical USD {hourly_cost * 1e6/served:.2f}/M output tokens")


def release_gate():
    for error_rate, p95_ms in ((0.004, 680), (0.018, 680), (0.004, 1100)):
        verdict = "advance" if error_rate < 0.01 and p95_ms <= 800 else "hold"
        print(f"{error_rate:.3f} {p95_ms}ms {verdict}")


def review():
    for action in (authorization, claims_contract, telemetry, saturation, unit_cost, release_gate):
        action()
    print("PASS: defensive controls and planning models")


EXERCISES = dict(zip(range(99, 106), (authorization, claims_contract, telemetry, saturation,
                                      unit_cost, release_gate, review)))
if __name__ == "__main__":
    EXERCISES[int(sys.argv[1])]()
