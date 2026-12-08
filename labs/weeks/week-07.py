"""Offline Kubernetes scheduling exercises with explicit synthetic inputs."""
import argparse
import json


GPU = "nvidia.com/gpu"


def device_plugin():
    for capacity, allocatable, scheduled in [(4, 4, 3), (4, 3, 3), (0, 0, 0)]:
        print(f"capacity={capacity} allocatable={allocatable} requested={scheduled} free={max(0, allocatable - scheduled)}")


def resources():
    for request, limit in [(None, 1), (1, 1), (1, 2), (0.5, 0.5)]:
        effective = limit if request is None else request
        valid = isinstance(limit, int) and limit > 0 and effective == limit
        print(f"request={request} limit={limit} effective={effective} valid={valid}")


def placement():
    nodes = [
        ("cpu-a", "cpu", False, 0),
        ("gpu-a", "l4", True, 2),
        ("gpu-b", "a100", True, 4),
    ]
    for tolerate in [False, True]:
        candidates = [name for name, kind, tainted, free in nodes if kind == "l4" and free >= 1 and (tolerate or not tainted)]
        print(f"tolerate={tolerate} hard_candidates={candidates}")


def sharing():
    devices = [
        {"resource": GPU, "advertised": 2, "mode": "exclusive"},
        {"resource": "nvidia.com/mig-1g.10gb", "advertised": 7, "mode": "MIG profile example"},
        {"resource": "nvidia.com/gpu.shared", "advertised": 8, "mode": "time-sliced"},
    ]
    for device in devices:
        print(f"{device['resource']} slots={device['advertised']} mode={device['mode']}")


def topology():
    cpu_nodes = {0}
    for device_nodes in [{0}, {1}, {0, 1}]:
        intersection = cpu_nodes & device_nodes
        print(f"CPU NUMA={sorted(cpu_nodes)} device hints={sorted(device_nodes)} shared={sorted(intersection)}")


def quota():
    for used, requested, free in [(1, 1, 0), (2, 1, 4), (0, 1, 2)]:
        allowed = used + requested <= 2
        decision = "Rejected: quota" if not allowed else "Pending: capacity" if requested > free else "Feasible"
        print(f"quota_used={used} requested={requested} free_on_node={free} {decision}")


def review():
    events = [
        ("FailedScheduling", "insufficient nvidia.com/gpu", "allocatable + existing pod requests"),
        ("FailedScheduling", "untolerated taint", "node taints + pod tolerations"),
        ("FailedMount", "PVC is not bound", "PVC, StorageClass and relevant node topology"),
        ("ImagePullBackOff", "image pull retry", "container registry and pull credentials"),
    ]
    for reason, message, inspect in events:
        print(f"{reason} / {message} -> {inspect}")


def pod_manifest(use_gpu):
    container = {"name": "placeholder", "image": "registry.k8s.io/pause:3.10"}
    if use_gpu:
        container["resources"] = {"limits": {GPU: 1}}
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": "academy-gpu-placement", "labels": {"app": "academy-gpu-placement"}},
        "spec": {
            "nodeSelector": {"academy.dev/accelerator": "l4"},
            "tolerations": [{"key": "dedicated", "operator": "Equal", "value": "gpu", "effect": "NoSchedule"}],
            "containers": [container],
        },
    }


EXERCISES = [device_plugin, resources, placement, sharing, topology, quota, review]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=int, choices=range(43, 50))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pod-json", action="store_true")
    modes.add_argument("--cpu-pod-json", action="store_true")
    args = parser.parse_args()
    if args.pod_json or args.cpu_pod_json:
        print(json.dumps(pod_manifest(use_gpu=args.pod_json), indent=2))
    else:
        EXERCISES[args.day - 43]()
