"""Distributed inference models, with an optional real PyTorch/Gloo collective."""
import argparse
from datetime import timedelta
import os


def tp():
    x = [1, 2, 3]
    weight = [[1, 0], [0, 1], [1, 1]]
    baseline = [sum(value * row[i] for value, row in zip(x, weight)) for i in range(2)]
    partial = [[sum(x[j] * weight[j][i] for j in shard) for i in range(2)]
               for shard in ((0, 1), (2,))]
    reduced = [sum(parts) for parts in zip(*partial)]
    assert reduced == baseline == [4, 5]
    print(f"partials={partial} reduced={reduced}")


def pp():
    # Equal-stage, forward-only pipeline with ideal point-to-point transfers.
    stages, microbatches, stage_ms = 3, 4, 10
    serial_ms = stages * microbatches * stage_ms
    pipeline_ms = (stages + microbatches - 1) * stage_ms
    occupancy = microbatches / (stages + microbatches - 1)
    assert pipeline_ms == 60
    print(f"serial_ms={serial_ms} pipeline_ms={pipeline_ms} utilization={occupancy:.3f}")


def dp():
    byte_gib = 1024 ** 3
    model = 4 * byte_gib
    kv_per_replica = 2 * byte_gib
    for replicas in (1, 2, 4):
        memory = replicas * (model + kv_per_replica)
        print(f"replicas={replicas} weights_per_replica_gib={model / byte_gib:g} total_gib={memory / byte_gib:g}")


def ring():
    # Ideal ring all-reduce transfers 2 * (n-1)/n of the tensor bytes per rank.
    tensor_mib, ranks = 64, 4
    for bandwidth_gib_s in (16, 64):
        traffic_mib = 2 * (ranks - 1) / ranks * tensor_mib
        elapsed_ms = traffic_mib / (1024 * bandwidth_gib_s) * 1000
        print(f"bandwidth_gib_s={bandwidth_gib_s} per_rank_mib={traffic_mib:g} lower_bound_ms={elapsed_ms:.3f}")


def ordering():
    expected = {
        0: [("all_reduce", 8), ("all_gather", 8)],
        1: [("all_reduce", 8), ("all_gather", 8)],
        2: [("all_reduce", 8), ("all_reduce", 8)],
    }
    bad = [rank for rank, sequence in expected.items() if sequence != expected[0]]
    assert bad == [2]
    print(f"mismatch_step=2 ranks={bad}")


def placement():
    assignments = {
        "tp2-pp2": {"tp": ((0, 1), (2, 3)), "pp": ((0, 2), (1, 3))},
        "tp4": {"tp": ((0, 1, 2, 3),), "pp": ()},
    }
    host = {0: "a", 1: "a", 2: "b", 3: "b"}
    for name, groups in assignments.items():
        crossing_tp = sum(len({host[rank] for rank in group}) > 1 for group in groups["tp"])
        crossing_pp = sum(len({host[rank] for rank in group}) > 1 for group in groups["pp"])
        print(f"{name} crossing_tp={crossing_tp} crossing_pp={crossing_pp}")


def gloo():
    import torch
    import torch.distributed as dist
    if "RANK" not in os.environ:
        raise SystemExit("Launch two local ranks with torchrun as shown in Day 077.")
    dist.init_process_group("gloo", timeout=timedelta(seconds=15))
    try:
        value = torch.tensor([dist.get_rank() + 1])
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        rank_count = dist.get_world_size()
        assert value.item() == rank_count * (rank_count + 1) // 2
        print(f"rank={dist.get_rank()} sum={value.item()}")
    finally:
        dist.destroy_process_group()


def review():
    for lab in (tp, pp, dp, ring, ordering, placement):
        lab()
    print("distributed inference model checks passed")


if __name__ == "__main__":
    labs = {run.__name__: run for run in (tp, pp, dp, ring, ordering, placement, gloo, review)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", choices=labs)
    labs[parser.parse_args().lab]()
