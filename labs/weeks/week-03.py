"""CPU arithmetic models for reasoning about CUDA. No timings are measured."""
import argparse
from math import ceil


def launch():
    elements, block_size = 1000, 256
    blocks = ceil(elements / block_size)
    indexes = [block * block_size + lane for block in range(blocks) for lane in range(block_size)]
    assert [i for i in indexes if i < elements] == list(range(elements))
    print(f"blocks={blocks} threads={len(indexes)} tail_masked={len(indexes) - elements}")


def sectors():
    for stride in (1, 2, 32):
        touched = len({lane * stride * 4 // 32 for lane in range(32)})
        print(f"stride={stride:2} sectors={touched:2} requested=128B modeled_transfer={32 * touched}B")


def roofline():
    peak_compute = 100e12
    peak_bandwidth = 1e12
    for intensity in (1, 50, 100, 200):
        combined = min(peak_compute, peak_bandwidth * intensity)
        print(f"intensity={intensity:3} FLOP/B bound={combined / 1e12:3.0f} TFLOP/s")
    assert peak_compute / peak_bandwidth == 100


def occupancy():
    sm_registers, sm_threads = 65536, 2048
    block = 256
    for registers in (32, 64, 128):
        resident_blocks = min(sm_registers // (block * registers), sm_threads // block)
        print(f"registers/thread={registers:3} blocks={resident_blocks} "
              f"thread occupancy={resident_blocks * block / sm_threads:.1%}")


def overlap():
    transfers = [3] * 4
    kernels = [5] * 4
    transfer_end, compute_end = 0, 0
    for transfer, kernel in zip(transfers, kernels):
        transfer_end += transfer
        compute_start = max(transfer_end, compute_end)
        compute_end = compute_start + kernel
        print(f"copy ends {transfer_end:2} ms; kernel span {compute_start:2}–{compute_end:2} ms")
    serial = sum(transfers) + sum(kernels)
    assert compute_end == 23
    print(f"serialized={serial} ms; ideal overlapped={compute_end} ms")


def tiling():
    size = 128
    for tile in (8, 16, 32):
        tile_load_bytes = 2 * size**3 // tile * 4
        shared_per_block = 2 * tile**2 * 4
        print(f"tile={tile:2} modeled input traffic={tile_load_bytes:8}B shared/block={shared_per_block:4}B")


def review():
    launch()
    sectors()
    roofline()
    occupancy()
    overlap()
    tiling()
    vector_intensity = 1 / 12
    print(f"vector add modeled bandwidth ceiling={1e12 * vector_intensity / 1e9:.2f} GFLOP/s")


if __name__ == "__main__":
    tasks = {15: launch, 16: sectors, 17: roofline, 18: occupancy, 19: overlap,
             20: tiling, 21: review}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=int, choices=tasks)
    tasks[parser.parse_args().day]()
