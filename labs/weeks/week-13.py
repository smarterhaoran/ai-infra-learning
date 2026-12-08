"""CPU reference exercises for kernel correctness and performance models."""
import math
import sys


def masked_tiles():
    values = list(range(19))
    tiles = [[values[i] if i < len(values) else None
              for i in range(start, start + 8)]
             for start in range(0, len(values), 8)]
    assert [value for tile in tiles for value in tile if value is not None] == values
    print(f"tiles={len(tiles)} masked={tiles[-1].count(None)}")


def coalescing():
    word_bytes = 4
    sector_bytes = 32
    for stride in (1, 8):
        sectors = {lane * stride * word_bytes // sector_bytes for lane in range(32)}
        print(f"stride={stride} sectors={len(sectors)}")
    # Aligned, idealized sector counting omits caching and replay.


def roofline():
    bandwidth = 500e9
    peak = 20e12
    for intensity in (4, 40, 80):
        print(f"{intensity} FLOP/B -> {min(peak, bandwidth * intensity)/1e12:.1f} TFLOP/s upper bound")


def tiled_matmul():
    a = [[1, 2, 3], [4, 5, 6]]
    b = [[1, 0], [0, 1], [1, 1]]
    result = [[0, 0], [0, 0]]
    for start in range(0, len(b), 2):
        for i, row in enumerate(a):
            for j in range(len(b[0])):
                result[i][j] += sum(row[k] * b[k][j] for k in range(start, min(start + 2, len(b))))
    assert result == [[4, 5], [10, 11]]
    print(result)


def online_softmax():
    scores = [1000.0, 999.0, 1001.0]
    values = [2.0, 4.0, 8.0]
    maximum, weight, weighted = -math.inf, 0.0, 0.0
    for score, value in zip(scores, values):
        new_max = max(maximum, score)
        correction = math.exp(maximum - new_max)
        new_weight = math.exp(score - new_max)
        weight = weight * correction + new_weight
        weighted = weighted * correction + new_weight * value
        maximum = new_max
    reference = [math.exp(score - max(scores)) for score in scores]
    expected = sum(w * v for w, v in zip(reference, values)) / sum(reference)
    assert math.isclose(weighted / weight, expected)
    print(f"weighted output={weighted/weight:.5f}")


def launch_model():
    # Hypothetical bandwidth and launch latency. Two unfused passes each read/write.
    count, width, bandwidth, launch = 2**20, 4, 500e9, 5e-6
    for passes in (1, 2):
        time = passes * (2 * count * width / bandwidth + launch)
        print(f"passes={passes} lower_bound_us={time * 1e6:.1f}")


def review():
    for exercise in EXERCISES.values():
        exercise()
    print("PASS: CPU references and analytical examples")


EXERCISES = dict(zip(range(85, 91), (masked_tiles, coalescing, roofline,
                                   tiled_matmul, online_softmax, launch_model)))
if __name__ == "__main__":
    day = int(sys.argv[1])
    (review if day == 91 else EXERCISES[day])()
