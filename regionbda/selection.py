"""One-dimensional RegionBDA selection on precomputed binary predictions."""

from math import ceil, exp, isfinite, log1p

GRID = 65
REGULAR = tuple(round(i * (GRID - 1) / 10) for i in range(1, 10))


def disagreement(fp: str, quantized: str) -> float:
    """Trapezoidal integral on a unit interval. Points must be equally spaced."""
    if len(fp) < 2 or len(fp) != len(quantized) or set(fp + quantized) - set("01"):
        raise ValueError("Expected aligned binary class strings with at least two points")
    diff = [x != y for x, y in zip(fp, quantized)]
    return (sum(diff) - (diff[0] + diff[-1]) / 2) / (len(fp) - 1)


def rank_paths(paths: dict[int, tuple[str, str]], fraction: float = .2) -> list[int]:
    """Input pool already passed the teacher endpoint check. Break ties by path ID."""
    if not 0 < fraction <= 1:
        raise ValueError("Fraction must be in (0, 1]")
    scores = {path: disagreement(*pair) for path, pair in paths.items()}
    positive = [path for path, score in scores.items() if score > 0]
    return sorted(positive, key=lambda i: (-scores[i], i))[:ceil(fraction * len(paths))]


def focused_slots(fp: str, quantized: str) -> list[int]:
    """Return nine unique grid indices in the original allocation order."""
    if len(fp) != GRID:
        raise ValueError("The recorded allocation rule uses a 65-point grid")
    disagreement(fp, quantized)  # Validate both traces.
    different = {i for i in range(GRID) if fp[i] != quantized[i]}
    chosen = [REGULAR[0], REGULAR[4], REGULAR[-1]]

    def spread(pool, limit):
        # Pick the farthest uncovered point, preferring the lower index on ties.
        while len(chosen) < limit and (available := pool.difference(chosen)):
            def priority(i):
                return min(abs(i - j) for j in chosen), -i
            chosen.append(max(available, key=priority))

    spread(different, 6)
    neighbors = {
        j for i in different for j in (i - 1, i + 1)
        if 0 <= j < GRID and (fp[i] != fp[j] or quantized[i] != quantized[j])
    }
    spread(neighbors, 9)
    for i in REGULAR:
        if len(chosen) == 9:
            break
        if i not in chosen:
            chosen.append(i)
    return chosen


def binary_kd(student_gap: float, teacher_gap: float, temperature: float = 2.) -> float:
    """T² KL(teacher || student) for binary logits, using only z1 - z0."""
    if temperature <= 0 or not all(map(isfinite, (student_gap, teacher_gap, temperature))):
        raise ValueError("Expected finite gaps and a positive finite temperature")

    def log_probs(gap):
        x = gap / temperature
        tail = log1p(exp(-abs(x)))
        return -max(0., x) - tail, min(0., x) - tail

    teacher = log_probs(teacher_gap)
    student = log_probs(student_gap)
    return temperature**2 * sum(exp(t) * (t - s) for t, s in zip(teacher, student))
