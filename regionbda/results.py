"""Read the public experiment snapshots. All rates below are in percent."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

from .selection import binary_kd, disagreement, focused_slots, rank_paths

DATA = Path(__file__).resolve().parents[1] / "data"
METHODS = ("ce_recovery", "teacher_region_matched", "bda_region", "bda_focused")
RECIPES = ("per_tensor", "per_channel")
SEEDS = ("42", "43", "44")


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def training_paths():
    return {int(r["path"]): (r["fp32"], r["per_channel"]) for r in read("train_paths.csv")}


def endpoint_audit():
    """Count paths that hide interior disagreement despite four correct endpoint decisions."""
    rows = read("train_paths.csv")
    return sum(r["all_endpoints_correct"] == "1" and r["fp32"] != r["per_channel"]
               for r in rows), len(rows)


def replay():
    paths = training_paths()
    ranked = rank_paths(paths)
    selected = [(i, k) for i in ranked for k in focused_slots(*paths[i])]
    archived = [(int(r["path"]), int(r["grid_index"])) for r in read("recorded_slots.csv")]
    if selected != archived:
        raise ValueError("Allocation differs from the original training log")
    gaps = {(int(r["path"]), int(r["grid_index"])):
            (float(r["student_gap"]), float(r["teacher_gap"])) for r in read("slot_gaps.csv")}
    if set(selected) != set(gaps):
        raise ValueError("The selected slots and gap records differ")
    return selected, mean(binary_kd(*gaps[key]) for key in selected)


def metrics(row):
    both, harmful, recovered, wrong = (
        int(row[key]) for key in ("both_correct", "harmful", "recovered", "both_wrong")
    )
    n = both + harmful + recovered + wrong
    if min(both, harmful, recovered, wrong) < 0 or n != 1200 or both + harmful == 0:
        raise ValueError("Invalid paired counts for the official test")
    return {
        "fp32": 100 * (both + harmful) / n,
        "int8": 100 * (both + recovered) / n,
        "loss": 100 * (harmful - recovered) / n,
        "hfr": 100 * harmful / (both + harmful),
    }


def accuracy(recipe):
    rows = [r for r in read("outcomes.csv") if r["recipe"] == recipe]
    result = {}
    for method in METHODS:
        runs = [r for r in rows if r["method"] == method]
        if sorted(r["seed"] for r in runs) != list(SEEDS):
            raise ValueError(f"Incomplete results for {method}, {recipe}")
        scores = [metrics(r) for r in runs]
        result[method] = {key: mean(s[key] for s in scores) for key in scores[0]}
        result[method]["sd"] = stdev(s["int8"] for s in scores)
    return result


def test_paths():
    traces = defaultdict(dict)
    for row in read("test_paths.csv"):
        key = row["method"], row["seed"]
        traces[key][int(row["path"])] = row["fp32"], row["int8"]
    return traces


def path_summary():
    traces = test_paths()
    initial = traces["anchor", "initial"]
    top = rank_paths(initial)
    result = {}
    for method in METHODS:
        record = {}
        for name, ids in (("all", list(initial)), ("top", top)):
            pairs = [(initial[i][0], *traces[method, seed][i]) for seed in SEEDS for i in ids]
            for label, a, b in (("own", 1, 2), ("anchor", 0, 2), ("drift", 0, 1)):
                record[f"{label}_{name}"] = 100 * mean(
                    disagreement(p[a], p[b]) for p in pairs
                )
        result[method] = record
    return top, result


def device_summary():
    models = defaultdict(list)
    for row in read("nano.csv"):
        models[row["model"]].append(row)
    return {name: {k: median(float(r[k]) for r in rounds)
                   for k in ("median_ms", "p95_ms", "peak_rss_mib")}
            for name, rounds in sorted(models.items())}
