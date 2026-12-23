"""Run with python -m regionbda."""
from .results import RECIPES, accuracy, device_summary, endpoint_audit, path_summary, replay


def table(title, records):
    keys = list(next(iter(records.values())))
    print(f"\n{title}")
    print("Method".ljust(24), *(k.rjust(13) for k in keys))
    for name, row in records.items():
        print(name.ljust(24), *(f"{row[k]:13.2f}" for k in keys))


def main():
    hidden, n = endpoint_audit()
    print(f"{hidden}/{n} paths had correct endpoints at both precisions but changed inside.")
    slots, kd = replay()
    print(f"Training replay matched all {len(slots)} slots across {len(set(i for i, _ in slots))} paths.")
    print(f"Mean initial T² KL at those slots = {kd:.5f} (before λ, without dropout)")
    for recipe in RECIPES:
        table(f"{recipe} / test % (loss in pp, SD across INT8 accuracies)", accuracy(recipe))
    top, scores = path_summary()
    table(f"Path disagreement % / per_tensor / fixed top paths {top}", scores)
    table("Jetson Nano CPU / median across three rounds", device_summary())


if __name__ == "__main__":
    main()
