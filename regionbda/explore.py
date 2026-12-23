"""Generate an offline, interactive walkthrough of the 38 selected training paths."""
from pathlib import Path

from .results import replay, training_paths
from .selection import REGULAR, disagreement, focused_slots, rank_paths


def diagram(path, fp, q):
    """Each rectangle is one observed class. Diamonds mark distillation slots."""
    slots = focused_slots(fp, q)
    score = disagreement(fp, q) * 100
    navy, mint, orange = "#10283b", "#56dcc0", "#ffae73"
    white, muted, grey = "#f5fafb", "#b4c7d3", "#38536a"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="364" viewBox="0 0 1040 364" role="img">',
        f'<title>Training path {path}. FP32 and INT8 disagree on {score:.2f}% of the path by trapezoidal weighting.</title>',
        f'<rect width="1040" height="364" rx="16" fill="{navy}"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def text(x, y, value, size=16, color=muted, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{value}</text>')

    def x(i):
        return 215 + i * 12

    text(36, 43, f"TRAINING PATH   /   {path:03}", 15, mint, 700)
    text(36, 80, "Where do the predictions change?", 28, white, 700)
    text(1000, 48, f"{score:.2f}%", 29, orange, 700, "end")
    text(1000, 75, "path disagreement", 16, muted, 400, "end")
    for y, label, values in [(123, "FP32", fp), (159, "INT8", q),
                             (195, "Disagreement", [a != b for a, b in zip(fp, q)])]:
        text(36, y + 6, label, 17, white, 600)
        for i, value in enumerate(values):
            color = (orange if value else "#243f54") if y == 195 else (mint if value == "1" else grey)
            svg.append(f'<rect x="{x(i)-5}" y="{y-11}" width="10" height="22" rx="2" fill="{color}"/>')
    for y, title, points in [(235, "Regular KD", REGULAR), (269, "Focused KD", slots)]:
        text(36, y + 6, title, 17, white, 600)
        svg.append(f'<path d="M215 {y}H983" stroke="{grey}" stroke-width="2"/>')
        for i in points:
            color = white if y == 235 else orange
            svg.append(f'<path d="M{x(i)} {y-7}l6 7 -6 7 -6 -7Z" fill="{color}"/>')
    for i in (0, 16, 32, 48, 64):
        text(x(i), 307, f"{i / 64:g}", 15, muted, 400, "middle")
    text(36, 307, "Interpolation t", 15)
    for left, color, name in [(36, grey, "Class 0"), (154, mint, "Class 1"), (272, orange, "Mismatch")]:
        svg.append(f'<rect x="{left}" y="331" width="13" height="13" rx="2" fill="{color}"/>')
        text(left + 21, 343, name, 15)
    text(1000, 343, "65 grid points    /    9 slots per method", 15, muted, 400, "end")
    return "\n".join(svg + ["</g></svg>"])


def build():
    replay()
    paths = training_paths()
    ranked = rank_paths(paths)
    frames = []
    for rank, path in enumerate(ranked, 1):
        pair = paths[path]
        slots = focused_slots(*pair)
        frames.append(
            f'<article id="p{rank}"{" hidden" if rank != 1 else ""}>'
            + diagram(path, *pair)
            + f'<p><b>Focused indices in selection order</b> &nbsp; {", ".join(map(str, slots))}</p>'
            + '</article>'
        )
    page = (Path(__file__).parent / "explorer.html").read_text(encoding="utf-8")
    return page.replace("<!-- frames -->", "\n".join(frames)).replace("MAX_RANK", str(len(ranked)))


if __name__ == "__main__":
    output = Path("paths.html")
    output.write_text(build(), encoding="utf-8")
    print(f"Open {output.resolve().as_uri()} in a browser.")
