"""Draw the pictures in the README from the saved measurements."""

import json
import statistics
from collections.abc import Callable
from math import log10
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIDTH = 760
LEFT, RIGHT, TOP = 52, 196, 72
THEMES = {
    "light": {"ink": "#1f2328", "muted": "#59636e", "grid": "#d1d9e0", "surface": "#ffffff"},
    "dark": {"ink": "#f0f6fc", "muted": "#9198a1", "grid": "#3d444d", "surface": "#0d1117"},
}
SERIES = {"light": ("#257de0", "#f47230", "#00b894"), "dark": ("#338ced", "#e76624", "#00a888")}


def text(x: float, y: float, content: str, color: str, size: int = 13, extra: str = "") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}"{extra}>{content}</text>'
    )


def document(height: int, parts: list[str]) -> str:
    font = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
        f'font-family="{font}" xml:space="preserve">\n' + "\n".join(parts) + "\n</svg>\n"
    )


def crossover(theme: str) -> str:
    """GPU time of one pass against the bytes it reads, with the time DRAM alone would need."""
    ink, muted, grid, surface = THEMES[theme].values()
    runs = json.loads((ROOT / "results" / "dram_share.json").read_text())["runs"]
    x_top, y_top, height = 4.0, 25.0, 420
    bottom, right = height - 58, WIDTH - RIGHT

    def at(gigabytes: float, ms: float) -> tuple[float, float]:
        across = LEFT + gigabytes / x_top * (right - LEFT)
        return across, bottom - ms / y_top * (bottom - TOP)

    def middle(found: list[dict], value: Callable[[dict], float]) -> float:
        return statistics.median(value(run) for run in found if run["usable"])

    loops = [one["sweep 8192 2048 dot pairs each"]["cache"] for one in runs.values()]
    peak = statistics.median(
        middle(loop, lambda r: r["counted_bytes"] / r["seconds"] / 1e9) for loop in loops
    )
    out = [
        text(LEFT - 36, 24, "At 4 bits, checking drafts waits for arithmetic, not DRAM", ink, 17),
        text(LEFT - 36, 46, "GPU time of one pass of Qwen2.5-3B on an M2 Pro, MLX 0.32.5", muted),
    ]
    out[0] = out[0].replace("<text", '<text font-weight="600"', 1)
    for ms in range(0, 26, 5):
        y = at(0, ms)[1]
        out.append(f'<path d="M{LEFT} {y:.1f}H{right}" stroke="{grid}"/>')
        label = f"{ms} ms" if ms == 25 else str(ms)
        out.append(text(LEFT - 10, y + 4, label, muted, 12, ' text-anchor="end"'))
    for gigabytes in range(5):
        x = at(gigabytes, 0)[0]
        out.append(text(x, bottom + 20, str(gigabytes), muted, 12, ' text-anchor="middle"'))
    across = (LEFT + right) / 2
    out.append(text(across, height - 10, "GB read from DRAM", muted, 12, ' text-anchor="middle"'))
    (x0, y0), (x1, y1) = at(0, 0), at(x_top, x_top / peak * 1e3)
    out.append(
        f'<path d="M{x0:.1f} {y0:.1f}L{x1:.1f} {y1:.1f}" stroke="{muted}" stroke-width="1.5" '
        'stroke-dasharray="5 4"/>'
    )
    out.append(text(x1 + 14, y1 - 8, "What DRAM alone needs", ink, 13, ' font-weight="600"'))
    out.append(text(x1 + 14, y1 + 9, f"at {peak:.0f} GB/s, our read loop", muted, 12))
    names = {"verify 5": "Five tokens at once", "verify 1": "One token"}
    for (kind, name), color in zip(names.items(), reversed(SERIES[theme][:2]), strict=True):
        points = []
        for bits in (3, 4, 6, 8):
            found = runs[f"dense, {bits} bits"][kind]["cache"]
            points.append(
                at(
                    middle(found, lambda r: r["counted_bytes"] / r["sweeps"]) / 1e9,
                    middle(found, lambda r: r["details"]["gpu_ms"]),
                )
            )
        path = "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        out.append(f'<path d="M{path}" fill="none" stroke="{color}" stroke-width="2"/>')
        dot = f'r="5" fill="{color}" stroke="{surface}" stroke-width="2"'
        out += [f'<circle cx="{x:.1f}" cy="{y:.1f}" {dot}/>' for x, y in points]
        if kind == "verify 5":
            for bits, (x, y) in zip((3, 4, 6, 8), points, strict=True):
                label = f"{bits} bits"
                out.append(text(x, y - 14, label, muted, 12, ' text-anchor="middle"'))
        x, y = points[0]
        out.append(text(x - 14, y + 4, name, ink, 13, ' font-weight="600" text-anchor="end"'))
    return document(height, out)


def banks(theme: str) -> str:
    """How long two reads take that are sent together, for random pairs of addresses."""
    ink, muted, grid, surface = THEMES[theme].values()
    saved = json.loads((ROOT / "results" / "banks.json").read_text())["runs"]
    width = saved[0]["bin_ns"]
    counts = [sum(found) for found in zip(*(run["histogram"] for run in saved), strict=True)]
    total, first, last, height = sum(counts), 96, 248, 360
    bottom, right, decades = height - 58, WIDTH - RIGHT, 7

    def at(ns: float, per_million: float) -> tuple[float, float]:
        tall = max(0.0, log10(per_million) + 1) / decades if per_million > 0 else 0.0
        return LEFT + (ns - first) / (last - first) * (right - LEFT), bottom - tall * (bottom - TOP)

    slow = sum(run["random"]["slow"] for run in saved)
    one_in = sum(run["random"]["pairs"] for run in saved) / slow
    later = statistics.median(run["random"]["extra_ns"] for run in saved)
    title = f"One pair of addresses in {one_in:.0f} meets in the same bank"
    out = [
        text(LEFT - 36, 24, title, ink, 17, ' font-weight="600"'),
        text(LEFT - 36, 46, "Time until two reads that were sent together are both back", muted),
        text(LEFT - 36, TOP - 6, "pairs per million, log scale", muted, 12),
    ]
    for power in range(0, decades - 1, 2):
        y = at(first, 10.0**power)[1]
        out.append(f'<path d="M{LEFT} {y:.1f}H{right}" stroke="{grid}"/>')
        out.append(text(LEFT - 8, y + 4, f"{10**power:,}", muted, 11, ' text-anchor="end"'))
    out.append(f'<path d="M{LEFT} {bottom}H{right}" stroke="{grid}"/>')
    blue, orange = SERIES[theme][:2]
    usual = saved[0]["usual_ns"]
    for index, count in enumerate(counts):
        ns = index * width
        if count == 0 or not first <= ns < last:
            continue
        x, y = at(ns, count / total * 1e6)
        wide = width / (last - first) * (right - LEFT) - 2
        color = orange if ns >= usual + 40 else blue
        out.append(
            f'<rect x="{x + 1:.1f}" y="{y:.1f}" width="{wide:.1f}" height="{bottom - y:.1f}" '
            f'fill="{color}"/>'
        )
    for ns in range(100, last, 20):
        out.append(text(at(ns, 1)[0], bottom + 20, str(ns), muted, 12, ' text-anchor="middle"'))
    across = (LEFT + right) / 2
    out.append(text(across, height - 10, "nanoseconds", muted, 12, ' text-anchor="middle"'))
    x = right + 14
    for y, color, name, notes in (
        (TOP + 34, blue, "Different banks", (f"both back after {usual:.0f} ns",)),
        (
            TOP + 104,
            orange,
            "Same bank, other row",
            (f"{later:.0f} ns later: the open row", "has to be closed first"),
        ),
    ):
        out.append(f'<rect x="{x}" y="{y - 10}" width="11" height="11" rx="2" fill="{color}"/>')
        out.append(text(x + 18, y, name, ink, 13, ' font-weight="600"'))
        out += [text(x + 18, y + 18 + 16 * i, note, muted, 12) for i, note in enumerate(notes)]
    return document(height, out)


for name in THEMES:
    (ROOT / "assets" / f"crossover-{name}.svg").write_text(crossover(name))
    (ROOT / "assets" / f"banks-{name}.svg").write_text(banks(name))
