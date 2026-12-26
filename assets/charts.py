"""Draw the pictures in the README from the saved measurements."""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT = 760, 372
LEFT, RIGHT, TOP, BOTTOM = 52, 196, 72, 52
THEMES = {
    "light": {"ink": "#1f2328", "muted": "#59636e", "grid": "#d1d9e0", "surface": "#ffffff"},
    "dark": {"ink": "#f0f6fc", "muted": "#9198a1", "grid": "#3d444d", "surface": "#0d1117"},
}
SERIES = {"light": ("#257de0", "#f47230", "#00b894"), "dark": ("#338ced", "#e76624", "#00a888")}
TOKENS = (1, 2, 3, 5, 7)
Y_TOP = 3.0


def relative(setup: str, field: str) -> list[float]:
    """Medians for each pass size, divided by the pass over one token."""
    runs = json.loads((ROOT / "results" / "speculative.json").read_text())["runs"][setup]
    medians = []
    for count in TOKENS:
        valid = [run for run in runs[f"verify {count}"] if run["valid"]]
        medians.append(
            statistics.median(
                run["counted_bytes"] / run["sweeps"] if field == "bytes" else run["sweep_ms"]
                for run in valid
            )
        )
    return [value / medians[0] for value in medians]


def x_of(count: float) -> float:
    return LEFT + (count - 1) / 6 * (WIDTH - LEFT - RIGHT)


def y_of(value: float) -> float:
    return HEIGHT - BOTTOM - value / Y_TOP * (HEIGHT - TOP - BOTTOM)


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


def one_pass(theme: str) -> str:
    ink, muted, grid, surface = THEMES[theme].values()
    old, new = "MLX 0.31.1", "MLX 0.32.5"
    lines = (
        ("Time, " + old, "", relative(old, "time"), 4.0),
        ("Time, " + new, "", relative(new, "time"), -6.0),
        ("Bytes from DRAM", "the same on both versions", relative(old, "bytes"), 14.0),
    )
    out = [
        text(
            LEFT - 36,
            24,
            "Checking five tokens at once reads the weights once",
            ink,
            17,
            ' font-weight="600"',
        ),
        text(
            LEFT - 36,
            46,
            "One pass of Qwen2.5-3B (8-bit) on an M2 Pro, relative to a pass over one token",
            muted,
        ),
    ]
    for tick in range(4):
        y = y_of(tick)
        out.append(f'<path d="M{LEFT} {y:.1f}H{WIDTH - RIGHT}" stroke="{grid}"/>')
        out.append(text(LEFT - 10, y + 4, f"{tick}×", muted, 12, ' text-anchor="end"'))
    for count in TOKENS:
        out.append(
            text(x_of(count), HEIGHT - BOTTOM + 20, str(count), muted, 12, ' text-anchor="middle"')
        )
    out.append(text(x_of(4), HEIGHT - 10, "tokens in one pass", muted, 12, ' text-anchor="middle"'))
    for (name, note, values, shift), color in zip(lines, SERIES[theme], strict=True):
        points = [(x_of(c), y_of(v)) for c, v in zip(TOKENS, values, strict=True)]
        path = "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        stroke = f'fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"'
        out.append(f'<path d="M{path}" {stroke}/>')
        dot = f'r="4.5" fill="{color}" stroke="{surface}" stroke-width="2"'
        out += [f'<circle cx="{x:.1f}" cy="{y:.1f}" {dot}/>' for x, y in points]
        x, y = points[-1]
        label = f'<tspan font-weight="600">{values[-1]:.2f}×</tspan>  {name}'
        out.append(text(x + 14, y + shift, label, ink))
        if note:
            out.append(text(x + 14, y + shift + 16, note, muted, 12))
    return document(HEIGHT, out)


def timeline(theme: str) -> str:
    """Bandwidth while drafting and checking, for the first part of each recorded run."""
    ink, muted, grid, surface = THEMES[theme].values()
    trace = json.loads((ROOT / "results" / "timeline.json").read_text())["traceEvents"]
    span_us, top_rate, row, plot = 260_000.0, 200, 116, 78
    rows = ("One token at a time", "4 drafts, MLX 0.31.1", "4 drafts, MLX 0.32.5")
    height = 72 + row * len(rows) + 14

    def at(us: float) -> float:
        return LEFT + min(us, span_us) / span_us * (WIDTH - LEFT - RIGHT)

    title = "Each check reads the same bytes. Only the speed differs."
    out = [
        text(LEFT - 36, 24, title, ink, 17, ' font-weight="600"'),
        text(LEFT - 36, 46, "GB per second that the GPU reads from DRAM. Shaded: drafting", muted),
    ]
    for index, name in enumerate(rows):
        mine = [event for event in trace if event["pid"] == index + 1]
        steps = [event for event in mine if event["ph"] == "X"]
        start = steps[0]["ts"]
        base = 72 + row * index + plot
        for step in steps:
            left = at(step["ts"] - start)
            right = at(step["ts"] + step["dur"] - start)
            if step["name"] == "draft" and right > left:
                box = f'x="{left:.1f}" y="{base - plot}" width="{right - left:.1f}"'
                out.append(f'<rect {box} height="{plot}" fill="{grid}" fill-opacity="0.6"/>')
        for rate in (0, top_rate):
            y = base - rate / top_rate * plot
            out.append(f'<path d="M{LEFT} {y:.1f}H{WIDTH - RIGHT}" stroke="{grid}"/>')
            out.append(text(LEFT - 10, y + 4, str(rate), muted, 12, ' text-anchor="end"'))
        reads = [e for e in mine if e["ph"] == "C" and e["name"] == "GPU reads"]
        path = f"M{LEFT} {base}"
        for event, after in zip(reads, reads[1:], strict=False):
            if start <= event["ts"] < start + span_us:
                y = base - min(event["args"]["GB/s"], top_rate) / top_rate * plot
                path += f"H{at(event['ts'] - start):.1f}V{y:.1f}H{at(after['ts'] - start):.1f}"
        color = SERIES[theme][0]
        out.append(f'<path d="{path}V{base}Z" fill="{color}" fill-opacity="0.25"/>')
        out.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.5"/>')
        x = WIDTH - RIGHT + 14
        out.append(text(x, base - plot + 14, name, ink, 13, ' font-weight="600"'))
        for line, kind in enumerate(dict.fromkeys(step["name"] for step in steps)):
            inner = [step for step in steps if step["name"] == kind][1:-1]
            ms = statistics.median(step["dur"] for step in inner) / 1e3
            rate = sum(step["args"]["GB read"] for step in inner) * 1e6
            rate /= sum(step["dur"] for step in inner)
            label = f"{kind}: {rate:.0f} GB/s for {ms:.0f} ms"
            out.append(text(x, base - plot + 34 + 18 * line, label, muted, 12))
    for ms in range(0, 261, 50):
        out.append(text(at(ms * 1e3), height - 24, str(ms), muted, 12, ' text-anchor="middle"'))
    out.append(
        text(at(span_us / 2), height - 6, "milliseconds", muted, 12, ' text-anchor="middle"')
    )
    return document(height, out)


for name in THEMES:
    (ROOT / "assets" / f"one-pass-{name}.svg").write_text(one_pass(name))
    (ROOT / "assets" / f"timeline-{name}.svg").write_text(timeline(name))
