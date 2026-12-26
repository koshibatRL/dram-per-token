"""Draw the animations in the README. Needs Pillow and the macOS fonts.

The race comes from results/race.json. The other one is an illustration: which bank holds which
block is made up, but that all blocks of a page lie in different banks is measured.
"""

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SCALE = 2  # draw large, then shrink, for smooth edges
WIDTH, LEFT, RIGHT, TOP, ROW, PLOT = 760, 24, 196, 74, 92, 56
THEMES = {
    "light": {"ink": "#1f2328", "muted": "#59636e", "grid": "#d1d9e0", "surface": "#ffffff"},
    "dark": {"ink": "#f0f6fc", "muted": "#9198a1", "grid": "#3d444d", "surface": "#0d1117"},
}
COLORS = {"light": {8: "#257de0", 4: "#f47230"}, "dark": {8: "#338ced", 4: "#e76624"}}
TOP_RATE = 200.0  # GB/s, the published bandwidth
FRAME_MS, SECONDS, HOLD_MS = 50, 9, 3500
BLENDS = 4
CHANNELS, BANKS, BLOCKS = 16, 16, 64  # a page of 16 KB in blocks of 256 bytes
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size * SCALE, index=1 if bold else 0)


def frame(theme: str, lanes: list[dict], now: float, span: float) -> Image.Image:
    """The state of all lanes, `now` milliseconds after the start."""
    look = THEMES[theme]
    height = TOP + ROW * len(lanes) + 26
    image = Image.new("RGB", (WIDTH * SCALE, height * SCALE), look["surface"])
    draw = ImageDraw.Draw(image)

    def text(x: float, y: float, content: str, color: str, size: int = 13, bold: bool = False):
        draw.text((x * SCALE, y * SCALE), content, look[color], font(size, bold), anchor="ls")

    plot_width = WIDTH - LEFT - RIGHT
    tokens = min(len(lane["token_ms"]) for lane in lanes)
    text(LEFT, 26, f"One answer of {tokens} tokens, four ways", "ink", 17, True)
    text(LEFT, 48, "Height: GB per second that the GPU reads from DRAM. Slowed down", "muted")
    for index, lane in enumerate(lanes):
        base = TOP + ROW * index + PLOT + 18
        drafts = f"{lane['drafts']} drafts per check" if lane["drafts"] else "one token at a time"
        text(LEFT, base - PLOT - 6, f"{lane['bits']} bits, {drafts}", "ink", 13, True)
        draw.line(
            [(LEFT * SCALE, base * SCALE), ((LEFT + plot_width) * SCALE, base * SCALE)],
            look["grid"],
            SCALE,
        )
        read = 0.0
        for i, gigabytes in enumerate(lane["gb_read"]):
            start = i * lane["bin_ms"]
            if start >= now:
                break
            length = min(lane["bin_ms"], lane["ms"] - start)
            read += gigabytes * min(1.0, (now - start) / length)
            tall = min(gigabytes / length * 1e3 / TOP_RATE, 1.0) * PLOT
            box = [
                (LEFT + start / span * plot_width) * SCALE,
                (base - tall) * SCALE,
                (LEFT + min(start + length, now) / span * plot_width) * SCALE,
                base * SCALE,
            ]
            draw.rectangle(box, COLORS[theme][lane["bits"]])
        made = sum(t <= now for t in lane["token_ms"][:tokens])
        x = WIDTH - RIGHT + 16
        done = now >= lane["ms"]
        text(x, base - 34, f"{made} tokens", "ink", 15, True)
        text(x, base - 15, f"{read:.0f} GB from DRAM", "muted")
        if done:
            text(x, base + 3, f"done after {lane['ms'] / 1e3:.2f} s", "muted")
    text(LEFT, height - 8, f"{min(now, span) / 1e3:.2f} s", "muted")
    return image.resize((WIDTH, height), Image.Resampling.LANCZOS)


def bank_frame(theme: str, step: int, one_in: float) -> Image.Image:
    """The first `step` blocks of a page have been read; after the last one, a collision."""
    look, blue, orange = THEMES[theme], COLORS[theme][8], COLORS[theme][4]
    height, cell, left, top = 398, 15, 336, 92
    image = Image.new("RGB", (WIDTH * SCALE, height * SCALE), look["surface"])
    draw = ImageDraw.Draw(image)

    def text(x: float, y: float, content: str, color: str, size: int = 13, bold: bool = False):
        draw.text((x * SCALE, y * SCALE), content, look[color], font(size, bold), anchor="ls")

    def box(x: float, y: float, size: float, fill: str) -> None:
        corners = [x * SCALE, y * SCALE, (x + size) * SCALE, (y + size) * SCALE]
        draw.rounded_rectangle(corners, 2 * SCALE, fill)

    rng = random.Random(3)
    chosen = rng.sample(range(CHANNELS * BANKS), BLOCKS)
    text(LEFT, 26, "Memory that is read in order lands in different banks", "ink", 17, True)
    text(
        LEFT,
        48,
        "Each square on the left is 256 bytes. Which bank it goes to is made up here",
        "muted",
    )
    text(LEFT, top - 12, "One page of 16 KB", "ink", 13, True)
    text(left, top - 12, "16 channels with 16 banks each", "ink", 13, True)
    for block in range(BLOCKS):
        color = blue if block < step else look["grid"]
        box(LEFT + block % 8 * 26, top + block // 8 * 26, 22, color)
    opened = set(chosen[: min(step, BLOCKS)])
    for bank in range(CHANNELS * BANKS):
        x, y = left + bank % CHANNELS * (cell + 3), top + bank // CHANNELS * (cell + 1)
        box(x, y, cell, blue if bank in opened else look["grid"])
    if step > BLOCKS:
        bank = chosen[20]
        box(
            left + bank % CHANNELS * (cell + 3),
            top + bank // CHANNELS * (cell + 1),
            cell,
            orange,
        )
        text(
            LEFT, height - 18, "Another row of a bank that is in use has to wait 58 ns.", "ink", 13
        )
        text(
            LEFT + 338,
            height - 18,
            f"Random addresses: 1 pair in {one_in:.0f}. In one page: never.",
            "muted",
        )
    else:
        text(LEFT, height - 18, f"{min(step, BLOCKS)} blocks, {len(opened)} banks", "ink", 13)
    return image.resize((WIDTH, height), Image.Resampling.LANCZOS)


def save(name: str, theme: str, frames: list[Image.Image], durations: list[int]) -> None:
    # Every color that is used, and its blends with the background at the edges of shapes.
    look = THEMES[theme]
    back, *front = (
        [int(color[i : i + 2], 16) for i in (1, 3, 5)]
        for color in (
            look["surface"],
            look["ink"],
            look["muted"],
            look["grid"],
            *COLORS[theme].values(),
        )
    )
    blends = [
        [round(b + (f - b) * part / BLENDS) for f, b in zip(color, back, strict=True)]
        for color in front
        for part in range(1, BLENDS + 1)
    ]
    palette = Image.new("P", (1, 1))
    palette.putpalette([value for color in (back, *blends) for value in color])
    small = [one.quantize(palette=palette, dither=Image.Dither.NONE) for one in frames]
    small[0].save(
        ROOT / "assets" / f"{name}-{theme}.gif",
        save_all=True,
        append_images=small[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def main() -> None:
    lanes = json.loads((ROOT / "results" / "race.json").read_text())["lanes"]
    span = max(lane["ms"] for lane in lanes)
    count = SECONDS * 1000 // FRAME_MS
    pairs = [
        run["random"] for run in json.loads((ROOT / "results" / "banks.json").read_text())["runs"]
    ]
    one_in = sum(one["pairs"] for one in pairs) / sum(one["slow"] for one in pairs)
    for theme in THEMES:
        frames = [frame(theme, lanes, span * i / (count - 1), span) for i in range(count)]
        save("race", theme, frames, [FRAME_MS] * (count - 1) + [HOLD_MS])
        steps = range(BLOCKS + 2)
        times = [600] + [70] * (BLOCKS - 1) + [1500, 4500]
        save("page", theme, [bank_frame(theme, step, one_in) for step in steps], times)


main()
