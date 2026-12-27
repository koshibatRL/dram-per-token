"""Draw the animations in the README. Needs Pillow and the macOS fonts.

The race comes from results/race.json. The other one is an illustration of results/row_mates.json:
the numbers of the channels and banks are made up, but not which blocks share a bank and a row.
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
CHANNELS, BANKS = 16, 16
BLOCKS, KILOBYTES = 64, 16  # in a page; a block has 256 bytes
MATES = 0, 9, 6, 15  # the XOR of block numbers in the same row, page by page
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size * SCALE, index=1 if bold else 0)


def frame(
    theme: str, lanes: list[dict], now: float, span: float, narrow: bool = False
) -> Image.Image:
    """The state of all lanes, `now` milliseconds after the start. The narrow one is for phones."""
    look = THEMES[theme]
    width, left, right, row = (400, 12, 12, ROW + 22) if narrow else (WIDTH, LEFT, RIGHT, ROW)
    height = TOP + row * len(lanes) + 26
    image = Image.new("RGB", (width * SCALE, height * SCALE), look["surface"])
    draw = ImageDraw.Draw(image)

    def text(x: float, y: float, content: str, color: str, size: int = 13, bold: bool = False):
        draw.text((x * SCALE, y * SCALE), content, look[color], font(size, bold), anchor="ls")

    plot_width = width - left - right
    tokens = min(len(lane["token_ms"]) for lane in lanes)
    text(left, 26, f"One answer of {tokens} tokens, four ways", "ink", 17, True)
    subtitle = "Height: GB per second that the GPU reads from DRAM. Slowed down"
    text(left, 48, subtitle.replace(" that the GPU reads", "") if narrow else subtitle, "muted")
    for index, lane in enumerate(lanes):
        base = TOP + row * index + PLOT + 18
        drafts = (
            f"{lane['drafts']} drafts per verification" if lane["drafts"] else "one token at a time"
        )
        text(left, base - PLOT - 6, f"{lane['bits']} bits, {drafts}", "ink", 13, True)
        draw.line(
            [(left * SCALE, base * SCALE), ((left + plot_width) * SCALE, base * SCALE)],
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
                (left + start / span * plot_width) * SCALE,
                (base - tall) * SCALE,
                (left + min(start + length, now) / span * plot_width) * SCALE,
                base * SCALE,
            ]
            draw.rectangle(box, COLORS[theme][lane["bits"]])
        made = sum(t <= now for t in lane["token_ms"][:tokens])
        done = now >= lane["ms"]
        if narrow:
            after = f", done after {lane['ms'] / 1e3:.2f} s" if done else ""
            text(left, base + 18, f"{made} tokens, {read:.0f} GB from DRAM{after}", "muted")
            continue
        x = width - right + 16
        text(x, base - 34, f"{made} tokens", "ink", 15, True)
        text(x, base - 15, f"{read:.0f} GB from DRAM", "muted")
        if done:
            text(x, base + 3, f"done after {lane['ms'] / 1e3:.2f} s", "muted")
    text(left, height - 8, f"{min(now, span) / 1e3:.2f} s", "muted")
    return image.resize((width, height), Image.Resampling.LANCZOS)


def row_frame(theme: str, step: int) -> Image.Image:
    """Four pages fill a quarter of the banks; then another page wants the same banks."""
    look, blue, orange = THEMES[theme], COLORS[theme][8], COLORS[theme][4]
    height, cell, left, top = 398, 15, 336, 92
    image = Image.new("RGB", (WIDTH * SCALE, height * SCALE), look["surface"])
    draw = ImageDraw.Draw(image)

    def text(x: float, y: float, content: str, color: str, size: int = 13, bold: bool = False):
        draw.text((x * SCALE, y * SCALE), content, look[color], font(size, bold), anchor="ls")

    def box(x: float, y: float, size: float, fill: str, round_by: float = 2) -> None:
        corners = [x * SCALE, y * SCALE, (x + size) * SCALE - 1, (y + size) * SCALE - 1]
        draw.rounded_rectangle(corners, round_by * SCALE, fill)

    rng = random.Random(3)
    channels = rng.sample(range(CHANNELS), CHANNELS)
    rows = [rng.sample(range(BANKS // 4), 4) for _ in range(CHANNELS)]
    text(LEFT, 26, "Where 64 KB of memory go in DRAM", "ink", 17, True)
    text(
        LEFT,
        48,
        "Which blocks share a bank and a row is measured. The channels are a guess",
        "muted",
    )
    text(LEFT, top - 12, "Four pages of 16 KB", "ink", 13, True)
    text(left, top - 12, "256 banks: 16 channels with 16 banks each", "ink", 13, True)
    done = min(step, 4 * KILOBYTES)
    filled: dict[tuple[int, int], int] = {}
    for page, mate in enumerate(MATES):
        x0, y0 = LEFT + page % 2 * 138, top + page // 2 * 130
        for block in range(BLOCKS):
            read = page * KILOBYTES + block // 4 < done
            box(x0 + block % 8 * 15, y0 + block // 8 * 15, 13, blue if read else look["grid"])
            if read:
                key = block ^ mate
                bank = channels[key >> 2], rows[key >> 2][key & 3] * 4 + (key >> 2) % 4
                filled[bank] = filled.get(bank, 0) + 1
    clash = step > 4 * KILOBYTES
    for channel in range(CHANNELS):
        for bank in range(BANKS):
            x, y = left + channel * (cell + 3), top + bank * (cell + 1)
            box(x, y, cell, look["grid"])
            # A row holds 2 KB, eight blocks. The other four were not found.
            for slot in range(filled.get((channel, bank), 0)):
                spot = [x + slot * 4, y, x + slot * 4 + 3, y + 7]
                color = orange if clash else blue
                draw.rectangle([one * SCALE - i // 2 for i, one in enumerate(spot)], color)
    page = (done - 1) // KILOBYTES
    if clash:
        lines = (
            "One page in four needs the same 64 banks,",
            "but other rows. Each block waits 58 ns.",
        )
    elif page == 0:
        lines = "A page opens rows in 64 banks.", "No two of its blocks share one."
    else:
        lines = "The next three pages use the same rows.", "Read together, they open no new ones."
    text(LEFT, height - 32, lines[0], "ink", 13)
    text(LEFT, height - 14, lines[1], "ink", 13)
    text(left, height - 14, "A row holds 2 KB. We found where 1 KB of it lies.", "muted")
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
    for theme in THEMES:
        frames = [frame(theme, lanes, span * i / (count - 1), span) for i in range(count)]
        times = [FRAME_MS] * (count - 1) + [HOLD_MS]
        save("race", theme, frames, times)
        nows = [span * i / (count - 1) for i in range(count)]
        save("race-narrow", theme, [frame(theme, lanes, now, span, True) for now in nows], times)
        count_rows = 4 * KILOBYTES
        times = [90] * count_rows + [5000]
        times[KILOBYTES - 1] = times[count_rows - 1] = 2500
        save("rows", theme, [row_frame(theme, 1 + step) for step in range(count_rows + 1)], times)


main()
