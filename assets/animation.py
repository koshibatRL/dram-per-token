"""Draw the animation in the README from results/race.json. Needs Pillow and the macOS fonts."""

import json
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


def main() -> None:
    lanes = json.loads((ROOT / "results" / "race.json").read_text())["lanes"]
    span = max(lane["ms"] for lane in lanes)
    count = SECONDS * 1000 // FRAME_MS
    for theme in THEMES:
        frames = [frame(theme, lanes, span * i / (count - 1), span) for i in range(count)]
        palette = frames[-1].quantize(48)
        small = [one.quantize(palette=palette, dither=Image.Dither.NONE) for one in frames]
        small[0].save(
            ROOT / "assets" / f"race-{theme}.gif",
            save_all=True,
            append_images=small[1:],
            duration=[FRAME_MS] * (count - 1) + [HOLD_MS],
            loop=0,
            optimize=True,
        )


main()
