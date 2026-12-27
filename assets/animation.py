"""Draw the animations in the README. Needs Pillow and the macOS fonts.

The race comes from results/race.json. The rows are an illustration of results/row_mates.json: the
numbers of the channels and banks are made up, but not which blocks share a bank and a row. The
kernels show times from results/kernels_shared.json and kernels_few.json, and between them an
illustration of what the kernels do.
"""

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from dram_per_token.kernels import CASES, gpu_ms, middle, read_gb
from dram_per_token.measure import Run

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
STEP = "next 4"  # four tokens at once: a verification with three drafts
READING = 193.0  # GB/s of a loop that only reads
COLUMNS, SHOWN_ROWS = 8, 8
SCENES = 30, 45, 40  # frames of 100 ms
WORDS = {
    "problem": "A verification of three drafts: one step with 4 tokens",
    "ms": "{:.1f} ms",
    "llama.cpp": "llama.cpp (b13728)",
    "limit": "if only DRAM set the pace",
    "problem_1": "DRAM could deliver the bytes of this step in {:.1f} ms.",
    "problem_2": "The GPU works for {:.1f} ms, more than twice as long.",
    "cause": "One of the reasons, and the new kernel for it",
    "old": "llama.cpp: tiles of 8 columns",
    "new": "New kernel: 4 columns",
    "tokens": "tokens",
    "useful": "{} of {} products are of use",
    "old_1": "4 tokens fill half of a tile.",
    "old_2": "The other half is thrown away.",
    "new_1": "Every product belongs to a token.",
    "new_2": "How much time this saves is still to be measured.",
    "illustration": "Illustration for a matrix outside the experts, not to scale in time",
    "state": "GPU time of that step, so far",
    "single": "+ kernels for single tokens",
    "shared": "+ weights shared by two tokens",
    "few": "+ the new kernel and faster unpacking",
    "unknown": "TBD",
    "state_1": "Medians of 16 texts.",
    "state_2": "TBD: the final measurement is still to come.",
}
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


def step_times() -> dict[str, dict[str, float | None]]:
    """The GPU time of the step in every version, and the time that DRAM needs for its bytes."""
    shared = json.loads((ROOT / "results" / "kernels_shared.json").read_text())
    newest = ROOT / "results" / "kernels_few.json"
    few = json.loads(newest.read_text()) if newest.exists() else {}

    def medians(saved: dict, model: str, version: str) -> tuple[float, float]:
        rows = saved[model]["steps"]["runs"]
        runs = [[x for x in rows[f"{version} {STEP} {text}"] if x["valid"]][-1] for text in CASES]
        found = [Run(**{k: v for k, v in x.items() if k != "valid"}) for x in runs]
        return middle([gpu_ms(x) for x in found]), middle([read_gb(x) for x in found])

    times: dict[str, dict[str, float | None]] = {}
    for model in shared:
        if "steps" not in shared[model]:
            continue
        before, gigabytes = medians(shared, model, "b13728")
        times[model] = {
            "llama.cpp": before,
            "single": medians(shared, model, "b13728 + ours")[0],
            "shared": medians(shared, model, "shared")[0],
            "few": medians(few, model, "few")[0] if "steps" in few.get(model, {}) else None,
            "limit": gigabytes / READING * 1e3,
        }
    return times


def kernel_frame(
    theme: str, step: int, times: dict[str, dict[str, float | None]], words: dict[str, str] = WORDS
) -> Image.Image:
    """Three scenes: the time of a step, how the two kernels calculate it, and the times so far."""
    look, blue, orange = THEMES[theme], COLORS[theme][8], COLORS[theme][4]
    height, first = 330, next(iter(times))
    image = Image.new("RGB", (WIDTH * SCALE, height * SCALE), look["surface"])
    draw = ImageDraw.Draw(image)

    def text(x: float, y: float, content: str, color: str, size: int = 13, bold: bool = False):
        draw.text((x * SCALE, y * SCALE), content, look[color], font(size, bold), anchor="ls")

    def bar(x: float, y: float, wide: float, tall: float, fill: str) -> None:
        corners = [x * SCALE, y * SCALE, (x + max(wide, 1)) * SCALE, (y + tall) * SCALE]
        draw.rounded_rectangle(corners, 2 * SCALE, fill)

    scene = 0
    while step >= SCENES[scene]:
        step -= SCENES[scene]
        scene += 1
    for i in range(len(SCENES)):  # which scene this is
        x = (WIDTH - LEFT - 12 * (len(SCENES) - i)) * SCALE
        draw.ellipse(
            [x, 17 * SCALE, x + 7 * SCALE, 24 * SCALE], look["ink" if i == scene else "grid"]
        )

    if scene == 0:
        now = times[first]
        before, limit = now["llama.cpp"], now["limit"]
        assert before and limit
        text(LEFT, 26, words["problem"], "ink", 17, True)
        text(LEFT, 48, first, "muted")
        grown = min(1.0, (step + 1) / 18) * before
        for y, name, whole, color in (
            (92, "limit", limit, blue),
            (164, "llama.cpp", before, orange),
        ):
            ms = min(grown, whole)
            text(LEFT, y, words[name], "ink", 13, True)
            bar(LEFT, y + 10, ms / before * 600, 26, color)
            text(LEFT + ms / before * 600 + 10, y + 29, words["ms"].format(ms), "ink", 15, True)
        if grown >= before:
            text(LEFT, 262, words["problem_1"].format(limit), "ink")
            text(LEFT, 282, words["problem_2"].format(before), "ink")
    elif scene == 1:
        text(LEFT, 26, words["cause"], "ink", 17, True)
        text(LEFT, 48, words["illustration"], "muted")
        cell, top = 17, 128
        done, used = min(step // 4 + 1, SHOWN_ROWS), 4
        for x0, name, columns in ((LEFT, "old", COLUMNS), (WIDTH // 2 + 12, "new", used)):
            text(x0, 78, words[name], "ink", 14, True)
            left = x0 + 22
            text(left, top - 22, words["tokens"], "muted", 11)
            for column in range(used):
                text(left + column * cell + 4, top - 7, str(column + 1), "muted", 11)
            for row in range(SHOWN_ROWS):
                bar(x0, top + row * cell, 13, 14, blue if row < done else look["grid"])
                for column in range(columns):
                    x, y = left + column * cell, top + row * cell
                    if row >= done:
                        draw.rectangle(
                            [x * SCALE, y * SCALE, (x + 14) * SCALE, (y + 14) * SCALE],
                            outline=look["grid"],
                            width=SCALE,
                        )
                    elif column < used:
                        bar(x, y, 14, 14, orange)
                    else:  # calculated, but no token asked for it
                        bar(x, y, 14, 14, look["grid"])
                        ends = [(x + 3, y + 3, x + 11, y + 11), (x + 3, y + 11, x + 11, y + 3)]
                        for end in ends:
                            draw.line([one * SCALE for one in end], look["muted"], SCALE)
            made = done * columns
            x = left + columns * cell + 14
            text(x, top + 24, words["useful"].format(done * used, made), "ink", 13, True)
            text(x0, height - 38, words[f"{name}_1"], "ink")
            text(x0, height - 18, words[f"{name}_2"], "ink")
    else:
        text(LEFT, 26, words["state"], "ink", 17, True)
        text(LEFT, 48, f"{words['state_1']} {words['state_2']}".strip(), "muted")
        names = "llama.cpp", "single", "shared", "few", "limit"
        shown = min(len(names), step // 4 + 1)
        for place, (model, found) in enumerate(times.items()):
            x0, y0 = LEFT + place * 366, 82
            whole = max(ms for ms in found.values() if ms)
            text(x0, y0, model, "ink", 14, True)
            for i, name in enumerate(names[:shown]):
                ms, y = found[name], y0 + 24 + i * 43
                text(x0, y, words[name], "ink" if name != "limit" else "muted", 12)
                if ms is None:
                    text(x0, y + 19, words["unknown"], "ink", 13, True)
                    continue
                bar(x0, y + 6, ms / whole * 270, 16, blue if name == "limit" else orange)
                text(x0 + ms / whole * 270 + 8, y + 19, words["ms"].format(ms), "ink", 13, True)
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
        steps = step_times()
        times = [100] * sum(SCENES)
        for scene in range(len(SCENES)):
            times[sum(SCENES[: scene + 1]) - 1] = 3500
        save("kernels", theme, [kernel_frame(theme, i, steps) for i in range(sum(SCENES))], times)


if __name__ == "__main__":
    main()
