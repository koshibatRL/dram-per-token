"""Draw one continuous camera ride through the DRAM of the MacBook. Needs Pillow, ffmpeg and macOS.

Everything lies in one drawing, and only the camera moves. An illustration: which bank is where,
and which row is read, is made up. The numbers in the captions are measured or from the standard.

usage: uv run --with pillow python assets/memory.py film OUT.mp4 | stills OUT.png SECOND...
"""

import math
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT, FPS, SCALE = 1920, 1080, 30, 2
STAGE = (0, 316, WIDTH, 1030)  # what the camera fills; players put their controls below
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
FAR_HALF = False  # whether four pages elsewhere share the row; not settled, see docs/specs
INK, SOFT, LINE, PALE, WHITE = "#14191a", "#5a6466", "#c3cccc", "#edf2f2", "#ffffff"
MARK, WARM, OTHER, FAR, GROUND = "#287c83", "#d9622b", "#74bcc0", "#c9dfe0", "#cbd8d9"

# the world: x, y, width, height
LAPTOP = (225, 62, 1150, 812)
PACKAGE = (540, 190, 520, 260)
DIE = (556, 206, 216, 228)
DRAM = (828, 206, 216, 228)
CHANNELS = BANKS = 16
PITCH_X, PITCH_Y = 13, 13.75
BANK = (11.4, 11.4)
ROWS, ROW_PITCH, ROW_TALL = 24, 0.36, 0.27  # rows drawn in a bank, of 32,768
CHOSEN = (6, 5)  # channel and bank that the camera visits
FIRST, SECOND = 7, 16  # rows that are read there
CARD = (1106, 230, 172)  # the page, drawn beside the memory

Box = tuple[float, float, float, float]


def bank_box(channel: int, bank: int) -> Box:
    return DRAM[0] + 5 + bank * PITCH_X, DRAM[1] + 4.7 + channel * PITCH_Y, *BANK


def row_box(row: int) -> Box:
    x, y, w, _ = bank_box(*CHOSEN)
    return x + 0.5, y + 0.45 + row * ROW_PITCH, w - 1, ROW_TALL


def open_box() -> Box:
    x, y, w, h = bank_box(*CHOSEN)
    return x + 0.5, y + h - 1.55, w - 1, 1.1


def around(box: Box, room: float) -> Box:
    x, y, w, h = box
    return x - w * room, y - h * room, w * (1 + 2 * room), h * (1 + 2 * room)


bx, by, bw, bh = bank_box(*CHOSEN)
VIEWS = {
    "laptop": (160, 40, 1960, 856),
    "package": around(PACKAGE, 0.03),
    "memory": around(DRAM, 0.05),
    "bank": (bx - 1.5, by - 0.5, bw * 2.05, bh + 1),
    "spread": (528, 176, 764, 288),
    "row": (bx - 0.2, open_box()[1] - 2.6, bw + 0.4, 5.6),
}
# (from second, to second, view): the camera rests between these moves
MOVES = [
    (0, 0, "laptop"),
    (11.6, 14.6, "package"),
    (20.2, 22.2, "memory"),
    (29.4, 33.2, "bank"),
    (47.0, 49.2, "row"),
    (64.0, 68.0, "spread"),
    (75.0, 77.0, "package"),
    (84.6, 87.6, "laptop"),
]
END = 110.0
# (second, for so long): the story stands still there, to leave time to read
HOLDS = [(4.0, 1.5), (37.4, 2.0), (54.4, 2.0)]
CAPTIONS = [
    (
        0.3,
        6.3,
        "In this MacBook Pro (M2 Pro), the CPU and the",
        "GPU share one memory: 16 GB of DRAM.",
    ),
    (
        6.6,
        12.8,
        "A language model reads weights from there,",
        "again for every word that it writes.",
    ),
    (13.8, 20.8, "16 channels carry data at the same time.", "Measured: about 193 GB per second."),
    (
        21.2,
        30.4,
        "Behind each channel are 16 banks that work on",
        "their own: 256 in all, with 64 MB each.",
    ),
    (
        31.2,
        38.8,
        "A bank has 32,768 rows of 2 KB. To read from",
        "a row, the bank has to open it first.",
    ),
    (
        39.2,
        47.8,
        "It keeps one row open. If two reads need two",
        "of its rows, one waits 58 ns (billionths) longer.",
    ),
    (
        48.4,
        55.8,
        "macOS hands out memory in pages of 16 KB. This",
        "row holds 256 bytes of one: 1/64 of the page.",
    ),
    (
        56.2,
        64.4,
        "Three pages beside it have a part in this row,",
        "and so do four pages from elsewhere.",
    ),
    (
        65.4,
        75.2,
        "The page's other 63 parts are in 63 other",
        "banks. That way, many can deliver it together.",
    ),
    (
        75.8,
        85.0,
        "While one bank changes its row, others deliver:",
        "reads shuffled over 4,096 pages keep 95% of the speed.",
    ),
    (
        86.0,
        94.6,
        "LFM2.5-8B-A1B, in 4 bits, reads 1.07 of its 5.2 GB",
        "per token (about a word): 5.5 ms for DRAM alone.",
    ),
    (
        95.0,
        101.4,
        "The program llama.cpp takes 9.5 ms per token,",
        "so DRAM explains only part of the time.",
    ),
    (
        101.8,
        119.0,
        "For the DRAM part, read fewer bytes. A cleverer",
        "order would save a few percent at most.",
    ),
]
if not FAR_HALF:
    CAPTIONS[7] = (
        56.2,
        64.4,
        "Three pages beside it have a part in this row.",
        "My tests could not settle what fills the other half.",
    )
CRUMBS = ["MacBook", "DRAM 16 GB", "bank 64 MB", "row 2 KB", "256 bytes"]
LEVELS = [(0, 0), (13.2, 1), (31.4, 2), (48.2, 3), (50.4, 4), (66, 1), (86, 0)]
SAID = [
    ("Tokyo", 0, 0),
    ("is", 0, 250),
    ("the", 0, 340),
    ("capital", 1, 0),
    ("of", 1, 260),
    ("Japan.", 2, 0),
]


def ease(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * t * (t * (6 * t - 15) + 10)


def ramp(now: float, start: float, end: float, fade: float = 0.5) -> float:
    """0 before `start`, 1 in between, 0 after `end`."""
    return ease((now - start) / fade) * ease((end - now) / fade)


def story(second: float) -> float:
    """The second of the story that is shown at a second of the film."""
    for start, length in HOLDS:
        if second > start:
            second = max(start, second - length)
    return second


def fitted(view: str) -> tuple[float, float, float]:
    """The centre of a view, and the pixels per unit at which it fills the stage."""
    x, y, w, h = VIEWS[view]
    return x + w / 2, y + h / 2, min((STAGE[2] - STAGE[0]) / w, (STAGE[3] - STAGE[1]) / h)


def camera(now: float) -> tuple[float, float, float]:
    x, y, zoom = fitted(MOVES[0][2])
    for start, end, view in MOVES[1:]:
        if now < start:
            break
        to_x, to_y, to_zoom = fitted(view)
        part = ease((now - start) / (end - start))
        # Even steps in the logarithm of the zoom, and one point that stays where it is.
        between = math.exp(math.log(zoom) + part * (math.log(to_zoom) - math.log(zoom)))
        moved = (1 / zoom - 1 / between) / (1 / zoom - 1 / to_zoom)
        x, y, zoom = x + (to_x - x) * moved, y + (to_y - y) * moved, between
    return x, y, zoom


def mixed(color: str, ground: str, alpha: float) -> tuple[int, int, int]:
    a, b = ([int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in (color, ground))
    r, g, b = (round(p * alpha + q * (1 - alpha)) for p, q in zip(a, b, strict=True))
    return r, g, b


def blend(color: str, ground: str, alpha: float) -> str:
    return "#" + bytes(mixed(color, ground, alpha)).hex()


@lru_cache(512)
def font(size: float, bold: bool) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size * SCALE, index=10 if bold else 0)


class Frame:
    def __init__(self, now: float) -> None:
        self.now = story(now)
        self.x, self.y, self.zoom = camera(self.now)
        self.image = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE), WHITE)
        self.draw = ImageDraw.Draw(self.image)

    def at(self, x: float, y: float) -> tuple[float, float]:
        """World to picture."""
        middle_x, middle_y = (STAGE[0] + STAGE[2]) / 2, (STAGE[1] + STAGE[3]) / 2
        return (x - self.x) * self.zoom + middle_x, (y - self.y) * self.zoom + middle_y

    def box(
        self, box: Box, fill: str | None, corner=0.0, alpha=1.0, ground=WHITE, edge="", line=3.0
    ) -> None:
        (x0, y0), (w, h) = self.at(box[0], box[1]), (box[2] * self.zoom, box[3] * self.zoom)
        if alpha <= 0.004 or x0 > WIDTH or y0 > HEIGHT or x0 + w < 0 or y0 + h < 0 or w < 0.3:
            return
        corners = [v * SCALE for v in (x0, y0, x0 + w, y0 + h)]
        self.draw.rounded_rectangle(
            corners,
            min(corner * self.zoom, w / 2, h / 2) * SCALE,
            mixed(fill, ground, alpha) if fill else None,
            mixed(edge, ground, alpha) if edge else None,
            round(line * SCALE),
        )

    def line(self, x0, y0, x1, y1, color: str, wide=3.0, alpha=1.0, ground=WHITE) -> None:
        if alpha > 0.004:
            points = [v * SCALE for p in (self.at(x0, y0), self.at(x1, y1)) for v in p]
            self.draw.line(points, mixed(color, ground, alpha), round(wide * SCALE))

    def words(self, x, y, text: str, size=44.0, color=INK, alpha=1.0, ground=WHITE, **how) -> None:
        """Text at a point of the picture."""
        if alpha > 0.004:
            self.draw.text(
                (x * SCALE, y * SCALE),
                text,
                mixed(color, ground, alpha),
                font(size, how.get("bold", False)),
                anchor=how.get("anchor", "ls"),
            )

    def label(self, x, y, text: str, size=44.0, color=INK, alpha=1.0, ground=WHITE, **how) -> None:
        """Text at a point of the world, always of the same size."""
        px, py = self.at(x, y)
        self.words(
            px + how.pop("dx", 0), py + how.pop("dy", 0), text, size, color, alpha, ground, **how
        )


def places() -> list[tuple[int, int]]:
    """Where the blocks of the page are; its block 27 is in the bank that the camera visits."""
    rng = random.Random(3)
    rows = [rng.sample(range(BANKS // 4), 4) for _ in range(CHANNELS)]
    order = rng.sample(range(CHANNELS), CHANNELS)
    swap = order.index(CHOSEN[0])
    order[swap], order[27 >> 2] = order[27 >> 2], CHOSEN[0]
    found = [(order[k >> 2], rows[k >> 2][k & 3] * 4 + (k >> 2) % 4) for k in range(64)]
    shift = (CHOSEN[1] - found[27][1]) % BANKS
    return [(c, (b + shift) % BANKS if c == CHOSEN[0] else b) for c, b in found]


PLACES = places()


def laptop(f: Frame) -> None:
    shown = 1 - ease((f.zoom - 1.2) / 1.4)  # the case fades as the camera comes closer
    f.box(LAPTOP, PALE, 40, shown, edge=LINE)
    if shown > 0:
        for row in range(6):
            for key in range(14):
                f.box((320 + key * 69, 124 + row * 66, 61, 58), WHITE, 9)
        f.box((580, 560, 440, 276), None, 16, shown, blend(PALE, WHITE, shown), edge=LINE)
    x = LAPTOP[0] + LAPTOP[2] + 66
    for k, (word, line, dx) in enumerate(SAID):
        alpha = ramp(f.now, 7.0 + k * 0.7, 12.4, 0.25)
        f.label(x, 300, word, 80, INK, alpha, dx=dx, dy=line * 104, bold=True)
    said = ease((END + 9 - f.now) / 0.5)
    numbers = [(88.4, "1.07 GB", "read per token"), (90.0, "÷ 193 GB/s", "")]
    numbers += [(91.4, "≈ 5.5 ms", "for DRAM alone"), (95.4, "9.5 ms", "llama.cpp")]
    for k, (start, words, below) in enumerate(numbers):
        alpha = said * ease((f.now - start) / 0.5)
        y = 150 + k * 196 - (56 if k > 1 else 0)
        f.label(x, y, words, 84, MARK if k == 2 else INK, alpha, bold=True)
        f.label(x, y, below, 60, SOFT, alpha, dy=70)


def package(f: Frame) -> None:
    f.box(PACKAGE, WHITE, 12, edge=LINE)
    f.box(DIE, GROUND, 6)
    x, y, w, h = DIE
    parts = [("CPU", (x + 8, y + 8, 62, h - 16)), ("GPU", (x + 78, y + 8, w - 86, h - 16))]
    names = max(ramp(f.now, 13.4, 22.0, 0.8), ramp(f.now, 66.4, 85.2, 0.8))
    for name, part in parts:
        f.box(part, WHITE, 4, 1, GROUND)
        middle = part[0] + part[2] / 2, part[1] + part[3] / 2
        f.label(*middle, name, 64, INK, names, anchor="mm", bold=True)
    f.box(DRAM, GROUND, 6)
    for channel in range(CHANNELS):
        middle = bank_box(channel, 0)[1] + BANK[1] / 2
        f.line(x + w, middle, DRAM[0], middle, LINE, 0.9 * f.zoom)
    near = max(ramp(f.now, 0.3, 12.4, 0.6), ramp(f.now, 87.0, END + 9, 0.6))
    for middle, one, two in ((x + w / 2, "CPU", "GPU"), (DRAM[0] + w / 2, "DRAM", "16 GB")):
        f.box((middle - 100, y + 34, 200, 160), WHITE, 8, near, GROUND)
        ground = blend(WHITE, GROUND, near)
        for text, dy in ((one, -31), (two, 33)):
            f.label(middle, y + 114, text, 58, INK, near, ground, dy=dy, anchor="mm", bold=True)
    for k in range(len(SAID)):  # for every word, a read of the weights
        part = (f.now - 6.6 - k * 0.7) / 0.6
        if 0 < part < 1:
            for line in range(5):
                at = DRAM[0] - 6 - (DRAM[0] - x - w - 4) * part
                f.box((at - 8, y + 34 + line * 38, 16, 9), MARK, 2, min(1, 5 * part, 5 - 5 * part))


def banks(f: Frame) -> None:
    alpha = ease((f.zoom - 1.6) / 0.8)
    if alpha <= 0:
        return
    now, place = f.now, {where: k for k, where in enumerate(PLACES)}
    calm = 1 - ease((f.zoom - 26) / 26)  # beside the bank that is visited, there is text
    for channel in range(CHANNELS):
        for bank in range(BANKS):
            box, visited = bank_box(channel, bank), (channel, bank) == CHOSEN
            f.box(box, WHITE, 0.8, alpha * (1 if visited else calm), GROUND)
            # First the banks of one channel, then all of them, then the one to visit.
            one = ramp(now, 22.6 + bank * 0.12, 26.4, 0.3) if channel == CHOSEN[0] else 0.0
            wave = ramp(now, 26.6 + (channel + bank) * 0.05, 28.8, 0.3)
            f.box(box, OTHER, 0.8, max(one, wave * 0.55) * alpha, WHITE)
            if visited:
                f.box(box, MARK, 0.8, chosen(now), WHITE)
                f.box(box, None, 0.8, ramp(now, 28.8, 34.0, 0.8), GROUND, edge=MARK, line=6)
            if f.zoom > 10 and not visited and calm:
                ground = blend(WHITE, GROUND, calm)
                rows(f, box, ease((f.zoom - 10) / 14), ground)
            k = place.get((channel, bank))
            if k is not None and now > 60:
                far = 1 - ease((f.zoom - 9) / 6)
                f.box(box, MARK, 0.8, lights(now, k) * ease((84.6 - now) / 0.8) * far)


def chosen(now: float) -> float:
    """The color of the bank that the camera visits, until its rows are seen."""
    return ramp(now, 28.8, 32.8, 0.8)


def lights(now: float, block: int) -> float:
    """How much of a part of the page has lit up; the one from the row comes first."""
    return 1.0 if block == 27 and now > 60 else ease((now - 69.0 - block * 0.045) / 0.35)


def rows(f: Frame, bank: Box, alpha: float, ground: str = WHITE) -> None:
    x, y, w, h = bank
    for row in range(ROWS):
        f.box((x + 0.5, y + 0.45 + row * ROW_PITCH, w - 1, ROW_TALL), GROUND, 0.05, alpha, ground)
    f.box((x + 0.5, y + h - 1.55, w - 1, 1.1), GROUND, 0.08, alpha, ground)


def inside(f: Frame) -> None:
    """The rows of the bank that the camera visits."""
    alpha = ease((f.zoom - 10) / 14)
    if alpha <= 0:
        return
    now = f.now
    rows(f, bank_box(*CHOSEN), alpha, blend(MARK, WHITE, chosen(now)))
    f.box(row_box(FIRST), OTHER, 0.05, ramp(now, 34.6, 41.0, 0.4), GROUND)
    f.box(row_box(SECOND), MARK, 0.05, alpha * ease((now - 40.2) / 0.4), GROUND)
    x, y, w, h = open_box()
    f.box((x, y, w, h), PALE, 0.08, alpha, edge=SOFT)
    side, calm = x + w + 0.9, ramp(now, 32.8, 47.4, 0.5)
    f.label(side, row_box(1)[1], "a row: 2 KB", 60, SOFT, calm, GROUND, anchor="lm")
    opened = max(ramp(now, 35.8, 41.4, 0.5), ramp(now, 44.4, 47.4, 0.5))
    f.label(side, y + h / 2, "the open row", 60, INK, opened, GROUND, anchor="lm", bold=True)
    # A row is copied down to where it can be read.
    for row, start, color in ((FIRST, 35.2, OTHER), (SECOND, 43.8, MARK)):
        part = ease((now - start) / 1.0)
        gone = ease((now - 41.0) / 0.5) if row == FIRST else 0.0
        if part and gone < 1:
            top = row_box(row)
            box = tuple(a + (b - a) * part for a, b in zip(top, (x, y, w, h), strict=True))
            f.box(box, color, 0.05 + 0.03 * part, alpha * (1 - gone), PALE)
    wait = ramp(now, 41.2, 47.2, 0.4)
    middle = row_box(12)[1]
    f.label(side, middle, "the second read waits", 60, INK, wait, GROUND, dy=-74, anchor="lm")
    f.label(side, middle, "58 ns longer", 90, WARM, wait, GROUND, anchor="lm", bold=True)
    done = 560 / f.zoom * ease((now - 41.4) / 3.2)
    f.box((side, middle + 1.05, done, 0.14), WARM, 0.06, wait, GROUND)
    pieces(f, x, y, w, h)


def pieces(f: Frame, x: float, y: float, w: float, h: float) -> None:
    """The open row, cut into the parts of eight pages."""
    now = f.now
    cut = ease((now - 49.4) / 0.9)
    if cut <= 0:
        return
    f.box((x, y, w, h), PALE, 0.08, edge=SOFT)
    wide, leave = w / 8, ease((now - 63.4) / 0.6)
    three, four = ease((now - 57.2) / 0.8), ease((now - 60.0) / 0.8) * FAR_HALF
    for k in range(8):
        came = 1.0 if k == 0 else three if k < 4 else four
        color = MARK if k == 0 else OTHER if k < 4 else FAR
        strong = max(1 - cut, came * (1 - 0.75 * leave * (k > 0)))
        block = (x + k * wide + 0.05 * cut, y + 0.08, wide - 0.1 * cut, h - 0.16)
        f.box(block, MARK if cut < 1 else color, 0.06, strong, PALE)
        ink = WHITE if k == 0 else INK
        seen = cut * came * (1 - leave)
        f.label(x + (k + 0.5) * wide, y + h / 2, "256 B", 52, ink, seen, color, anchor="mm")
    text = cut * (1 - leave)
    alone = 1 - ease((now - 56.4) / 0.5)
    f.label(x, y, "1/64 of a page", 62, MARK, text * alone, dy=-40, bold=True)
    f.label(x + 2 * wide, y, "4 neighboring pages", 58, INK, text * three, dy=-40, anchor="ms")
    f.label(x + 6 * wide, y, "4 pages from elsewhere", 58, INK, text * four, dy=-40, anchor="ms")


def page(f: Frame) -> None:
    """The page that the part belongs to, and how its parts lie in the banks."""
    alpha = ramp(f.now, 66.0, 76.6, 0.8)
    if alpha <= 0:
        return
    (x, y, side), step = CARD, CARD[2] / 8
    f.box((x - 2, y - 2, side + 4, side + 4), PALE, 3, alpha, edge=LINE)
    for k in range(64):
        box = (x + k % 8 * step + 1, y + k // 8 * step + 1, step - 2, step - 2)
        f.box(box, MARK, 1.5, alpha * (0.15 + 0.85 * lights(f.now, k)), PALE)
    for k in range(64):
        fly = (f.now - 69.0 - k * 0.045) / 1.0
        if 0 < fly < 1 and k != 27:
            x0, y0 = x + k % 8 * step + 1, y + k // 8 * step + 1
            to, part = bank_box(*PLACES[k]), ease(fly)
            size = (step - 2) * (1 - part) + BANK[0] * part
            at = x0 + (to[0] - x0) * part, y0 + (to[1] - y0) * part
            f.box((*at, size, size), MARK, 1.2)
    name = ramp(f.now, 67.6, 76.6, 0.6)
    f.label(x + side / 2, y + side, "a page: 16 KB", 62, INK, name, dy=76, anchor="ms", bold=True)


def name_of_memory(f: Frame) -> None:
    alpha = ramp(f.now, 13.4, 21.6, 0.8)
    middle = DRAM[0] + DRAM[2] / 2, DRAM[1] + DRAM[3] / 2
    f.box((middle[0] - 44, middle[1] - 20, 88, 40), WHITE, 6, alpha, GROUND)
    f.label(*middle, "DRAM", 64, INK, alpha, blend(WHITE, GROUND, alpha), anchor="mm", bold=True)


def traffic(f: Frame) -> None:
    """Data on its way to the GPU."""
    late = ramp(f.now, 76.8, 85.2, 0.6)
    strength = max(ramp(f.now, 14.6, 20.8, 0.6), late)
    if strength <= 0:
        return
    start, end = DRAM[0] + 2, DIE[0] + 172
    for channel in range(CHANNELS):
        y = bank_box(channel, 0)[1] + BANK[1] / 2
        for k in range(6):
            part = (f.now * 0.5 + k / 6 + channel * 0.37) % 1
            seen = strength * min(1, part * 8, (1 - part) * 5)
            f.box((start + (end - start) * part, y - 2.4, 7, 4.8), MARK, 1, seen)
    change = late * ramp(f.now, 78.0, 84.0, 0.4)
    bank = bank_box(*CHOSEN)
    f.box(bank, WARM, 0.8, change)
    right, middle = PACKAGE[0] + PACKAGE[2] + 4, bank[1] + BANK[1] / 2
    f.line(bank[0] + BANK[0], middle, right, middle, WARM, 3, change)
    f.label(right, middle, "changes", 58, WARM, change, dx=8, dy=-6, bold=True)
    f.label(right, middle, "its row", 58, WARM, change, dx=8, dy=56, bold=True)


def frame_words(f: Frame) -> None:
    """The way down at the top, and the captions."""
    f.draw.rectangle((0, 0, WIDTH * SCALE, 304 * SCALE), WHITE)
    level = [v for t, v in LEVELS if f.now >= t][-1]
    x = 70.0
    for k, name in enumerate(CRUMBS[: level + 1]):
        f.words(x, 72, name, 52, INK if k == level else SOFT, bold=k == level)
        x += font(52, k == level).getlength(name) / SCALE + 22
        if k < level:
            f.words(x, 72, "›", 52, SOFT)
            x += 38
    note = "Schematic: positions and order are made up."
    f.words(WIDTH - 40, HEIGHT - 14, note, 38, SOFT, anchor="rs")
    for start, end, *lines in CAPTIONS:
        alpha = ramp(f.now, start, end, 0.35)
        for k, line in enumerate(lines):
            assert font(70, False).getlength(line) / SCALE < WIDTH - 140, line
            f.words(70, 176 + k * 86, line, 70, INK, alpha)


def picture(now: float) -> Image.Image:
    f = Frame(now)
    for part in (laptop, package, banks, inside, name_of_memory, traffic, page, frame_words):
        part(f)
    return f.image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def raw(number: int) -> bytes:
    return picture(number / FPS).tobytes()


def film(out: str) -> None:
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    command += ["-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264"]
    command += ["-preset", "slow", "-crf", "27", "-pix_fmt", "yuv420p", "-g", "15"]
    command += ["-movflags", "+faststart", out]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg, ProcessPoolExecutor(6) as pool:
        assert ffmpeg.stdin
        for data in pool.map(
            raw, range(round((END + sum(length for _, length in HOLDS)) * FPS)), chunksize=8
        ):
            ffmpeg.stdin.write(data)
        ffmpeg.stdin.close()


def stills(out: str, times: list[float]) -> None:
    across = 3
    w, h = 640, 360
    sheet = Image.new("RGB", (across * (w + 8), -(-len(times) // across) * (h + 8)), "#888888")
    for k, now in enumerate(times):
        small = picture(now).resize((w, h), Image.Resampling.LANCZOS)
        sheet.paste(small, (k % across * (w + 8), k // across * (h + 8)))
    sheet.save(out)


if __name__ == "__main__":
    if sys.argv[1] == "film":
        film(sys.argv[2])
    else:
        stills(sys.argv[2], [float(t) for t in sys.argv[3:]])
