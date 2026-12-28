"""Draw what the patches change and what each change brings, as an animated SVG.

usage: python assets/how.py             light and dark, for GitHub
       python assets/how.py SITE        the versions for the website in the folder SITE
"""

import base64
import json
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "LFM2.5-8B-A1B"
# "ours" is the only one from another run, in which b13728 took 9.24 instead of 9.26 ms
VERSIONS = {
    "llama.cpp": ("stages", "b13728"),
    "faster kernels, awake CPU": ("chain", "ours"),
    "and merged operations (1)": ("stages", "stages"),
    "and eight in a row (2)": ("stages", "chains, table, stages"),
}
PEAK = 193e9  # bytes per second of a large matrix product, see docs/report.md
WAITS = (387, 149)  # per token, see docs/report.md
SYSTEM = '-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans",Helvetica,Arial,sans-serif'
LOOP = 13.5  # seconds; the picture is complete from 9.4 on
START = 12.5  # shows the complete picture for a moment, then builds it up
ROW = 98  # from one version to the other in a panel
GROUPS, SMALL = 4, 4  # in the picture: large products, and small operations after each
TOKENS = 8


@dataclass(frozen=True)
class Theme:
    ink: str
    dim: str
    panel: str
    edge: str
    memory: str
    matrix: str  # the output matrix, a part of what memory delivers
    rest: str
    on_memory: str
    on_rest: str = "#ffffff"
    font: str = SYSTEM
    face: str = ""
    color: str = "blue"  # the name of `rest`
    shade: str = "dark"  # and of `matrix`
    small: str = ""  # small operations, where `rest` is too close to `memory`


THEMES = {
    "light": Theme(
        "#1f2328", "#59636e", "#f6f8fa", "#d1d9e0", "#9aa4af", "#57606a", "#0969da", "#1f2328"
    ),
    "dark": Theme(
        "#f0f6fc",
        "#9198a1",
        "#151b23",
        "#3d444d",
        "#59636e",
        "#c0c8d1",
        "#1f6feb",
        "#f0f6fc",
        shade="light",
        small="#58a6ff",
    ),
}


def measured() -> list[tuple[float, float]]:
    """ms per token of each version, and how many of them memory needs at least."""
    found = []
    for run_of, version in VERSIONS.values():
        saved = json.loads((ROOT / "results" / f"{run_of}.json").read_text())[MODEL]
        rows = [r for r in saved["answers"]["rows"] if r["valid"] and r["version"] == version]
        read = statistics.fmean(
            statistics.median(run["counted_bytes"] / run["sweeps"] for run in runs)
            for name, runs in saved["reads"]["runs"].items()
            if name.startswith(f"{version} answer ")
        )
        ms = statistics.median(row["ms"] / row["made"] for row in rows)
        found.append((ms, read / PEAK * 1e3))
    return found


@dataclass
class Drawing:
    theme: Theme
    width: int
    still: bool = False
    parts: list[str] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)

    def moved(self, frames: Sequence[tuple[float, str]], origin: str = "", low: float = 0) -> str:
        """The class of something that changes: (second, properties), the last ones stay."""
        name = f"k{len(self.rules)}"
        frames = [(at, how if "opacity" in how else f"{how};opacity:1") for at, how in frames]
        shown = [f"0%{{{frames[0][1]}}}"]
        shown += [f"{at / LOOP * 100:.4g}%{{{how}}}" for at, how in frames]
        shown += [f"{(LOOP - 0.5) / LOOP * 100:.4g}%{{{frames[-1][1]}}}"]
        shown += [f"100%{{{frames[-1][1].replace('opacity:1', f'opacity:{low:g}')}}}"]
        self.rules.append(
            f"@keyframes {name}{{{''.join(shown)}}}.{name}{{animation-name:{name}{origin}}}"
        )
        return f"a {name}"

    def appears(self, at: float, fade: float = 0.3, low: float = 0) -> str:
        return self.moved([(at, f"opacity:{low:g}"), (at + fade, "opacity:1")], low=low)

    def text(self, x, y, content: str, kind: str = "", anchor: str = "start") -> None:
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" class="{kind}" text-anchor="{anchor}">{content}</text>'
        )

    def box(self, x, y, w, h, kind: str, corner: float = 0) -> None:
        self.parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'rx="{corner}" class="{kind}"/>'
        )

    def lines(self, x, y, content: Sequence[str], kind: str = "") -> None:
        for k, line in enumerate(content):
            self.text(x, y + 19 * k, line, kind)

    def finish(self, height: float) -> str:
        t = self.theme
        style = (
            f"{t.face}text{{font:14px {t.font};fill:{t.ink}}}text.b{{font-weight:600}}"
            f"text.dim{{fill:{t.dim}}}text.on-m{{fill:{t.on_memory}}}text.on-r{{fill:{t.on_rest}}}"
            f".panel{{fill:{t.panel};stroke:{t.edge};stroke-width:1.5}}.m{{fill:{t.memory}}}"
            f".x{{fill:{t.matrix}}}.r{{fill:{t.rest}}}.s{{fill:{t.small or t.rest}}}"
            f".t{{fill:{t.ink}}}.o{{fill:none;stroke:{t.dim};stroke-width:1.5}}"
        )
        if not self.still:
            # without an end: Safari shows an image that has ended as it is, even after a reload
            style += f".a{{animation:{LOOP:g}s -{START:g}s infinite both}}" + "".join(self.rules)
            if not t.face:  # the homepage has a switch of its own
                style += "@media(prefers-reduced-motion:reduce){.a{animation:none}}"
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {height:.0f}" '
            f'width="{self.width}" height="{height:.0f}"><style>{style}</style>'
            + "".join(self.parts)
            + "</svg>\n"
        )


def waits(d: Drawing, x: float, y: float, full: float, times: list[tuple[float, float]]) -> None:
    """One token as a row of steps, as long as it takes; small operations move into large ones."""
    _, (before, memory), (after, _), _ = times  # what the panel is about, and nothing else
    scale = full / before
    large = memory * scale / GROUPS
    thin, tall = 3.0, 34
    gap = ((before - memory) * scale / GROUPS - SMALL * thin) / (SMALL + 1)
    # one small operation stays by itself, between two waits as long as before
    joined = after * scale / GROUPS - thin - 2 * gap
    d.text(x, y, "llama.cpp", "dim")
    d.text(x + full, y, f"{WAITS[0]} waits per token", "", "end")
    low = y + ROW
    d.text(x, low, "with my patches", "dim")
    d.text(x + full, low, f"{WAITS[1]} waits per token", f"b {d.appears(3.0)}", "end")
    for group in range(GROUPS):
        old = x + group * before * scale / GROUPS
        new = x + group * after * scale / GROUPS
        places = [(old, new, joined, large / joined, "m", tall)]
        # one goes to the front of its product, two to the end, the last one waits for its turn
        inside = (new, new + joined - 2 * thin - 1, new + joined - thin, new + joined + gap)
        for k in range(SMALL):
            high = tall if k == SMALL - 1 else 16
            places.append((old + large + gap + k * (thin + gap), inside[k], thin, 1.0, "s", high))
        for start, end, wide, narrower, kind, high in places:
            d.box(start, y + 10, wide * narrower, tall, kind)
            size = f"scale({narrower:.4f},{tall / high:.3f})"
            here = f"transform:translate({start - end:.2f}px,0) {size}"
            how = d.moved(
                [
                    (0.6, f"{here};opacity:0"),
                    (1.0, here),
                    (1.5, f"{here};animation-timing-function:ease-in-out"),
                    (2.8, "transform:none"),
                ],
                f";transform-origin:{end:.2f}px {low + 10 + tall}px",
            )
            d.box(end, low + 10 + tall - high, wide, high, f"{kind} {how}")


def reads(d: Drawing, x: float, y: float, full: float, times: list[tuple[float, float]]) -> None:
    """Eight tokens; the height of a column is what a token reads."""
    pitch = full / (TOKENS + 1)
    wide, tall, side = pitch - 7, 48.0, 10
    before, after = (memory * PEAK / 1e12 for _, memory in (times[0], times[-1]))  # GB
    matrix, table = (tall * mb / 1e3 / before for mb in (215, 26))  # 26: with the rows it proposes
    low = y + ROW
    d.text(x, y, "llama.cpp", "dim")
    d.text(x + full, y, f"{before:.2f} GB per token", "", "end")
    d.text(x, low, "with my patches", "dim")
    d.text(x + full, low, f"{after:.2f} GB per token", f"b {d.appears(8.0)}", "end")
    d.text(x + full, y + 70, "tokens", "dim", "end")
    d.text(x + full, low + 70, "tokens", f"dim {d.appears(4.6)}", "end")
    for k in range(TOKENS):
        left, middle = x + k * pitch, x + k * pitch + (wide - side) / 2
        at = 4.6 + 0.3 * k
        for top, part, seen, there in (
            (y + 8, matrix, "", ""),
            (low + 8, table, f" {d.appears(at, 0.15)}", f" {d.appears(at + 0.12, 0.15)}"),
        ):
            d.box(left, top + matrix + 1, wide, tall - matrix - 1, f"m{seen}")
            d.box(left, top + matrix - part, wide, part, f"x{seen}")
            if there:
                d.box(middle, top + 53, side, side, f"o{there}")
        d.box(middle, y + 61, side, side, "t")
        d.box(middle, low + 61, side, side, f"t {d.appears(7.9)}")
    grown = [
        (7.1, "transform:scaleX(0);animation-timing-function:ease-in-out"),
        (7.8, "transform:none"),
    ]
    left = x + TOKENS * pitch
    d.box(left, low + 8, wide, matrix, f"x {d.moved(grown, f';transform-origin:{left:.2f}px 0')}")


def bars(d: Drawing, y: float, times: list[tuple[float, float]], narrow: bool) -> float:
    left = 0 if narrow else 190
    scale = (d.width - left - (8 if narrow else 262)) / times[0][0]
    d.text(0, y, "Time per token", "b")
    d.text(
        d.width - 1 if narrow else left, y, f"{MODEL}, M2 Pro", "dim", "end" if narrow else "start"
    )
    y += 22 if narrow else 16
    last = len(times) - 1
    for k, (name, (ms, memory)) in enumerate(zip(VERSIONS, times, strict=True)):
        start = {2: 3.2, last: 8.2}.get(k)  # pale until their turn
        late = f" {d.appears(start, 0.8, 0.3)}" if start else ""
        strong = "b" if k in (0, last) else ""
        told, gain = (
            f"{ms:.1f} ms, {1000 / ms:.0f} tokens/s",
            f"{times[0][0] / ms:.1f} times as fast",
        )
        end = left + ms * scale
        if narrow:
            d.text(0, y + 13, name, "dim")
            d.text(d.width - 1, y + 13, told, strong + late, "end")
            y += 21
        else:
            d.text(0, y + 18, name, "dim")
            d.text(end + 12, y + 18, told + f", {gain}" * (k == last), strong + late)
        if narrow and k == last:
            d.text(end + 12, y + 18, gain, strong + late)
        middle = left + memory * scale
        d.box(left, y, memory * scale - 1, 26, f"m{late}")
        d.box(middle + 1, y, (ms - memory) * scale - 1, 26, f"r{late}")
        needs = {0: f"memory needs about {memory:.1f} ms", last: f"{memory:.1f} ms"}.get(
            k, "as before"
        )
        d.text(left + 9, y + 18, needs, f"on-m{late}")
        if k == 0:
            d.text(middle + 10, y + 18, "everything else", "on-r")
        y += 26 + (12 if narrow else 10)
    return y - (12 if narrow else 10)


def how(theme: Theme, narrow: bool, still: bool = False) -> str:
    times = measured()
    d = Drawing(theme, 358 if narrow else 830, still)
    panel, inner = (356, 326) if narrow else (398, 366)
    first = (
        "Merged operations",
        (
            f"Each gap is a wait. Small operations ({theme.color}) move",
            "into the large products (gray): fewer gaps remain.",
        ),
    )
    second = (
        "Eight tokens in a row",
        (
            f"A small table replaces the output matrix ({theme.shade}).",
            "After eight tokens, the real one checks them all.",
        ),
    )
    tall = 288
    for k, (title, told) in enumerate((first, second)):
        x, y = (1, 1 + k * (tall + 14)) if narrow else (1 + k * 430, 1)
        d.box(x, y, panel, tall, "panel", 8)
        d.text(x + 15, y + 27, f"{k + 1}", "b")
        d.text(x + 33, y + 27, title, "b")
        if k == 0:
            waits(d, x + 15, y + 60, inner, times)
        else:
            reads(d, x + 15, y + 60, inner, times)
        d.lines(x + 15, y + tall - 34, told)
    end = 2 * tall + 14 if narrow else tall
    return d.finish(bars(d, end + 36, times, narrow) + 2)


def main() -> None:
    if len(sys.argv) > 1:
        site = Path(sys.argv[1])
        font = base64.b64encode((site / "assets/fonts/host-grotesk-latin.woff2").read_bytes())
        face = (
            '@font-face{font-family:"Host Grotesk";font-weight:300 800;'
            f"src:url(data:font/woff2;base64,{font.decode()})}}"
        )
        theme = Theme(
            "#14191a",
            "#5a6466",
            "#f6f9f9",
            "#d5dfe0",
            "#a3b1b3",
            "#4d5a5c",
            "#287c83",
            "#14191a",
            font='"Host Grotesk",Helvetica,Arial,sans-serif',
            face=face,
            color="teal",
        )
        for narrow, still in ((False, False), (False, True), (True, False), (True, True)):
            name = "how" + "-tall" * narrow + "-still" * still
            (site / "assets" / f"{name}.svg").write_text(how(theme, narrow, still))
        return
    for name, theme in THEMES.items():
        for narrow in (False, True):
            out = ROOT / "assets" / f"how-{name}{'-narrow' * narrow}.svg"
            out.write_text(how(theme, narrow))


if __name__ == "__main__":
    main()
