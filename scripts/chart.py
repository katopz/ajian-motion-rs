#!/usr/bin/env python3
"""Draw the README's benchmark figures from bench/results.json.

    .raw/ajian-venv/bin/python scripts/bench.py --json bench/results.json
    python3 scripts/chart.py

Writes bench/chart-{light,dark}.svg (every row) and bench/card-{light,dark}.png
(the summary). The PNGs need Chrome or Chromium; CHROME names another binary.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
MACHINE = "Apple M5 Ultra, otherwise idle"
FONT = "-apple-system, Segoe UI, Helvetica, Arial, sans-serif"
# The colours follow ARMS. Checked for colour-blind separation.
THEMES = {
    "light": dict(paper="#ffffff", ink="#191919", quiet="#666666", bars=("#3776AB", "#d14400", "#00b894")),
    "dark": dict(paper="#0d1117", ink="#f0f6fc", quiet="#a3afbd", bars=("#338ced", "#e76624", "#00a888")),
}
ARMS = ("Ajian Motion, Python", "ajian-motion-rs, same output", "ajian-motion-rs, typed API")


def times(ratio):
    return f"{ratio:.0f}×" if ratio >= 9.5 else f"{ratio:.1f}×"


def span(rows, arm):
    ratios = [row[1] / row[arm] for row in rows if row[arm]]
    return f"{times(min(ratios))[:-1]}–{times(max(ratios))}"


class Drawing:
    def __init__(self, width, height, theme, label):
        self.theme = theme
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="{FONT}" role="img" aria-label="{escape(label)}">',
            f'<rect width="{width}" height="{height}" fill="{theme["paper"]}"/>']

    def text(self, x, y, words, size=13, weight=400, ink="ink", anchor="start"):
        self.parts.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" '
                          f'text-anchor="{anchor}" fill="{self.theme.get(ink, ink)}">{escape(words)}</text>')

    def bar(self, x, y, width, height, arm):
        # Square at the baseline, rounded at the value.
        r = min(4, width / 2, height / 2)
        self.parts.append(
            f'<path d="M{x:g} {y:g}h{width - r:.2f}a{r:.2f} {r:.2f} 0 0 1 {r:.2f} {r:.2f}v{height - 2 * r:.2f}'
            f'a{r:.2f} {r:.2f} 0 0 1 {-r:.2f} {r:.2f}h{r - width:.2f}z" fill="{self.theme["bars"][arm]}"/>')

    def value(self, x, y, ms, ratio, size):
        """`11.19 ms  3.9×`, the ratio in bold, laid out by the renderer."""
        bold = f'<tspan dx="{size * .6:.0f}" font-weight="700">{times(ratio)}</tspan>' if ratio else ""
        shown = f"{ms:.1f}" if ms >= 10 else f"{ms:.2f}"
        self.parts.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{self.theme["ink"]}">'
                          f'{shown} ms{bold}</text>')

    def done(self):
        return "\n".join([*self.parts, "</svg>"]) + "\n"


def chart(theme, rows, rounds):
    clips = [r for r in rows if not r[0].startswith("command") and "loop" not in r[0]]
    loops = [r for r in rows if "loop" in r[0]]
    commands = [r for r in rows if r[0].startswith("command")]
    groups = [
        ("Make a clip", "in a running process", clips),
        ("Make a loop", "one seamless stride; the original has no loops, so its bar is its shortest clip, 1.5 s", loops),
        ("Run the program", "start it, write or check one file, exit", commands),
    ]
    left, width, thick, step, rest = 194, 530, 12, 14, 12
    height = 118 + sum(46 + sum(step * sum(v is not None for v in r[1:]) + rest for r in g[2]) for g in groups) + 26
    d = Drawing(940, height, theme, "Ajian Motion in Python against the Rust port, median milliseconds per task")
    d.text(20, 30, "Ajian Motion   /   Python and Rust", 18, 600)
    d.text(20, 54, f"{MACHINE} · median of {rounds} interleaved rounds, {max(5, rounds // 3)} for the program runs",
           ink="quiet")
    x = 20
    for arm, name in enumerate(ARMS):
        d.bar(x, 73, 14, 12, arm)
        d.text(x + 21, 84, name)
        x += 45 + 6.6 * len(name)
    y = 118
    for title, note, members in groups:
        d.text(20, y, title, 14, 600)
        d.text(left, y, note, 12, ink="quiet")
        y += 16
        longest = max(r[1] for r in members)
        for name, *values in members:
            shown = [(arm, v) for arm, v in enumerate(values) if v is not None]
            middle = y + (step * len(shown) - 2) / 2
            d.text(20, middle + 4.5, name.removeprefix("command: ").split(" (")[0])
            for arm, ms in shown:
                long = max(2, width * ms / longest)
                d.bar(left, y, long, thick, arm)
                d.value(left + long + 8, y + 10.5, ms, values[0] / ms if arm else None, 12)
                y += step
            y += rest
        y += 30
    d.text(20, height - 16, "Shorter is faster · each group has its own scale · × is Python time ÷ Rust time · "
           "raw medians in bench/results.json", 12, ink="quiet")
    return d.done()


def card(theme, rows, rounds):
    named = {r[0]: r for r in rows}
    commands = [r for r in rows if r[0].startswith("command")]
    clips = [r for r in rows if r[2] and r not in commands]
    d = Drawing(1600, 900, theme, "ajian-motion-rs benchmark summary")
    d.text(80, 130, "Procedural human motion, ported to Rust", 62, 700)
    d.text(80, 192, f"{span(clips, 2)} faster clips · {span(commands, 2)} faster commands", 30, 700,
           ink=theme["bars"][1])
    d.text(80, 241, "ajian-motion-rs · Ajian Motion 6.4.0 ported · no Python, NumPy, SciPy or Node", 24, ink="quiet")
    y = 325
    for row, title, note in (("run, 4 s", "Four seconds of running", "in a running process"),
                             ("command: --example walk", "ajian-motion --example walk", "start, write the file, exit")):
        d.parts.append(f'<text x="80" y="{y}" font-size="27" font-weight="700" fill="{theme["ink"]}">{title}'
                       f'<tspan dx="14" font-size="20" font-weight="400" fill="{theme["quiet"]}">{note}</tspan></text>')
        y += 28
        values = named[row][1:]
        for arm, ms in enumerate(values):
            if ms is None:
                continue
            long = 740 * ms / values[0]
            d.text(494, y + 26, ARMS[arm], 23, anchor="end")
            d.bar(510, y, long, 36, arm)
            d.value(510 + long + 14, y + 26, ms, values[0] / ms if arm else None, 23)
            y += 48
        y += 58
    d.text(80, 765, "Checked against the original on 11,000 random inputs", 24, 700)
    d.text(80, 799, "same bytes, apart from the rounding cases the README names", 21, ink="quiet")
    d.text(80, 850, f"{MACHINE} · medians of {rounds} interleaved rounds, {max(5, rounds // 3)} for commands · "
           "github.com/katopz/ajian-motion-rs", 21, ink="quiet")
    return d.done()


def chrome():
    names = [os.environ.get("CHROME"), "google-chrome", "chromium", "chrome",
             "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    return next((found for n in names if n and (found := shutil.which(n))), None)


def main():
    data = json.loads((BENCH / "results.json").read_text(encoding="utf-8"))
    browser = chrome()
    for name, theme in THEMES.items():
        (BENCH / f"chart-{name}.svg").write_text(chart(theme, data["rows"], data["rounds"]), encoding="utf-8")
        if not browser:
            continue
        with tempfile.TemporaryDirectory(prefix="ajian_card_") as tmp:
            page = Path(tmp) / "card.html"
            page.write_text("<!doctype html><meta charset=utf-8><style>body{margin:0;background:%s}svg{display:block}</style>"
                            % theme["paper"]
                            + card(theme, data["rows"], data["rounds"]), encoding="utf-8")
            subprocess.run([browser, "--headless", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={tmp}/p",
                            "--window-size=1600,900", f"--screenshot={BENCH / f'card-{name}.png'}", page.as_uri()],
                           check=True, capture_output=True, timeout=60)
    if not browser:
        sys.exit("no Chrome found: the SVG charts are new, the PNG cards are not (set CHROME)")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
