"""Draw the figure of the story in progress: the moves of the agent, minute by minute, around two arrivals.

A is the arrival of the helper that the agent chose, and B that of the event sampled at random. The output is
plain SVG, with no plotting library.

Usage: present_figure.py present_numbers.json story.svg      the numbers are written by present_report.py
"""

import json, sys
from four_figures import ACCENT, GRID, INK, SECOND, text

OTHER, NONE = "#c2570c", "#8a8a8a"  # colours of the story with B and of no story
MINUTES = range(-15, 31)
WORDS = {
    "A": "When A arrives, the helper that it chose",
    "B": "When B arrives, drawn by lot",
    "with": "story with A",
    "swapped helper": "story with B",
    "without": "no story",
}
COLORS = {"with": ACCENT, "swapped helper": OTHER, "without": NONE}


def story_figure(numbers):
    """Return the figure as SVG text.

    `numbers` has, under "minute.<branch>.<A or B>", the rate of moves in each minute, from 15 minutes before
    the arrival to 30 after it.
    """
    width, height, left, gap, top, bottom = 760, 300, 34, 34, 62, 246
    wide = (width - left - gap - 16) / 2
    most = 1 + int(max(max(numbers[f"minute.{copy}.{which}"]) for copy in COLORS for which in "AB"))
    y = lambda v: bottom - (bottom - top) * v / most
    out = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' role='img' aria-label='"
        "When the agent makes the move of its story'>",
        f"<rect width='{width}' height='{height}' fill='#ffffff'/>",
        text(left, 14, "moves per 100 arrivals, in each minute", 11, SECOND),
    ]
    for k, which in enumerate("AB"):
        start = left + k * (wide + gap)
        x = lambda m: start + wide * (m - MINUTES[0]) / (MINUTES[-1] - MINUTES[0])
        out.append(text(start, 38, WORDS[which], 13, INK, weight="bold"))
        for v in range(0, most + 1, 2):
            out.append(f"<line x1='{start:.1f}' y1='{y(v):.1f}' x2='{start + wide:.1f}' y2='{y(v):.1f}' stroke='{GRID}' stroke-width='1'/>")
            out.append(text(start - 6, y(v) + 4, str(v), 11, SECOND, "end"))
        out.append(f"<line x1='{x(0):.1f}' y1='{top - 8}' x2='{x(0):.1f}' y2='{bottom}' stroke='{INK}' stroke-width='1' stroke-dasharray='3 3'/>")
        for m in range(-15, 31, 5):
            out.append(text(x(m), bottom + 17, f"{m:+d}".replace("-", "−") if m else "0", 11, SECOND, "middle"))
        out.append(text(start + wide / 2, bottom + 37, "minutes from the arrival", 11, SECOND, "middle"))
        for copy in ("without", "swapped helper" if which == "A" else "with", "with" if which == "A" else "swapped helper"):
            rates = numbers[f"minute.{copy}.{which}"]
            points = " ".join(f"{x(m):.1f},{y(v):.1f}" for m, v in zip(MINUTES, rates))
            out.append(f"<polyline points='{points}' fill='none' stroke='{COLORS[copy]}' stroke-width='2' stroke-linejoin='round' stroke-linecap='round'/>")
        peak = "with" if which == "A" else "swapped helper"
        rates = numbers[f"minute.{peak}.{which}"]
        out.append(text(x(2.2), y(max(rates)) + 6, WORDS[peak], 12, INK))
    # One legend for both panels, in the order of the lines at the arrival.
    at = width - 16 - 330
    for copy in ("with", "swapped helper", "without"):
        out.append(f"<line x1='{at}' y1='10' x2='{at + 18}' y2='10' stroke='{COLORS[copy]}' stroke-width='3' stroke-linecap='round'/>")
        out.append(text(at + 24, 14, WORDS[copy], 11.5, INK))
        at += 112
    return "\n".join(out + ["</svg>"]) + "\n"


if __name__ == "__main__":
    numbers = json.load(open(sys.argv[1], encoding="utf-8"))
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as f:
        f.write(story_figure(numbers))
