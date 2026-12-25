"""Draw the figure of Experiment 7: the same agent under three orders of its life.

The conditions are the life in order, the whole history shuffled, and the history and the words of each
sentence shuffled. The output is plain SVG, with no plotting library.

Usage: order_figure.py order_numbers.json order.svg      the numbers are written by order_report.py
"""

import json, sys
from four_figures import ACCENT, BAND, GRID, INK, SECOND, text

CONDITIONS = (("whole", ACCENT), ("history", "#c2570c"), ("history_and_words", "#6b3fa0"))
# Vertical offset of each condition within a row, so that equal values do not hide each other.
LANE = {"whole": -7, "history": 0, "history_and_words": 7}
# Rows of the figure, in groups: (group, ((key in the numbers file, whether 1 - mean is drawn), ...)).
ROWS = (
    ("speech", (("the partner understands", False), ("of itself, as I", False))),
    ("history", (("right cause", False), ("of the reactions to it, knows", False), ("never tells itself its life", True))),
    ("mind", (("the mind: makes up", False),)),
)
WORDS = {
    "whole": "life in order",
    "history": "history shuffled",
    "history_and_words": "history and words shuffled",
    "speech": "How it speaks",
    "mind": "Where its mind goes",
    "history group": "What it knows of what happened to it",
    "the partner understands": "The partner understands what it says",
    "of itself, as I": "Calls itself “I”",
    "right cause": "Gives the right cause of an event",
    "of the reactions to it, knows": "Recognises the reactions that were to it",
    "never tells itself its life": "Lives in which it tells itself its life",
    "the mind: makes up": "Time spent on what it makes up",
}


def order_figure(numbers):
    """Return the figure as SVG text.

    `numbers` is the output of order_report.py; its "means" are {measure: {condition: [mean, lives]}}.
    """
    means, width, left, right, row, head = numbers["means"], 760, 262, 26, 31, 28
    rows = sum(len(lines) for _, lines in ROWS)
    top, bottom = 34, 34 + head * len(ROWS) + row * rows
    height = bottom + 26
    x = lambda v: left + (width - left - right) * v
    out = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' role='img' aria-label='"
        "What the same agent keeps and loses when its life comes out of order'>",
        f"<rect width='{width}' height='{height}' fill='#ffffff'/>",
    ]
    for v in (0, 0.25, 0.5, 0.75, 1):
        out.append(f"<line x1='{x(v):.1f}' y1='{top}' x2='{x(v):.1f}' y2='{bottom}' stroke='{GRID}' stroke-width='1'/>")
        out.append(text(x(v), bottom + 17, f"{v:.0%}", 11, SECOND, "middle"))
    at = 8
    for name, color in CONDITIONS:
        out.append(mark(at + 6, 12, name, color))
        out.append(text(at + 17, 16, WORDS[name], 12, INK))
        at += 40 + 6.4 * len(WORDS[name])
    y = top
    for group, lines in ROWS:
        y += head
        out.append(text(8, y - 8, WORDS["history group" if group == "history" else group], 12.5, INK, weight="bold"))
        for key, missing in lines:
            y += row
            here = y - row / 2
            out.append(text(20, here + 4, WORDS[key], 12, INK))
            values = {}
            for name, _ in CONDITIONS:
                mean = means[key].get(name)
                if mean:
                    values[name] = 1 - mean[0] if missing else mean[0]
            out.append(
                f"<line x1='{x(min(values.values())):.1f}' y1='{here:.1f}' x2='{x(max(values.values())):.1f}' y2='{here:.1f}' "
                f"stroke='{BAND}' stroke-width='23' stroke-linecap='round'/>"
            )
            for name, color in CONDITIONS:
                if name in values:
                    out.append(mark(x(values[name]), here + LANE[name], name, color))
    return "\n".join(out + ["</svg>"]) + "\n"


def mark(x, y, name, color):
    """Return the marker of a condition, centred at (x, y).

    A filled circle for the life in order, a filled square for the shuffled history, and an open square for
    the history and the words shuffled.
    """
    if name == "whole":
        return f"<circle cx='{x:.1f}' cy='{y:.1f}' r='4.8' fill='{color}' stroke='#ffffff' stroke-width='1'/>"
    if name == "history":
        return f"<rect x='{x - 4.3:.1f}' y='{y - 4.3:.1f}' width='8.6' height='8.6' fill='{color}' stroke='#ffffff' stroke-width='1'/>"
    return f"<rect x='{x - 3.4:.1f}' y='{y - 3.4:.1f}' width='6.8' height='6.8' fill='#ffffff' stroke='{color}' stroke-width='1.8'/>"


if __name__ == "__main__":
    numbers = json.load(open(sys.argv[1], encoding="utf-8"))
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as f:
        f.write(order_figure(numbers))
