"""Draw Figures 1 and 2 of the paper as plain SVG, with no plotting library.

`loop_figure` shows the simulated participants and the components of the agent. `weight_figure` shows, on a
single scale, the effect of each event on later behaviour; it is the one that the script writes.

Usage: four_figures.py numbers.json weight.svg       numbers.json is written by four_report.py
"""

import json, sys

INK, SECOND, GRID, BAND, ACCENT, REST = "#191919", "#666666", "#e4e4e4", "#f1f1f1", "#257de0", "#8a8a8a"
FONT = "font-family='Helvetica, Arial, sans-serif'"
# Rows, in the order of the text: (key, title, description, chance-only comparison drawn behind it).
ROWS = (
    ("question", "Question", "the partner asks for a story", "story_luck"),
    ("laugh", "Laugh", "after the story", "story_luck"),
    ("complaint", "Complaint", "after the story", "story_luck"),
    ("ordinary", "Ordinary event", "a service does what it always does", "luck"),
    ("surprise", "Surprise without weight", "a service laughs", "luck"),
    ("good_day", "Day of approval", "of one manner of speaking", "luck"),
    ("hurt_day", "Day of complaints", "about one manner of speaking", "luck"),
    ("remembered", "Remembered week", "complaints that never happened", "remembered_luck"),
)
IN_BOLD = ("good_day", "hurt_day", "remembered")
X_AXIS = "change in the use of that manner of speaking over the next three days"


def text(x, y, words, size=12, color=INK, anchor="start", weight="normal"):
    return (
        f"<text x='{x:.1f}' y='{y:.1f}' {FONT} font-size='{size}' fill='{color}' text-anchor='{anchor}' "
        f"font-weight='{weight}'>{words}</text>"
    )


def line(x1, x2, y1, y2, color, width=1, more=""):
    return f"<line x1='{x1}' x2='{x2}' y1='{y1}' y2='{y2}' stroke='{color}' stroke-width='{width}'{more}/>"


def circle(x, y, r, fill, stroke, width):
    return f"<circle cx='{x}' cy='{y}' r='{r}' fill='{fill}' stroke='{stroke}' stroke-width='{width}'/>"


def percent(v):
    return f"{'+' if v > 0.0049 else '−' if v < -0.0049 else ''}{abs(v):.0%}"


def weights(N):
    """Return the signed weight of each event: how many good or bad reactions it brings to the agent.

    The counts come from the numbers file (mean per morning, rounded), and not from the effects in the figure.
    """
    a_day = lambda k: round(N[k] / N["day.times"]) if N.get("day.times") else 0
    return {
        "laugh": 1,
        "complaint": -1,
        "good_day": a_day("day.pleases"),
        "hurt_day": -a_day("day.falls"),
        "remembered": -a_day("day.changed"),
    }


def weight_figure(agent, chronicler, luck, weighs=None):
    """Draw the change in behaviour after each event, for the agent and for the chronicler.

    `agent` and `chronicler` are {key: (change, low, high)}. `luck` holds the same for the chance-only
    comparisons, drawn as grey bands. `weighs` holds the weight written beside each row.
    """
    left, right, top, step, width = 276, 62, 62, 38, 760
    weighs = weighs or {}
    low, high = -1.0, 1.0
    x = lambda v: left + (min(max(v, low), high) - low) / (high - low) * (width - left - right)
    bottom = top + step * len(ROWS)
    height = bottom + 44
    out = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' role='img' "
        "aria-label='What each thing weighed'>",
        f"<rect width='{width}' height='{height}' fill='#ffffff'/>",
    ]
    for k, (*_, which) in enumerate(ROWS):
        if not luck.get(which) or luck[which][1] is None:
            continue
        a, b = luck[which][1:]
        out.append(
            f"<rect x='{x(a):.1f}' y='{top + step * k - 12}' width='{x(b) - x(a):.1f}' height='{step + 0.5}' "
            f"fill='{BAND}'/>"
        )
    for v in (-1.0, -0.5, 0.0, 0.5, 1.0):
        out.append(line(f"{x(v):.1f}", f"{x(v):.1f}", top - 12, bottom - 8, SECOND if v == 0 else GRID))
        out.append(text(x(v), bottom + 10, percent(v) if v else "0", 11, SECOND, "middle"))

    # Headings, legend and axis.
    out += [
        text(x(-0.98), top - 24, "less use", 11, SECOND),
        text(x(0.98), top - 24, "more use", 11, SECOND, "end"),
        f"<circle cx='{left + 170}' cy='18' r='4.5' fill='{ACCENT}'/>",
        text(left + 180, 22, "agent", 12),
        circle(left + 262, 18, 4, "#ffffff", REST, 1.8),
        text(left + 272, 22, "chronicler", 12),
        f"<rect x='{left + 372}' y='11' width='14' height='14' fill='{BAND}' stroke='{GRID}'/>",
        text(left + 391, 22, "chance only", 12),
        text(x(0), bottom + 30, X_AXIS, 11, SECOND, "middle"),
        text(left - 14, top - 24, "weight", 11, SECOND, "end"),
    ]
    for k, (key, title, what, _) in enumerate(ROWS):
        y = top + step * k + 8
        w = weighs.get(key, 0)
        weight = "bold" if key in IN_BOLD else "normal"
        out += [
            text(left - 56, y - 1, title, 12.5, INK, "end", weight),
            text(left - 56, y + 12, what, 10, SECOND, "end"),
            text(left - 14, y + 4, f"{'+' if w > 0 else '−' if w < 0 else ''}{abs(w)}", 12.5, INK if w else SECOND, "end"),
        ]
        for who, color, dy in ((chronicler, REST, 7), (agent, ACCENT, -3)):
            n = who.get(key) if who else None
            if not n or n[0] is None:
                continue
            v, a, b = n
            if a is not None:
                out.append(line(f"{x(a):.1f}", f"{x(b):.1f}", y + dy, y + dy, color, 2, " stroke-linecap='round'"))
            at = f"{x(v):.1f}"
            out.append(
                circle(at, y + dy, 4.5, color, "#ffffff", 1.5) if who is agent else circle(at, y + dy, 4, "#ffffff", color, 1.8)
            )
        if agent.get(key) and agent[key][0] is not None:
            out.append(text(width - 8, y + 1, percent(agent[key][0]), 12.5, INK, "end", weight))
    return "\n".join(out + ["</svg>"]) + "\n"


# --- Environment and agent ---

# Boxes of Figure 1: title and description, one string per line.
BOXES = {
    "services": ("Services (8)", "code, tests, review, release,", "research, database, backup, mail"),
    "teacher": ("Teacher", "comments aloud,", "talks with the partner"),
    "partner": ("Partner", "listens, reacts,", "asks questions"),
    "outward": ("Outward senses",),
    "inward": ("Inward senses",),
    "present": ("Present", "one thought at a time;", "whatever attracts", "most comes next"),
    "imagination": ("Imagination", "scenes that are", "not happening"),
    "memory": ("Episodic memory", "fades, and is", "never labelled"),
    "story": ("Life story", "told at night"),
    "speak": ("Decision", "to speak"),
}


def loop_figure():
    """Draw the participants of the environment, the components of the agent, and the loop between them."""
    width, height = 760, 372
    markers = "".join(
        f"<marker id='{name}' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='6.5' markerHeight='6.5' "
        f"orient='auto-start-reverse'><path d='M0,0 L10,5 L0,10 z' fill='{color}'/></marker>"
        for name, color in (("tip", INK), ("blue", ACCENT))
    )
    out = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' role='img' "
        "aria-label='The environment and the agent'>",
        f"<defs>{markers}</defs>",
        f"<rect width='{width}' height='{height}' fill='#ffffff'/>",
    ]

    def frame(x, y, w, h, title, color):
        out.append(
            f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='8' fill='none' stroke='{color}' stroke-width='1.4' "
            "stroke-dasharray='5 4'/>"
        )
        out.append(text(x + w / 2, y + 19, title, 11.5, color, "middle", "bold"))

    def box(name, x, y, w, h, blue=False):
        fill, stroke = ("#e9f1fd", ACCENT) if blue else ("#f6f6f6", "#b5b5b5")
        out.append(
            f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='5' fill='{fill}' stroke='{stroke}' stroke-width='1.2'/>"
        )
        title, *description = BOXES[name]
        top = y + h / 2 - len(description) * 7 + 4
        out.append(text(x + w / 2, top, title, 12.5, INK, "middle", "bold"))
        out.extend(text(x + w / 2, top + 14 * k, words, 10.5, "#444444", "middle") for k, words in enumerate(description, 1))

    def arrow(path, blue=False, both=False):
        name, color, thick = ("blue", ACCENT, 2) if blue else ("tip", INK, 1.3)
        start = f" marker-start=\"url(#{name})\"" if both else ""
        out.append(
            f"<path d='{path}' fill='none' stroke='{color}' stroke-width='{thick}' marker-end='url(#{name})'{start}/>"
        )

    frame(8, 8, 226, 356, "SIMULATED ENVIRONMENT", SECOND)
    frame(322, 8, 430, 356, "AGENT", ACCENT)
    box("services", 22, 42, 198, 66)
    box("teacher", 22, 130, 198, 62)
    box("partner", 22, 262, 198, 66)
    box("outward", 338, 88, 128, 40)
    box("speak", 338, 268, 128, 52, True)
    box("present", 338, 160, 128, 76, True)
    box("imagination", 592, 42, 138, 62)
    box("memory", 592, 142, 138, 62)
    box("story", 592, 246, 138, 50)
    box("inward", 471, 268, 114, 40)

    # Loop between the environment and the agent.
    arrow("M220,75 L254,75 L254,108 L336,108")
    arrow("M220,161 L254,161 L254,108 L336,108")
    arrow("M196,262 L196,226 L254,226 L254,108 L336,108", True)
    arrow("M338,300 L222,300", True)
    for k, words in enumerate(("events,", "words,", "reactions")):
        out.append(text(290, 76 + 12.5 * k, words, 10.5, "#444444", "middle"))
    out.append(text(279, 293, "utterances", 10.5, ACCENT, "middle"))

    # Inside the agent.
    arrow("M402,128 L402,158")
    arrow("M402,236 L402,266", True)
    arrow("M468,184 L590,80", both=True)
    arrow("M468,192 L590,176", both=True)
    arrow("M661,206 L661,244", both=True)

    # What feeds the decision: remembered reactions from memory; goals and self-model from the life story.
    out.append(f"<path d='M661,296 L661,340' fill='none' stroke='{ACCENT}' stroke-width='2'/>")
    arrow("M730,173 L742,173 L742,340 L402,340 L402,322", True)
    out.append(text(536, 334, "remembered reactions, goals, idea of itself", 10.5, ACCENT, "middle"))
    arrow("M528,268 L528,222 L468,222")
    out.append(text(522, 250, "own state", 10, "#444444", "end"))
    return "\n".join(out + ["</svg>"]) + "\n"


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        N = json.load(f)
    effects = lambda who: {key: N[f"{who}{key}"] for key, *_ in ROWS if f"{who}{key}" in N}
    luck = {k: N.get(f"weight.{k}") for k in ("story_luck", "luck", "remembered_luck")}
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as f:
        f.write(weight_figure(effects("weight."), effects("chronicler.weight."), luck, weights(N)))
