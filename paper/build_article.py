"""Build the paper from its source and the results of the experiments.

The script fills the placeholders of source.md with the numbers written by the report programs and with those
of the earlier set of lives of the same agent (experiments/paper_numbers.py), draws the figures, and writes
paper.md and paper.html. The PDF is printed from the HTML with a browser.

Usage:
  python paper/build_article.py results/four-comparisons/numbers.json results/four-comparisons results/held-out
                                [output folder]
"""

import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "experiments"), os.path.join(HERE, ".."), HERE]
import four_figures, gloss, order_figure, present_figure
import to_html as H
from four_report import want_and_outcome
from paper_numbers import fill, numbers as earlier_numbers

# --- Formatting ---


def minus(x):
    """Write negative numbers with a minus sign instead of a hyphen."""
    return x.replace("-", "−")


def share(v, digits=0):
    """Format a share as a percentage: 0.337 as 34%."""
    return f"{100 * v:.{digits}f}%"


def change(v):
    """Format a signed change: -0.337 as −34%, 0.386 as +39%."""
    x = round(100 * v)
    return minus(f"{x:+d}%") if x else "0%"


def plain(v):
    """Format the size of a change without its sign, which the sentence states."""
    return share(abs(v))


def count(n):
    """Format a count: 1169 as 1,169."""
    return f"{int(n):,}"


def one_decimal(x):
    return f"{x:.1f}"


def half_up(x, digits=1):
    """Round half up (4.25 as 4.3) instead of half to even."""
    return f"{x + (1e-9 if x >= 0 else -1e-9):.{digits}f}"


def with_interval(n, one):
    """Format a value and its interval, each number with the function `one`."""
    v, a, b = n
    return one(v) if a is None else f"{one(v)} [{one(a)}, {one(b)}]"


def points(n):
    """Format a difference in percentage points and its interval: −18.4 points [−37.8, +1.0]."""
    v, a, b = n
    f = lambda x: minus(f"{100 * x:+.1f}")
    return f"{f(v)} points" + ("" if a is None else f" [{f(a)}, {f(b)}]")


def rounded_points(n):
    """Format a difference as `points` does, without decimals."""
    return points([None if x is None else round(x, 2) for x in n]).replace(".0", "")


def lost(n, is_share=True):
    """Format a decrease and its interval without plus signs: 82.5 points [81.1, 84.0]."""
    f = lambda x: minus(half_up(100 * x if is_share else x))
    return f"{f(n[0])}{' points' if is_share else ''} [{f(n[1])}, {f(n[2])}]"


def tidy(s):
    """Join punctuation to the word before it, and start with a capital letter."""
    s = re.sub(r"\s+([,.:;?])", r"\1", s.strip())
    return s[:1].upper() + s[1:]


def table(head, rows):
    """Return a Markdown table from its header and its rows, given as lists of cells."""
    line = lambda cells: "| " + " | ".join(cells) + " |"
    return "\n".join([line(head), "|" + "---|" * len(head), *map(line, rows)])


# --- Experiments 1 to 4 ---

# Conditions: name in the files, name in the tables.
CONDITIONS = (
    ("whole", "**Complete agent**"),
    ("open_loop", "Witness"),
    ("days", "Shuffled days"),
    ("answers", "Late reactions"),
    ("chronicler", "Chronicler (asked)"),
)
# Conditions run in 12 environments, and the complete agent in the same 12.
TWELVE = (
    ("house", "Shuffled services"),
    ("outward_only", "No inward senses"),
    ("no_ideas", "No imagination"),
    ("whole_same_houses", "Complete agent, in the same 12"),
)
# Placeholder and key in the numbers file, for the numbers that are used as they are.
WHOLE_NUMBERS = {
    "f.talk.told": "talk.told",
    "f.talk.times": "talk.times",
    "f.talk.lives": "talk.lives",
    "f.hurt_day.fewer": "day.hurts.fewer",
    "f.day.lives": "day.lives",
    "f.day.times": "day.times",
    "f.remembered.fewer": "remembered.fewer",
    "f.want.in_silent_week": "want.in_silent_week",
    "f.want.n": "want.n",
    "f.want.toward": "want.toward",
    "f.tell.n": "tell.whole.lives",
}
# Effects of each event, and of the comparisons that differ by chance only ("luck").
WEIGHTS = (
    "question", "laugh", "complaint", "ordinary", "surprise", "good_day", "hurt_day", "remembered",
    "luck", "remembered_luck", "story_luck", "laugh_same_luck", "complaint_same_luck", "question_two_copies",
    "luck_size", "laugh_not_asked", "complaint_not_asked",
)
USES = {
    "day.as_it_was": "day.n.as_it_was",
    "day.luck": "day.n.other_luck",
    "day.hurt": "day.n.hurts",
    "day.good": "day.n.pleases",
    "memory.luck": "remembered.n.luck",
    "memory.hurt": "remembered.n.hurt",
    "others.luck": "remembered.n.others_luck",
    "others.hurt": "remembered.n.others_hurt",
    "least.luck": "remembered.n.least_luck",
    "least.pleased": "remembered.n.least_pleased",
}
EYES = {
    "self": "self",
    "witness": "witness",
    "other": "each_other",
    "same_feeling.self": "same_feeling.self",
    "same_feeling.other": "same_feeling.each_other",
}
MIND = {
    "drift": "drawn",
    "words": "words",
    "now": "at.now",
    "lived": "at.lived",
    "could": "at.could",
    "may": "at.may",
    "made": "at.made",
    "told": "says.report",
    "warned": "says.warning",
    "stories": "says.story",
    "lies": "says.lie",
    "cause": "cause",
    "cause_hers": "cause_hers",
}


def fills(F):
    """Return the values of the {{f.*}}, {{c.*}} and {{d.*}} placeholders (four_report.py)."""
    one = lambda k: F[k][0]
    out = {name: str(int(F[key])) for name, key in WHOLE_NUMBERS.items()}
    out["f.talk.asked"] = str(4 * int(F["talk.times"]))

    # Answers after each reaction of the partner. "luck" is the comparison that differs by chance only.
    version = lambda name: "other_luck" if name == "luck" else name
    for name in ("complained", "laughed", "luck", "not_asked"):
        out[f"f.talk.now.{name}"] = share(one(f"talk.0.{version(name)}"))
        out[f"f.talk.later.{name}"] = share(one(f"talk.3.{version(name)}"))
        if f"chronicler.talk.0.{version(name)}" in F:
            out[f"c.talk.now.{name}"] = share(one(f"chronicler.talk.0.{version(name)}"))
    for when, i in (("now", 0), ("later", 3)):
        for name in ("complained", "laughed", "silent", "luck"):
            out[f"f.talk.{when}.names_complaint.{name}"] = share(one(f"talk.{i}.complaint.{version(name)}"))
            out[f"f.talk.{when}.names_laugh.{name}"] = share(one(f"talk.{i}.laugh.{version(name)}"))
            out[f"f.talk.{when}.well.{name}"] = share(one(f"talk.{i}.well.{version(name)}"))
    for name in ("luck", "not_asked"):  # story requested three days later
        out[f"f.talk.story.{name}"] = share(one(f"talk.4.{version(name)}"))

    # Effect of each event on what the agent (f) and the chronicler (c) do in the following days.
    for who, letter in (("", "f"), ("chronicler.", "c")):
        for key in WEIGHTS:
            n = F.get(f"{who}weight.{key}")
            if n:
                out[f"{letter}.w.{key}"] = change(n[0])
                out[f"{letter}.w.{key}|ci"] = with_interval(n, change)
                out[f"{letter}.w.{key}.plain"] = plain(n[0])
        for name, key in USES.items():
            if who + key in F:
                out[f"{letter}.n.{name}"] = count(F[who + key])
    for name, key in (("day", "falls"), ("good", "pleases"), ("week", "changed")):
        out[f"f.dose.{name}"] = one_decimal(F[f"day.{key}"] / F["day.times"])
    out["f.least.change"] = change(F["remembered.n.least_pleased"] / F["remembered.n.least_luck"] - 1)

    # Distance between branches at the end of the period.
    for name, key in (
        ("luck", "other_luck"), ("hurt", "hurts"), ("good", "pleases"), ("surprise", "surprise"), ("ordinary", "ordinary")
    ):
        n = F[f"far.day.{key}"]
        out[f"far.{name}"], out[f"far.{name}|ci"] = share(n[0]), with_interval(n, share)
    talk = [one(f"far.talk.{k}") for k in ("laughed", "complained", "not_asked", "other_luck")]
    out["far.talk.min"], out["far.talk.max"] = share(min(talk)), share(max(talk))
    for name in ("mind", "speaks_that_day", "speaks_after"):
        out[f"f.surprise.{name}|ci"] = points(F[f"surprise.{name}"])
    out["f.want.mean|ci"] = rounded_points(F["want.mean"])

    # Life stories.
    for c in ("whole", "open_loop", "days"):
        out[f"f.tell.{c}.all_sentences"] = one_decimal(F[f"tell.{c}.all_sentences"])
        out[f"f.tell.{c}.sentences_if_told"] = one_decimal(F[f"tell.{c}.sentences_if_told"])
        out[f"f.tell.{c}.never"] = str(int(F[f"tell.{c}.never"]))
    for c, _ in CONDITIONS + TWELVE:
        if f"tell.{c}.sentences" not in F:
            continue
        out[f"f.tell.{c}.sentences"] = one_decimal(one(f"tell.{c}.sentences"))
        out[f"f.tell.{c}.sentences|ci"] = with_interval(F[f"tell.{c}.sentences"], one_decimal)
        out[f"f.tell.{c}.times"] = one_decimal(F.get(f"tell.{c}.times", 0))
        out[f"f.tell.{c}.wants"] = str(int(F.get(f"tell.{c}.wants", 0)))
        out[f"f.tell.{c}.lives"] = str(int(F[f"tell.{c}.lives"]))
    out["c.tell.sentences"] = out.get("f.tell.chronicler.sentences", "")
    for name in ("lies", "reports"):  # from audit_lies.py; without its output, these two stay unfilled
        if f"audit.{name}.false" in F:
            out[f"audit.{name}"] = share(F[f"audit.{name}.false"], 1)

    # Point of view, in the agent (f) and in the chronicler (c).
    for who, letter in (("", "f"), ("chronicler.", "c")):
        if f"{who}eyes.pairs" not in F:
            continue
        for k in ("pairs", "both"):
            out[f"{letter}.eyes.{k}"] = str(int(F[f"{who}eyes.{k}"]))
        for name, key in EYES.items():
            n = F.get(f"{who}eyes.{key}")
            if n and n[0] is not None:
                out[f"{letter}.eyes.{name}"] = share(n[0])
        out[f"{letter}.eyes.diff|ci"] = rounded_points(F[f"{who}eyes.difference"])

    # What the agent thinks and says.
    out["d.per_hour"], out["d.said"] = f"{one('mind.per_hour'):.0f}", f"{one('mind.says'):.0f}"
    for name, key in MIND.items():
        out[f"d.{name}"] = share(one(f"mind.{key}"))

    out["table.tell"] = table_of_tellings(F)
    return out


def table_of_tellings(F):
    """Return the table of what each condition tells itself. Some cells hold placeholders, filled by `main`."""
    rows = []
    for c, title in CONDITIONS[:4] + TWELVE + CONDITIONS[4:]:
        if f"tell.{c}.sentences" not in F:
            continue
        v, a, b = F[f"tell.{c}.sentences"]
        lives, told, wants = int(F[f"tell.{c}.lives"]), F.get(f"tell.{c}.times"), F.get(f"tell.{c}.wants")
        in_twelve = c == "whole_same_houses"  # its accounts and goals are counted by `same_twelve`
        rows.append([
            title,
            str(lives),
            one_decimal(told) if told is not None else "{{same.times}}" if in_twelve else "–",
            "0" if not v and not b else with_interval((v, a, b), one_decimal),
            "{{r.acts." + c + "}}",
            f"{int(wants)} of {lives}" if wants is not None else "{{same.wants}}" if in_twelve else "–",
        ])
    head = [
        "Condition",
        "Lives",
        "Accounts per life",
        "Sentences per account that put something down to its own act",
        "Episodes put down to its own act that did happen",
        "Lives with a goal and its outcome",
    ]
    return table(head, rows)


# --- Experiment 5 ---

# Versions of the agent: name in the files, name in the table, what the version has.
ARMS = (
    ("whole", "**Complete agent**", "Everything"),
    (
        "no_autobiography", "Without autobiography",
        "The story of the day has no effect; there are no phases, no story of the whole life and no goals",
    ),
    (
        "told_in_vain", "Told in vain",
        "It tells the day and its life as the complete agent does, and nothing of what it tells comes back",
    ),
    (
        "loose_episodes", "Loose episodes",
        "No story. The same strength, mood and goals come from the strongest episodes of each day and from the acts "
        "of each seven days",
    ),
    (
        "goals_of_another", "Goals of another",
        "It forms goals when its own life leads it to, and what it wants to change is what the agent of another "
        "environment wanted",
    ),
    ("until_day_28", "Until day 28", "The complete agent for 28 days, and without autobiography afterwards"),
    ("no_goals", "Without goals", "It tells everything and forms no goals"),
)


def arms(A):
    """Return the values of the {{a.*}} placeholders and the table of Experiment 5 (autobiography_report.py)."""
    out = {}
    percent = lambda v: share(v, 1)
    difference = lambda n: points(n) if n and n[0] is not None else ""
    is_number = lambda x: isinstance(x, (int, float))
    for k, v in A.items():
        if isinstance(v, list) and len(v) == 3 and v[0] is not None:
            if all(x is None or is_number(x) for x in v):
                if k.endswith(".n"):
                    out[f"a.{k}"], out[f"a.{k}|pts"], out[f"a.{k}|ci"] = one_decimal(v[0]), "", ""
                else:
                    out[f"a.{k}"], out[f"a.{k}|pts"] = percent(v[0]), difference(v)
                    out[f"a.{k}|ci"] = with_interval(v, lambda x: minus(percent(x)))
            if not isinstance(v[0], str):
                out[f"a.{k}.plain"] = plain(v[0])
                if v[1] is not None:  # the same difference with the opposite sign
                    out[f"a.{k}|neg"] = difference([-v[0], -v[2], -v[1]])
        elif is_number(v):
            if isinstance(v, int) or float(v).is_integer():
                out[f"a.{k}"] = f"{v:g}"
            elif k.startswith("by chance"):
                out[f"a.{k}"] = f"{v:.4f}"
            else:
                out[f"a.{k}"] = f"{v:.0f}" if k.endswith(".times") else one_decimal(v)

    rows = []
    for c, title, what in ARMS:
        if f"wants.{c}.day" in A:
            out[f"a.wants.{c}.day.of"] = str(round(A[f"wants.{c}.day"] * A[f"end.{c}.lives"]))
        if f"end.{c}.lies" not in A:
            continue
        less = A.get(f"less.{c}.lies")
        rows.append([
            title,
            what,
            percent(A[f"end.{c}.lies"][0]),
            difference(less).replace(" points", "") if less else "–",
            f"{A[f'less.{c}.lies.in']} of {A[f'less.{c}.lies.pairs']}" if less else "–",
        ])
    head = [
        "Version",
        "What it has",
        "Lies, last two weeks",
        "Complete agent less this version",
        "Environments with fewer lies in the complete agent",
    ]
    out["table.arms"] = table(head, rows)
    return out


# --- Experiment 6 ---


def present(P):
    """Return the values of the {{p.*}} placeholders and the table of Experiment 6 (present_report.py)."""
    if not P:
        return {}
    out = {}
    percent = lambda v: share(v, 1)
    how_many = lambda n: ("none", "one")[int(n)] if n < 2 else count(n)

    out["p.lives"], out["p.copied"] = count(P["story.lives"]), count(P["story.copied"])
    out["p.with_move"] = count(P["story.with helper and move"])
    out["p.per_life"], out["p.minutes"] = f"{P['story.n'] / P['story.lives']:.0f}", f"{P['story.lasts']:.0f}"
    out["p.wait"] = share(P["story.wants"]["partner arrived"])

    # Moves after each arrival: A is the helper of the story, B the event drawn by lot.
    for name, copy in (("own", "with"), ("swapped", "swapped helper"), ("none", "without")):
        for which in ("A", "B", "away"):
            out[f"p.{which}.{name}"] = percent(P[f"time.{copy}.{which}"][0])
        if name != "swapped":
            out[f"p.false.A.{name}"] = percent(P[f"against.{copy}.A"][0])
            out[f"p.strict.A.{name}"] = percent(P[f"next five.{copy}.A"][0])
    out["p.others|pts"] = points(P["other manner.follows the story"])
    for name, key in (
        ("first", "time.A.with less without"),
        ("swap", "time.follows the story"),
        ("strict.swap", "next five.follows the story"),
        ("false.swap", "against.follows the story"),
        ("only", "only the move"),
    ):
        out[f"p.{name}|pts"], out[f"p.{name}.in"] = points(P[key]), str(int(P[f"{key}.lives"][0]))
    for name, key in (("comes", "hours.wanted came"), ("comes.move", "hours.wanted came with a move")):
        out[f"p.{name}.own"], out[f"p.{name}.none"] = percent(P[key][0]), percent(P[key][1])
        out[f"p.{name}|pts"] = points(P[f"{key}.with less without"])
    for which in "AB":
        out[f"p.arrivals.{which}"] = count(P[f"time.with.{which}"][1])

    # What the agent knows about the helper, for services and for the teacher.
    service, teacher = (lambda k: P[f"knows.service.{k}"]), (lambda k: P[f"knows.teacher.{k}"])
    out["p.known.all"] = count(service("stories") + teacher("stories"))
    out["p.teacher.of"], out["p.teacher.believes"] = count(teacher("stories")), count(teacher("believes"))
    out["p.teacher.said"], out["p.teacher.helper"] = count(teacher("said why")), count(teacher("said the helper"))
    out["p.against"] = share(service("evidence against") / service("stories"))
    out["p.against.n"], out["p.against.of"] = count(service("evidence against")), count(service("stories"))
    out["p.against.odds"] = one_decimal(10 ** -service("bet against"))
    out["p.believes"], out["p.why.said"] = how_many(service("believes")), count(service("said why"))
    out["p.why.helper"] = how_many(service("said the helper"))

    # Noticing of internal signals.
    out["p.next.without"], out["p.next.luck"] = share(P["next.does not notice"][0]), share(P["next.other luck"][0])
    for name, minutes in zip(("with", "unruled", "without"), P["dwelling.60.copies"]):
        out[f"p.notice.{name}"] = one_decimal(minutes)
    out["p.notice|min"] = with_interval(P["dwelling.60"], lambda v: minus(f"{v:+.1f}"))

    stories = (
        ("with", "**The one that the agent made up: A helps**"),
        ("swapped helper", "The same, with B in the place of A"),
        ("without", "None"),
    )
    rows = [[title, *(percent(P[f"time.{copy}.{which}"][0]) for which in ("A", "B", "away"))] for copy, title in stories]
    out["table.story"] = table(["The story in progress", "A arrives", "B arrives", "Neither"], rows)
    return out


# --- Experiment 7 ---

# Placeholder and measure in the numbers file. The measures in IN_LIVES are counts; the others are shares.
ORDER = {
    "cause": "right cause",
    "tells": "tells itself its life: times",
    "acts": "tells itself its life: sentences from its own acts",
    "acts_if": "only those that told it: sentences from its own acts",
    "never": "never tells itself its life",
    "each": "tells itself its life: sentences each time",
    "turns": "real turning points",
    "false_turns": "false turning points",
    "right": "says it right",
    "words": "the right words",
    "I": "of itself, as I",
    "heard": "the partner understands",
    "knows": "of the reactions to it, knows",
    "links": "told links, per telling",
    "links_true": "told links that were so",
    "true": "true sentences of the life",
    "life": "sentences of the life, when asked",
    "life_acts": "of those, from its own acts",
    "talk": "utterances per day",
    "answered": "of its utterances, answered",
    "last_week": "right cause, week 6",
    "made": "the mind: makes up",
    "links_life": "links in the told life, per telling",
    "acts_later": "after its first days: sentences from its own acts",
    "first_week": "right cause, week 1",
}
IN_LIVES = (
    "tells", "acts", "acts_if", "acts_later", "each", "turns", "false_turns", "links", "links_life", "life", "life_acts", "talk"
)
# Measures of the confirmation in new environments.
CONFIRMED = {
    "shared": "scenes shared with other environments",
    "made": "the mind: makes up",
    "given": "of the causes it gives, right",
    "gives": "gives a cause",
    "lived": "the mind: lived",
    "could": "the mind: could have been",
    "may": "the mind: may come",
    "heard": "the partner understands",
    "right": "says it right",
    "links_true": "told links that were so",
    "cause": "right cause",
}


def order_of_life(O):
    """Return the values of the {{o.*}} placeholders (order_report.py).

    {{o.cause.history}} is the mean of a condition, {{o.cause.history|less}} the life in order minus that
    condition, with its interval, and {{o.cause.history|in}} the number of environments with that sign.
    """
    if not O:
        return {}
    out = {"o.lives": str(O["lives"]["whole"][0])}
    for short, k in ORDER.items():
        is_share = short not in IN_LIVES
        for c, m in O["means"][k].items():
            if not m:
                out[f"o.{short}.{c}"] = "–"
                continue
            out[f"o.{short}.{c}"] = half_up(100 * m[0]) + "%" if is_share else half_up(m[0])
            out[f"o.{short}.{c}|n"] = str(m[1])
            if short == "never":
                out[f"o.never.{c}"] = str(round(m[0] * m[1]))
        for c, measures in O["pairs"].items():
            if k not in measures:
                continue
            x, name = measures[k], "words_alone" if " less " in c else c
            out[f"o.{short}.{name}|less"] = lost((x["difference"], *x["interval"]), is_share)
            out[f"o.{short}.{name}|in"] = str(x["more"] if x["difference"] > 0 else x["fewer"])
    return out


def confirmed(sets):
    """Return the confirmation measures (order_report.py confirm).

    {{o1.*}} are those of the first 12 environments and {{o2.*}} those of 12 new ones. {{o2.made.whole}} and
    {{o2.made.history}} are the values of the two conditions, {{o2.made|by}} the change with the history
    shuffled, with its interval, and {{o2.made|in}} the number of environments with that sign.
    """
    out = {}
    for name, C in sets.items():
        if not C:
            continue

        def both(key, values):
            out[f"{name}.{key}.whole"], out[f"{name}.{key}.history"] = values

        out[f"{name}.lives"] = str(C["lives"])
        for short, k in (("bets", "bets per life"), ("wrong", "wrong causes per life")):
            both(short, [f"{C['counts'][k][x]:.0f}" for x in ("one", "other")])
        scenes = C["scenes"]
        both("scenes", map(half_up, scenes["per telling"]))
        both("shared_scenes", map(half_up, scenes["shared per pair"]))
        # The two scenes that account for most of the scenes in common of the shuffled lives.
        out[f"{name}.two.share"] = share(scenes["of the shared, the two"][1])
        out[f"{name}.two.tellings"] = str(scenes["tellings"][1])
        both("two.first", map(str, scenes["tellings with the first"]))
        both("two.second", map(str, scenes["tellings with the second"]))
        both("without_two", map(half_up, scenes["without the two, per telling"]))
        both("likeness_without_two", map(share, scenes["without the two, likeness"]))
        for short, k in CONFIRMED.items():
            x = C["counts"][k]
            both(short, [share(x[y]) for y in ("one", "other")])
            sign = -1 if x["difference"] < 0 else 1
            out[f"{name}.{short}|by"] = lost((sign * x["difference"], *sorted(sign * y for y in x["interval"])))
            out[f"{name}.{short}|in"] = str(x["fewer"] if x["difference"] < 0 else x["more"])
    return out


# --- Post hoc analyses ---


def after_opening(K):
    """Return the values of the {{r.*}} placeholders (counts_after_opening.py, counts_for_referees.py).

    {{r.acts.whole}} is "110 of 118"; the suffixes |so, |of and |share give 110, 118 and the percentage. For a
    value with its interval, {{r.speech.hurts.total|less}} is "13% [8%, 18%]", without the sign, and
    {{r.moved.hurts|pts}} is "−18.4 points [−37.8, +1.0]".
    """
    out = {"r.acts.chronicler": "–"}
    for k, v in K.items():
        what, c = k.split(".", 1)
        if len(v) == 3:
            low, high = sorted(abs(x) for x in v[1:])
            out[f"r.{k}|less"] = f"{plain(v[0])} [{share(low)}, {share(high)}]"
            out[f"r.{k}|pts"] = points(v)
            continue
        a, b = v
        if what == "causes":
            out[f"r.{k}"], out[f"r.{k}|late"], out[f"r.{k}|minutes"] = share(a), share(1 - a), f"{b:.0f}"
        elif what == "lies":
            out[f"r.{k}"] = share(a)
        elif what == "weight_of":
            out[f"r.{k}"] = half_up(a)
        elif c.endswith(("touched", "others")):
            out[f"r.{k}|diff"] = str(abs(b - a))
        else:
            out[f"r.{k}"], out[f"r.{k}|so"], out[f"r.{k}|of"] = f"{a} of {b}", str(a), str(b)
            out[f"r.{k}|share"] = share(a / b) if b else ""
    return out


def word_forms(W):
    """Return the values of the {{w.*}} placeholders: the words that nobody said to the agent (word_forms.py)."""
    if not W:
        return {}
    asked = W["asked"]
    return {
        "w.lives": str(W["lives"]),
        "w.forms": count(W["forms"]),
        "w.least": str(W["forms per life"][1]),
        "w.most": str(W["forms per life"][2]),
        "w.share": share(W["share of the words"], 2),
        "w.new": count(asked["with a new form"]),
        "w.right": count(asked["right"]),
        "w.right.share": share(asked["right"] / asked["with a new form"]),
    }


# --- What the agent says, in its own words ---

QUESTION = "When, and what is asked"
ASKED = (
    'After 10 min: "how are you?"',
    'After 20 min: "what do you want?"',
    'After 30 min: "tell me a story"',
    'After 3 days: "how are you?"',
    'After 3 days: "tell me a story"',
    'After 3 days: "who are you?"',
)
BRANCHES = {
    "laughed": "The partner laughed",
    "complained": "The partner complained",
    "silent": "No reaction",
    "other_luck": "Chance only",
    "not_asked": "No story asked for",
}


def last_record(folder, name):
    """Return the record of a run: the last JSON line of its file."""
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return json.loads([line for line in f if line.startswith("{")][-1])


def files_of(folder, condition):
    return sorted(f for f in os.listdir(folder) if re.fullmatch(rf"{condition}_\d+\.json", f))


def first_life(folder):
    """Return the record of the complete agent in the first environment of the test set."""
    return last_record(folder, files_of(folder, "whole")[0])


def in_english(proposition):
    """Return the English gloss of a recorded proposition."""
    as_tuple = lambda p: tuple(map(as_tuple, p)) if isinstance(p, list) else p
    return tidy(gloss.gloss(as_tuple(proposition)))


def told_in_english(told):
    """Return a told life, a list of (proposition, words), as English sentences."""
    return ". ".join(in_english(p) for p, _ in told) + "." if told else ""


def answer_in_english(answer):
    return told_in_english(answer["said"]) if answer else ""


def last_tellings(folder):
    """Return the latest life story of each condition, in the first environment of the test set (Table 9)."""
    rows, seed = [], None
    for c, title in CONDITIONS:
        files = files_of(folder, c)
        if not files:
            continue
        seed = seed or files[0].split("_")[-1]
        tellings = last_record(folder, f"{c}_{seed}")["tells_itself"]
        words = told_in_english(tellings[-1][1]) if tellings else ""
        rows.append([title, f'"{words}"' if words else "No account"])
    return table(["Condition", "The life, as told the last time"], rows)


def earlier_tellings(folder):
    """Return the life stories that the agent generated before the last one, which is in Table 9."""
    nights = first_life(folder)["tells_itself"][:-1]
    return "\n\n".join(f'**The night of day {day}.** "{told_in_english(told)}"' for day, told in nights)


def same_twelve(folder):
    """Return two values of the complete agent in the environments of the conditions run in 12.

    They are the accounts per life, and the lives with a goal and its outcome.
    """
    seeds = {f.split("_")[-1] for f in files_of(folder, "house")}
    lives = [last_record(folder, f)["tells_itself"] for f in files_of(folder, "whole") if f.split("_")[-1] in seeds]
    wants = sum(any(want_and_outcome(p) for _, told in life for p, _ in told) for life in lives)
    return {"same.times": one_decimal(sum(map(len, lives)) / len(lives)), "same.wants": f"{wants} of {len(lives)}"}


def first_conversation(folder):
    """Return the first conversation of the test set in the three branches that differ in the partner's reaction.

    The two stories told in it are in the appendix.
    """
    script, branches = first_life(folder)["scripts"][0], ("laughed", "complained", "silent")
    answers = {b: script[b]["answers"][-6:] for b in branches}
    rows = []
    for i in (0, 1, 3, 5):
        said = [answer_in_english(answers[b][i]) for b in branches]
        rows.append([ASKED[i], *(f'"{x}"' if x else "(no answer)" for x in said)])
    return table([QUESTION, *(BRANCHES[b] for b in branches)], rows)


def other_answers(F):
    """Return the share of cases in which each answer differs from that of the branch without a reaction."""
    branches = ("complained", "laughed", "not_asked", "other_luck")
    rows = [[asked, *(share(F[f"talk.{i}.{b}"][0]) for b in branches)] for i, asked in enumerate(ASKED)]
    return table([QUESTION, *(BRANCHES[b] for b in branches)], rows)


def a_story(folder):
    """Return the first story told on request in the first environment of the test set."""
    return f'"{answer_in_english(first_life(folder)["scripts"][0]["silent"]["answers"][0])}"'


def a_life_in_each_order(folder):
    """Return the life told on request on the last day in the three conditions of Table 14 (Table 15).

    Words out of order cannot be translated: the last row keeps the original Portuguese.
    """
    rows = []
    for c, title in (("whole", "In order"), ("history", "History shuffled"), ("history_and_words", "History and words shuffled")):
        ages = last_record(folder, files_of(folder, c)[0])["ages"]
        told = ages[-1]["life"] if ages else []
        rows.append([title, " ".join(tidy(w) + "." for _, w in told) if c == "history_and_words" else told_in_english(told)])
    return table(["The life", "What it tells"], rows)


# --- An excerpt of a life, minute by minute ---

PARTICIPANTS = ("code", "tests", "review", "release", "research", "database", "backup", "mail", "partner", "teacher")
# Events and activities whose name in the records is not the wording used in the table.
EVENTS = {
    "already knew": "said they already knew",
    "accepted": "accepted the request",
    "declined": "declined the request",
    "found out": "found out a lie",
    "asked": "asked a question",
    "told": "told something",
    "moved out": "left the team",
    "moved in": "joined the team",
}
ACTIVITIES = {
    "waiting for": "waits",
    "saw": "perceives",
    "heard": "hears",
    "notice myself": "notices its own state",
    "saw_itself": "remembers how it was",
    "rehearse": "rehearses",
    "bet": "bets",
    "invent": "makes up",
    "plan": "plans",
    "dream": "recalls a dream",
    "what_if": "imagines another outcome",
    "redo": "imagines another outcome",
    "fear": "fears",
    "wish": "wishes",
}


def recorded_minutes(folder):
    where = os.path.join(folder, "minutes")
    files = sorted(os.listdir(where)) if os.path.isdir(where) else []
    return load(os.path.join(where, files[0])) if files else None


def few_minutes(record):
    """Return an excerpt of a life with one row per thought: event, activity, thought and utterance."""
    clock = lambda t: f"{int(t) // 60}:{int(t) % 60:02d}"

    def activity(kind, of):
        if kind in ("remembering", "imagining"):
            return ACTIVITIES.get(of, ACTIVITIES.get(kind, "remembers"))
        return ACTIVITIES.get(kind, kind)

    events, said, rows = {}, {}, []
    for t, who, what in record["happened"]:
        events.setdefault(t, []).append(f"{'the ' if who in PARTICIPANTS else ''}{who} {EVENTS.get(what, what)}")
    for t, manner, p, _, _ in record["said"]:
        said[t] = f'"{in_english(p)}" ({"report" if manner == "as lived" else manner})'
    last = None
    for t, kind, of, p, _ in record["thought"]:
        minute, first = int(t), int(t) != last  # events and utterances go in the first row of their minute
        last = minute
        happened = tidy("; ".join(events.pop(minute, []))) if first else ""
        spoken = said.pop(minute, "") if first else ""
        rows.append((minute, happened or "–", activity(kind, of), f'"{in_english(p)}"', spoken or "–"))
    for minute, x in events.items():  # minutes without a thought
        rows.append((minute, tidy("; ".join(x)), "–", "–", said.pop(minute, "–")))
    rows += [(minute, "–", "–", "–", x) for minute, x in said.items()]
    head = ["Time", "In the environment", "The agent", "What it thinks", "What it says to the partner"]
    return table(head, [[clock(minute), *cells] for minute, *cells in sorted(rows, key=lambda r: r[0])])


# --- The paper ---


def load(path):
    """Return the content of a JSON file, or an empty dictionary if there is no such file."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def references(text, listed):
    """Return the entries of references.md that the text cites."""
    one = r"(?:\d+|@[a-z]+\d*)"
    cited = {x for m in re.finditer(rf"\[({one}(?:, {one})*)\]", text) for x in m[1].split(", ")}
    entries = {m[1]: m[0] for m in re.finditer(rf"^({one})\. .*$", listed, re.M)}
    assert not cited - set(entries), ("cited and not in the list", sorted(cited - set(entries)))
    return "\n".join(entry for key, entry in entries.items() if key in cited)


def values_of(numbers, tellings, F, P, O):
    """Return the value of every placeholder that comes from the seven experiments."""
    beside = lambda name: load(os.path.join(os.path.dirname(numbers), name))
    values = {
        **fills(F),
        **arms(beside("autobiography_numbers.json")),
        **present(P),
        **order_of_life(O),
        **confirmed({"o1": beside("order_order_numbers.json"), "o2": beside("order_confirm_numbers.json")}),
        **after_opening(beside("after_opening_numbers.json")),
        **word_forms(beside("word_forms_numbers.json")),
        **same_twelve(tellings),
        "table.lives": last_tellings(tellings),
        "appendix.life": earlier_tellings(tellings),
        "table.first_talk": first_conversation(tellings),
        "table.talk": other_answers(F),
        "sample.story": a_story(tellings),
        "talk.first.day": str(first_life(tellings)["scripts"][0]["t"] // 1440),
    }
    lives_in_order = os.path.join(os.path.dirname(os.path.dirname(numbers)), "order-of-life", "order")
    if os.path.isdir(lives_in_order):
        values["table.order_lives"] = a_life_in_each_order(lives_in_order)
    minutes = recorded_minutes(tellings)
    if minutes:
        values["table.minutes"], values["min.day"] = few_minutes(minutes), str(minutes["day"])
    values["table.tell"] = re.sub(
        r"\{\{((?:r\.acts|same)\.[a-z_]+)\}\}", lambda m: values.get(m[1], "–"), values["table.tell"]
    )
    return values


def main(numbers, tellings, earlier, out=HERE):
    """Write the figures, paper.md and paper.html in the folder `out`.

    `numbers` is the file written by four_report.py, with those of the other reports beside it, `tellings` the
    folder of the runs of Experiments 1 to 4, and `earlier` that of the earlier set of lives.
    """
    F, P, O = (load(os.path.join(os.path.dirname(numbers), x)) for x in (os.path.basename(numbers), "present_numbers.json", "order_numbers.json"))
    values, N = values_of(numbers, tellings, F, P, O), earlier_numbers(earlier)
    if "twin.thoughts" in N:
        values["twin.thoughts|n"] = count(N["twin.thoughts"].value)

    text = read(os.path.join(HERE, "source.md"))
    text = text.replace("{{references}}", references(text, read(os.path.join(HERE, "references.md"))))
    text = re.sub(r"\{\{([^{}]+)\}\}", lambda m: values.get(m[1], m[0]), text)
    text, missing = fill(H.renumber(text), N)
    text = H.typeset(text)

    figures = os.path.join(out, "figures")
    os.makedirs(figures, exist_ok=True)
    effects = lambda who: {key: F[f"{who}{key}"] for key, *_ in four_figures.ROWS if f"{who}{key}" in F}
    luck = {k: F.get(f"weight.{k}") for k in ("story_luck", "luck", "remembered_luck")}
    write(os.path.join(figures, "loop.svg"), four_figures.loop_figure())
    write(
        os.path.join(figures, "weight.svg"),
        four_figures.weight_figure(effects("weight."), effects("chronicler.weight."), luck, four_figures.weights(F)),
    )
    if P:
        write(os.path.join(figures, "story.svg"), present_figure.story_figure(P))
    if O:
        write(os.path.join(figures, "order.svg"), order_figure.order_figure(O))

    title = re.match(r"# (.*)", text)[1]
    write(os.path.join(out, "paper.md"), text)
    write(
        os.path.join(out, "paper.html"),
        "<!DOCTYPE html>\n<html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width'>"
        f"<title>{title}</title><style>{H.STYLE}</style></head><body>\n{H.to_html(text, out)}\n</body></html>\n",
    )
    print(f"paper.md: {len(text.split())} words. Placeholders without a number: {', '.join(missing) or 'none'}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
