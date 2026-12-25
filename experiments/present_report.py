"""Report of Experiment 6: the story in progress, noticing itself, and what the agent has learned.

It reads the output of exp_present.py, exp_noticing.py and exp_what_it_knows.py. The unit of analysis is the
life: the cases of each life are added up. The 95% intervals come from a bootstrap that resamples whole lives
ten thousand times, and the p values from a two-sided sign-flip test on the difference of each life. No
criterion is applied to single lives.

Usage: present_report.py story_folder noticing_folder [knows_folder] [numbers.json]

Each folder has one file for each life, .json or .json.gz, with the line that the program printed. The third
folder and the file in which the numbers are kept are optional.

1  The story in progress and the timing of the move. A is the helper that the agent chose, and B the event,
   sampled at random, that takes its place in the branch "swapped helper". Only the stories with a helper and
   a move are used, and only the minutes in which both the original story and the altered one are running. The
   measure is the share of the arrivals of A, and of those of B, after which the agent speaks in the manner of
   its move, in the minute of the arrival or in the next five. The agent perceives the arrival in that same
   minute and can already speak. "Away" is the same measure at every minute more than five minutes from any
   arrival of A or B.
2  The effect of noticing: the branch that notices minus the branch that does not, from the same minute of the
   same life; and minus the chance-only branch ("other luck"), which shows the size of the effect of chance.
3  What the agent has learned about the helper of its stories. Only the stories with a move in which the
   wanted event is a reaction of the partner, separately for those in which a service helps and those in which
   the teacher does.

Post hoc and descriptive, defined after the results had been inspected: "service", "against", "next five",
"only the move" and "hours.wanted came with a move".

Keys of the numbers file. A number with an interval is [value, from, to]; "x less y" is x minus y.
  story          number of lives, stories and stories copied; share that came true, mean duration, wanted
                 events
  time           section 1, all stories. "time.with.A" is [share, number of arrivals], and so on for each
                 branch and for A, B and away. "time.A.with less without" is one branch minus the other when A
                 arrives, and with ".lives" [lives in which it is positive, negative, number of lives, p].
                 "time.follows the story" is the mean of the two differences that the swap makes: what A
                 loses, and what B gains
  false          the same, only in the stories in which A never caused the wanted event, in the whole life
  other manner   the same, for utterances in any manner but that of the move
  service        the same, only in the stories in which a service helps and a reaction is wanted
  against        the same, only in those of them in which the evidence of the agent is against the helper
  next five      the same as time, without the minute of the arrival itself
  only the move  the effect of the swap on the manner of the move, minus its effect on the other manners
  caused         in how many stories A, or B, ever caused the wanted event; and in what share of its
                 occurrences
  minute         moves per hundred arrivals, in each minute from fifteen before to thirty after
  hours          the three hours that follow: [with, without, other luck], and the differences
  dwelling       section 2, minutes of thought on the subject to which thought kept returning, in the next 10,
                 60 and 180; with ".luck", minus the chance-only branch. "dwelling.60.copies" is [notices,
                 without the rule, does not notice, cases]; "the rule" and "the rest" are the differences
                 between them; and ".lives" is [lives in which the difference is negative, positive, number of
                 lives, p]
  cause          minutes of thought on the presumed cause of the state
  back           minutes until the variable returns to its normal range
  spoke, mood    number of utterances, and mood three hours later
  next, later    share of the cases in which the next thought differs, and in which the thought differs
                 minutes later
  says           share of the answers that name the noticed state, and share of the answers that differ
  knows          section 3, in how many stories the agent believes, has evidence against, or is undecided; the
                 median of the bet in those with evidence against, in powers of ten; and how many times it
                 told itself why the wanted event came, and in how many of these it gave the helper of the
                 story
"""

import collections, glob, gzip, json, os, statistics, sys
import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import four_report as F
from autobiography_report import by_chance

SWAPPED, NO_RULE = "swapped helper", "notices without the rule"
# Branches of each story, with the printed label of the story that runs in each.
RUNNING = {
    "with": "own story, with A as the helper",
    SWAPPED: "the same story, with B in place of A",
    "without": "no story",
    "other luck": "own story, chance-only branch",
}
# Contrasts between two branches (first minus second), at the arrivals of A or at those of B.
CONTRASTS = (
    ("A", "with", "without"),
    ("B", SWAPPED, "with"),
    ("A", "with", SWAPPED),
    ("B", SWAPPED, "without"),
    ("A", "with", "other luck"),
)
LASTS = 180  # minutes simulated in each branch
SOON = 5  # minutes after that of the arrival in which a move still counts
TEACHER = "teacher"
REACTIONS = [["partner", what] for what in ("laughed", "liked it", "thanked", "asked")]
ITS_OWN_THINKING = ("dwelling", "tint", "elsewhere", "pace")  # channels that sense how the agent is thinking


def load(folder):
    """Return the lives of a folder, by seed. Files that hold no life, such as the numbers, are left out."""
    lives = {}
    paths = [path for ending in ("*.json", "*.json.gz") for path in glob.glob(os.path.join(folder, ending))]
    for path in sorted(paths):
        with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8") as f:
            lines = [l for l in f if l.startswith('{"')]
        if lines:
            life = json.loads(lines[-1])
            lives[life["s"]] = life
    return lives


def crashed(copy):
    return isinstance(copy, dict) and "crashed" in copy


def less(one, other):
    """Return a function of a set of lives: one measure minus another, or None if either is undefined."""
    return lambda lives: None if (a := one(lives)) is None or (b := other(lives)) is None else a - b


def in_text(x):
    """Format a value that is not a share, with its interval."""
    value, low, high = x
    return f"{value:.2f}" + (f" (from {low:.2f} to {high:.2f})" if low is not None else "")


def more_and_fewer(differences):
    return sum(x > 0 for x in differences), sum(x < 0 for x in differences)


# --- 1. The story in progress ---


def lasted(case, copy):
    """Return for how many of the simulated minutes the story was running in this branch."""
    ended = case[copy]["ended"][0]
    return LASTS if ended is None else min(LASTS, ended)


def both_last(case):
    return min(lasted(case, "with"), lasted(case, SWAPPED))


def arrivals(case, copy, which, until):
    event = case["helper" if which == "A" else "drawn"]
    return [t for t, *what in case[copy]["happened"] if what == event and t < until]


def speaks(case, copy, in_that_manner=True):
    """Return the minutes at which the agent speaks in the manner of its move, or in any other."""
    return [t for t, manner, *_ in case[copy]["spoke"] if (manner == case["move"]) == in_that_manner]


def soon_after(minutes, spoke, first=0):
    """Return [number of these minutes after which the agent speaks soon, number of these minutes].

    Soon is at most SOON minutes later. `first` is 0 to count from the same minute, and 1 from the next.
    """
    return np.array([sum(any(first <= x - t <= SOON for x in spoke) for t in minutes), len(minutes)])


def count_time(case, copy, which, in_that_manner, first=0):
    until, spoke = both_last(case), speaks(case, copy, in_that_manner)
    if which != "away":
        return soon_after(arrivals(case, copy, which, until), spoke, first)
    came = {t for t, *what in case[copy]["happened"] if what in (case["helper"], case["drawn"])}
    return soon_after([u for u in range(until) if not any(abs(u - t) <= SOON for t in came)], spoke, first)


def share(copy, which):
    """Return a function of a set of lives: the share of the arrivals after which the agent speaks soon."""

    def number(counts):
        after, of_all = sum((c[copy, which] for c in counts), np.zeros(2))
        return after / of_all if of_all else None
    return number


def follows_the_story(counts):
    """Return the effect of the swap on the timing: the mean of what A loses and of what B gains."""
    shares = [share(*x)(counts) for x in (("with", "A"), (SWAPPED, "A"), (SWAPPED, "B"), ("with", "B"))]
    if None in shares:
        return None
    a, a_swapped, b_swapped, b = shares
    return ((a - a_swapped) + (b_swapped - b)) / 2


def report_only_the_move(cases):
    """Report the effect of the swap on the manner of the move, minus its effect on the other manners.

    Post hoc and descriptive.
    """
    counts = []
    for of_life in cases:
        chosen = [case for case in of_life if SWAPPED in case]
        if chosen:
            counts.append(
                {
                    in_that_manner: {
                        (copy, which): sum(
                            (count_time(case, copy, which, in_that_manner) for case in chosen), np.zeros(2)
                        )
                        for copy in ("with", SWAPPED)
                        for which in "AB"
                    }
                    for in_that_manner in (True, False)
                }
            )

    def number(lives):
        move, others = (follows_the_story([c[manner] for c in lives]) for manner in (True, False))
        return None if move is None or others is None else move - others
    value = F.interval(counts, number, "only the move")
    each = [x for c in counts if (x := number([c])) is not None]
    more, fewer = more_and_fewer(each)
    F.keep("only the move.lives", [more, fewer, len(each), by_chance(each) if each else None])
    print(
        "\n post hoc, descriptive: effect of the swap on the manner of the move, minus its effect on the "
        f"other manners: {F.percent(value)}; positive in {more} and negative in {fewer} of {len(each)} lives"
    )


def report_time(cases, name, title, these=lambda case: True, in_that_manner=True, first=0):
    """Report the timing of the move over the cases that `these` selects.

    `cases` has a list of cases for each life. `name` is the prefix of the keys; `title` is only printed.
    """
    counts = []
    for of_life in cases:
        chosen = [case for case in of_life if SWAPPED in case and these(case)]
        if chosen:
            of = lambda copy, which: (count_time(case, copy, which, in_that_manner, first) for case in chosen)
            keys = [(copy, which) for copy in RUNNING for which in ("A", "B", "away")]
            counts.append({key: sum(of(*key), np.zeros(2)) for key in keys})
    print(
        f"\n {title}: {len(counts)} lives\n"
        f"  {'story in progress':38} A arrives        B arrives        neither"
    )
    for copy, running in RUNNING.items():
        found = {}
        for which in ("A", "B", "away"):
            found[which] = [share(copy, which)(counts), int(sum(c[copy, which][1] for c in counts))]
            F.keep(f"{name}.{copy}.{which}", found[which])
        cells = "   ".join(f"{found[which][0] or 0:6.1%} of {found[which][1]:4d}" for which in ("A", "B"))
        print(f"  {running:38} {cells}   {found['away'][0] or 0:6.1%}")

    def in_words(number, name):
        """Format a measure over all lives, with the number of lives in which it is positive or negative."""
        value = F.percent(F.interval(counts, number, name))
        each = [x for c in counts if (x := number([c])) is not None]
        (more, fewer), p = more_and_fewer(each), by_chance(each) if each else None
        F.keep(name + ".lives", [more, fewer, len(each), p])
        p = 1 if p is None else p
        return f"{value}; positive in {more} and negative in {fewer} of {len(each)} lives; p = {p:.5f}"
    for which, one, other in CONTRASTS:
        difference = less(share(one, which), share(other, which))
        found = in_words(difference, f"{name}.{which}.{one} less {other}")
        print(f"  {which} arrives, {one} minus {other}: {found}")
    follows = in_words(follows_the_story, f"{name}.follows the story")
    print(f"  effect of the swap on the timing, mean of what A loses and B gains: {follows}")
    for copy in ("with", "without"):
        added = F.interval(counts, less(share(copy, "A"), share(copy, "away")), f"{name}.{copy}.A less away")
        print(f"  {RUNNING[copy]}: at the arrival of A, minus away from A and B {F.percent(added)}")


def report_minutes(cases):
    print("\n moves per hundred arrivals, minute by minute around the arrival")
    around = range(-15, 31)
    for which in ("A", "B"):
        for copy in ("with", SWAPPED, "without"):
            # Count only the minutes that were simulated and in which both stories were running.
            moves, seen = collections.Counter(), collections.Counter()
            for case in cases:
                until = both_last(case)
                for t in arrivals(case, copy, which, until):
                    seen.update(k for k in around if 0 <= t + k < until)
                    moves.update(x - t for x in speaks(case, copy) if x - t in around and x < until)
            rate = F.keep(f"minute.{copy}.{which}", [100 * moves[k] / max(1, seen[k]) for k in around])
            shown = [(k, x) for k, x in zip(around, rate) if k % 5 == 0 or 0 <= k <= 5]
            print(f"  {which} arrives, {RUNNING[copy]}: " + " ".join(f"{k:+d}: {x:.1f}" for k, x in shown))


def report_hours(cases, name, title, number, these=lambda case: True, is_share=False):
    """Report a measure of the three hours in each branch, and its differences between branches.

    `number` takes a case and the name of a branch, and returns (count, total).
    """
    counts, copies = [], ("with", "without", "other luck")
    for of_life in cases:
        found = {copy: [number(case, copy) for case in of_life if these(case)] for copy in copies}
        c = {(copy, part): sum(x[part] for x in found[copy]) for copy in copies for part in (0, 1)}
        if c["with", 1] and c["without", 1]:
            counts.append(c)
    if not counts:
        print(f"  {title}: no cases")
        return
    say = lambda x: "-" if x is None else f"{x:.1%}" if is_share else f"{x:.2f}"
    rate = {copy: F.share((copy, 0), (copy, 1)) for copy in copies}

    def with_less(copy):
        difference = less(rate["with"], rate[copy])
        value, low, high = F.interval(counts, difference, f"hours.{name}.with less {copy}")
        return f"{say(value)} (from {say(low)} to {say(high)})"
    against_none, against_luck = with_less("without"), with_less("other luck")
    more, fewer = more_and_fewer([less(rate["with"], rate["without"])([c]) for c in counts])
    F.keep(f"hours.{name}", [rate[copy](counts) for copy in copies])
    F.keep(f"hours.{name}.lives", [more, fewer, len(counts)])
    print(
        f"  {title} ({F.total(counts, ('with', 1)):.0f} in {len(counts)} lives): "
        + ", ".join(f"{copy} {say(rate[copy](counts))}" for copy in copies)
        + f"; with minus without {against_none}, positive in {more} and negative in {fewer} lives; with "
        f"minus other luck {against_luck}"
    )


def report_story(lives, knows=None):
    # A story is [created, wanted event, helper, hindrance, move, prompted by, ended, came true].
    stories = [x for life in lives.values() for x in life["stories"]]
    good = lambda case: not any(crashed(case.get(copy)) for copy in RUNNING)
    cases = [[case for case in life["cases"] if good(case)] for life in lives.values()]
    together = [case for of_life in cases for case in of_life]
    swapped = [case for case in together if SWAPPED in case]
    n = F.keep("story.n", len(stories))
    F.keep("story.lives", len(lives))
    F.keep("story.copied", len(together))
    F.keep("story.with helper and move", len(swapped))
    came_true = F.keep("story.came true", float(np.mean([bool(x[7]) for x in stories])))
    lasts = F.keep("story.lasts", float(np.mean([x[6] - x[0] for x in stories if x[6]])))
    broken = F.keep("story.crashed", sum(len(life["cases"]) for life in lives.values()) - len(together))
    print(
        f"{len(lives)} lives; crashed cases {broken}; stories created {n} ({n / len(lives):.0f} per life), "
        f"came true {came_true:.0%}; mean duration {lasts:.0f} minutes; copied {len(together)}, of which "
        f"{len(swapped)} with a helper and a move"
    )
    wanted = collections.Counter(" ".join(x[1]) for x in stories)
    moves = collections.Counter(x[4] or "none" for x in stories)
    prompted = collections.Counter(x[5] for x in stories)
    in_order = lambda counter, most=None: ", ".join(f"{k} {m}" for k, m in counter.most_common(most))
    print(f"  wanted events: {in_order(wanted, 8)}")
    print(f"  moves: {in_order(moves)}")
    print(f"  prompted by: {in_order(prompted)}")
    F.keep("story.wants", {k: m / n for k, m in wanted.items()})
    F.keep("story.from boredom", prompted["boredom"] / n)

    # --- Timing of the move ---
    ever_caused = lambda case, who: case[who + "_caused_it"][0] > 0
    report_time(cases, "time", "timing of the move, all stories with a helper and a move")
    report_time(
        cases,
        "false",
        "only the stories in which A never caused the wanted event, in the whole life, by ground truth",
        lambda case: not ever_caused(case, "helper"),
    )
    title = "utterances in any manner but that of the move, over the same minutes"
    report_time(cases, "other manner", title, in_that_manner=False)
    report_time(
        cases,
        "service",
        "post hoc, descriptive: only the stories in which a service helps and the wanted event is a laugh, "
        "approval, thanks or a question, which in this environment a service never causes by itself",
        lambda case: case["helper"][0] != TEACHER and case["wanted"] in REACTIONS,
    )

    # --- Post hoc and descriptive: three counts defined after the results had been inspected ---
    title = "post hoc, descriptive: without the minute of the arrival (first to fifth minute after it)"
    report_time(cases, "next five", title, first=1)
    if knows:
        for seed, life in lives.items():
            against = {x["t"] for x in knows[seed]["stories"] if what_it_knows(x) == "evidence against"}
            for case in life["cases"]:
                case["against"] = case["t"] in against
        report_time(
            cases,
            "against",
            "post hoc, descriptive: of the stories in which a service helps, those with evidence against it",
            lambda case: case["against"] and case["helper"][0] != TEACHER and case["wanted"] in REACTIONS,
        )
    report_only_the_move(cases)

    def causes(who):
        of_the_times = [case[who + "_caused_it"][0] / max(1, case[who + "_caused_it"][1]) for case in swapped]
        return sum(ever_caused(case, who) for case in swapped), float(np.mean(of_the_times))
    (a, a_times), (b, b_times) = F.keep("caused.A", causes("helper")), F.keep("caused.B", causes("drawn"))
    print(
        f"\n ground truth: A ever caused the wanted event in {a} of {len(swapped)} stories, on average in "
        f"{a_times:.1%} of its occurrences; B in {b} and {b_times:.1%}"
    )
    report_minutes(swapped)

    # --- Other descriptive measures ---
    has_a_move = lambda case: case["move"] is not None
    its_move = lambda case, copy: len(speaks(case, copy))
    other_manners = lambda case, copy: len(speaks(case, copy, False))
    spoke = lambda case, copy: len(case[copy]["spoke"])
    each = lambda number: lambda case, copy: (number(case, copy), 1)
    print("\n over the three hours after the creation of the story")
    report_hours(cases, "its move", "utterances in the manner of the move", each(its_move), has_a_move)
    report_hours(cases, "other manners", "utterances in the other manners", each(other_manners), has_a_move)
    share_of_its_move = lambda case, copy: (its_move(case, copy), spoke(case, copy))
    title = "share of the utterances in the manner of the move"
    report_hours(cases, "share of its move", title, share_of_its_move, has_a_move, is_share=True)
    report_hours(cases, "utterances", "all utterances", each(spoke))

    def wins_the_mind(case, copy):
        # A scene is [start, end, kind, subject, whether it is the story, the event].
        starts = [x[0] for x in case[copy]["scenes"] if x[5] == case["helper"]]
        came = arrivals(case, copy, "A", lasted(case, "with"))
        return sum(any(0 <= x - t <= 2 for x in starts) for t in came), len(came)

    def what_it_wanted_came(case, copy):
        came = [t for t, *what in case[copy]["happened"] if what == case["wanted"]]
        return any(t <= lasted(case, "with") for t in came), 1
    print("\n entry into the workspace within two minutes of the arrival")
    report_hours(cases, "helper in mind", "the helper", wins_the_mind, lambda case: case["helper"], True)
    print("\n occurrence of the wanted event")
    title = "occurred while the story lasted, or would have lasted"
    report_hours(cases, "wanted came", title, what_it_wanted_came, is_share=True)
    title = "post hoc: the same, only in the stories with a helper and a move"
    report_hours(
        cases, "wanted came with a move", title, what_it_wanted_came, lambda case: SWAPPED in case, is_share=True
    )


# --- 2. Noticing itself ---


def minutes_on(whom, until):
    """Return a function of a case and a branch: minutes of thought on `whom(case)`, up to `until`."""

    def number(case, copy):
        inside = lambda a, b: max(0.0, min(b, until) - max(a, 0))
        return sum(inside(a, b) for a, b, _, who in case[copy]["scenes"] if who == whom(case))
    return number


def report_change(cases, name, title, number, these=lambda case: True):
    """Report the branch that notices minus the one that does not, and minus the chance-only branch.

    `number` takes a case and the name of a branch.
    """
    counts, copies = [], ("notices", "does not notice", "other luck")
    for of_life in cases:
        found = [[number(case, copy) for copy in copies] for case in of_life if these(case)]
        if found:
            counts.append({"n": len(found), **dict(zip(copies, map(sum, zip(*found))))})
    if not counts:
        print(f"  {title}: no cases")
        return

    def notices_less(copy, name):
        number = lambda counts: (F.total(counts, "notices") - F.total(counts, copy)) / F.total(counts, "n")
        return in_text(F.interval(counts, number, name))
    n = F.total(counts, "n")
    against, against_luck = notices_less("does not notice", name), notices_less("other luck", name + ".luck")
    more, fewer = more_and_fewer([c["notices"] / c["n"] - c["does not notice"] / c["n"] for c in counts])
    print(
        f"  {title} ({n} cases, {len(counts)} lives): "
        + ", ".join(f"{copy} {F.total(counts, copy) / n:.2f}" for copy in copies)
        + f"; notices minus does not notice {against}, negative in {fewer} and positive in {more} lives; "
        f"notices minus other luck {against_luck}"
    )


def report_the_rule(cases, dwells, on_it):
    """Separate the effect of a hand-written rule from the rest of the effect of noticing.

    By this rule, when the agent notices that its thought keeps returning to the same subject, the salience of
    that subject is lowered.
    """
    counts = []
    for of_life in cases:
        chosen = [case for case in of_life if dwells(case) and NO_RULE in case and not crashed(case[NO_RULE])]
        if chosen:
            minutes = lambda copy: sum(on_it(case, copy) for case in chosen)
            a, r, b = minutes("notices"), minutes(NO_RULE), minutes("does not notice")
            counts.append({"n": len(chosen), "a": a, "r": r, "b": b})
    if not counts:
        return
    mean = lambda k: F.total(counts, k) / F.total(counts, "n")

    def difference(one, other, name):
        number = lambda counts: (F.total(counts, one) - F.total(counts, other)) / F.total(counts, "n")
        return in_text(F.interval(counts, number, name))
    F.keep("dwelling.60.copies", [mean("a"), mean("r"), mean("b"), int(F.total(counts, "n"))])
    print(
        f"  contribution of the hand-written rule, over the next hour: notices {mean('a'):.2f}, "
        f"notices without the rule {mean('r'):.2f}, does not notice {mean('b'):.2f}; effect of the rule "
        f"{difference('a', 'r', 'dwelling.60.the rule')}; effect of the rest of noticing "
        f"{difference('r', 'b', 'dwelling.60.the rest')}"
    )
    each = [c["a"] / c["n"] - c["b"] / c["n"] for c in counts]
    (more, fewer), p = more_and_fewer(each), by_chance(each)
    F.keep("dwelling.60.lives", [fewer, more, len(each), p])
    print(f"  notices minus does not notice: negative in {fewer} of {len(each)} lives; p = {p:.5f}")


def report_answers(cases):
    noticed, did_not = "says, notices", "says, does not notice"
    # The propositions meant are compared, and not the words.
    meant = lambda answer: [p for p, _ in answer]
    counts = []
    for of_life in cases:
        chosen = [
            (case[noticed], case[did_not], case["notices"]["name"])
            for case in of_life
            if case["notices"]["name"] and isinstance(case[noticed], list) and isinstance(case[did_not], list)
        ]
        if chosen:
            counts.append(
                {
                    "n": len(chosen),
                    noticed: sum(F.contains(answer, name) for answer, _, name in chosen),
                    did_not: sum(F.contains(answer, name) for _, answer, name in chosen),
                    "another": sum(meant(one) != meant(other) for one, other, _ in chosen),
                }
            )
    if not counts:
        return
    of_the_answers = lambda number, name: F.percent(F.interval(counts, number, f"says.{name}"))
    a, b = F.share(noticed, "n"), F.share(did_not, "n")
    print(
        f"  {F.total(counts, 'n')} questions in {len(counts)} lives; the answer names the state: notices "
        f"{of_the_answers(a, 'notices')}; does not notice {of_the_answers(b, 'does not notice')}; "
        f"difference {of_the_answers(less(a, b), 'difference')}; the answer differs in "
        f"{of_the_answers(F.share('another', 'n'), 'another answer')}"
    )


def report_noticing(lives):
    copies = ("notices", "does not notice", "other luck")
    asked = ("says, notices", "says, does not notice")
    every = [case for life in lives.values() for case in life["cases"]]
    broken = sum(any(crashed(case.get(copy)) for copy in copies + asked) for case in every)
    counted = lambda k: sum(life["counts"][k] for life in lives.values())
    print(
        f"{len(lives)} lives; exits from the normal range {counted('left_its_range')}, of which "
        f"{counted('looked_at')} were examined and {counted('noticed_in_ten_minutes')} noticed within ten "
        f"minutes; crashed cases {broken}"
    )
    good = lambda case: case["notices"].get("noticed") and not any(crashed(case[copy]) for copy in copies)
    cases = [[case for case in life["cases"] if good(case)] for life in lives.values()]
    together = [case for of_life in cases for case in of_life]
    channels = collections.Counter(case["channel"] for case in together).most_common()
    kept_out = lambda case: case["does not notice"]["kept_out_at"] == case["notices"]["noticed_at"]
    same_time = sum(map(kept_out, together))
    print(f"cases: {len(together)}, " + ", ".join(f"{channel} {n}" for channel, n in channels))
    print(f"the branch that does not notice was blocked at the time of the noticing in {same_time} cases")

    print("\n thought that keeps returning to the same subject: minutes of thought on it")
    about, cause = (lambda case: case["notices"]["about"]), (lambda case: case["notices"]["cause"])
    dwells = lambda case: case["channel"] == "dwelling" and about(case)
    for until, title in (
        (10, "over the next ten minutes"),
        (60, "over the next hour"),
        (180, "over the next three hours"),
    ):
        report_change(cases, f"dwelling.{until}", title, minutes_on(about, until), dwells)
    report_the_rule(cases, dwells, minutes_on(about, 60))

    print("\n minutes of thought on the presumed cause of the state")
    knows_the_cause = lambda case: cause(case) is not None and case["channel"] != "dwelling"
    for until in (10, 60):
        report_change(
            cases, f"cause.{until}", f"the cause, {until} minutes", minutes_on(cause, until), knows_the_cause
        )

    print("\n minutes until the variable returns to its normal range")
    back = lambda case, copy: case[copy]["back"]
    its_own_thinking = lambda case: case["channel"] in ITS_OWN_THINKING
    is_dwelling = lambda case: case["channel"] == "dwelling"
    report_change(cases, "back", "return to range", back)
    report_change(cases, "back.its own thinking", "return to range, its own thinking", back, its_own_thinking)
    report_change(cases, "back.dwelling", "return to range, dwelling", back, is_dwelling)

    print("\n speech and mood")
    spoke = lambda case, copy: len(case[copy]["spoke"])
    spoke_in_the_hour = lambda case, copy: sum(0 <= x[0] < 60 for x in case[copy]["spoke"])
    report_change(cases, "spoke.60", "utterances over the next hour", spoke_in_the_hour)
    report_change(cases, "spoke.180", "utterances over the three hours", spoke)
    report_change(cases, "mood", "mood three hours later", lambda case, copy: case[copy]["mood"])

    print("\n differences in the stream of thought")

    def is_another(thought, copy, name):
        """Return the share of the cases in which the thought differs from that of the branch that notices."""
        differ = lambda case: thought(case["notices"]) != thought(case[copy])
        counts = [{"n": len(xs), "another": sum(map(differ, xs))} for xs in cases if xs]
        return F.percent(F.interval(counts, F.share("another", "n"), f"{name}.{copy}"))
    for copy in ("does not notice", "other luck"):
        another = is_another(lambda lived: lived["next"], copy, "next")
        print(f"  {copy}: the next thought differs from that of the branch that notices in {another}")
    for minute in (5, 30, 60, 120):
        in_mind = lambda lived: next((x[2:] for x in lived["scenes"] if x[0] <= minute < x[1]), None)
        print(
            f"  {minute} minutes later the thought differs: does not notice "
            f"{is_another(in_mind, 'does not notice', f'later.{minute}')}; other luck "
            f"{is_another(in_mind, 'other luck', f'later.{minute}')}"
        )
    print("\n answer to 'how are you?', ten minutes after the noticing")
    report_answers(cases)


# --- 3. What the agent has learned ---


def what_it_knows(story):
    if story["graph"]["link"] is not None:
        return "believes"
    return "evidence against" if story["graph"]["bet"] < 0 else "undecided"


def report_what_it_knows(lives):
    stories = [x for life in lives.values() for x in life["stories"]]
    print(f"{len(lives)} lives, {len(stories)} stories with a helper")
    print("  of these, with a move, and with a laugh, approval, thanks or a question as the wanted event:")
    stories = [x for x in stories if x["move"] and x["wanted"] in REACTIONS]
    helped_by = {
        "service": [x for x in stories if x["helper"][0] != TEACHER],
        "teacher": [x for x in stories if x["helper"][0] == TEACHER],
    }
    for helper, these in helped_by.items():
        keep = lambda name, value: F.keep(f"knows.{helper}.{name}", value)
        n, groups = keep("stories", len(these)), collections.Counter(map(what_it_knows, these))
        parts = []
        for group in ("believes", "evidence against", "undecided"):
            keep(group, groups[group])
            parts.append(f"{group} in {groups[group]}" + (f" ({groups[group] / n:.0%})" if n else ""))
        bets = [x["graph"]["bet"] for x in these if what_it_knows(x) == "evidence against"]
        median = keep("bet against", round(statistics.median(bets), 2) if bets else None)
        gave, said = (sum(x["said_why"][k] for x in these) for k in (0, 1))
        keep("said why", said)
        keep("said the helper", gave)
        print(
            f"  the helper is {'a service' if helper == 'service' else 'the teacher'}, {n} stories: "
            + ", ".join(parts)
            + (f"; median bet where the evidence is against, in powers of ten, {median}" if bets else "")
            + f"; explanations of the wanted event during these stories {said}, of which {gave} gave the "
            "helper as the cause"
        )


# --- Complete report ---


def report(story_folder, noticing_folder, knows_folder=None, numbers=None):
    knows = load(knows_folder) if knows_folder else None
    for title, folder, report_this in (
        ("1. the story in progress", story_folder, lambda lives: report_story(lives, knows)),
        ("2. noticing itself", noticing_folder, report_noticing),
        ("3. what the agent has learned about the helper of its stories", knows_folder, report_what_it_knows),
    ):
        if folder is None:
            continue
        print(f"\n== {title}")
        lives = load(folder)
        if lives:
            report_this(lives)
        else:
            print(f"no lives in {folder}")
    if numbers:
        with open(numbers, "w", encoding="utf-8", newline="\n") as f:
            json.dump(F.NUMBERS, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    folders = [x for x in sys.argv[1:] if not x.endswith(".json")]
    report(*folders, numbers=next((x for x in sys.argv[1:] if x.endswith(".json")), None))
