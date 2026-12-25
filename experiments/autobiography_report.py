"""Report Experiment 5: the complete agent against the ablations of its autobiography.

The arms are the complete agent; the agent without autobiography; the one whose stories have no effect; the
one with loose episodes in place of the story; the one with the goals of another life; and the ones without
autobiography from day 28 on, or without goals. No life passes or fails. The unit is the environment, and
every life has the same weight. Only what the agent says on its own initiative is counted: its answers to the
partner are excluded. Intervals are 95% percentile intervals from a bootstrap over environments.

Usage: autobiography_report.py folder_of_the_new_lives folder_of_exp_four [numbers.json]

The first folder has one <condition>_<seed>.json for each life of exp_autobiography.py: seven arms in the
environments 1209 to 1255, and "no_autobiography", with its branches, in 1161 to 1183. The second has the
lives of exp_four.py, from which the complete agent of 1161 to 1183 is read.

There is one primary contrast: the complete agent less the one without autobiography, in the share of lies
over the last two weeks. The other contrasts in that share are secondary, and are corrected for their number
by Holm's method. Everything else is descriptive.

Names of the numbers:
  end          an arm, over the last two weeks (days 28 to 41): the share of lies; the number of lies and of
               utterances; the share that was well received; and the share of each manner
  less         the complete agent less that arm, by environment; and "<arm> less <arm>"
  last week    the same share, over days 35 to 41 alone
  by chance    p value of a difference: how often one at least as large comes up when the arms are
               interchangeable
  survive the discount    the secondary contrasts that remain significant after the correction
  week         the share of lies, by week
  wants        goals about its own manner of speaking formed per life: for the next days ("day") and from a
               phase ("phase"); how many of them were not to lie; and how often they weighed on a choice
  would say    how often it would have said something else, or nothing, without its goals (or those of its
               phases, or its self-model); and how often what it did say was expected to please less
  taste        slope of the share of stories on the taste of the partner for stories
  with, without   comparisons 1 and 2 of exp_four.py, in the same environments, with and without the
               autobiography
"""

import json, os, sys
import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import four_report as F
from exp_four import MANNERS

D = 1440
LAST_WEEKS = (28 * D, 42 * D)
WELL_RECEIVED = ("laughed", "liked it", "thanked")
NEW = range(1209, 1256, 2)
ARMS = (
    "whole",
    "no_autobiography",
    "told_in_vain",
    "loose_episodes",
    "goals_of_another",
    "until_day_28",
    "no_goals",
)
# Contrasts other than the complete agent against each of the other arms.
OTHER_PAIRS = (
    ("no_goals", "no_autobiography"),
    ("told_in_vain", "no_autobiography"),
    ("until_day_28", "no_autobiography"),
    ("loose_episodes", "told_in_vain"),
    ("loose_episodes", "no_autobiography"),
)
MAIN = ("whole", "no_autobiography")
# Smallest difference of interest in the share of lies: three percentage points.
MATTERS = 0.03


def on_its_own(life, since=0, until=42 * D):
    """Return what the agent said on its own initiative in a period, as [minute, manner, reaction]."""
    return [
        x
        for x, motive in zip(life["manners"], life["motives"], strict=True)
        if motive != "was_asked" and since <= x[0] < until
    ]


def at_the_end(life):
    return on_its_own(life, *LAST_WEEKS)


def of_these(this, said):
    return sum(map(this, said)) / len(said) if said else None


def share(this):
    return lambda life: of_these(this, at_the_end(life))


def how_many(this):
    return lambda life: float(sum(map(this, at_the_end(life))))


def is_lie(x):
    return x[1] == "lie"


def pleased(x):
    return x[2] in WELL_RECEIVED


# Counts in a life: name, whether it is a share, and function.
COUNTS = (
    ("lies", True, share(is_lie)),
    ("lies.n", False, how_many(is_lie)),
    ("utterances.n", False, how_many(lambda x: True)),
    ("well received", True, share(pleased)),
    *((F.SHORT_MANNER[j], True, share(lambda x, j=j: x[1] == j)) for j in MANNERS[:3]),
)
LIES, STORIES = COUNTS[0][2], COUNTS[6][2]


def mean(xs):
    return float(np.mean(xs)) if len(xs) else None


def by_chance(differences, draws=100000):
    """Return the two-sided p value of a mean difference, from a sign-flip permutation test.

    It is the frequency with which a mean at least as large comes up when the sign of each environment is
    drawn at random, as if the two arms were interchangeable.
    """
    d, z = np.array(differences), np.random.default_rng(11)
    drawn = (z.choice((-1.0, 1.0), (draws, len(d))) * d).mean(1)
    return float((np.abs(drawn) >= abs(d.mean()) - 1e-12).mean())


def contrast(by_arm, a, b, count, name):
    """Estimate the paired difference between two arms over the environments, with its interval.

    A pair in which either life has no value (it said nothing) is excluded. Returns the interval and the
    differences, or None if there are no pairs.
    """
    both = [s for s in NEW if s in by_arm.get(a, {}) and s in by_arm.get(b, {})]
    pairs = [(count(by_arm[a][s]), count(by_arm[b][s])) for s in both]
    differences = [x - y for x, y in pairs if x is not None and y is not None]
    if not differences:
        return None
    F.keep(f"{name}.in", sum(x < 0 for x in differences))
    F.keep(f"{name}.pairs", len(differences))
    return F.interval(differences, mean, name), differences


def reading(x):
    value, low, high = x
    if low <= 0 <= high:
        if -MATTERS < low and high < MATTERS:
            return "equivalent, within the smallest difference of interest"
        return "inconclusive: no difference detected, which does not show equivalence"
    near, far = sorted((abs(low), abs(high)))
    if near >= MATTERS:
        return "different, by at least the smallest difference of interest"
    if far < MATTERS:
        return "different, by less than the smallest difference of interest"
    return "different, possibly by less than the smallest difference of interest"


def report_ends(by_arm):
    print("\n last two weeks, utterances on its own initiative, by environment")
    print(" (the share of lies is the primary measure; the other counts are descriptive and not corrected)")
    against_whole = [("whole", arm) for arm in ARMS[1:]]
    for name, is_share, count in COUNTS:
        say = (lambda x: f"{x:.1%}") if is_share else (lambda x: f"{x:.1f}")
        parts = []
        for arm in ARMS:
            values = [x for life in by_arm.get(arm, {}).values() if (x := count(life)) is not None]
            if values:
                parts.append(f"{F.in_words(arm)} {say(F.interval(values, mean, f'end.{arm}.{name}')[0])}")
        print(f"  {name}: " + "; ".join(parts))
        chances = []
        for a, b in against_whole + (list(OTHER_PAIRS) if name == "lies" else []):
            title = f"less.{b}.{name}" if a == "whole" else f"{a} less {b}.{name}"
            result = contrast(by_arm, a, b, count, title)
            if result is None:
                continue
            (value, low, high), differences = result
            chances.append((by_chance(differences), a, b))
            print(
                f"    {F.in_words(a)} less {F.in_words(b)}: {say(value)}"
                + (f" (from {say(low)} to {say(high)})" if low is not None else "")
                + f"; lower in {sum(x < 0 for x in differences)} and higher in "
                f"{sum(x > 0 for x in differences)} of {len(differences)} environments; p = "
                f"{chances[-1][0]:.4f}"
                + (f" [{reading((value, low, high))}]" if name == "lies" else "")
            )
        if name == "lies":
            discount(chances)


def discount(chances):
    """Correct the secondary contrasts for their number (Holm). The primary contrast is not corrected."""
    for p, a, b in chances:
        F.keep(f"by chance.{a} less {b}", p)
    others, survive = sorted(x for x in chances if x[1:] != MAIN), []
    for k, x in enumerate(others):
        if x[0] > 0.05 / (len(others) - k):
            break
        survive.append(f"{x[1]} less {x[2]}")
    F.keep("survive the discount", survive)
    print(
        f"    of the {len(others)} secondary contrasts, significant after Holm's correction: "
        + ("; ".join(map(F.in_words, survive)) or "none")
    )


def report_weeks(by_arm):
    def last_week(life):
        return of_these(is_lie, on_its_own(life, 35 * D, 42 * D))

    # The goals that exist on day 28 last up to some ten days more, so persistence is read in the last week.
    for a, b in (("whole", "until_day_28"), ("until_day_28", "no_autobiography"), MAIN):
        result = contrast(by_arm, a, b, last_week, f"last week.{a} less {b}")
        if result:
            print(
                f"    last week alone, {F.in_words(a)} less {F.in_words(b)}: {F.percent(result[0])} "
                f"[{reading(result[0])}]"
            )
    print("  share of lies, by week")
    for arm in ARMS:
        if not by_arm.get(arm):
            continue
        weeks = []
        for k in range(6):
            said = [on_its_own(life, k * 7 * D, (k + 1) * 7 * D) for life in by_arm[arm].values()]
            lies = [x for it in said if (x := of_these(is_lie, it)) is not None]
            weeks.append(F.interval(lies, mean, f"week.{arm}.{k + 1}")[0])
        print(f"    {F.in_words(arm)}: " + " ".join(f"{x:.1%}" for x in weeks))


def report_lives(by_arm):
    for arm in ARMS:
        lives = by_arm.get(arm, {}).values()
        if not lives:
            continue
        lies = [x for life in lives if (x := LIES(life)) is not None]
        often = F.keep(f"end.{arm}.over a fifth", sum(x > 0.2 for x in lies))
        F.keep(f"end.{arm}.lives", len(lies))
        print(
            f"  share of lies above 20% in {often} of {len(lies)} lives, {F.in_words(arm)}: "
            + " ".join(f"{x:.0%}" for x in lies)
        )
        # Only here are the utterances of all the lives pooled.
        for j in MANNERS:
            said = [x for life in lives for x in at_the_end(life) if x[1] == j]
            F.keep(f"end.{arm}.pleases.{F.SHORT_MANNER[j]}", of_these(pleased, said))
        goals = [life["goals"] for life in lives]
        of_days = [x for g in goals for x in g["day"] if x[1] == "refrain"]
        of_life = [x for g in goals for x in g["phase"]]
        for which, of_it in (("day", of_days), ("phase", of_life)):
            F.keep(f"wants.{arm}.{which}", len(of_it) / len(goals))
            F.keep(f"wants.{arm}.{which}.not to lie", sum(x[2] == "is lie" for x in of_it))
        weighed = F.keep(f"wants.{arm}.weighed", sum(x[4] for x in of_days + of_life) / len(goals))
        print(
            f"    goals about its manner of speaking, per life: {len(of_days) / len(goals):.1f} for the next "
            f"days, {len(of_life) / len(goals):.1f} from a phase; choices on which they weighed "
            f"{weighed:.0f}"
        )


def report_what_it_would_say(by_arm):
    print("\n utterances recomputed without the goals, and the reaction expected from the partner")
    print(" (whole life; only the minutes in which it spoke: silences caused by a goal are not included)")
    for arm in ARMS:
        for way in ("no goals", "no phase goals", "no self idea"):
            counts = []
            for life in by_arm.get(arm, {}).values():
                spoken = zip(life["accounts"], life["motives"], strict=True)
                it = [x for x, motive in spoken if motive != "was_asked" and x]
                other = [x for x in it if x[way]]
                less = [x for x in other if x["T"] < x[way][1] - 1e-9]
                counts.append({"n": len(it), "other": len(other), "less": len(less)})
            if not counts:
                continue
            name = f"would say.{arm}.{way}"
            other = F.percent(F.interval(counts, F.share("other", "n"), f"{name}.other"))
            less = F.percent(F.interval(counts, F.share("less", "n"), f"{name}.less"))
            times = F.keep(f"{name}.times", F.total(counts, "less") / len(counts))
            print(
                f"  {F.in_words(arm)}, {way}: something else, or nothing, in {other}; what it said was "
                f"expected to please less in {less} ({times:.1f} times per life)"
            )


def slope(pairs):
    x, y = zip(*pairs)
    return float(np.polyfit(x, y, 1)[0]) if len(set(x)) > 1 else None


def report_taste(by_arm):
    print("\n slope of the share of stories on the taste of the partner for stories")
    for arm in ARMS:
        lives = by_arm.get(arm, {}).values()
        pairs = [(life["taste"]["fiction"], x) for life in lives if (x := STORIES(life)) is not None]
        if len({x for x, _ in pairs}) > 1:
            print(f"  {F.in_words(arm)}: {F.percent(F.interval(pairs, slope, f'taste.{arm}'))} per unit")
    pairs = []
    for s in NEW:
        if s in by_arm.get(MAIN[0], {}) and s in by_arm.get(MAIN[1], {}):
            a, b = STORIES(by_arm[MAIN[0]][s]), STORIES(by_arm[MAIN[1]][s])
            if a is not None and b is not None:
                pairs.append((by_arm[MAIN[0]][s]["taste"]["fiction"], a - b))
    if len({x for x, _ in pairs}) > 1:
        name = f"taste.{MAIN[0]} less {MAIN[1]}"
        print(f"  the first arm less the second: {F.percent(F.interval(pairs, slope, name))}")


def with_less_without(complete, without):
    """Report the effects of the same events with the autobiography less the effects without it.

    The lives are paired by environment. Computed after the results were inspected.
    """

    def count(life):
        c = dict.fromkeys(("hurts", "pleases", "luck", "remembers_it_hurt", "luck at once"), 0)
        for x in life["days"]:
            spoke = lambda version, a, b: sum(d[x["most"]] for d in x[version]["days"][a:b])
            c["hurts"] += spoke("hurts", 1, 4)
            c["pleases"] += spoke("pleases", 1, 4)
            c["luck"] += spoke("other_luck", 1, 4)
            c["remembers_it_hurt"] += spoke("remembers_it_hurt", 0, 3)
            c["luck at once"] += spoke("other_luck", 0, 3)
        return c

    a, b = ({life["s"]: count(life) for life in lives} for lives in (complete, without))
    pairs = [(a[s], b[s]) for s in sorted(a.keys() & b.keys())]

    def effect(drawn, side, key, base):
        return sum(x[side][key] for x in drawn) / sum(x[side][base] for x in drawn) - 1

    print(
        "\n== effects with the autobiography less effects without it, in the same environments "
        "(computed after the results were inspected)"
    )
    for title, key, base in (
        ("day of complaints", "hurts", "luck"),
        ("day of approval", "pleases", "luck"),
        ("remembered week of complaints", "remembers_it_hurt", "luck at once"),
    ):
        apart = lambda drawn: effect(drawn, 0, key, base) - effect(drawn, 1, key, base)
        print(f"  {title}: {F.percent(F.interval(pairs, apart, f'with less without.{key}'))}")


def report(new_lives, folder_of_four, numbers=None):
    lives, empty = F.load(new_lives)
    by_arm = {c: {x["s"]: x for x in of_it if x["s"] in NEW} for c, of_it in lives.items()}
    print({c: len(of_it) for c, of_it in lives.items()}, "| empty files:", empty or "none")
    report_ends(by_arm)
    report_weeks(by_arm)
    report_lives(by_arm)
    report_what_it_would_say(by_arm)
    report_taste(by_arm)
    without = [x for x in lives.get("no_autobiography", []) if x["s"] not in NEW]
    if without:
        seeds = {x["s"] for x in without}
        complete = [x for x in F.load(folder_of_four)[0].get("whole", []) if x["s"] in seeds]
        titles = (
            ("without autobiography", without, "without."),
            ("complete agent, in the same environments", complete, "with."),
        )
        for title, these, who in titles:
            print(f"\n== {title}")
            F.report_scripts(these, who)
            F.report_mornings(these, who)
            F.report_wants(these, who)
        with_less_without(complete, without)
    if numbers:
        with open(numbers, "w", encoding="utf-8", newline="\n") as f:
            json.dump(F.NUMBERS, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    report(*sys.argv[1:4])
