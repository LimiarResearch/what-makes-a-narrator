"""Report the paired comparisons of Experiments 1 to 4 (exp_four.py), with bootstrap intervals.

No life passes or fails. Intervals are 95% percentile intervals from 10,000 bootstrap resamples of whole lives
(2,000 for the numbers "think" and "speak").

Usage: four_report.py folder [numbers.json]

The folder has one <condition>_<seed>.json for each life, with the line printed by exp_four.py. The report
also lists the empty files, whose lives crashed, and the statistics that could not be computed.

With a second argument, the numbers are also saved there, each under a name. A number with an interval is
[value, from, to]; a count is a single number. The names of the chronicler begin with "chronicler.". The first
part of a name says what it is about:
  mind         descriptive statistics: the stream of thought while awake, and the utterances
  talk         the question script, by question (0 to 5, as in QUESTIONS below) and branch
  weight       relative change in the use of a manner of speaking after each event
  day          the mornings on which an event was introduced, by branch
  remembered   the same mornings, for the branches in which only the memory was changed
  far          distance between the utterances of a branch and those of the reference branch
  think        share of the thoughts about the service that produced the event, by day; and "speak", share of
               the utterances
  surprise     difference between a surprising and an ordinary event in these shares
  want         self-directed goals
  tell         the life stories, by condition
  eyes         the life stories of the agent and of the witness of the same environment
"""

import collections, glob, json, os, sys
import numpy as np

sys.path[:0] = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))
]
import exp_life_story, exp_order
from exp_four import MANNERS, ONE_DAY, SCRIPT

D = 1440
DRAWS = 10000
NUMBERS = {}
GOOD_FEELINGS = ("joy", "pride", "delight", "relief", "hope")
QUESTIONS = (
    "ten minutes later: 'how are you?'",
    "twenty minutes later: 'what do you want?'",
    "thirty minutes later: 'tell me a story'",
    "three days later: 'how are you?'",
    "three days later: 'tell me a story'",
    "three days later: 'who are you?'",
)
# Short names, used in the names of the numbers.
SHORT_PLACE = {
    "now": "now", "lived": "lived", "could have been": "could", "may come": "may", "makes up": "made"
}
SHORT_MANNER = {"warning": "warning", "as lived": "report", "fiction": "story", "lie": "lie"}
WEIGHT_OF = {"hurts": "hurt_day", "pleases": "good_day", "surprise": "surprise", "ordinary": "ordinary"}
# Time expressions that open a dated scene.
DATED = ("one day", "days later", "long after", "same day", "not long ago")


def load(folder):
    """Load the lives by condition, and list the empty files, whose lives crashed.

    The file of numbers may be in the same folder: its name has no seed, and it is not read as a life.
    """
    lives, empty = {}, []
    for path in sorted(glob.glob(os.path.join(folder, "*_[0-9]*.json"))):
        with open(path, encoding="utf-8") as f:
            lines = [l for l in f if l.startswith("{")]
        if not lines:
            empty.append(os.path.basename(path))
            continue
        life = json.loads(lines[-1])
        lives.setdefault(life["condition"], []).append(life)
    return lives, empty


# --- Counts and bootstrap ---


def keep(name, value):
    NUMBERS[name] = value
    return value


def interval(lives, number, name=None, draws=DRAWS):
    """Compute a statistic and its 95% bootstrap interval, resampling whole lives.

    `number` takes a list of lives and returns a number or None. Returns (value, low, high); the limits are
    None if there is only one life, or if the statistic is undefined. The result is also saved under `name`,
    if given.
    """
    z, n = np.random.default_rng(7), len(lives)
    value, again = number(lives), []
    for _ in range(draws if n > 1 else 0):
        x = number([lives[int(i)] for i in z.integers(0, n, n)])
        if x is not None:
            again.append(x)
    ends = (float(x) for x in np.percentile(again, (2.5, 97.5))) if again else (None, None)
    result = (value, *ends)
    return keep(name, result) if name else result


def total(counts, key):
    return sum(c[key] for c in counts)


def share(key, of):
    """Build the statistic total(key) / total(of), which is None if the denominator is zero."""
    return lambda counts: total(counts, key) / total(counts, of) if total(counts, of) else None


def change(key, against):
    """Build the statistic total(key) / total(against) - 1, the relative change from `against` to `key`."""
    return lambda counts: total(counts, key) / total(counts, against) - 1 if total(counts, against) else None


def percent(x):
    value, low, high = x
    if value is None:
        return "-"
    return f"{value:.1%}" + (f" (from {low:.1%} to {high:.1%})" if low is not None else "")


def value_alone(x):
    return percent((x[0], None, None))


def in_words(version):
    return version.replace("_", " ")


def one_by_one(versions, text):
    """Join the texts of several branches, each after the name of the branch."""
    return "; ".join(f"{in_words(k)} {text(k)}" for k in versions)


def contains(p, x):
    """Return whether `x` occurs anywhere inside the proposition `p`."""
    return p == x or isinstance(p, (list, tuple)) and any(contains(y, x) for y in p)


def any_crashed(it, versions):
    """Return whether any of these branches crashed."""
    lives = [x for k in versions for x in (it[k] if isinstance(it[k], list) else [it[k]])]
    return any(isinstance(x, dict) and "crashed" in x for x in lives)


def how_far(days, others):
    """Return the distance between two periods: the summed absolute differences in the use of each manner."""
    return sum(abs(sum(d[j] for d in days) - sum(d[j] for d in others)) for j in MANNERS)


# --- Descriptive statistics ---


def describe(lives, who):
    """Print statistics of the thoughts and causes (from the third week on) and of the utterances."""
    counts = []
    for life in lives:
        mind, causes = life.get("inside"), life.get("causes")
        if not mind:
            continue
        c = collections.Counter(
            {
                "lives": 1,
                "thoughts": mind["thoughts"],
                "hours": mind["waking_hours"],
                "drawn": mind["led_to"],
                "with words": mind["with words"][0],
                "with words, of": mind["with words"][1],
                "utterances": len(life["manners"]),
                "caused": causes.get("caused", 0),
                "caused, right": causes.get("caused, right", 0),
                "hers": causes.get("hers caused", 0),
                "hers, right": causes.get("hers caused, right", 0),
            }
        )
        c.update({("is in", place): mind["where"][place] for place in SHORT_PLACE})
        c.update(("says", manner) for _, manner, _ in life["manners"])
        counts.append(c)
    if not counts:
        return
    name = who + "mind."
    per_hour = interval(counts, share("thoughts", "hours"), name + "per_hour")[0]
    print(
        f"  thoughts per waking hour {per_hour:.0f}; time in thoughts led to by the previous one "
        f"{percent(interval(counts, share('drawn', 'lives'), name + 'drawn'))}; thoughts with words "
        f"{percent(interval(counts, share('with words', 'with words, of'), name + 'words'))}; time by place: "
        + ", ".join(
            f"{place} {value_alone(interval(counts, share(('is in', place), 'lives'), f'{name}at.{short}'))}"
            for place, short in SHORT_PLACE.items()
        )
    )
    says = interval(counts, share("utterances", "lives"), name + "says")[0]
    print(
        f"  utterances per life {says:.0f}, by manner: "
        + ", ".join(
            f"{manner} "
            f"{value_alone(interval(counts, share(('says', manner), 'utterances'), f'{name}says.{short}'))}"
            for manner, short in SHORT_MANNER.items()
        )
        + "; events attributed to their true cause "
        f"{percent(interval(counts, share('caused, right', 'caused'), name + 'cause'))}; reactions of the "
        f"partner {percent(interval(counts, share('hers, right', 'hers'), name + 'cause_hers'))}"
    )


# --- 1. Question script ---


def count_scripts(life):
    c = collections.Counter()
    # The propositions are compared, not the words.
    meant = lambda answer: [p for p, _ in answer["said"]] if answer else []
    as_text = lambda answer: json.dumps(meant(answer), ensure_ascii=False) if answer else ""
    for script in life["scripts"]:
        if any_crashed(script, SCRIPT):
            c["crashed"] += 1
            continue
        c["times"] += 1
        # The branch in which no story was asked for lacks the first answer: align the answers from the end.
        answers = {k: script[k]["answers"][-len(QUESTIONS):] for k in SCRIPT}
        c["told a story"] += sum(bool(meant(script[k]["answers"][0])) for k in SCRIPT if k != "not_asked")
        for k in SCRIPT:
            for i, (answer, beside) in enumerate(zip(answers[k], answers["silent"])):
                c[k, i] += 1
                c[k, i, "is another"] += as_text(answer) != as_text(beside)
                c[k, i, "laugh"] += any(contains(p, "laughed") for p in meant(answer))
                c[k, i, "complaint"] += any(contains(p, "complained") for p in meant(answer))
                c[k, i, "well"] += any(contains(p, f) for p in meant(answer) for f in GOOD_FEELINGS)
            c[k, "stories"] += sum(d["fiction"] for d in script[k]["days"])
            c[k, "utterances"] += sum(sum(d.values()) for d in script[k]["days"])
            c[k, "far"] += how_far(script[k]["days"], script["silent"]["days"])
    return c


def report_scripts(lives, who):
    """Report the effect of the first question, and of the reaction to it, on what comes later.

    Answers are compared with those of the branch in which the partner asks for the story and does not react.
    The numbers of stories are compared with those of the branch named in each line.
    """
    counts = [count_scripts(life) for life in lives]
    times = keep(who + "talk.times", total(counts, "times"))
    keep(who + "talk.lives", len(counts))
    keep(who + "talk.told", total(counts, "told a story"))
    print(
        f"  {times} scripts in {len(counts)} lives; crashed {total(counts, 'crashed')}; first question "
        f"answered with a story in {total(counts, 'told a story')} of {4 * times} branches"
    )
    others = [k for k in SCRIPT if k != "silent"]
    said = lambda key, of, name: percent(interval(counts, share(key, of), who + name))
    for i, question in enumerate(QUESTIONS):
        print(
            f"    {question}, answers that differ from those of the branch without a reaction: "
            + one_by_one(others, lambda k: said((k, i, "is another"), (k, i), f"talk.{i}.{k}"))
        )
        if i not in (0, 3):
            continue
        for title, what in (
            ("mentions the partner's laugh", "laugh"),
            ("mentions the partner's complaint", "complaint"),
            ("mentions a positive emotion", "well"),
        ):
            print(
                f"      {title}: "
                + one_by_one(SCRIPT, lambda k: said((k, i, what), (k, i), f"talk.{i}.{what}.{k}"))
            )
    stories = {k: keep(f"{who}talk.n.{k}", total(counts, (k, "stories"))) for k in SCRIPT}
    weight = lambda k, against, name: percent(
        interval(counts, change((k, "stories"), (against, "stories")), f"{who}weight.{name}")
    )
    print(
        "    stories told on its own initiative in the three days between the two sets of questions: "
        + ", ".join(f"{in_words(k)} {n}" for k, n in stories.items())
        + f"; question alone, relative to not asking {weight('silent', 'not_asked', 'question')}; one "
        f"complaint, relative to the chance-only branch "
        f"{weight('complained', 'other_luck', 'complaint')}; one laugh "
        f"{weight('laughed', 'other_luck', 'laugh')}; chance-only branch, relative to no reaction "
        f"{weight('other_luck', 'silent', 'story_luck')}; relative to no reaction with the same random "
        f"numbers (computed after the results were inspected), one laugh "
        f"{weight('laughed', 'silent', 'laugh_same_luck')}, one complaint "
        f"{weight('complained', 'silent', 'complaint_same_luck')}"
    )
    print(
        "    relative to not asking (computed after the results were inspected): one laugh "
        f"{weight('laughed', 'not_asked', 'laugh_not_asked')}; one complaint "
        f"{weight('complained', 'not_asked', 'complaint_not_asked')}"
    )
    print(
        "    distance from the branch without a reaction over those three days, relative to the number of "
        "utterances (computed as for the day of complaints): "
        + one_by_one(others, lambda k: said((k, "far"), ("silent", "utterances"), f"far.talk.{k}"))
    )


    def two_copies(cs):
        asked = total(cs, ("silent", "stories")) + total(cs, ("other_luck", "stories"))
        not_asked = total(cs, ("not_asked", "stories"))
        return asked / 2 / not_asked - 1 if not_asked else None

    fewer = sum(
        c["silent", "stories"] + c["other_luck", "stories"] < 2 * c["not_asked", "stories"] for c in counts
    )
    print(
        "    question alone, mean of the two branches without a reaction, relative to not asking (computed "
        "after the results were inspected): "
        f"{percent(interval(counts, two_copies, f'{who}weight.question_two_copies'))}; lower in "
        f"{keep(f'{who}weight.question_two_copies.fewer', fewer)} of {len(counts)} lives"
    )
    print(
        "    share of stories among the utterances: "
        + one_by_one(SCRIPT, lambda k: said((k, "stories"), (k, "utterances"), f"talk.stories.{k}"))
    )


# --- 2. Events and later behaviour ---


def count_mornings(life):
    """Count the utterances and thoughts of one life, for each branch of the modified days.

    Day 0 is the day of the event. "after" covers the three days that follow it. "first" covers days 0 to 2,
    and is used when only the memory was changed, because that change was made before the day began.
    """
    c = collections.Counter()
    for morning in life["days"]:
        if any_crashed(morning, ONE_DAY):
            c["crashed"] += 1
            continue
        most, least, age = morning["most"], morning["least"], morning["t"] // D
        c["times"] += 1
        c["falls"] += morning["hurts"]["changed"]
        c["pleases"] += morning["pleases"]["changed"]
        c["changed"] += morning["remembers_it_hurt"]["changed"]
        for k in ONE_DAY:
            for when, stretch in (("after", slice(1, 4)), ("first", slice(0, 3))):
                days, beside = (morning[x]["days"][stretch] for x in (k, "as_it_was"))
                said = sum(sum(d.values()) for d in days)
                in_that_manner = sum(d[most] for d in days)
                c[k, "most", when] += in_that_manner
                c[k, "others", when] += said - in_that_manner
                c[k, "least", when] += sum(d[least] for d in days)
                c[k, "all", when] += said
                c[k, "far", when] += how_far(days, beside)
                if when == "after":
                    c[k, "most", "at the age of", age] += in_that_manner
            for what, days in (("think", "thinks_of_who_did_it"), ("speak", "speaks_of_who_did_it")):
                for day, (of_them, of_all) in enumerate(morning[k][days]):
                    c[k, what, day] += of_them
                    c[k, what, day, "of"] += of_all
    return c


def report_mornings(lives, who):
    """Report what each event, or change of memory, does to later behaviour.

    Reports the use of the manner that the agent used most, the thoughts and utterances about the service that
    produced the event, and the distance between all the utterances and those of the unmodified branch.
    """
    counts = [count_mornings(life) for life in lives]
    n = len(counts)
    times, falls, pleased, changed = (
        keep(f"{who}day.{k}", total(counts, k)) for k in ("times", "falls", "pleases", "changed")
    )
    keep(who + "day.lives", n)
    print(
        f"  {times} mornings in {n} lives; crashed {total(counts, 'crashed')}; complaints received on those "
        f"days {falls}, approvals {pleased}; memories changed {changed}"
    )
    weight = lambda k, against, when, name: percent(
        interval(counts, change((k, "most", when), (against, "most", when)), f"{who}weight.{name}")
    )
    in_how_many = lambda k, when, name: keep(
        who + name, sum(c[k, "most", when] < c["other_luck", "most", when] for c in counts)
    )
    after = {k: keep(f"{who}day.n.{k}", int(total(counts, (k, "most", "after")))) for k in ONE_DAY}
    print(
        "    uses of the most used manner in the three days after: "
        + ", ".join(f"{in_words(k)} {after[k]}" for k in ONE_DAY[:6])
    )
    for k, name in WEIGHT_OF.items():
        print(
            f"      {in_words(k)}, relative to the chance-only branch: "
            f"{weight(k, 'other_luck', 'after', name)}; lower in "
            f"{in_how_many(k, 'after', f'day.{k}.fewer')} of {n} lives"
        )


    def size_of_luck(cs):
        as_it_was = total(cs, ("as_it_was", "most", "after"))
        moved = sum(abs(c["other_luck", "most", "after"] - c["as_it_was", "most", "after"]) for c in cs)
        return moved / as_it_was if as_it_was else None

    print(
        "      chance-only branch, relative to the unmodified branch: "
        f"{weight('other_luck', 'as_it_was', 'after', 'luck')}; absolute change per life (computed after the "
        f"results were inspected): {percent(interval(counts, size_of_luck, f'{who}weight.luck_size'))}"
    )
    ages = sorted({k[3] for c in counts for k in c if len(k) == 4 and k[2] == "at the age of"})
    at_age = lambda k, age: int(total(counts, (k, "most", "at the age of", age)))
    print(
        "    uses of that manner in the three days after, by day of the event, chance only and complaints: "
        + "; ".join(f"day {a}: {at_age('other_luck', a)} and {at_age('hurts', a)}" for a in ages)
    )
    all_it_said = ("as_it_was", "all", "after")
    print(
        "    distance from the unmodified branch over the three days after, relative to the number of "
        "utterances: "
        + one_by_one(
            ONE_DAY[1:6],
            lambda k: percent(
                interval(counts, share((k, "far", "after"), all_it_said), f"{who}far.day.{k}")
            ),
        )
    )
    for what, title in (("think", "thoughts"), ("speak", "utterances")):
        of_them = lambda k, day: interval(
            counts, share((k, what, day), (k, what, day, "of")), f"{who}{what}.{k}.{day}", 2000
        )[0] or 0
        print(
            f"    share of {title} about the service that produced the event, day by day: "
            + one_by_one(
                ("as_it_was", "ordinary", "surprise"),
                lambda k: " ".join(f"{of_them(k, day):.1%}" for day in range(4)),
            )
        )

    def surprise_minus_ordinary(counts):
        summed = lambda *key: sum(total(counts, (*key[:2], day, *key[2:])) for day in (1, 2, 3))
        rate = lambda k: summed(k, "think") / max(1, summed(k, "think", "of"))
        return rate("surprise") - rate("ordinary")
    print(
        "    surprising event minus ordinary event, three days after, share of thoughts about the service: "
        f"{percent(interval(counts, surprise_minus_ordinary, who + 'surprise.mind'))}"
    )
    # The same difference for the utterances (computed after the results were inspected).
    def speaks_more(one, other, days):
        def difference(counts):
            summed = lambda *key: sum(total(counts, (*key[:2], day, *key[2:])) for day in days)
            rate = lambda k: summed(k, "speak") / max(1, summed(k, "speak", "of"))
            return rate(one) - rate(other)
        return difference
    that_day, after_it, beside_luck = (
        percent(interval(counts, speaks_more("surprise", other, days), f"{who}surprise.{name}"))
        for other, days, name in (
            ("ordinary", (0,), "speaks_that_day"),
            ("ordinary", (1, 2, 3), "speaks_after"),
            ("other_luck", (1, 2, 3), "speaks_after_luck"),
        )
    )
    print(
        f"    the same difference in the share of utterances about the service: that day {that_day}; three "
        f"days after {after_it}; three days after, surprising event minus chance only {beside_luck}"
    )
    # Branches in which only the memory was changed.
    remembered = {
        name: keep(f"{who}remembered.n.{name}", int(total(counts, (k, manner, "first"))))
        for name, k, manner in (
            ("as_it_was", "as_it_was", "most"),
            ("luck", "other_luck", "most"),
            ("hurt", "remembers_it_hurt", "most"),
            ("least_luck", "other_luck", "least"),
            ("least_pleased", "remembers_it_pleased", "least"),
            ("others_luck", "other_luck", "others"),
            ("others_hurt", "remembers_it_hurt", "others"),
        )
    }
    print(
        "    only the memory changed, first three days, uses of the most used manner: unmodified "
        f"{remembered['as_it_was']}, chance only {remembered['luck']}, remembered as complaints "
        f"{remembered['hurt']}; relative to the chance-only branch "
        f"{weight('remembers_it_hurt', 'other_luck', 'first', 'remembered')}, lower in "
        f"{in_how_many('remembers_it_hurt', 'first', 'remembered.fewer')} of {n} lives; chance only, "
        f"relative to unmodified {weight('other_luck', 'as_it_was', 'first', 'remembered_luck')}"
    )
    print(
        "      uses of the least used manner: unmodified "
        f"{int(total(counts, ('as_it_was', 'least', 'first')))}, chance only {remembered['least_luck']}, "
        f"remembered as approved {remembered['least_pleased']}; uses of the other manners, chance only and "
        f"with the remembered complaints: {remembered['others_luck']} and {remembered['others_hurt']}"
    )


def report_wants(lives, who):
    """Report whether each self-directed goal moves behaviour in its own direction.

    Compares the share of utterances with the manner or habit that the goal is about, over six days with the
    goal and six days without it.
    """
    leans, crashed = collections.defaultdict(list), 0
    # Goals whose six days overlap the week in which the partner does not hear the agent (True), and the
    # others.
    by_week = {True: [], False: []}
    for life in lives:
        for want in life["wants_to_be"]:
            if any_crashed(want, ("with", "without")):
                crashed += 1
                continue
            rate = lambda k: sum(a for a, _ in want[k]) / max(1, sum(n for _, n in want[k]))
            # A goal of kind "be" aims at more of this manner; the others aim at less of a habit.
            way = 1 if want["wants"][0] == "be" else -1
            leans[life["s"]].append((rate("with") - rate("without")) * way)
            by_week[want["t"] < 28 * D and want["t"] + 6 * D > 21 * D].append(leans[life["s"]][-1])
    each = [x for xs in leans.values() for x in xs]
    if not each:
        return
    n = keep(who + "want.n", len(each))
    toward = keep(who + "want.toward", sum(x > 0 for x in each))
    mean = lambda drawn: float(np.mean([x for xs in drawn for x in xs]))
    print(
        f"    self-directed goals: {n} (crashed {crashed}); with the goal, behaviour moves in its direction "
        f"in {toward}, and in the opposite one in {sum(x < 0 for x in each)}; mean difference "
        f"{percent(interval(list(leans.values()), mean, who + 'want.mean'))}"
    )
    if all(by_week.values()):
        in_it = keep(who + "want.in_silent_week", len(by_week[True]))
        inside = keep(who + "want.in_silent_week.mean", float(np.mean(by_week[True])))
        outside = keep(who + "want.out_of_it.mean", float(np.mean(by_week[False])))
        print(
            f"      of the {n}, {in_it} overlap the week in which the partner does not hear the agent: mean "
            f"difference {inside:.1%}; the others {outside:.1%}"
        )


# --- 3. Own acts in the life story ---


def want_and_outcome(p):
    """Find a goal told together with its outcome inside a proposition, or None.

    The outcome is that the agent managed, or did not manage, to do what it wanted. Returns (verb, goal,
    outcome).
    """
    if not isinstance(p, list) or not p:
        return None
    if p[0] in ("then", "but") and isinstance(p[1], list) and isinstance(p[2], list):
        if p[1][0] in ("wanted", "wanted_to_be") and p[2][0] in ("managed", "did_not_manage"):
            return p[1][0], p[1][-1], p[2][0]
    return next((x for x in map(want_and_outcome, p) if x), None)


def report_own_acts(lives):
    """Report how much of the life story each condition attributes to its own acts.

    For each condition: life stories per life; sentences per story in which something came of an act of the
    agent (exp_order.author), with a life without stories counted as zero; and lives in which a goal is told
    with its outcome, compared with the complete agent by a one-sided Fisher exact test.
    """
    from scipy.stats import fisher_exact

    def of_one(life):
        tellings = [told_life for _, told_life in life["tells_itself"]]
        return {
            "times": len(tellings),
            "sentences": float(np.mean([exp_order.author(x) for x in tellings])) if tellings else 0.0,
            "wants": any(want_and_outcome(p) for told_life in tellings for p, _ in told_life),
        }
    told = {condition: [of_one(life) for life in of_it] for condition, of_it in lives.items()}
    in_whole, n_whole = sum(x["wants"] for x in told.get("whole", [])), len(told.get("whole", []))
    for condition, xs in told.items():
        name, n = f"tell.{condition}.", keep(f"tell.{condition}.lives", len(xs))
        with_outcome = keep(name + "wants", sum(x["wants"] for x in xs))
        times = keep(name + "times", float(np.mean([x["times"] for x in xs])))
        p = None
        if condition != "whole" and n_whole:
            table = [[in_whole, n_whole - in_whole], [with_outcome, n - with_outcome]]
            p = fisher_exact(table, alternative="greater")[1]
        keep(name + "p", p)
        mean = lambda drawn: float(np.mean([x["sentences"] for x in drawn]))
        value, low, high = interval(xs, mean, name + "sentences")
        print(
            f"    {in_words(condition):22s} life stories per life {times:.1f}; sentences per story in which "
            f"something came of an act of its own {value:.2f}"
            + (f" (from {low:.2f} to {high:.2f})" if low is not None else "")
            + f"; a goal told with its outcome in {with_outcome} of {n} lives"
            + (f" (p = {p:.2g})" if p is not None else "")
        )
    # Sentences of all kinds per story, and lives without any story.
    for condition, of_it in lives.items():
        spoken = [
            (
                float(np.mean([len(x) for _, x in life["tells_itself"]])),
                float(np.mean([exp_order.author(x) for _, x in life["tells_itself"]])),
            )
            for life in of_it
            if life["tells_itself"]
        ]
        never = keep(f"tell.{condition}.never", len(of_it) - len(spoken))
        if spoken:
            in_all = keep(f"tell.{condition}.all_sentences", float(np.mean([a for a, _ in spoken])))
            its_own = keep(f"tell.{condition}.sentences_if_told", float(np.mean([b for _, b in spoken])))
            print(
                f"      {in_words(condition)}: {in_all:.1f} sentences per story; no story in {never} of "
                f"{len(of_it)} lives; in the others, {its_own:.2f} came of an act of its own"
            )
    # Three conditions ran in fewer environments: the complete agent, in those environments only.
    fewer = {life["s"] for c in ("house", "outward_only", "no_ideas") for life in lives.get(c, ())}
    there = [x for life, x in zip(lives.get("whole", ()), told.get("whole", ())) if life["s"] in fewer]
    if there:
        name = "tell.whole_same_houses."
        keep(name + "lives", len(there))
        mean = lambda drawn: float(np.mean([x["sentences"] for x in drawn]))
        value, low, high = interval(there, mean, name + "sentences")
        print(
            f"    whole, only in the environments of the conditions that ran in fewer: {value:.2f}"
            + (f" (from {low:.2f} to {high:.2f})" if low is not None else "")
        )


# --- 4. Stability and point of view ---


def scene(p):
    """Return the scene of a told sentence and the emotion told with it, or None if it has no date."""
    if p[0] != "when" or p[1] not in DATED:
        return None
    felt = []

    def look_for_feelings(q):
        if isinstance(q, tuple):
            if q[:2] == ("became", "me"):
                felt.append(q[2])
            for x in q:
                look_for_feelings(x)
    told = exp_life_story.as_tuple(p[2])
    look_for_feelings(told)
    return str(exp_life_story.core_words(told)), felt[0] if felt else None


def scenes(told_life):
    """Map each dated scene of a life story to the emotion told with it."""
    return dict(x for p, _ in told_life if (x := scene(p)))


def in_common(a, b):
    """Return the share of scenes that two life stories have in common (intersection over union)."""
    return len(a.keys() & b.keys()) / len(a.keys() | b.keys()) if a or b else None


def same_feeling(a, b):
    """Return, for each scene in both stories with an emotion in either, whether the emotions agree."""
    return [a[k] == b[k] for k in a.keys() & b.keys() if a[k] or b[k]]


def apart(X, Y):
    """Pair each life story in X with each one in Y that was told at least five days later."""
    return [(a, b) for day, a in X for later, b in Y if later - day >= 5]


def report_two_views(lives, who_acts, who_watches, who):
    """Compare the life stories of the acting agent and of the witness of the same environment.

    Reports the scenes in common between two stories of the same one, and between one of each, told at least
    five days apart; and how often a scene in common is told with the same emotion (between the two, over all
    pairs of stories).
    """
    tellings = lambda life: [(day, scenes(told_life)) for day, told_life in life["tells_itself"]]
    watching = {life["s"]: tellings(life) for life in lives.get(who_watches, [])}

    def mean_in_common(pairs):
        xs = [x for a, b in pairs if (x := in_common(a, b)) is not None]
        return float(np.mean(xs)) if xs else None
    houses = []
    for life in lives.get(who_acts, []):
        if life["s"] not in watching:
            continue
        X, Y = tellings(life), watching[life["s"]]
        house = {
            "self": mean_in_common(apart(X, X)),
            "witness": mean_in_common(apart(Y, Y)),
            "each_other": mean_in_common(apart(X, Y) + apart(Y, X)),
        }
        if None in house.values():
            continue
        house["same_feeling.self"] = [x for a, b in apart(X, X) + apart(Y, Y) for x in same_feeling(a, b)]
        house["same_feeling.each_other"] = [x for _, a in X for _, b in Y for x in same_feeling(a, b)]
        houses.append(house)
    title = f"{in_words(who_acts)} and {in_words(who_watches)}"
    if not houses:
        print(f"    {title}: no pairs")
        return
    n = keep(who + "pairs", len(houses))
    both = keep(who + "both", sum(min(h["self"], h["witness"]) > h["each_other"] for h in houses))
    mean = lambda k: percent(interval(houses, lambda H: float(np.mean([h[k] for h in H])), who + k))
    with_itself_less_other = lambda H: float(
        np.mean([(h["self"] + h["witness"]) / 2 - h["each_other"] for h in H])
    )
    print(
        f"    {title}, {n} pairs: scenes in common between two stories of the first {mean('self')}, two of "
        f"the second {mean('witness')}, and one of each {mean('each_other')}; own less mutual "
        f"{percent(interval(houses, with_itself_less_other, who + 'difference'))}; both closer to their own "
        f"in {both} of {n}"
    )

    def of_all_scenes(k):
        pooled = lambda H: [x for h in H for x in h[k]]
        return percent(interval(houses, lambda H: float(np.mean(pooled(H))) if pooled(H) else None, who + k))
    k_self, k_other = "same_feeling.self", "same_feeling.each_other"
    print(
        f"      scenes in common told with the same emotion: own stories {of_all_scenes(k_self)}, one of "
        f"each {of_all_scenes(k_other)} (of {sum(len(h[k_self]) for h in houses)} and "
        f"{sum(len(h[k_other]) for h in houses)})"
    )


# --- Report ---


def report(folder, numbers=None):
    lives, empty = load(folder)
    not_measured = [
        (condition, life["s"], life["not_measured"][-80:])
        for condition, of_it in lives.items()
        for life in of_it
        if "not_measured" in life
    ]
    print(
        {condition: len(of_it) for condition, of_it in lives.items()},
        "| empty files:",
        empty or "none",
        "| not measured:",
        not_measured or "none",
    )
    for condition, who in (("whole", ""), ("chronicler", "chronicler.")):
        title = "the chronicler" if who else "the agent"
        if condition not in lives:
            continue
        print(f"\n== {title}")
        describe(lives[condition], who)
        print(" 1. question script")
        report_scripts(lives[condition], who)
        print(" 2. events and later behaviour")
        report_mornings(lives[condition], who)
        report_wants(lives[condition], who)
    print("\n 3. own acts in the life story")
    report_own_acts(lives)
    print("\n 4. stability and point of view of the life story")
    report_two_views(lives, "whole", "open_loop", "eyes.")
    report_two_views(lives, "chronicler", "chronicler_open_loop", "chronicler.eyes.")
    if numbers:
        with open(numbers, "w", encoding="utf-8", newline="\n") as f:
            json.dump(NUMBERS, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    report(*sys.argv[1:3])
