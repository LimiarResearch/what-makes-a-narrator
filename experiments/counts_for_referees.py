"""Further post hoc counts, made with all the results inspected. They are descriptive and decide nothing.

speech    Total speech after a day of complaints, a day of approval, or a remembered week of complaints: uses
          of the affected manner, and of the other three together, over three days, in the chance-only branch
          and in the branch with the event; relative change of the total, with its interval; and number of
          lives in which it falls
moved     Effect of each of these events on the use of the affected manner, with the autobiography minus
          without it, in the 12 environments in which both were run, with a jackknife interval (Student's t)
weight    Mean weight of the good memory: the number of remembered reactions that it changes
words     Share of the utterances that are false as the partner can understand them. The words state no time:
          the partner takes each event to be its last occurrence, if that was within a day, and in a chain
          each event as coming before the next. (audit_lies.py checks the minute that the agent remembers, and
          does not say)
causes    Share of right causes, for the events of the services and for those of the partner
its own   Attribution of the partner's reactions by a simple rule, against that of the agent. By the rule, a
          reaction is to the agent if it comes in the minute after one of its utterances. The discovery of a
          lie is left out
taste     Number of lives in which, asked who it is on the last day, the agent says that the partner does not
          like stories; and the same among the lives in which the partner's taste for stories has its highest
          value
place     Share of the events that, with the history shuffled, keep their hour and change only with their day:
          the arrivals, departures and questions of the partner, and the changes in the team. Counted in the
          lives in order
silent    Of the stories in progress copied with a helper and a move, how many fall in the week in which the
          partner does not hear the agent; and, in them, after how many arrivals of the helper the agent makes
          its move, with the story and without it
borrowed  Of the goals taken from another life, how many are the same as those that its own life asked for

Usage: counts_for_referees.py results numbers.json

The numbers are added to those already in the file. Only files of this repository are read.
"""

import collections, concurrent.futures, glob, json, os, sys
import numpy as np
from scipy.stats import t as student

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import counts_after_opening as C, exp_life_story as m8, present_report as present

DAY, ME, PARTNER = C.DAY, C.ME, C.PARTNER
# Days counted after each event: from the day after it, or from the same morning for the remembered week.
EVENTS = {"hurts": slice(1, 4), "pleases": slice(1, 4), "remembers_it_hurt": slice(0, 3)}
SILENT_WEEK = range(21, 28)


def lives(folder, condition):
    """Return {seed: result} for one condition, from the line that the program printed for each life."""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, condition + "_*.json"))):
        name, seed = os.path.basename(f)[:-5].rsplit("_", 1)
        if name == condition and seed.isdigit():  # leaves out "history_and_words" when reading "history"
            with open(f, encoding="utf-8") as g:
                out[int(seed)] = json.loads([l for l in g if l.startswith("{")][-1])
    return out


def records(results, lot):
    """Yield the raw records of the complete agent, one life at a time."""
    for f in C.lives(os.path.join(results, lot, "raw"))["whole"].values():
        yield C.read(f)


def with_interval(of_each, number):
    """Return a value with its 95% jackknife interval, leaving out one life at a time (Student's t)."""
    n, value = len(of_each), number(of_each)
    without = np.array([number(of_each[:i] + of_each[i + 1:]) for i in range(n)])
    half = student.ppf(0.975, n - 1) * float(np.sqrt((n - 1) / n * ((without - without.mean()) ** 2).sum()))
    return [value, value - half, value + half]


def moved(results):
    whole = lives(os.path.join(results, "four-comparisons"), "whole")
    bare = lives(os.path.join(results, "autobiography"), "no_autobiography")
    found, both = {}, sorted(set(whole) & set(bare))
    for event, days in EVENTS.items():
        def uses(life):
            touched = lambda copy: sum(day[m["most"]] for m in life["days"] for day in m[copy]["days"][days])
            return touched(event), touched("other_luck")
        pairs = [(uses(whole[seed]), uses(bare[seed])) for seed in both]
        change = lambda xs: sum(a for a, _ in xs) / sum(b for _, b in xs) - 1
        found[f"moved.{event}"] = with_interval(
            pairs, lambda ps: change([x for x, _ in ps]) - change([y for _, y in ps])
        )
    return found


def weight(results):
    whole = lives(os.path.join(results, "four-comparisons"), "whole").values()
    changed = [m["remembers_it_pleased"]["changed"] for life in whole for m in life["days"]]
    return {"weight_of.good_memory": [float(np.mean(changed)), len(changed)]}


def speech(results):
    whole, found = lives(os.path.join(results, "four-comparisons"), "whole"), {}
    for event, days in EVENTS.items():
        of_each = []
        for life in whole.values():
            c = collections.Counter()
            for morning in life["days"]:
                for copy in ("other_luck", event):
                    for day in morning[copy]["days"][days]:
                        for manner, times in day.items():
                            c[copy, "touched" if manner == morning["most"] else "others"] += times
            of_each.append(c)
        total = lambda copy, cs: sum(c[copy, "touched"] + c[copy, "others"] for c in cs)
        change = lambda cs: total(event, cs) / total("other_luck", cs) - 1
        found[f"speech.{event}.total"] = with_interval(of_each, change)
        for part in ("touched", "others"):
            found[f"speech.{event}.{part}"] = [sum(c[copy, part] for c in of_each) for copy in ("other_luck", event)]
        found[f"speech.{event}.fewer"] = [sum(total(event, [c]) < total("other_luck", [c]) for c in of_each), len(of_each)]
    return found


def words(results):
    of, false = collections.Counter(), collections.Counter()
    for life in records(results, "four-comparisons"):
        when = collections.defaultdict(list)
        seen = {(t, who, what) for t, who, what, _ in life["happened"]} | {tuple(x) for x in life["perceived"]}
        for t, who, what in sorted(seen):
            when[who, what].append(t)
        for said in life["utterances"]:
            if said["motive"] == "was_asked":
                continue
            until, happened = said["t"], True
            for _, who, what in reversed(said["about"]):
                last = max((t for t in when.get((who, what), ()) if t <= until), default=None)
                if last is None or last < said["t"] - DAY:
                    happened = False
                else:
                    until = last
            of[said["manner"]] += 1
            false[said["manner"]] += not happened
    return {f"words.{C.MANNER_OF.get(k, k).replace(' ', '_')}": [false[k], of[k]] for k in of}


def causes(results):
    of, right = collections.Counter(), collections.Counter()
    for life in records(results, "four-comparisons"):
        happened, true = life["happened"], collections.defaultdict(list)
        for t, who, what, cause in happened:
            true[t, who, what].append(None if cause is None else tuple(happened[cause][:3]))
        gave = {position: cause for position, cause, *_ in life["said because"]}
        for position, (t, who, what) in enumerate(life["perceived"]):
            if t < C.O.SINCE_WORDS or who in (ME, "clock") or (t, who, what) not in true:
                continue
            if (who == PARTNER and what in C.REACTIONS) or None in true[t, who, what]:
                continue
            cause = gave.get(position)
            whose = "partner" if who == PARTNER else "services"
            of[whose] += 1
            right[whose] += bool(cause) and cause[1] != "clock" and tuple(cause) in true[t, who, what]
    return {f"cause_of.{k}": [right[k], of[k]] for k in of}


def its_own(results):
    c = collections.Counter()
    for life in records(results, "four-comparisons"):
        spoke = {said["t"] for said in life["utterances"]}
        mine = {said["number"] for said in life["utterances"]}
        took = {tuple(said["took as its own"][:3]) for said in life["utterances"] if said["took as its own"]}
        for t, who, what, cause in life["happened"]:
            if who == PARTNER and what in C.O.REACTIONS[:6]:
                was = cause in mine
                c["to it"] += was
                for name, says in (("rule", t - 1 in spoke), ("agent", (t, who, what) in took)):
                    c[name] += says
                    c[name, "right"] += says and was
    return {f"own_rule.{k}": [c[k, "right"], c[k]] for k in ("rule", "agent")} | {
        f"own_rule.{k}_of_all": [c[k, "right"], c["to it"]] for k in ("rule", "agent")
    }


def taste(results):
    found, folder = {}, os.path.join(results, "order-of-life")
    likes = {}
    for f in C.lives(os.path.join(folder, "raw"))["whole"].values():
        life = C.read(f)
        likes[life["seed"]] = life["taste"]["fiction"]
    most = max(likes.values())
    for condition in ("whole", "history"):
        says = {}
        for part in ("order", "confirm"):
            for seed, life in lives(os.path.join(folder, part), condition).items():
                told = [m8.as_tuple(p) for p, _ in life["ages"][-1]["who"]]
                says[seed] = any(p[0] == "dislikes_hearing_of" and p[1] == PARTNER and p[-1] == "a_story" for p in told)
        loves = [seed for seed in says if likes[seed] == most]
        found[f"no_stories.{condition}"] = [sum(says.values()), len(says)]
        found[f"no_stories.{condition}_loves"] = [sum(says[seed] for seed in loves), len(loves)]
    return found


def place(results):
    kept = of = 0
    for life in records(results, "order-of-life"):
        for _, who, what, _ in life["happened"]:
            if who != ME:
                of += 1
                kept += who == PARTNER and what in ("arrived", "left", "asked") or what in ("moved in", "moved out")
    return {"in_place.history": [kept, of]}


def silent(results):
    cases = [
        case for life in present.load(os.path.join(results, "present", "story")).values() for case in life["cases"]
        if present.SWAPPED in case
    ]
    quiet = [case for case in cases if case["t"] // DAY in SILENT_WEEK]
    found = {"silent.stories": [len(quiet), len(cases)]}
    for copy in ("with", "without"):
        after, of = sum(present.count_time(case, copy, "A", True) for case in quiet)
        found[f"silent.{copy}"] = [int(after), int(of)]
    return found


def borrowed(results):
    goals = [
        goal for life in lives(os.path.join(results, "autobiography"), "goals_of_another").values()
        for which in ("day", "phase") for goal in life["goals"][which] if len(goal) > 5
    ]
    return {"borrowed.same": [sum(list(goal[5]) == [goal[1], goal[2]] for goal in goals), len(goals)]}


ALL = (speech, moved, weight, words, causes, its_own, taste, place, silent, borrowed)


def main(results, numbers):
    with concurrent.futures.ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        found = [(count.__name__, pool.submit(count, results)) for count in ALL]
        found = [(name, x.result()) for name, x in found]
    kept = json.load(open(numbers, encoding="utf-8")) if os.path.exists(numbers) else {}
    for name, x in found:
        print(name.replace("_", " "))
        for k, v in x.items():
            print(f"  {k:32s} " + (f"{v[0]:+.1%} [{v[1]:+.1%}, {v[2]:+.1%}]" if len(v) == 3
                                   else f"{v[0]} by chance only, {v[1]} with the event"
                                   if k.endswith(("touched", "others")) else f"{v[0]:.2f}, mean over {v[1]}"
                                   if isinstance(v[0], float) else f"{v[0]} of {v[1]} ({v[0] / v[1]:.1%})"))
        kept |= x
    json.dump(kept, open(numbers, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
