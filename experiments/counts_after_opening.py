"""Post hoc counts, defined after the results had been inspected. They are descriptive and decide nothing.

acts    Accuracy of the acts told in the life stories. When the agent tells that a reaction of the partner
        came from something it had said ("I told you that the release finished and then you liked it"), the
        episode is true if there is an utterance of its own, no later than the day after the telling, in that
        manner and about that event, to which the partner did give that reaction. Further counts:
          distinct   the same episode told on several nights is counted once
          own        without the lies that were found out, since in those the partner itself says what it
                     found out
          elsewhere  the same episodes against the record of each other life, which gives the chance level
          lessons    what the agent says it has learned ("I learned that when I lie, you find out
                     everything"). It is true if, up to that day, the reaction followed that manner more often
                     than the other manners
links   Accuracy of the links told in the dated scenes, about itself and about the others, at four ages: in
        how many the one thing came from the other, within a day and a half of that date, and in how many the
        effect is the discovery of a lie. This recomputes from the record a count of exp_life_story.py that
        has a known error: it scores as false every "I told you this and you found out everything". That file
        is kept as it is, so that a life simulated again gives the numbers that were recorded
causes  Ceiling of the share of right causes with the history shuffled: of the events that had a cause and
        reached the agent from the third week on, the share whose cause had reached it before, and the median
        delay in minutes
lies    Median, over the lives of Experiment 5, of the share of lies in what the agent says on its own
        initiative over the last two weeks. The paper gives the mean, which a few lives can move

All but the last read the raw records, which hold the ground truth. Evaluation only; not available to the
agent.

Usage: counts_after_opening.py acts folder_of_raw_records numbers.json
       counts_after_opening.py links folder_of_raw_records numbers.json
       counts_after_opening.py causes folder_of_raw_records numbers.json
       counts_after_opening.py lies results/autobiography numbers.json

The numbers are added to those already in the file.
"""

import collections, glob, gzip, json, os, sys
import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import exp_life_story as m8, exp_order as O

DAY, ME, PARTNER = O.D, O.M.ME, O.M.PARTNER
REACTIONS = O.REACTIONS[:7]
FIFTH_FROM = 1209  # first seed of the 24 environments of Experiment 5
CONFIRMED_FROM = 1329  # first seed of the 12 environments of the confirmation of Experiment 7
MANNER_OF = {"warned": "warning", "told": "as lived", "made up a story": "fiction", "lied": "lie"}


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def lives(folder):
    """Return {condition: {seed: path}} for the raw records of a folder."""
    found = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.json.gz"))):
        condition, seed = os.path.basename(f)[: -len(".json.gz")].rsplit("_", 1)
        if seed.isdigit():
            found.setdefault(condition, {})[int(seed)] = f
    return found


def reactions_to(life):
    """Return the reactions that the partner gave to each utterance of the agent (ground truth).

    The keys are the numbers of the utterances in the record.
    """
    came = collections.defaultdict(set)
    # The utterances of the witness do not reach the partner: those in its record are of the acting agent.
    if not life["condition"].endswith("open_loop"):
        for _, who, what, cause in life["happened"]:
            if who == PARTNER and cause is not None:
                came[cause].add(what)
    return came


def says(said, act):
    """Return whether an utterance matches the act told: the same manner, about the same event.

    An act told as a story of its own (`told_own_story`) names neither, and any utterance matches it.
    """
    if act[0] not in m8.WHAT_CAME:
        return True
    return said["manner"] == m8.WHAT_CAME[act[0]] and tuple(said["about"][-1][1:]) == tuple(act[-1][1:])


def told_acts(life):
    """Yield (day, reaction, act) for each reaction that a life story attributes to an act of the agent."""
    for day, told in life["ages"]:
        for p, _ in told:
            for this, act in O._linked_pairs(m8.as_tuple(p)):
                if this[:2] == ("event", PARTNER) and (act[0] in m8.WHAT_CAME or act[0] == "told_own_story"):
                    yield day, this[2], act


def was_so(day, reaction, act, life, came):
    return any(
        said["t"] < (day + 2) * DAY and says(said, act) and reaction in came.get(said["number"], ())
        for said in life["utterances"]
    )


def lessons(life):
    """Yield (day, manner, reaction) for each lesson told about one of the four manners of speaking."""
    for day, told in life["ages"]:
        for p, _ in told:
            p = m8.as_tuple(p)
            if p[0] == "learned" and p[2][0] == "usually" and p[2][1][1] == ME and p[2][1][2] in MANNER_OF:
                yield day, MANNER_OF[p[2][1][2]], p[2][2][2]


def is_right(day, manner, reaction, life, came):
    """Return whether, up to that day, the reaction followed that manner more often than the others.

    Return None if the agent had not used the manner.
    """
    share = {}
    for mine in (True, False):
        said = [x for x in life["utterances"] if x["t"] < (day + 1) * DAY and (x["manner"] == manner) == mine]
        got = [came.get(x["number"], ()) for x in said]
        share[mine] = sum(not g if reaction == "went silent" else reaction in g for g in got) / len(said) if said else None
    if share[True] is None:
        return None
    return share[True] > (share[False] or 0)


def links(life):
    """Return (effect, whether it is true) for each link between two things told in the dated scenes."""
    happened, arrived, near = life["happened"], life["arrived at another hour"], 1.5 * DAY
    when = {n: t for t, n in arrived} if arrived is not None else {n: x[0] for n, x in enumerate(happened)}
    said, came = {x["number"]: x for x in life["utterances"]}, reactions_to(life)
    lines = collections.defaultdict(list)
    for n, x in enumerate(happened):
        lines[x[1], x[2]].append(n)

    def came_from(n):
        cause, steps = happened[n][3], 0
        while cause is not None and steps < 6:
            yield cause
            cause, steps = happened[cause][3], steps + 1

    out = []
    for age in life["ages"]:
        for t, p in age["dated"] + [x for other in age["others"] for x in other["dated"]]:
            for this, that in O._linked_pairs(m8.as_tuple(p)):
                here = [n for n in lines.get(this[1:3], ()) if n in when and abs(when[n] - t) <= near]
                if that[0] in m8.WHAT_CAME or that[0] == "told_own_story":
                    if this[0] == "nothing":  # as in "I told you, but you said nothing"
                        so = any(
                            says(x, that) and abs(x["t"] - t) <= near and not came.get(x["number"]) for x in said.values()
                        )
                    else:
                        so = any(c in said and says(said[c], that) for n in here for c in came_from(n))
                elif this[0] == that[0] == "event":
                    so = any(tuple(happened[c][1:3]) == that[1:3] for n in here for c in came_from(n))
                else:
                    continue
                out.append((this[2] if this[0] == "event" else this[0], so))
    return out


def before_its_effect(life):
    """Return how often a cause had arrived before its effect, and the median delay in minutes.

    The share is over the events with a cause that reached the agent from the third week on. Its own acts, the
    clock and the partner's reactions are left out.
    """
    arrived = life["arrived at another hour"]
    when = {n: t for t, n in arrived} if arrived is not None else {n: x[0] for n, x in enumerate(life["happened"])}
    waits, of = [], 0
    for n, (_, who, what, cause) in enumerate(life["happened"]):
        if cause is None or who in (ME, "clock") or (who == PARTNER and what in REACTIONS):
            continue
        if n not in when or when[n] < O.SINCE_WORDS:
            continue
        of += 1
        if cause in when and when[cause] <= when[n]:
            waits.append(when[n] - when[cause])
    return len(waits) / of, float(np.median(waits))


def share_of_lies(path):
    r = json.loads([l for l in open(path, encoding="utf-8") if l.startswith("{")][-1])
    said = [
        manner for (t, manner, _), motive in zip(r["manners"], r["motives"])
        if t >= 28 * DAY and motive != "was_asked"
    ]
    return said.count("lie") / len(said) if said else None


def main(what, folder, numbers):
    kept = json.load(open(numbers, encoding="utf-8")) if os.path.exists(numbers) else {}
    found = {}
    everyone = lives(folder)
    if what == "lies":
        shares = {}
        for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
            condition, seed = os.path.basename(f)[:-5].rsplit("_", 1)
            if seed.isdigit() and int(seed) >= FIFTH_FROM and (x := share_of_lies(f)) is not None:
                shares.setdefault(condition, []).append(x)
        for condition, x in shares.items():
            found[f"lies.{condition}"] = [float(np.median(x)), len(x)]
            print(f"  {condition:18s} median share of lies {np.median(x):.1%}, over {len(x)} lives")
    elif what == "acts":
        few, count = set(everyone.get("house", {})), lambda xs: [sum(xs), len(xs)]
        for condition, paths in everyone.items():
            if condition.startswith("chronicler"):
                continue
            here = {seed: read(f) for seed, f in paths.items()}
            came = {seed: reactions_to(life) for seed, life in here.items()}
            told = {seed: list(told_acts(life)) for seed, life in here.items()}
            so = {seed: [was_so(*x, here[seed], came[seed]) for x in told[seed]] for seed in here}
            found[f"acts.{condition}"] = count([y for seed in here for y in so[seed]])
            once = {
                (seed, *x[1:]): any(y for z, y in zip(told[seed], so[seed]) if z[1:] == x[1:])
                for seed in here for x in told[seed]
            }
            found[f"distinct.{condition}"] = count(list(once.values()))
            found[f"own.{condition}"] = count([
                y for seed in here for x, y in zip(told[seed], so[seed]) if x[1] != "found out"
            ])
            if condition == "whole":
                found["acts.whole_same_houses"] = count([y for seed in here if seed in few for y in so[seed]])
                found["elsewhere.whole"] = count([
                    was_so(*x, here[other], came[other]) for seed in here for x in told[seed]
                    for other in here if other != seed
                ])
                learned = {seed: list(lessons(life)) for seed, life in here.items()}
                right = lambda x, seed: is_right(*x, here[seed], came[seed])
                found["lessons.whole"] = count([
                    y for seed in here for x in learned[seed] if (y := right(x, seed)) is not None
                ])
                found["lessons.elsewhere"] = count([
                    y for seed in here for x in learned[seed] for other in here
                    if other != seed and (y := right(x, other)) is not None
                ])
        saying = {
            "acts": "reactions attributed to its own acts in the life stories {1}, of which true {0}",
            "distinct": "true, with each episode counted once: {0} of {1}",
            "own": "true, without the lies that were found out: {0} of {1}",
            "elsewhere": "true against the record of each other life (chance level): {0} of {1}",
            "lessons": "true among what it says it has learned about its manners: {0} of {1}",
        }
        for k, x in found.items():
            print(f"  {k.split('.')[1]:18s} {saying[k.split('.')[0]].format(*x)}")
    elif what == "links":
        for condition in ("whole", "history"):
            parts = {"first": [], "confirmed": []}
            for seed, f in everyone[condition].items():
                parts["first" if seed < CONFIRMED_FROM else "confirmed"].extend(links(read(f)))
            for part, x in parts.items():
                found[f"links.{part}.{condition}"] = [sum(y for _, y in x), len(x)]
                found[f"found_out.{part}.{condition}"] = [sum(k == "found out" for k, _ in x), len(x)]
                print(f"  {condition:8s} {part:10s} {found[f'links.{part}.{condition}'][0]} of {len(x)} "
                      f"links are true; in {found[f'found_out.{part}.{condition}'][0]} the effect is the "
                      "discovery of a lie")
    else:
        for condition, paths in everyone.items():
            if condition not in ("whole", "history"):
                continue
            x = [before_its_effect(read(f)) for f in paths.values()]
            found[f"causes.{condition}"] = [float(np.mean([a for a, _ in x])), float(np.median([b for _, b in x]))]
            print(f"  {condition:18s} the cause had arrived before its effect in {found[f'causes.{condition}'][0]:.1%} "
                  f"of the events that had one, {found[f'causes.{condition}'][1]:.0f} minutes before; {len(x)} lives")
    json.dump(kept | found, open(numbers, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
