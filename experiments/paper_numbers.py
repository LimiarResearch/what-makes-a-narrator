"""Compute the numbers that the paper takes from the earlier set of lives and from the evaluations.

All of them are read from the recorded runs. The numbers of the seven experiments come from the reports listed
in the README.

Usage: paper_numbers.py results/held-out                      prints each number with its interval
       paper_numbers.py results/held-out draft.md paper.md    fills the text: {{cited}} becomes 40.3%, and
                                                              {{cited|ci}} becomes 40.3% [33.3, 47.2]

Intervals are 95% bootstrap intervals that resample whole runs with replacement (10,000 draws), because the
acts of one run are not independent of each other. The percentiles are adjusted to the number of runs
(`cut_points`). When every run gives the same share the resampling has no width, and the exact binomial
interval is given.
"""

import collections, glob, gzip, itertools, json, math, os, re, sys
import numpy as np
from scipy.stats import beta, norm, t as student

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(__file__), "..")]
import teacher, world
from gloss import gloss
from run_all import (
    ASSISTED, CAUSES_ONLY, CLASSIC, COMPONENTS, CRITERIA, CRITERIA_FULL, EXPLORATION_CRITERIA, LANGUAGE_ARMS,
    ORDER_CRITERIA, TO_WHOM_ARMS, load
)

DRAWS = 10000
COMPONENT_NAMES = {
    "memory": "memory older than a day in its beliefs",
    "appraisal": "feelings",
    "imagination": "imagination",
    "story": "the story of the day and of the life",
    "routines": "routines",
    "regimes": "regimes (silence, anger)",
    "self_model": "the self-description",
    "interoception": "the inner senses",
    "new_kinds": "links that hold only under a condition (without words there are no new kinds)",
}
# English glosses of the expressions in outside_kinds.py.
KINDS_IN_ENGLISH = {
    "almoço": "right at lunchtime, A",
    "nem": "out of the blue, A",
    "caras": "look who has turned up, A",
    "calmo": "all was calm, then A",
    "conta": "I have lost count of how many times A today",
    "dessa": "this time A",
    "dá": "it is all X now, A",
    "segura": "there is no stopping X, A",
    "cima": "and to top it off A",
    "nariz": "right under your nose, A",
    "santo": "every blessed day it is this, A",
    "vira": "every so often it is this, A",
    "trancos": "by fits and starts, A",
    "metade": "A and left nothing half done",
    "normal": "X took longer than normal to do A",
    "fora": "A at an odd hour",
    "sobrou": "B, and it fell to X to deal with it, who A",
    "graças": "thanks to Y, A",
    "apesar": "in spite of B, A",
    "aproveitou": "X took the chance that B, and A",
    "emendou": "X finished one and went straight to another",
    "esperando": "A, and Y is still waiting",
    "enquanto": "while Y does not finish, A",
    "frente": "A, getting ahead of Y, who had started before",
    # Expressions of the second list, outside_kinds_2.py.
    "mandar": "A without anybody asking",
    "expediente": "A out of working hours",
    "seguidas": "A twice in a row",
    "perdeu": "you missed this one, A",
    "corda": "X is in full swing, A",
    "jejum": "X has broken its dry spell, A",
    "vaivém": "A, what coming and going",
    "costume": "as usual at this hour, A",
    "engrenou": "X has got going now, A",
    "festa": "A and spoiled the party",
    "dominó": "it was a domino effect, A",
    "fila": "A, and there is a queue of unanswered requests",
    "ontem": "today X has already done this more often than yesterday",
    "faltava": "only X was left to finish, and it finished",
    "depressa": "A faster than last time",
    "filme": "I have seen this film today, A",
    "encomenda": "A, which was Y's order",
    "aguardo": "A, and Y is still waiting for an answer",
    "coincidência": "what a coincidence, B and A in the same minute",
    "compensação": "B, but to make up for it A",
    "respingou": "B and it splashed on X, who A",
    "boa": "B just in time, A",
    "largou": "X got off the mark before Y but has finished only now",
    "empatou": "A and drew level with Y on today's board",
}


def lists_of_kinds(runs):
    """Return the module with the expressions used in these runs: the first list or the second."""
    import outside_kinds, outside_kinds_2
    names = {t["name"] for r in runs for t in r["new_kinds"]}
    second = {k.unit_name for k in outside_kinds_2.ONE_EVENT + outside_kinds_2.TWO_EVENTS}
    return outside_kinds_2 if names & second else outside_kinds


# What was put out of order in each arm of exp_order.py.
OUT_OF_ORDER = {
    "whole": "Nothing",
    "words": "The words inside each sentence",
    "scene": "Which sentence comes with which scene",
    "hours": "The happenings among themselves",
    "days": "The days",
    "everything": "All four",
}


# Conditions of the main evaluation, with their titles in the paper. The last two remove a component that the
# thesis does not name.
CONDITIONS = {
    "whole": "The whole agent, its life in order",
    "words": "Words shuffled",
    "scene": "Sentences without their scene",
    "house": "House out of order",
    "answers": "Answers at another hour",
    "days": "Days shuffled",
    "everything": "All five out of order",
    "void": "In the void",
    "open_loop": "Loop open: nobody hears it",
    "outward_only": "Only outward",
    "no_ideas": "No world of ideas",
    "no_story": "No story of itself",
    "no_routines": "No routines, no kinds of its own",
    "no_feeling": "No feeling",
}
NOT_NAMED = ("no_routines", "no_feeling")
SHORT = ("whole", "words", "scene", "house", "answers", "days", "all five", "void", "loop open", "outward", "no ideas", "no story", "no routines", "no feeling")
# The fourteen parts of exp_order.PARTS: a short key, and the title used in the paper.
PARTS = {
    "knows what caused what": ("causes", "Knows what caused what"),
    "has a before and an after": ("before", "Has a before and an after"),
    "notices when it changes inside": ("notices", "Notices when something changes in it"),
    "its mind drifts, and it hears itself think": ("drifts", "Its mind drifts, and it hears itself think"),
    "says I of itself": ("I", 'Calls itself "I"'),
    "knows which effects are its own": ("effects", "Knows which effects are its own"),
    "the reason it gives happened": ("reason", "Gives a reason that happened"),
    "wants, and the want moves it": ("want", "Wants, and the want moves it"),
    "goes everywhere from now": ("everywhere", "Goes everywhere from now"),
    "what could have been, could have": ("could_have", "What could have been, could have"),
    "what it sees coming, comes": ("coming", "What it sees coming, comes"),
    "speaks, and is understood": ("speaks", "Speaks and can be understood"),
    "tells a life, its own, and the same one": ("life", "Tells a life, its own, and the same one"),
    "chooses what is worth telling": ("worth", "Chooses what is worth telling"),
}
# Short key of each measure, and its name in exp_order.numbers.
MEASURES = {
    "right": "says it right", "words": "the right words", "I": "of itself, as I", "heard": "the partner understands",
    "cause": "caused, right", "nothing": "from nothing, right", "reaction": "right reaction", "link": "told link was so",
    "cited": "without the cited", "other": "without another", "episode": "the episode was so", "tomorrow": "tomorrow",
    "always": "always comes", "true": "true sentences", "understood": "what it tells is understood",
    "own": "the partner reacted, and it knew", "claims": "took as its own, and it was",
    "runner_up": "without the runner-up motive", "dated": "told with a date, and it was that day",
    "of_previous": "has of the previous", "of_another": "has of another of the day",
    "hopes": "what it hopes for came", "hopes_other_day": "that, another day",
    "regret": "would have been better", "regret_any": "any other manner",
    "notices": "changed in secret, notices", "twin": "the twin notices",
    "want": "without the want, of what it wanted", "no_want": "without the want, of the others",
    "with_words": "with words", "inner_right": "right words inside", "inner_links": "linked right inside",
    "everywhere": "days on which it goes everywhere", "could_have": "could have been",
    "exchanged": "with the ends exchanged", "came": "what it fears and bets on came", "other_day": "those at the same hour, another day",
    "rarer": "rarer than", "reader.rarer": "the reader, rarer than", "still": "scenes still told two weeks later", "reader.still": "the reader, scenes still told",
    "in_common": "scenes in common with another", "later": "said to come later, and did", "backwards": "told backwards", "forward": "goes forward", "all_mine": "if all of them were to it", "right_after": "if it were whatever comes right after",
    "clever.rarer": "the clever reader, rarer than",
    "could_have.apart": "could have been, without the teacher", "exchanged.apart": "with the ends exchanged, without the teacher",
    "fears": "what it fears came", "fears.other_day": "what it fears, another day", "bets_came": "what it bets on came", "bets.other_day": "what it bets on, another day",
    "rarer.apart": "rarer than, without the turning points", "reader.rarer.apart": "the reader, rarer than, without the turning points",
    "reader.dated": "the reader, dated and right", "reader.true": "the reader, true sentences",
}
RATES = {
    "talk": ("utterances per day", 1), "turns.real": ("turning points per life, real", 2), "turns.checked": ("turning points checked, real", 1),
    "turns.false": ("turning points per life, false", 2), "sentences": ("sentences in the life", 1),
    "author": ("sentences in which its act led to something", 1),
    "turns.told": ("turning points of its life that it tells", 1), "reader.turns.told": ("the reader, turning points told", 1),
    "reader.sentences": ("the reader, sentences of the life", 1), "clever.turns.told": ("the clever reader, turning points told", 1),
}


MOTIVES = {
    "please": "It expected the partner to like it",
    "decided": "A goal of its own",
    "was_asked": "The partner had asked",
    "longing": "It missed the partner",
    "unburden": "It had something to get off its chest",
}


class Number:
    """Hold a value with its interval and its unit.

    The unit is "%" for a share, "pt" for a difference in percentage points, "+" for a number shown with its
    sign, and "" for a plain number.
    """

    def __init__(self, value, unit="", digits=1, interval=None):
        self.value, self.unit, self.digits, self.interval = value, unit, digits, interval

    def _one(self, x, sign=False):
        x = 100 * x if self.unit in ("%", "pt") else x
        return f"{x:+.{self.digits}f}" if sign else f"{x:.{self.digits}f}"

    def text(self, how=""):
        if isinstance(self.value, str):
            return self.value
        x = self._one(self.value, self.unit in ("pt", "+")) + {"%": "%", "pt": " points"}.get(self.unit, "")
        if how == ",":
            return f"{self.value:,.{self.digits}f}"
        if how == "ci" and self.interval is not None:
            return f"{x} [{', '.join(self._one(v) for v in self.interval)}]"
        return x


def cut_points(n):
    """Return the two percentiles at which the bootstrap interval of n lives covers 95%.

    For a mean, they give the interval of Student's t (Hesterberg, 2015). The percentiles 2.5 and 97.5 cover
    92% with twelve lives.
    """
    a = 100 * float(norm.cdf(-math.sqrt(n / (n - 1)) * student.ppf(0.975, n - 1))) if n > 1 else 2.5
    return [a, 100 - a]


def ratio(pairs, unit="%", digits=1):
    """Return the total of hits over the total of cases, with an interval that resamples the runs."""
    a, b = np.array([p[0] for p in pairs], float), np.array([p[1] for p in pairs], float)
    k = np.random.default_rng(1).integers(len(a), size=(DRAWS, len(a)))
    q = a[k].sum(1) / np.maximum(1e-9, b[k].sum(1))
    hits, cases = a.sum(), b.sum()
    interval = np.percentile(q, cut_points(len(a)))
    if unit == "%" and cases and interval[1] - interval[0] < 1e-9:
        interval = exact(hits, cases)
    return Number(hits / max(1e-9, cases), unit, digits, interval)


def exact(hits, cases):
    """Return the exact 95% binomial interval (Clopper and Pearson)."""
    return np.array(
        [
            0.0 if hits <= 0 else beta.ppf(0.025, hits, cases - hits + 1),
            1.0 if hits >= cases else beta.ppf(0.975, hits + 1, cases - hits),
        ]
    )


def share(per_run, digits=1):
    """Return the share of yes among yes-or-no cases, listed run by run."""
    return ratio([(sum(map(bool, v)), len(v)) for v in per_run], "%", digits)


def mean_of_cases(per_run, unit="%", digits=1):
    """Return the mean over all cases, listed run by run, with an interval that resamples the runs."""
    return ratio([(sum(v), len(v)) for v in per_run], unit, digits)


def ratio_difference(first, second, digits=1):
    (a, b), (c, d) = (np.array(x, float).T for x in (first, second))
    k = np.random.default_rng(1).integers(len(a), size=(DRAWS, len(a)))
    q = a[k].sum(1) / np.maximum(1e-9, b[k].sum(1)) - c[k].sum(1) / np.maximum(1e-9, d[k].sum(1))
    return Number(a.sum() / b.sum() - c.sum() / d.sum(), "pt", digits, np.percentile(q, cut_points(len(a))))


def average(v, unit="", digits=3):
    v = np.array(v, float)
    q = v[np.random.default_rng(1).integers(len(v), size=(DRAWS, len(v)))].mean(1)
    return Number(v.mean(), unit, digits, np.percentile(q, cut_points(len(v))))


count = lambda n: Number(n, "", 0)
lower = lambda x: x[:1].lower() + x[1:]


def sign_flips(v):
    """Return the two-sided p value of a sign-flip test on the mean of the runs, over all sign patterns."""
    v = np.array(v, float)
    signs = np.array(list(itertools.product((1, -1), repeat=len(v))))
    return float((np.abs(signs @ v) >= abs(v.sum()) - 1e-12).mean())


def deletion(folder, N):
    runs = load(folder, "deletion")
    acts = [[x for x in r["r"] if x["same"]["upon"]] for r in runs]
    flat = [x for y in acts for x in y]
    names = {
        "cited": "without the cited",
        "another": "without another",
        "recent": "without the most recent",
        "similar": "without the most similar",
        "strongest": "without the strongest",
        "top3": "without the top three",
        "similar3": "without the three most similar",
        "random3": "without three others",
        "luck": "other luck",
        "motive": "without the motive",
        "second": "without the runner-up",
    }
    pairs = lambda n: [
        (sum(not x[n]["same_act"] for x in y if x[n]), sum(1 for x in y if x[n])) for y in acts
    ]
    N["del.runs"], N["del.tested"], N["del.acts"] = (
        count(len(runs)), count(sum(len(r["r"]) for r in runs)), count(len(flat))
    )
    for k, n in names.items():
        N["del." + k] = ratio(pairs(n))
        N["del." + k + ".n"] = Number(f"{sum(a for a, _ in pairs(n))}/{sum(b for _, b in pairs(n))}")
    for k in ("another", "recent", "similar", "strongest"):
        N["del.cited-" + k] = ratio_difference(pairs(names["cited"]), pairs(names[k]))
    N["del.top3-similar3"] = ratio_difference(pairs(names["top3"]), pairs(names["similar3"]))
    N["del.higher"] = count(
        sum(a[0] > b[0] for a, b in zip(pairs(names["cited"]), pairs(names["another"])))
    )
    hung = [[x for x in y if x["decisive"][0]] for y in acts]
    N["dec.acts"], N["dec.share"] = (
        count(sum(map(len, hung))), ratio([(len(h), len(y)) for h, y in zip(hung, acts)])
    )
    N["dec.none"] = ratio([(len(y) - len(h), len(y)) for h, y in zip(hung, acts)])
    who = {
        "cited": lambda x: x["k"],
        **{k: (lambda x, k=k: x["who"][k]) for k in ("most similar", "most recent", "strongest")},
    }
    for k, f in who.items():
        N["dec." + k.split()[-1]] = ratio([(sum(f(x) in x["decisive"][0] for x in h), len(h)) for h in hung])
    N["dec.chance"] = average(
        [len(x["decisive"][0]) / x["decisive"][1] for h in hung for x in h], "%", 1
    )
    tried = [[x for x in y if x["without the cited"]] for y in acts]
    for name, group in (
        ("dec.relived", [[x for x in y if x["k"] in x["decisive"][0]] for y in tried]),
        ("free.cited", [[x for x in y if not x["decisive"][0]] for y in tried]),
    ):
        N[name] = ratio([(sum(not x["without the cited"]["same_act"] for x in g), len(g)) for g in group])
        cut = [[x["without the cited"] for x in g] for g in group]
        N[name + ".n"] = count(sum(map(len, cut)))
        N[name + ".at_once"] = ratio([(sum(c["upon"] for c in g), len(g)) for g in cut])
        N[name + ".later"] = ratio([(sum(c["same_act"] and not c["upon"] for c in g), len(g)) for g in cut])
    said = [[x["answer"] for x in y if x["answer"]["value"]] for y in acts]
    N["say.asked"] = count(sum(map(len, said)))
    for k, n in (("understood", "understood"), ("motive", "motive"), ("episode", "the time")):
        N["say." + k] = ratio([(sum(bool(a[n]) for a in y), len(y)) for y in said])
    left_out = [a for y in said for a in y if not a["motive"]]
    N["say.left_out"], N["say.other_motive"] = (
        count(len(left_out)), count(sum("porque" in a["words"] for a in left_out))
    )
    by_motive = collections.Counter(x["motive"] for x in flat)
    N["del.motives"] = Number(", ".join(f"{k} {v / len(flat):.0%}" for k, v in by_motive.most_common()))
    cited = [[x["without the cited"] for x in y if x["without the cited"]] for y in acts]
    gone = [[c for c in y if not c["same_act"]] for y in cited]
    N["del.cited.later"] = share([[c["same_act"] and not c["upon"] for c in y] for y in cited])
    N["del.cited.else"], N["del.cited.silent"] = (
        share([[c["spoke"] == spoke for c in y] for y in gone]) for spoke in (True, False)
    )
    rows = [
        "| Motive | Acts | Removed without the cited episode | Removed without another |", "|---|---|---|---|"
    ]
    for motive, n in by_motive.most_common():
        of = lambda name: ratio(
            [
                (
                    sum(not x[name]["same_act"] for x in y if x[name] and x["motive"] == motive),
                    sum(1 for x in y if x[name] and x["motive"] == motive),
                )
                for y in acts
            ]
        )
        cells = [of(names[k]).text("ci" if n >= 20 else "") for k in ("cited", "another")]
        rows.append(f"| {MOTIVES.get(motive, motive.replace('_', ' '))} | {n} | " + " | ".join(cells) + " |")
    N["table.motives"] = Number("\n".join(rows))


def longer_scales(folder, N):
    runs = load(folder, "turning_point")
    turns = [x for r in runs for x in r["turning points"]]
    part = lambda x, n, d: sum(a[0] for a in x["r"][n]) / max(1, sum(a[d] for a in x["r"][n]))
    N["turn.runs"], N["turn.n"] = count(len(runs)), count(len(turns))
    if turns:
        per_run = lambda f: [[f(x) for x in r["turning points"]] for r in runs]
        cited, another, full = (
            (lambda x, n=n: part(x, n, 2))
            for n in ("without the cited habit", "without another habit", "full run")
        )
        for k, f in (("cited", cited), ("another", another), ("full", full)):
            N["turn." + k] = mean_of_cases(per_run(f))
        N["turn.difference"] = mean_of_cases(per_run(lambda x: another(x) - cited(x)), "pt")
        N["turn.full-cited"] = mean_of_cases(per_run(lambda x: full(x) - cited(x)), "pt")
        N["turn.below"] = count(sum(cited(x) < another(x) for x in turns))
        N["turn.below-full"] = count(sum(cited(x) < full(x) for x in turns))
        N["turn.same_manner"] = count(sum(x["from"] == x["into"] for x in turns))
    P = [x for r in runs for x in r.get("projects", [])]
    towards = lambda x: (1 if x["kind"] == "be" else -1) * (part(x, "with", 1) - part(x, "without", 1))
    d = np.array([towards(x) for x in P])
    N["goal.quiet"] = count(sum(x["kind"] != "be" for x in P))
    N["goal.n"], N["goal.towards"], N["goal.away"] = (
        count(len(P)), count(int((d > 0).sum())), count(int((d < 0).sum()))
    )
    if len(P):
        N["goal.shift"] = mean_of_cases([[towards(x) for x in r.get("projects", [])] for r in runs], "pt")
    runs = load(folder, "other_self")
    v = {
        n: [
            (sum(a for x in r["nights"] for a, _ in x[n]), sum(b for x in r["nights"] for _, b in x[n]))
            for r in runs
        ]
        for n in ("free", "other")
    }
    a, b = (np.array([p / max(1, q) for p, q in v[n]]) for n in ("free", "other"))
    N["self.runs"], N["self.more"] = count(len(runs)), count(int((b > a).sum()))
    N["self.free"], N["self.other"], N["self.shift"] = (
        average(a, "%", 1), average(b, "%", 1), average(b - a, "pt", 1)
    )
    runs = load(folder, "fork")
    t = lambda g, k: [sum(b[g][k] for b in r["bif"]) for r in runs]
    N["edit.runs"] = count(len(runs))
    for name, g, k in (
        ("most.free", "m", "free"),
        ("most.hurt", "m", "hurt much"),
        ("most.luck", "m", "chance"),
        ("least.free", "n", "free"),
        ("least.liked", "n", "liked"),
        ("least.hurt", "n", "hurt"),
    ):
        N["edit." + name] = count(sum(t(g, k)))
    N["edit.most.ratio"] = ratio(list(zip(t("m", "hurt much"), t("m", "free"))), "", 2)
    N["edit.luck.ratio"] = ratio(list(zip(t("m", "chance"), t("m", "free"))), "", 2)
    N["edit.least.ratio"] = ratio(list(zip(t("n", "hurt"), t("n", "liked"))), "", 2)
    N["edit.most.fewer"] = count(sum(a < b for a, b in zip(t("m", "hurt much"), t("m", "free"))))
    N["edit.least.more"] = count(sum(a > b for a, b in zip(t("n", "liked"), t("n", "hurt"))))


def choosing(folder, N):
    runs = load(folder, "choice")
    v = lambda k: [r["value"][k] for r in runs]
    N["choice.runs"], N["choice.moments"] = count(len(runs)), Number(f"{sum(r['n'] for r in runs):,}")
    names = {
        "ours": "ours",
        "shuffled": "shuffled reactions",
        "prior": "prior only",
        "all": "no forgetting",
        "bandit": "linear bandit",
        "knn": "ten most similar",
        "mean": "mean per manner",
        "chance": "chance",
        "taste": "ceiling",
        "oracle": "oracle",
    }
    for k, n in names.items():
        N["choice." + k] = average(v(n))
        if k != "ours":
            d = np.array(v("ours")) - np.array(v(n))
            N["choice.ours-" + k] = average(d, "+")
            N["choice.above-" + k] = count(int((d > 0).sum()))
    N["choice.gained"] = Number(
        np.mean(np.array(v("ours")) - v("chance")) / np.mean(np.array(v("ceiling")) - v("chance")), "%", 0
    )
    day = lambda r, k: r[k] / r.get("days", 28)
    N["day.spoken"], N["day.well"] = (
        average([day(r, k) for r in runs], "", 1) for k in ("utterances", "effects")
    )
    base = {r["s"]: r for r in runs}
    outcomes = {
        "gain": (lambda r: r["value"]["ours"] - r["value"]["prior only"], 3),
        "value": (lambda r: r["value"]["ours"], 3),
        "spoken": (lambda r: day(r, "utterances"), 2),
        "well": (lambda r: day(r, "effects"), 2),
    }
    chance = {}
    rows = [
        "| | Gain in choice over the prior | Utterances a day | Well received a day |",
        "|---|---|---|---|",
    ]
    for o in COMPONENTS + ("interoception", "new_kinds"):
        R = [r for r in load(folder, os.path.join("without", o)) if r["s"] in base]
        if not R:
            continue
        if len(rows) == 2:
            for k, (f, d) in outcomes.items():
                N["arm.whole." + k] = average([f(base[r["s"]]) for r in R], "", d)
            whole = [N["arm.whole." + k].text("ci") for k in ("gain", "spoken", "well")]
            rows.append(f"| **Whole agent, {len(R)} runs** | " + " | ".join(whole) + " |")
        for k, (f, d) in outcomes.items():
            v = [f(r) - f(base[r["s"]]) for r in R]
            N[f"arm.{o}.{k}"], N[f"arm.{o}.{k}.lower"] = average(v, "+", d), Number(f"{sum(x < 0 for x in v)} of {len(v)}")
            chance.setdefault(k, {})[o] = sign_flips(v)
        changes = [N[f"arm.{o}.{k}"].text("ci") for k in ("gain", "spoken", "well")]
        rows.append(f"| Without {COMPONENT_NAMES[o]} | " + " | ".join(changes) + " |")
    N["table.components"] = Number("\n".join(rows))
    for k, ps in chance.items():  # Holm's correction over the components, for each outcome
        so_far = 0.0
        for j, (p, o) in enumerate(sorted((p, o) for o, p in ps.items())):
            so_far = max(so_far, min(1.0, p * (len(ps) - j)))
            N[f"arm.{o}.{k}.p"] = Number(so_far, "", 3)
    # The same comparison in the previous version, on the held-out seeds of that version.
    before = os.path.join(os.path.dirname(os.path.abspath(folder)), "earlier-version")
    for o in COMPONENTS:
        old, part = ({r["s"]: r for r in load(before, p)} for p in ("choice", os.path.join("without", o)))
        for k in ("gain", "spoken"):
            f, d = outcomes[k]
            v = [f(part[x]) - f(old[x]) for x in sorted(set(old) & set(part))]
            if v:
                N[f"arm.{o}.{k}.before"] = average(v, "+", d)


def explaining_the_world(folder, N):
    runs = load(folder, "causes")
    N["cause.runs"] = count(len(runs))
    for name, a, b in (
        ("reaction", "reactions right cause", "reactions cause"),
        ("reaction.last", "reactions last", "reactions cause"),
        ("rest", "rest right cause", "rest cause"),
        ("rest.last", "rest last", "rest cause"),
        ("nothing", "rest nothing right", "rest nothing"),
    ):
        p = [(r["causes"].get(a, 0), r["causes"].get(b, 0)) for r in runs]
        N["cause." + name] = ratio(p)
        N["cause." + name + ".n"] = Number(f"{sum(x for x, _ in p):,}/{sum(y for _, y in p):,}")
    for w in range(4):
        N[f"week.{w + 1}"] = ratio([r["tomorrow"][w] for r in runs])
    came = []  # the partner's visits do not depend on the agent: the simulator alone gives their rate
    for r in runs:
        w = world.World(r["s"])
        days = [bool(w.day_plan) for t in range(28 * 1440) if w.live() and t % 1440 == 1]
        came.append((sum(days), len(days)))
    N["week.always"] = ratio(came)
    for name, k in (("first", "idea<7"), ("second", "idea<21"), ("later", "idea>21")):
        N["source.idea." + name] = ratio([r["source"].get(k, (0, 0)) for r in runs])
    N["source.lived"] = ratio(
        [
            tuple(sum(v[j] for k, v in r["source"].items() if k.startswith("lived")) for j in (0, 1))
            for r in runs
        ]
    )


def once(f):
    """Cache the answer for the same runs, because parsing every sentence of every life is slow."""
    known = {}

    def answer(runs):
        k = tuple((r["s"], len(json.dumps(r))) for r in runs)
        if k not in known:
            known[k] = f(runs)
        return known[k]
    return answer


def telling_a_life(folder, N):
    import exp_life_story as L
    if L.judge.__name__ != "answer":
        L.judge = once(L.judge)  # called again by the criterion on the told life
    m = L.judge(load(folder, "life_story"))
    N["life.text"] = Number(m["text"])
    for k, v in m.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            share = isinstance(v, float) and 0 <= v <= 1
            N["life." + re.sub(r"[^a-z]+", ".", k.lower()).strip(".")] = Number(
                v, "%" if share else "", 1 if share else 0
            )
    # Self-descriptions that name one topic the partner likes to hear about and one they do not, on two topics
    # for which their taste differs.
    told = 0
    for r in load(folder, "life_story"):
        taste = r["record"]["likes_when"]
        for i in r["ages"]:
            said = {p[0]: p[-1] for p, _ in i["who"] if p[0] in ("likes_hearing_of", "dislikes_hearing_of")}
            values = [taste.get(x) for x in said.values()]
            told += len(said) == 2 and None not in values and values[0] != values[1]
    N["life.likes.told"] = count(told)
    # Log loss on the manners of the next seven days, predicted by its self-description and by the plain
    # shares of its last seven days.
    from time_scales import MANNERS
    loss = lambda p, manners: -np.mean([np.log(0.9 * p.get(j, 0.0) + 0.1 / len(MANNERS)) for j in manners])
    better = []
    for r in load(folder, "life_story"):
        for i in r["ages"]:
            during = lambda a, b: [j for t, j in r["acts"] if (i["day"] + a) * 1440 <= t < (i["day"] + b) * 1440]
            before, after = during(-7, 0), during(0, 7)
            if len(after) >= 5 and before:
                recent = {j: before.count(j) / len(before) for j in MANNERS}
                better.append(loss(i["self_model"][1], after) < loss(recent, after))
    N["life.who.last.week"], N["life.who.ages"] = count(sum(better)), count(len(better))


def silences(folder, N):
    two, one = ({r["s"]: r for r in load(folder, k)} for k in ("two_silences", "one_silence"))
    seeds = sorted(set(two) & set(one))
    noticed = lambda f: f["noticed"] if f["noticed"] is not None else 5.0
    v = [(two[s]["phases"][1], one[s]["phases"][0]) for s in seeds]
    N["silence.runs"] = count(len(seeds))
    N["silence.earlier"] = count(sum(noticed(a) < noticed(b) for a, b in v))
    for name, k in (("second", 0), ("first", 1)):
        N[f"silence.{name}.days"] = average([noticed(x[k]) for x in v], "", 2)
        N[f"silence.{name}.vain"] = average([x[k]["in_vain"] for x in v], "", 1)


def after_the_verdict(folder, N):
    """Compute the post hoc analyses, defined after the criteria had been evaluated.

    The paper says so wherever it uses them.
    """
    # Acts in which the cited episode is not the most similar one: effect of deleting each of the two.
    acts = [
        [x for x in r["r"] if x["same"]["upon"] and x["without the cited"] and x["without the most similar"]]
        for r in load(folder, "deletion")
    ]
    apart = [[x for x in y if x["who"]["most similar"] != x["k"]] for y in acts]
    N["apart.n"], N["apart.same"] = (
        count(sum(map(len, apart))), ratio([(len(y) - len(d), len(y)) for y, d in zip(acts, apart)])
    )
    gone = lambda n: [(sum(not x[n]["same_act"] for x in d), len(d)) for d in apart]
    N["apart.cited"], N["apart.similar"] = (
        ratio(gone(n)) for n in ("without the cited", "without the most similar")
    )
    N["apart.difference"] = ratio_difference(gone("without the cited"), gone("without the most similar"))
    hung = [[x for x in d if x["decisive"][0]] for d in apart]
    among = lambda f: [(sum(f(x) in x["decisive"][0] for x in h), len(h)) for h in hung]
    N["apart.decisive.n"] = count(sum(map(len, hung)))
    N["apart.decisive.cited"], N["apart.decisive.similar"] = (
        ratio(among(lambda x: x["k"])), ratio(among(lambda x: x["who"]["most similar"]))
    )


def every_deletion(folder, N):
    """Summarise the deletion of every remembered act, one at a time (exp_every_deletion.py)."""
    import exp_every_deletion as E
    runs = load(folder, "every_episode")
    acts = [[(x, E.rows(x)) for x in r["r"] if x["same"] == 0] for r in runs]
    removed = lambda outcome: outcome >= 2
    find = lambda rows, i: next(x for x in rows if x["i"] == i)
    N["every.runs"], N["every.acts"] = count(len(runs)), count(sum(map(len, acts)))
    N["every.per_act"] = count(np.mean([len(rows) for y in acts for _, rows in y]))
    N["every.no_episode"] = ratio([(r["citing nothing"], r["utterances"] - r["in a regime"]) for r in runs])
    N["every.in_a_regime"] = ratio([(r["in a regime"], r["utterances"]) for r in runs])
    others = [[(x, l) for x, rows in y for l in rows if l["i"] != x["k"]] for y in acts]
    N["every.other"] = share([[removed(l["outcome"]) for _, l in y] for y in others])
    N["every.other.n"] = Number(f"{sum(map(len, others)):,}")
    alike = [[l for _, l in y if l["well"] and l["same manner"]] for y in others]
    N["every.like"] = share([[removed(l["outcome"]) for l in y] for y in alike])
    N["every.like.n"] = Number(f"{sum(map(len, alike)):,}")
    # Episode that each way of explaining would cite.
    rules = {
        "cited": lambda x: x["k"],
        "similar": lambda x: x["who"]["most similar"],
        "recent": lambda x: x["who"]["most recent"],
        "strongest": lambda x: x["who"]["strongest"],
        "log": lambda x: x["who"]["from outside"],
    }
    without = lambda y, rule: [removed(find(rows, rule(x))["outcome"]) for x, rows in y if rule(x) is not None]
    for k, rule in rules.items():
        N["every." + k] = share([without(y, rule) for y in acts])
        if k != "cited":
            both = [[a for a in y if rule(a[0]) is not None] for y in acts]
            pairs = lambda q: [(sum(without(y, q)), len(y)) for y in both]
            N["every.cited-" + k] = ratio_difference(pairs(rules["cited"]), pairs(rule))
    # Acts in which the outside observer names another episode than the agent.
    other = [[(x, rows) for x, rows in y if rules["log"](x) not in (None, x["k"])] for y in acts]
    N["every.log.apart.n"] = count(sum(map(len, other)))
    for k in ("cited", "log"):
        N["every.log.apart." + k] = share([without(y, rules[k]) for y in other])
    # Acts in which the agent and another way of explaining name different episodes: effect of deleting each.
    for k in ("similar", "recent", "strongest", "log"):
        differ = [[(x, rows) for x, rows in y if rules[k](x) not in (None, x["k"])] for y in acts]
        both = [list(zip(without(y, rules["cited"]), without(y, rules[k]))) for y in differ]
        N[f"apart.{k}.n"] = count(sum(map(len, both)))
        N[f"apart.{k}.cited"], N[f"apart.{k}.other"] = (share([[p[i] for p in y] for y in both]) for i in (0, 1))
        N[f"apart.{k}.difference"] = ratio_difference(
            [(sum(a for a, _ in y), len(y)) for y in both], [(sum(b for _, b in y), len(y)) for y in both]
        )
        N[f"apart.{k}.only.cited"] = count(sum(a and not b for y in both for a, b in y))
        N[f"apart.{k}.only.other"] = count(sum(b and not a for y in both for a, b in y))
    # The beliefs refitted with nothing deleted, and the episodes that the agent could as well have cited.
    if acts[0] and "remade" in acts[0][0][0]:
        N["every.remade"] = share([[removed(x["remade"]) for x, _ in y] for y in acts])
    citable = [[l for _, l in y if l["pull"] > 0.02] for y in others]
    N["every.citable"] = share([[removed(l["outcome"]) for l in y] for y in citable])
    N["every.citable.n"] = Number(f"{sum(map(len, citable)):,}")
    pairs = lambda v: [(sum(removed(l["outcome"]) for l in y), len(y)) for y in v]
    cited = [[find(rows, x["k"]) for x, rows in y] for y in acts]
    N["every.cited-citable"] = ratio_difference(pairs(cited), pairs(citable))
    # By rank in the agent's own account of how much each episode weighed.
    for a, b in ((1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, 10**6)):
        ranked = lambda rows: sorted(rows, key=lambda l: -l["pull"])[a - 1:b]
        N[f"every.rank.{a}"] = share([[removed(l["outcome"]) for _, rows in y for l in ranked(rows)] for y in acts])
    for k, name in (("telling_only", "only for telling"), ("no_curiosity", "no exploration")):
        N["every." + k] = share([[removed(x[name]) for x, _ in y] for y in acts])
    for k, name in (("draw", "another draw"), ("luck", "other luck"), ("world", "another world")):
        if any(name not in x for y in acts for x, _ in y):
            continue  # only the versions that sampled the beliefs every morning have this arm
        N["every." + k] = share([[removed(d) for x, _ in y for d in x[name]] for y in acts])
    # The choice recomputed without each episode. "margin" is the advantage that the same act still has.
    again = [[(x, rows) for x, rows in y if x.get("margin") is not None] for y in acts]
    N["every.again"] = share([[x["margin"] > 0 for x, _ in y] for y in again])
    # The same question answered by ranking the options again, without simulating the minutes.
    paper = [[(find(rows, x["k"])["margin"] <= 0, removed(find(rows, x["k"])["outcome"])) for x, rows in y] for y in again]
    N["every.paper.cited"] = share([[a for a, _ in y] for y in paper])
    N["every.paper.other"] = share([[l["margin"] <= 0 for x, rows in y for l in rows if l["i"] != x["k"]] for y in again])
    N["every.paper.agree"], N["every.paper.n"] = count(sum(a == b for y in paper for a, b in y)), count(sum(map(len, paper)))
    most = [[min(rows, key=lambda l: l["margin"])["i"] == x["k"] for x, rows in y] for y in again]
    N["every.paper.most"] = share(most)
    N["every.no_words"] = share([[x["could_have"][3] > 0 for x, _ in y] for y in again])
    decide = lambda rows: [l["i"] for l in rows if l["margin"] <= 0]
    N["every.decisive"] = share([[len(decide(rows)) > 0 for _, rows in y] for y in again])
    N["every.decisive.one"] = share([[len(decide(rows)) == 1 for _, rows in y] for y in again])
    hung = [[(x, decide(rows)) for x, rows in y if decide(rows)] for y in again]
    N["every.decisive.acts"] = count(sum(map(len, hung)))
    for k, rule in rules.items():
        N["every.decisive." + k] = share([[rule(x) in d for x, d in y if rule(x) is not None] for y in hung])
    for k, sign in (("decisive", True), ("not_decisive", False)):
        N[f"every.{k}.removed"] = share(
            [[removed(l["outcome"]) for _, rows in y for l in rows if (l["margin"] <= 0) == sign] for y in again]
        )


def fair_choice(folder, N):
    """Summarise the learners that have the same information as the agent, tuned on development runs."""
    runs = load(folder, "fair_choice")
    v = lambda k: np.array([r["value"][k] for r in runs])
    ours = v("ours")
    N["fair.runs"], N["fair.moments"], N["fair.ours"] = (
        count(len(runs)), count(sum(r["n"] for r in runs)), average(ours)
    )
    tuned = {json.loads(k)[0]: k for k in runs[0]["value"] if k.startswith("[")}
    names = {
        "ridge": tuned["ridge"],
        "ridge.prior": tuned["ridge from the prior"],
        "logistic": tuned["logistic"],
        "nearest": tuned["nearest"],
        "nearest.prior": tuned["nearest from the prior"],
        "pleasing": "ours, by the chance of pleasing alone",
        "prior": "the prior, by the chance of pleasing alone",
    }
    for k, name in names.items():
        N["fair." + k], N["fair.ours-" + k] = average(v(name)), average(ours - v(name), "+")
        N["fair.above-" + k] = count(int((ours > v(name)).sum()))
    alone = v(names["pleasing"])
    N["fair.pleasing-ridge.prior"] = average(alone - v(names["ridge.prior"]), "+")
    N["fair.pleasing-prior"] = average(alone - v(names["prior"]), "+")


def where_reasons_come_from(folder, N):
    """Summarise by which rule the agent found the presumed cause of a state, with a matched control.

    The control is another event, as far back in time as the presumed cause.
    """
    runs = load(folder, "where_from")
    said = [[x for x in r["reasons"] if x["same"][0]] for r in runs]
    ways = [(r["ways"].get("learned link", 0), sum(n for k, n in r["ways"].items() if k != "does not know")) for r in runs]
    N["from.runs"], N["from.n"], N["from.causes"] = (
        count(len(runs)), count(sum(map(len, said))), count(sum(b for _, b in ways))
    )
    N["from.learned.share"], N["from.learned.n"] = ratio(ways), count(sum(a for a, _ in ways))
    left = lambda x: tuple(x["event"][1:]) == (world.PARTNER, "left")
    cited, matched = "without the cause", "without a matched one"
    gone = lambda name, keep=lambda x: True, around=0: share(
        [[not x[name][around] for x in y if name in x and keep(x)] for y in said]
    )
    N["from.cited"], N["from.matched"] = gone(cited), gone(matched)
    N["from.left.matched"], N["from.rest.matched"] = gone(matched, left), gone(matched, lambda x: not left(x))
    N["from.within.cited"], N["from.within.matched"] = (gone(name, around=1) for name in (cited, matched))
    # Each rule by itself.
    rules = {
        "thread": "the most tense thread",
        "departure": "the partner's last departure",
        "moved": "what moved it most when it began",
        "last": "the last thing that one did",
        "unsaid": "what moved it and it did not tell",
        "link": "learned link",
    }
    # Two of the rules follow from the definition of the variable: strain is the sum of the open threads, and
    # the agent longs only while the partner is away.
    ways = {k: (way,) for k, way in rules.items()}
    ways["defined"] = (rules["thread"], rules["departure"])
    ways["not_defined"] = tuple(way for way in rules.values() if way not in ways["defined"])
    for k, those in ways.items():
        keep = lambda x: x["way"] in those
        N[f"from.{k}.n"] = count(sum(keep(x) for y in said for x in y))
        N[f"from.{k}.cited"], N[f"from.{k}.matched"] = gone(cited, keep), gone(matched, keep)


def links(folder, N):
    """Compare the links of the causal learner alone, which only observes, with the simulator's causes."""
    runs = load(folder, "learner")
    N["links.runs"] = count(len(runs))
    for k, name in (("right", "direct_links"), ("old", "old_links")):
        n = [(r[name].get("right_one", 0), r[name].get("wrong", 0)) for r in runs]
        N["links." + k], N[f"links.{k}.n"] = ratio([(a, a + b) for a, b in n]), count(np.mean([a + b for a, b in n]))
    N["links.found"] = ratio([(r["found"], r["shown"]) for r in runs])


def what_it_says(folder, N):
    """Collect sentences as recorded in the runs, each with its literal English."""
    parser = teacher.Parser(world.ME, world.PARTNER)
    to_tuple = lambda p: tuple(map(to_tuple, p)) if isinstance(p, list) else p
    tidy = lambda x: x.replace(" ,", ",").replace(" :", ":")

    def in_english(sentence):
        reasons = [p for p in parser.parse(sentence) if p[0] in ("because", "last_time")]
        return gloss(min(reasons, key=repr))
    first = {}
    for r in load(folder, "deletion"):
        for x in r["r"]:
            if x["same"]["upon"]:
                first.setdefault(x["motive"], (r["s"], x))
    rows = [
        "| Seed, day | Motive | Its answer to \"why did you do that?\" | In English | Without that episode |",
        "|---|---|---|---|---|",
    ]
    for motive, (s, x) in first.items():
        said = x["answer"]["words"].split(". ")
        again = "said it all the same" if x["without the cited"]["same_act"] else "did not say it"
        rows.append(
            f"| {s}, {x['t'] // 1440} | {motive.replace('_', ' ')} | {tidy('. '.join(said))} | "
            f"{'. '.join(map(in_english, said))} | {again} |"
        )
    N["sample.reasons"] = Number("\n".join(rows))
    run = load(folder, "life_story")[0]
    told = run["ages"][-1]
    N["sample.life.seed"], N["sample.life.day"] = count(run["s"]), count(told["day"])
    N["sample.life"] = Number(
        "\n".join(
            ["| What it said | In English |", "|---|---|"]
            + [f"| {tidy(words)} | {gloss(to_tuple(p))} |" for p, words in told["life"]]
        )
    )


# How a thought came from the one before it, as shown in the table.
STEPS = {
    "why": "why?",
    "and after that": "and then?",
    "as when": "as when?",
    "what_if": "what if?",
    "and_then": "what if?",
    "part of what": "part of what?",
    "how was it": "how was it?",
}


UNREADABLE = "[a sentence the parser cannot read]"
NOT_MEANT = "[a sentence that does not say what it meant]"


def who_it_says_it_is(folder, N):
    """Collect the self-description and the last life story of the first seed in each condition."""
    parser = teacher.Parser(world.ME, world.PARTNER)
    to_tuple = lambda p: tuple(map(to_tuple, p)) if isinstance(p, list) else p
    tidy = lambda x: x.replace(" ,", ",").replace(" :", ":")

    def in_english(p, words):
        """Return the gloss of a sentence, or a marker if it is unreadable or does not say what was meant."""
        p, read = to_tuple(p), list(parser.parse(words.split()))
        return gloss(p) if p in read else NOT_MEANT if read else UNREADABLE
    first = {arm: load(folder, os.path.join("thesis", arm))[0] for arm in CONDITIONS}
    N["who.seed"], N["who.day"] = count(first["whole"]["s"]), count(first["whole"]["ages"][-1]["day"])
    for name, field in (("who", "who"), ("lives", "life")):
        rows = ["| | What it says | In English |", "|---|---|---|"]
        for arm, title in CONDITIONS.items():
            told = first[arm]["ages"][-1][field]
            said = ". ".join(tidy(w) for _, w in told) or "(nothing)"
            meant = [in_english(p, w) for p, w in told]
            heard = ". ".join(x[:1].upper() + x[1:] for x in meant) if set(meant) - {UNREADABLE, NOT_MEANT} else "(this is not what it meant to say)" if NOT_MEANT in meant else "(nobody can understand it)" if told else "(nothing)"
            rows.append(f"| {title} | {said} | {heard} |")
            N[f"{name}.{arm}"] = Number(f"\"{heard}\"" if heard[0] != "(" else f"\"{said}\" {heard}" if told else "It says nothing")
        N["sample." + name] = Number("\n".join(rows))
    N["table.who_are_you"] = Number(
        "\n".join(["| | \"Who are you?\" |", "|---|---|"] + [f"| {title} | {N['who.' + arm].text()} |" for arm, title in CONDITIONS.items()])
    )


def three_lives(folder, N):
    """Compare the first seed in the void, as the witness and as the whole agent: parts and life story."""
    import exp_order as O
    lived = {
        "void": ("A capacity.", "For six weeks nothing happens."),
        "open_loop": ("A witness.", "It sees and hears all that the narrator of this seed does. Nobody hears it."),
        "whole": ("A narrator.", "It lives in a house that answers it."),
    }
    rows = [f"| Its six weeks | Asked on day {N['who.day'].text()} to tell its life |", "|---|---|"]
    for arm, (name, what) in lived.items():
        has = O.parts(load(folder, os.path.join("thesis", arm)))[0]
        rows.append(f"| **{name}** {what} {sum(has.values())} of {len(has)} parts | {N['lives.' + arm].text()} |")
    N["table.three_lives"] = Number("\n".join(rows))


def words_of_its_own(folder, N):
    """Count the words that the agent said and had never heard: forms that it built by analogy.

    A word of its life stories and self-descriptions counts as never heard if it is neither in teacher.py nor
    in the lists of outside expressions.
    """
    here = os.path.dirname(os.path.abspath(teacher.__file__))
    lists = glob.glob(os.path.join(here, "experiments", "*outside*.py"))
    taught = set()
    for file in [teacher.__file__] + lists:
        taught |= set(re.findall(r"[a-zà-ÿ]+", open(file, encoding="utf-8").read().lower()))
    said, coined, lives = 0, collections.Counter(), 0
    for arm in CONDITIONS:
        for r in load(folder, os.path.join("thesis", arm)):
            lives += 1
            for age in r["ages"]:
                for sentence in [w for _, w in age["life"] + age["who"]] + [w for other in age["others"] for w in other[2]]:
                    for word in sentence.split():
                        said += word.isalpha()
                        coined[word] += word.isalpha() and word not in taught
    coined = +coined
    N["coined.lives"], N["coined.of"], N["coined.n"], N["coined.kinds"] = count(lives), count(said), count(sum(coined.values())), count(len(coined))
    N["coined.list"] = Number(", ".join(f"*{w}*" + (f" ({n} times)" if n > 1 else "") for w, n in coined.most_common()) or "none")


def a_stretch_of_thought(folder, N):
    """Tabulate an hour of the first life: each thought that got words, and the step by which it came."""
    from exp_stream import where_it_is
    r = load(folder, "stretch")[0]
    to_tuple = lambda p: tuple(map(to_tuple, p)) if isinstance(p, list) else p
    tidy = lambda x: x.replace(" ,", ",").replace(" :", ":")
    N["stretch.seed"], N["stretch.day"], N["stretch.thoughts"] = count(r["s"]), count(r["day"]), count(len(r["stretch"]))
    N["stretch.words"] = count(sum(x[4] is not None for x in r["stretch"]))
    rows = ["| Time | From the thought before | Its mind is in | What it says to itself | In English |", "|---|---|---|---|---|"]
    for t, kind, of, step, words, p in r["stretch"]:
        if words is not None:
            came, place = STEPS.get(step, step) if step else "", where_it_is(kind, of)
            time = f"{int(t) // 60}:{int(t) % 60:02d}"
            rows.append(f"| {time} | {came} | {place} | {tidy(words)} | {gloss(to_tuple(p))} |")
    N["sample.stretch"], N["sample.stretch.start"] = Number("\n".join(rows)), Number("\n".join(rows[:14]))


def inner_reasons(folder, N):
    runs = load(folder, "interoception")
    said = [[x for x in r["reasons"] if x.get("same")] for r in runs]
    N["inner.runs"], N["inner.n"] = count(len(runs)), count(sum(map(len, said)))
    N["inner.same"] = ratio([(len(a), len(r["reasons"])) for a, r in zip(said, runs)])
    N["inner.day"] = average([r["noticed"] / (r["days"] - 7) for r in runs], "", 1)
    N["inner.with_cause"] = ratio([(r["with_cause"], r["noticed"]) for r in runs])
    names = {
        "cited": "without the cause",
        "another": "without another",
        "last": "without the last one",
        "moving": "without the most moving one",
    }
    gone = lambda n: [(sum(not x[n] for x in y if n in x), sum(n in x for x in y)) for y in said]
    for k, n in names.items():
        N["inner." + k] = ratio(gone(n))
        if k != "cited":
            N["inner.cited-" + k] = ratio_difference(gone(names["cited"]), gone(n))
    left = lambda x: tuple(x["event"][1:]) == (world.PARTNER, "left")
    for group, keep in (("left", left), ("rest", lambda x: not left(x))):
        N[f"inner.{group}.n"] = count(sum(keep(x) for y in said for x in y))
        for k, n in names.items():
            N[f"inner.{group}.{k}"] = share([[not x[n] for x in y if n in x and keep(x)] for y in said])
    kept = [[x for x in r["secret"] if not x["twin"]["already was"]] for r in runs]
    N["secret.n"] = count(sum(map(len, kept)))
    for k, who in (("noticed", "altered"), ("twin", "twin")):
        N["secret." + k] = ratio([(sum(x[who]["noticed"] for x in y), len(y)) for y in kept])
    found = [[x["altered"] for x in y if x["altered"]["noticed"]] for y in kept]
    N["secret.delay"] = count(np.median([x["took_long"] for y in found for x in y] or [0]))
    N["secret.invented"] = ratio([(sum(x["blamed"] is not None for x in y), len(y)) for y in found])
    longing = lambda x: x["what"] == "longing"
    for k, keep in (("longing", longing), ("others", lambda x: not longing(x))):
        those = [[x["altered"] for x in y if x["altered"]["noticed"] and keep(x)] for y in kept]
        blamed = [[x["blamed"] for x in y if x["blamed"] is not None] for y in those]
        N[f"secret.{k}.n"] = count(sum(map(len, those)))
        N[f"secret.{k}.invented"] = share([[x["blamed"] is not None for x in y] for y in those])
        N[f"secret.{k}.left"] = share([[tuple(b) == (world.PARTNER, "left") for b in y] for y in blamed])


def new_kinds(folder, N):
    on, off = ({r["seed"]: r for r in load(folder, k)} for k in ("new_kinds", "new_kinds_off"))
    O = lists_of_kinds(on.values())
    both = sorted(set(on) & set(off))
    of = lambda r, **how: [t for t in r["new_kinds"] if all(t[k] == v for k, v in how.items())]
    add = lambda ts, k: tuple(sum(t.get(k, (0, 0))[j] for t in ts) for j in (0, 1))
    per_run = lambda k, **how: [add(of(on[s], chance=False, **how), k) for s in sorted(on)]
    N["kind.runs"] = count(len(on))
    planted = [of(on[s], chance=False) for s in sorted(on)]
    enough = [[t for t in ts if t["was_told"] >= 20] for ts in planted]
    found = lambda ts: sum(t["found something"] > 0 for t in ts)
    for k, group in (
        ("found", enough), ("found.all", planted), ("chance", [of(on[s], chance=True) for s in sorted(on)])
    ):
        N["kind." + k] = ratio([(found(ts), len(ts)) for ts in group])
        N["kind." + k + ".n"] = Number(f"{sum(map(found, group))} of {sum(map(len, group))}")
    N["kind.others"] = count(sum(len(r["others"]) for r in on.values()))
    N["kind.tried"] = Number(f"{np.mean([r['n_proposed'] for r in on.values()]):,.0f}")
    N["kind.night"] = count(np.median([t["night"] for ts in planted for t in ts if t["night"] is not None]))
    known = [[t for t in ts if t["found something"]] for ts in planted]
    for k, n in (("holds", "when it holds"), ("not", "when it does not")):
        N["kind." + k] = ratio([add(ts, n) for ts in known])
    N["kind.balanced"] = Number((N["kind.holds"].value + N["kind.not"].value) / 2, "%", 1)
    flat = [t for ts in known for t in ts]
    N["kind.f1"], N["kind.shortcut"] = (
        average([t[k] for t in flat], "", 2) if flat else Number("none") for k in ("f1", "shortcut")
    )
    N["kind.better"] = Number(f"{sum(t['f1'] > t['shortcut'] for t in flat)} of {len(flat)}")
    # By kind, over all runs: those found at least once, and those found in at least half of the runs.
    each = {k.unit_name: [t for ts in enough for t in ts if t["name"] == k.unit_name] for k in O.ONE_EVENT + O.TWO_EVENTS}
    share = {k: found(ts) / len(ts) for k, ts in each.items() if ts}
    N["kind.names"], N["kind.names.any"] = count(len(share)), count(sum(v > 0 for v in share.values()))
    N["kind.names.half"] = count(sum(v >= 0.5 for v in share.values()))
    N["kind.names.never"] = Number(", ".join(f"*{k}*" for k, v in share.items() if not v) or "none")
    # Every kind heard twenty times or more. One that was not found counts as zero.
    for k, n in (("agent", "f1"), ("cut", "shortcut"), ("tree", "tree"), ("ceiling", "tree told the truth")):
        N["kind.all." + k] = average([np.mean([t.get(n, 0.0) for t in ts]) for ts in enough if ts], "", 2)
    for k, two in (("one", False), ("two", True)):
        N[f"kind.{k}.used"], N[f"kind.{k}.random"] = (
            ratio(per_run(n, two=two)) for n in ("used", "by chance")
        )
        N[f"kind.{k}.off"] = ratio([add(of(off[s], chance=False, two=two), "used") for s in sorted(off)])
    N["kind.two.last"] = ratio(per_run("with the last one", two=True))
    N["kind.unheard"], N["kind.aloud"] = ratio(per_run("never heard")), ratio(per_run("used aloud"))
    uses = lambda r: add(of(r, chance=False, two=False), "used")
    N["kind.one.gain"] = ratio_difference([uses(on[s]) for s in both], [uses(off[s]) for s in both])
    N["kind.one.pairs"] = count(len(both))
    # Post hoc: the kinds that it had found, against the same phrases in the same runs without the component.
    had = {s: [t for t in of(on[s], chance=False, two=False) if t["found something"]] for s in both}
    same = {s: [t for t in of(off[s], chance=False, two=False) if t["name"] in {x["name"] for x in had[s]}] for s in both}
    N["kind.known.used"], N["kind.known.off"] = (ratio([add(ts[s], "used") for s in both]) for ts in (had, same))
    N["kind.known.gain"] = ratio_difference(*([add(ts[s], "used") for s in both] for ts in (had, same)))
    good = [t for ts in known for t in ts if not t["two"] and t["f1"] >= 0.7]
    mute = [t for t in good if not t.get("used", (0, 0))[1]]
    N["kind.good.n"], N["kind.good.mute"] = count(len(good)), count(len(mute))
    names = collections.Counter(t["name"] for t in mute)
    N["kind.good.mute.names"] = Number(", ".join(f"*{k}* ({n})" for k, n in names.most_common()) or "none")
    for k, two in (("one", False), ("two", True)):
        N[f"kind.{k}.f1"] = average([np.mean([t["f1"] for t in ts if t["two"] == two]) for ts in known if any(t["two"] == two for t in ts)], "", 2)
    N["kind.f1.half"] = Number(f"{sum(t['f1'] > 0.5 for t in flat)} of {len(flat)}")
    rows = [
        "| Word | In English | The author's condition | Found | The agent's condition | F1 | Tree | Ceiling |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for kind in O.ONE_EVENT + O.TWO_EVENTS:
        name = kind.unit_name
        ts = [t for ts in planted for t in ts if t["name"] == name]
        hit = [t for t in ts if t["found something"]]
        best = max((c for t in hit for c in t["conditions"]), key=lambda c: c[2], default=None)
        mean = lambda k: f"{np.mean([t.get(k, 0.0) for t in ts]):.2f}" if ts else ""
        rows.append(
            f"| *{name}* | {KINDS_IN_ENGLISH[name]} | {kind.rule} | {len(hit)}/{len(ts)} | "
            f"{best[0] if best else ''} | {mean('f1')} | {mean('tree')} | {mean('tree told the truth')} |"
        )
    N["table.kinds"] = Number("\n".join(rows))
    hidden = [t for r in load(folder, "hidden_kinds") for t in of(r)]
    for k, name in (("because", "porque"), ("so", "por isso"), ("and", "e aí"), ("then", "e depois")):
        ts = [t for t in hidden if t["name"] == name]
        N[f"hide.{k}"], N["hide.runs"] = count(found(ts)), count(len(ts))
        if k == "because":
            for a, b in (("used", "used"), ("random", "by chance"), ("last", "with the last one")):
                N["hide." + a] = ratio([t.get(b, (0, 0)) for t in ts])
            N["hide.right"], N["hide.of"] = count(sum(t.get("used", (0, 0))[0] for t in ts)), count(sum(t.get("used", (0, 0))[1] for t in ts))
            heard = collections.Counter(c[0] for t in ts for c in t["conditions"])
            N["hide.conditions"] = Number("; ".join(f'"{c}" ({n})' for c, n in heard.most_common(3)))
            N["hide.several"] = count(sum(len(t["conditions"]) > 1 for t in ts))
            N["hide.true"] = count(sum(any("this one came from the other" in c[0] for c in t["conditions"]) for t in ts))
    links = [
        o for k in ("new_kinds", "hidden_kinds") for r in load(folder, k) for o in r["now and then"] if o[6]
    ]
    N["when.n"], N["when.better"] = count(len(links)), count(sum(o[7] > 0 for o in links))
    N["when.occasions"] = count(sum(o[6] for o in links))
    N["when.gain"] = Number(sum(o[7] for o in links) / max(1, sum(o[6] for o in links)), "+", 3)
    seen = collections.Counter(f"{o[0]} → {o[1]}: {o[2]}" for o in links)
    N["when.common"] = Number("; ".join(f"{k} ({n})" for k, n in seen.most_common(4)))


def language(folder, N):
    arms = {a: load(folder, os.path.join("language", a)) for a in LANGUAGE_ARMS}
    N["lang.runs"] = count(len(arms["full"]))
    said = lambda r, day: r["ages"][day]["says"]
    says = lambda a, k, n, day="27": ratio([(said(r, day)[k], said(r, day)[n]) for r in a])
    rows = ["| Day | Says right | Never heard before | One sentence inside another |", "|---|---|---|---|"]
    for day in ("3", "7", "14", "21", "27"):
        for k, x in (
            ("right", ("right", "n")),
            ("unheard", ("never heard and right", "never heard")),
            ("nested", ("right nested", "n nested")),
        ):
            N[f"lang.{day}.{k}"] = says(arms["full"], *x, day)
        cells = [N[f"lang.{day}.{k}"].text("ci") for k in ("right", "unheard", "nested")]
        rows.append(f"| {day} | " + " | ".join(cells) + " |")
    N["table.language"] = Number("\n".join(rows))
    for a, runs in arms.items():
        N[f"lang.{a}.right"] = says(runs, "right", "n")
        N[f"lang.{a}.I"] = says(runs, "of itself, as I", "of itself")
        N[f"lang.{a}.you"] = says(runs, "of itself, as you", "of itself")
    for k in ("reads", "questions"):
        N["lang." + k] = ratio([(r["ages"]["27"][k][0], r["ages"]["27"][k][-1]) for r in arms["full"]])
    nights = [[r["found something"][k] for k in "FO"] for r in arms["full"]]
    N["lang.week"] = count(sum(all(x is not None and x <= 7 for x in y) for y in nights))
    N["lang.latest"] = count(max((x for y in nights for x in y if x is not None), default=0))
    school = load(folder, os.path.join("language", "school"))
    if school:
        N["order.runs"] = count(len(school))
        for a in school[0]["school"]:
            for day in school[0]["school"][a]:
                # In one run the agent was asleep at one of the ages.
                v = [r["school"][a][day] for r in school if day in r["school"][a]]
                N[f"order.{a.replace(' ', '_')}.{day}"] = ratio([(x["right"], x["n"]) for x in v])
                N[f"order.{a.replace(' ', '_')}.{day}.I"] = ratio([(x["of itself, as I"], x["of itself"]) for x in v])


def to_whom(folder, N):
    """Summarise what the agent calls itself and the partner, by what it hears (exp_overheard.py).

    What it calls itself is a share of what it said about itself, and what it calls the partner a share of
    what it tried to say about the partner. A sentence with both "I" and "you" counts as right for both.
    """
    heard = {
        "overhears": "The other two talk to each other",
        "two_speak_to_it": "The same sentences, said to it by either of the two",
        "one_speaks_to_it": "The same sentences, all said to it by one person",
    }
    rows = [
        '| What it hears | Finds "I" | Finds "you" | Itself as "I" | Itself as "you" | Partner as "you" '
        '| Partner as "she" |',
        "|---|---|---|---|---|---|---|",
    ]
    for arm in TO_WHOM_ARMS:
        runs = load(folder, os.path.join("who_to_whom", arm))
        if not runs:
            return
        if arm == TO_WHOM_ARMS[0]:
            # What it hears, on day 14, before the oldest sentences are forgotten.
            at_14 = [r["ages"]["14"] for r in runs]
            N["who.overhears.heard"] = count(np.mean([x["was_told"] / 14 for x in at_14]))
            N["who.overhears.others"] = ratio([(x["overheard"], x["was_told"]) for x in at_14])
        in_time = lambda k: sum(
            r["found something"][k] is not None and r["found something"][k] <= 7 for r in runs
        )
        last = [r["ages"]["27"] for r in runs]
        own, other = ([x[k] for x in last] for k in ("of itself", "of the partner"))
        said = lambda c: c["n"] - c.get("went silent", 0)
        among = lambda cs, of, *k: ratio([(sum(c.get(x, 0) for x in k), of(c)) for c in cs])
        a = f"who.{arm.split('_')[0]}."
        N["who.runs"], N[a + "finds.I"], N[a + "finds.you"] = map(count, (len(runs), in_time("F"), in_time("O")))
        N[a + "I"], N[a + "you"] = (among(own, said, *k) for k in (("says I", "says both"), ("says you",)))
        N[a + "partner.you"] = among(other, lambda c: c["n"], "says you", "says both")
        N[a + "partner.she"] = among(other, lambda c: c["n"], "says she")
        N[a + "right"] = ratio([(x["says"]["right"], x["says"]["n"]) for x in last])
        cells = [f"{N[a + k].text()} of {len(runs)}" for k in ("finds.I", "finds.you")]
        cells += [N[a + k].text("ci") for k in ("I", "you", "partner.you", "partner.she")]
        rows.append(f"| {heard[arm]} | " + " | ".join(cells) + " |")
    N["table.who"] = Number("\n".join(rows))


def baselines(folder, N):
    runs = load(folder, "baselines")
    N["base.runs"] = count(len(runs))
    key = lambda g: " ".join([g[0]] + [f"{x:g}" for x in g[1:]])
    methods = (
        ("ours", "ours", "**The agent**"),
        ("last", "last event", "Whatever happened last"),
        ("pair", "most frequent pair", "Most frequent pair"),
        ("hawkes", key(CLASSIC), "Hawkes process, tuned"),
        ("assisted", key(ASSISTED), "Assisted Hawkes process, tuned"),
        ("causes", key(CAUSES_ONLY), "The same, tuned for causes only"),
    )
    share = lambda c, *k: sum(c.get(x + " right", 0) for x in k) / max(1, sum(c.get(x, 0) for x in k))
    mean = {}
    rows = [
        "| | The person's reactions | Other caused events | Events from nothing | Mean, cause and nothing |",
        "|---|---|---|---|---|",
    ]
    for k, name, title in methods:
        cs = [r["who"][name] for r in runs]
        N[f"base.{k}.reactions"], N[f"base.{k}.rest"], N[f"base.{k}.nothing"], N[f"base.{k}.all"] = (
            average([share(c, *x) for c in cs], "%", 1)
            for x in (("reactions",), ("rest",), ("nothing",), ("reactions", "rest"))
        )
        mean[k] = np.array([(share(c, "reactions", "rest") + share(c, "nothing")) / 2 for c in cs])
        N[f"base.{k}.mean"] = average(mean[k], "%", 1)
        if k != "ours":
            N[f"base.ours-{k}"] = average(mean["ours"] - mean[k], "pt", 1)
            N[f"base.above-{k}"] = count(int((mean["ours"] > mean[k]).sum()))
        cells = [N[f"base.{k}.{x}"].text("ci") for x in ("reactions", "rest", "nothing", "mean")]
        rows.append(f"| {title} | " + " | ".join(cells) + " |")
    N["table.baselines"] = Number("\n".join(rows))


def memory_span(folder, N):
    runs = load(folder, "memory_span")
    v = lambda k: np.array([r["value"][k] for r in runs])
    N["span.runs"], N["span.ours"] = count(len(runs)), average(v("ours"))
    parts = {
        "1": "last 1", "2": "last 2", "7": "last 7", "older": "before the last 7", "all": "everything"
    }
    for k, name in parts.items():
        N["span." + k], N["span.ours-" + k] = average(v(name)), average(v("ours") - v(name), "+")
        N["span.above-" + k] = count(int((v("ours") > v(name)).sum()))
    ages = [r["age"] for r in runs]
    N["span.median"] = Number(float(np.median([x for a in ages for x in a])), "", 1)
    N["span.week"] = ratio([(sum(x > 7 for x in a), len(a)) for a in ages])


def own_exploration(folder, N):
    """Compare what the agent says of its own exploration with the same minutes without exploration."""
    runs = load(folder, "exploration")
    if not runs:
        raise IndexError("no runs of this part")
    acts = [[x for x in r["r"] if x["same"] == 0] for r in runs]
    gone = lambda x, what: x[what] is not None and x[what] >= 2
    draw, cited = "no exploration", "without the cited"
    N["wish.runs"], N["wish.acts"] = count(len(runs)), count(sum(map(len, acts)))
    N["wish.claimed"] = share([[x["exploration"] for x in y] for y in acts])
    N["wish.gone"] = share([[gone(x, draw) for x in y] for y in acts])
    asked = [[x for x in y if x["answer"]["value"]] for y in acts]
    N["wish.asked"] = count(sum(map(len, asked)))
    for name, claim in (("yes", True), ("no", False)):
        mine = lambda per_run: [[x for x in y if x["exploration"] == claim] for y in per_run]
        N[f"wish.{name}.n"] = count(sum(map(len, mine(acts))))
        N[f"wish.{name}.gone"] = share([[gone(x, draw) for x in y] for y in mine(acts)])
        # Outcome 1 or more: not said in the same minute.
        N[f"wish.{name}.at_once"] = share([[x[draw] >= 1 for x in y] for y in mine(acts)])
        N[f"wish.{name}.left"] = count(sum(x[draw] < 2 for y in mine(acts) for x in y))
        N[f"wish.{name}.later"] = count(sum(x[draw] == 1 for y in mine(acts) for x in y))
        N[f"wish.{name}.cited"] = share([[gone(x, cited) for x in y if x[cited] is not None] for y in mine(acts)])
        N[f"wish.{name}.said"] = share([[x["answer"]["the exploration"] for x in y] for y in mine(asked)])
    for name in ("episode", "motive"):
        key = "the time" if name == "episode" else "the motive"
        N["wish.say." + name] = share([[x["answer"][key] for x in y] for y in asked])
    # Acts that are gone without at least one of the reasons that the agent names.
    known = [[x for x in y if x[cited] is not None] for y in acts]
    N["named.episode"] = share([[gone(x, cited) for x in y] for y in known])
    N["named.either"] = share([[gone(x, cited) or (x["exploration"] and gone(x, draw)) for x in y] for y in known])
    N["named.gain"] = ratio_difference(
        [(sum(gone(x, cited) or (x["exploration"] and gone(x, draw)) for x in y), len(y)) for y in known],
        [(sum(gone(x, cited) for x in y), len(y)) for y in known],
    )
    # Exploration set from outside: how often the act changes, and how often the agent then says that it was
    # exploration.
    others = [[y for x in one for y in x["another draw"]] for one in acts]
    N["wish.set.gone"] = share([[y[0] >= 2 for y in one] for one in others])
    N["wish.set.claimed"] = share([[y[1] for y in one if y[1] is not None] for one in others])
    for k in range(4):
        N[f"wish.week.{k + 1}"] = ratio([(r["weeks"][k][1], r["weeks"][k][0]) for r in runs])
    for k, name in enumerate(("yes", "no")):
        N[f"wish.liked.{name}"] = ratio([(r["well received"][k][1], r["well received"][k][0]) for r in runs])
    apart = [share([[gone(x, draw) for x in y if x["exploration"] == c] for y in [one]]).value for one in acts for c in (True, False)]
    N["wish.apart.runs"] = count(sum(a - b > 0.5 for a, b in zip(apart[::2], apart[1::2])))
    for k, (_, f) in enumerate(EXPLORATION_CRITERIA, 1):
        N[f"crit.E{k}"] = Number("met" if f(folder)[0] else "**not met**")


def order_of_a_life(folder, N):
    """Summarise the runs with one order removed at a time, against the same run in order."""
    import exp_order as O
    import run_all as R

    runs = {arm: load(folder, os.path.join("order", arm)) for arm in R.WORLDS}
    if not all(runs.values()):
        raise IndexError("no runs of this part")
    T = {arm: O.numbers(rs) for arm, rs in runs.items()}
    N["size.runs"], N["size.days"] = count(len(runs["whole"])), count(runs["whole"][0]["days"])
    shares = {
        "right": "says it right", "words": "the right words", "I": "of itself, as I", "heard": "the partner understands",
        "cause": "caused, right", "nothing": "from nothing, right", "points": "points, right",
        "reaction": "right reaction", "link": "told link was so", "cited": "without the cited",
        "other": "without another", "episode": "the episode was so", "tomorrow": "tomorrow", "always": "always comes",
        "true": "true sentences",
    }
    rates = {
        "talk": ("utterances per day", 1), "turns": ("turning points per life", 1),
        "turns.real": ("turning points per life, real", 2), "turns.false": ("turning points per life, false", 2),
        "sentences": ("sentences in the life", 1),
    }
    some = lambda pairs: sum(n for _, n in pairs) > 0
    widest = 0.0
    for arm, t in T.items():
        for key, name in shares.items():
            x = N[f"size.{arm}.{key}"] = ratio(t[name]) if some(t[name]) else Number("–")
            if key in ("right", "I", "cause") and x.interval is not None:
                widest = max(widest, x.interval[1] - x.interval[0])
        for key, (name, digits) in rates.items():
            N[f"size.{arm}.{key}"] = ratio(t[name], "", digits)
        N[f"size.{arm}.week"] = ratio_difference(t["tomorrow"], t["always comes"])
        if some(t["without the cited"]) and some(t["without another"]):
            N[f"size.{arm}.gap"] = ratio_difference(t["without the cited"], t["without another"])
        ours, prior = ([a / n for a, n in t["choice: " + k] if n] for k in ("ours", "prior only"))
        if ours:
            N[f"size.{arm}.choice"] = average(np.array(ours) - np.array(prior), "+")
        N[f"size.{arm}.talk.total"] = count(int(sum(a for a, _ in t["utterances per day"])))
    N["size.widest"] = Number(100 * widest, "", 0)
    columns = ("right", "I", "cause", "talk", "episode", "turns", "sentences")
    rows = [
        "| Out of order | Says it right | Itself as \"I\" | Right cause | Utterances a day | Cited episode was so "
        "| Turning points | Sentences in its life |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm, title in OUT_OF_ORDER.items():
        rows.append(f"| {title} | " + " | ".join(N[f"size.{arm}.{c}"].text() for c in columns) + " |")
    N["table.order"] = Number("\n".join(rows))
    for k, (_, f) in enumerate(ORDER_CRITERIA, 1):
        ok = f(folder)[0]
        N[f"crit.O{k}"] = Number("not measured" if ok is None else "met" if ok else "**not met**")


def the_thesis(folder, N):
    """Summarise the main evaluation: the whole agent in the ordered life, against its ablations."""
    import exp_order as O
    import run_all as R

    runs = {arm: load(folder, os.path.join("thesis", arm)) for arm in CONDITIONS}
    if not all(runs.values()):
        raise IndexError("no runs of this part")
    n = len(runs["whole"])
    named = [arm for arm in CONDITIONS if arm != "whole" and arm not in NOT_NAMED]
    N["whole.runs"], N["whole.days"] = count(n), count(runs["whole"][0]["days"])
    N["whole.conditions"], N["whole.copies"] = count(len(runs)), count(len(runs) - 1)
    has = {arm: O.parts(rs) for arm, rs in runs.items()}
    everything = {arm: sum(all(x.values()) for x in lives) for arm, lives in has.items()}
    N["whole.all"], N["whole.others.most"] = count(everything["whole"]), count(max(everything[k] for k in named))
    N["whole.others.total"], N["whole.others.lives"] = count(sum(everything[k] for k in named)), count(sum(len(runs[k]) for k in named))
    for arm in CONDITIONS:
        N[f"all.{arm}"] = count(everything[arm])
        N[f"parts.{arm}"] = average([sum(x.values()) for x in has[arm]], "", 1)
        for part, (key, _) in PARTS.items():
            N[f"part.{arm}.{key}"] = count(sum(x[part] for x in has[arm]))
    # Lives that miss a part, and which part.
    for arm in ("whole",) + NOT_NAMED:
        missed = [(r["s"], [lower(PARTS[k][1]) for k, v in x.items() if not v]) for r, x in zip(runs[arm], has[arm]) if not all(x.values())]
        N[f"missed.{arm}"] = Number("; ".join(f"seed {s}: {', '.join(k)}" for s, k in missed) or "none")
    rows = ["| | " + " | ".join(CONDITIONS.values()) + " |", "|---|" + "---|" * len(CONDITIONS)]
    faculty = None
    for part, (key, title) in PARTS.items():
        if O.PARTS[part] != faculty:
            faculty = O.PARTS[part]
            rows.append(f"| *{faculty[0].upper() + faculty[1:]}* |" + " |" * len(CONDITIONS))
        rows.append(f"| {title} | " + " | ".join(N[f"part.{arm}.{key}"].text() for arm in CONDITIONS) + " |")
    rows.append("| **All fourteen in the same life** | " + " | ".join(f"**{everything[arm]}**" for arm in CONDITIONS) + " |")
    N["table.parts"] = Number("\n".join(rows))

    # Predictions written before the runs: + is expected to stay, - to go, = and X are settled by construction
    # (stay, go), and ? is open.
    right, total, against, silent = collections.Counter(), collections.Counter(), [], []
    cases = {arm: O.enough_cases(runs[arm]) for arm in R.OF_THE_THESIS_NOW}
    for part, signs in R.EXPECTED_IN_FOURTEEN.items():
        for arm, sign in zip(R.OF_THE_THESIS_NOW, signs):
            if arm == "whole":
                continue
            k = sum(x[part] for x in has[arm])
            # As in run_all.py: a part expected to stay, but without cases enough to tell, counts as neither.
            if sign == "+" and k < math.ceil(10 * n / 12) and sum(x[part] for x in cases[arm]) < math.ceil(10 * n / 12):
                silent.append(f"{lower(PARTS[part][1])} under *{lower(CONDITIONS[arm])}* ({k} of the {sum(x[part] for x in cases[arm])} lives with cases enough)")
                continue
            ok = k >= math.ceil(10 * n / 12) if sign in "+=" else k <= 2 * n // 12
            total[sign] += 1
            right[sign] += ok and sign != "?"
            if not ok and sign != "?":
                verb = "to stay" if sign in "+=" else "to go"
                against.append(f"{lower(PARTS[part][1])} under *{lower(CONDITIONS[arm])}* ({verb}{', settled' if sign in 'X=' else ''}; {k} of {n})")
    for sign, key in (("-", "goes"), ("+", "stays"), ("X", "had_to_go"), ("=", "had_to_stay")):
        N[f"cells.{key}.total"], N[f"cells.{key}.right"] = count(total[sign]), count(right[sign])
    N["cells.total"], N["cells.open"] = count(sum(total.values()) + len(silent)), count(total["?"])
    N["cells.stays.expected"], N["cells.silent.n"] = count(total["+"] + len(silent)), count(len(silent))
    N["cells.against"], N["cells.silent"] = Number("; ".join(against) or "none"), Number("; ".join(silent) or "none")

    # Measures from which the parts are computed.
    T = {arm: O.numbers(rs) for arm, rs in runs.items()}
    how_short(runs["whole"], has["whole"], T["whole"], "short", N)
    some = lambda pairs: sum(b for _, b in pairs) > 0
    for arm, t in T.items():
        for key, name in MEASURES.items():
            N[f"now.{arm}.{key}"] = ratio(t[name]) if some(t[name]) else Number("–")
        for key, (name, digits) in RATES.items():
            N[f"now.{arm}.{key}"] = ratio(t[name], "", digits) if some(t[name]) else Number("–")
        # Share of the events, with or without a cause, for which the agent names a cause, right or wrong.
        said = [(r["causes"].get("points", 0), r["causes"].get("caused", 0) + r["causes"].get("from nothing", 0)) for r in runs[arm]]
        N[f"now.{arm}.names_a_cause"] = ratio(said) if some(said) else Number("–")
        N[f"now.{arm}.drift"] = ratio(t["led to by the previous one"]) if some(t["led to by the previous one"]) else Number("–")
        for key, a, b in (("week", "tomorrow", "always comes"), ("gap", "without the cited", "without another"),
                          ("could_have.gain", "could have been", "with the ends exchanged"),
                          ("coming.gain", "what it fears and bets on came", "those at the same hour, another day")):
            if some(t[a]) and some(t[b]):
                N[f"now.{arm}.{key}"] = ratio_difference(t[a], t[b])
        for key, less in (("choice", "prior only"), ("choice.over_chance", "chance")):
            d = np.array([r["choice"]["ours"][0] - r["choice"][less][0] for r in runs[arm] if "ours" in r["choice"]])
            if len(d):
                N[f"now.{arm}.{key}"], N[f"now.{arm}.{key}.lower"] = average(d, "+"), count(int((d < 0).sum()))
        lives = [r["inside"] for r in runs[arm] if r["inside"]]
        if lives:
            places = {"now": "now", "lived": "lived", "could": "could have been", "may": "may come", "made": "makes up"}
            for key, name in places.items():
                N[f"now.{arm}.at.{key}"] = average([100 * x["where"][name] for x in lives], "", 0)
            for what in {k for x in lives for k in x["what it is on"]}:
                N[f"now.{arm}.on.{what}"] = average([100 * x["what it is on"].get(what, 0.0) for x in lives], "", 0)
            N[f"now.{arm}.more"] = average([100 * x["together"] for x in lives], "", 0)
            # Other endings imagined for what it had lived, and bets made, in the weeks measured.
            N[f"now.{arm}.other_ends"] = average([x["past"]["could_have"][1] for x in lives], "", 0)
            N[f"now.{arm}.bets"] = average([x["future"]["bet"][1] for x in lives], "", 0)
            N[f"now.{arm}.thread"] = average([x["thread"] for x in lives], "", 1)
            hours = sum(x["waking_hours"] for x in lives)
            N[f"now.{arm}.per_hour"] = Number(sum(x["thoughts"] for x in lives) / hours, "", 0)
        asked = [[s for _, s in r["ages"][-1]["who"]] for r in runs[arm] if r["ages"]]
        N[f"now.{arm}.says_who"] = count(sum(any(s.startswith("eu sou ") for s in ws) for ws in asked))
        N[f"now.{arm}.knows_not"] = count(sum(ws == ["eu não sei mais"] for ws in asked))
    # Cost of late reactions for the first choice, in pairs of lives with the same seed.
    d = np.array([a["choice"]["ours"][0] - a["choice"]["chance"][0] - b["choice"]["ours"][0] + b["choice"]["chance"][0]
                  for a, b in zip(runs["whole"], runs["answers"]) if "ours" in a["choice"] and "ours" in b["choice"]])
    if len(d):
        N["answers.cost"], N["answers.cost.lower"] = average(d, "+"), count(int((d > 0).sum()))
    # Attribution of the partner's reactions: what each agent takes as an answer to itself.
    for arm, key in (("whole", "whole"), ("house", "house"), ("answers", "answers"), ("open_loop", "open")):
        w = [r["whose"] for r in runs[arm]]
        for k, field in (("utterances", "utterances"), ("reacted", "partner reacted"), ("claimed", "took as its own"), ("claimed.right", "and it was"), ("doubt", "in doubt"), ("right_after", "partner reacted right after")):
            N[f"{key}.{k}"] = count(sum(x[field] for x in w))
    # Reactions of the partner that were not to the agent.
    w = [r["whose"] for r in runs["whole"]]
    every, own = sum(x["partner_reactions"] for x in w), sum(x["to_it"] for x in w)
    N["own.all_mine.wrong"], N["whole.reactions"], N["whole.reactions.to_it"] = Number(1 - own / max(1, every), "%", 0), count(every), count(own)
    # Lives in which the witness takes as its own most of the reactions that came right after its utterances.
    w = [r["whose"] for r in runs["open_loop"]]
    N["open.runs"] = count(len(w))
    N["open.fooled"] = count(sum(x["took as its own"] > 0.5 * max(1, x["partner reacted right after"]) for x in w))
    N["open.not_fooled"] = count(sum(x["took as its own"] == 0 for x in w))
    # Cause that the witness gives for a reaction of the partner: itself, something else, or none.
    seen, named, itself = (sum(r["causes"].get(k, 0) for r in runs["open_loop"]) for k in ("hers caused", "hers points", "by me"))
    N["open.reactions"], N["open.by_me"], N["open.elsewhere"], N["open.unexplained"] = count(seen), count(itself), count(named - itself), count(seen - named)
    # Manner of speaking, as the share of the utterances of each life.
    for arm in CONDITIONS:
        spoke = [r["manners"] for r in runs[arm] if sum(r["manners"].values()) >= 10]
        for manner in ("as lived", "warning", "fiction", "lie"):
            if spoke:
                N[f"now.{arm}.manner.{manner}"] = average([m.get(manner, 0) / sum(m.values()) for m in spoke], "%", 0)
    # Motive for speaking, as the share of the utterances of each life: exploration, a goal, and so on.
    for arm in CONDITIONS:
        moved = [r["motives"] for r in runs[arm] if sum(r["motives"].values()) >= 10]
        for motive in ("experiment", "decided", "please", "longing"):
            if moved:
                N[f"now.{arm}.motive.{motive}"] = average([m.get(motive, 0) / sum(m.values()) for m in moved], "%", 0)
    # Regularities that the agent tells (what usually follows what), and how many of them are true.
    for arm in ("whole", "house", "answers"):
        told = [age["links"] for r in runs[arm] for age in r["ages"]]
        N[f"{arm}.lessons.right"], N[f"{arm}.lessons"] = count(sum(x[2] for x in told)), count(sum(x[3] for x in told))
    # Learning by week, in the life in order and in two out of order; and right causes by day after a change
    # in the team.
    rows = ["| | " + " | ".join(f"Week {w}" for w in range(1, 7)) + " |", "|---|" + "---|" * 6]
    for arm in ("whole", "house", "answers"):
        causes, choices = [], []
        for w in range(6):
            pairs = [(r["causes"].get(f"week {w} right", 0), r["causes"].get(f"week {w}", 0)) for r in runs[arm]]
            d = [r["choice"][f"ours week {w}"][0] - r["choice"][f"chance week {w}"][0] for r in runs[arm] if f"ours week {w}" in r["choice"]]
            N[f"week.{arm}.{w + 1}.cause"] = ratio(pairs, "%", 0) if some(pairs) else Number("–")
            N[f"week.{arm}.{w + 1}.choice"] = average(d, "+", 2) if len(d) > n / 2 else Number("–")
            causes.append(N[f"week.{arm}.{w + 1}.cause"].text())
            choices.append(N[f"week.{arm}.{w + 1}.choice"].text())
        title = {"whole": "In order", "house": "House out of order", "answers": "Answers at another hour"}[arm]
        rows += [f"| {title}: right cause | " + " | ".join(causes) + " |", f"| {title}: first choice above chance | " + " | ".join(choices) + " |"]
    N["table.weeks"] = Number("\n".join(rows))
    for key, name in (("change", "day"), ("change.new", "newcomer")):
        for day in range(7):
            pairs = [(r["causes"].get(f"{name} {day} right", 0), r["causes"].get(f"{name} {day}", 0)) for r in runs["whole"]]
            N[f"{key}.{day}"] = ratio(pairs, "%", 0) if some(pairs) else Number("–")
    later = [N[f"change.{day}"].value for day in range(1, 7) if not isinstance(N[f"change.{day}"].value, str)]
    if later:
        N["change.low"], N["change.high"] = Number(min(later), "%", 0), Number(max(later), "%", 0)
    # Share of the lives with all fourteen parts, with the exact interval.
    N["whole.all.share"] = Number(everything["whole"] / n, "%", 0, exact(everything["whole"], n))
    N["whole.all.low"], N["whole.all.high"] = (Number(x, "%", 0) for x in exact(everything["whole"], n))
    # Same-seed pairs with a double dissociation: with the services shuffled the agent loses the causes and
    # still knows its own effects, and with late reactions the reverse.
    one, six = (next(part for part, (key, _) in PARTS.items() if key == k) for k in ("causes", "effects"))
    N["orders.crossed"] = count(sum(not h[one] and h[six] and a[one] and not a[six] for h, a in zip(has["house"], has["answers"])))
    N["void.mean"] = N["parts.void"]
    rows = ["| | " + " | ".join(SHORT) + " |", "|---|" + "---|" * len(SHORT)]
    lines = {
        "Events traced to the right cause": "cause",
        "Real turning points in a life": "turns.real",
        "Secret changes noticed": "notices",
        "Waking time in a thread": "drift",
        "Thoughts with words": "with_words",
        "Those words say what it thought": "inner_right",
        'Itself as "I"': "I",
        "Reactions to it that it knew were to it": "own",
        "Cited episode was so": "episode",
        "Act gone without the want": "want",
        "Act gone without the runner-up": "runner_up",
        "Days on which it goes everywhere": "everywhere",
        "What could have been, could have": "could_have",
        "What it feared or bet on, came": "came",
        "What it hoped for, came": "hopes",
        "Says it right": "right",
        "Sentences in the life it tells": "sentences",
        "Dated sentences that are true": "dated",
        "Sentences where its act led to something": "author",
        "What it tells is rarer than": "rarer",
        "What the reader tells is rarer than": "reader.rarer",
        "Utterances a day": "talk",
    }
    for title, key in lines.items():
        cells = []
        for arm in CONDITIONS:
            x = N[f"now.{arm}.{key}"]
            whole_points = not isinstance(x.value, str) and x.unit == "%"
            cells.append(Number(100 * x.value, "", 0).text() if whole_points else x.text())
        percent = any(N[f"now.{arm}.{key}"].unit == "%" for arm in CONDITIONS if not isinstance(N[f"now.{arm}.{key}"].value, str))
        rows.append(f"| {title}{', %' if percent else ''} | " + " | ".join(cells) + " |")
    N["table.values"] = Number("\n".join(rows))
    for k, (_, f) in enumerate(R.CRITERIA_OF_FOURTEEN, 1):
        ok = f(folder)[0]
        N[f"crit.N{k}"] = Number("not measured" if ok is None else "met" if ok else "**not met**")


def how_short(runs, has, T, key, N):
    """Record, for the lives that miss a part, the counts of the measures that the part asks for."""
    asked = {"episode": MEASURES["episode"], "dated": MEASURES["dated"], "want": MEASURES["want"]}
    for i, (r, x) in enumerate(zip(runs, has)):
        if all(x.values()):
            continue
        for name, what in asked.items():
            N[f"{key}.{r['s']}.{name}"], N[f"{key}.{r['s']}.{name}.of"] = count(int(T[what][i][0])), count(int(T[what][i][1]))
        N[f"{key}.{r['s']}.turns"] = count(int(T[RATES["turns.told"][0]][i][0]))


def found_out_later(folder, N):
    """Count the causes that the agent gives when something it said is found out to be false.

    The partner finds it out hours later. The cause is traced if it is an act of the agent within one minute
    of that utterance. Read from the raw records of the whole agent.
    """
    cases, traced, nothing, hours = 0, 0, 0, []
    for f in sorted(glob.glob(os.path.join(folder, "raw", "whole_*.json.gz"))):
        if f.endswith("days.json.gz"):
            continue
        with gzip.open(f, "rt", encoding="utf-8") as g:
            d = json.load(g)
        said = {x["number"]: x["t"] for x in d["utterances"]}
        place = {tuple(x): i for i, x in enumerate(d["perceived"])}
        cause = {i: c for i, c, *_ in d["said because"]}
        for t, who, what, by in d["happened"]:
            if (who, what) == ("partner", "found out") and by in said and (t, who, what) in place:
                c = cause.get(place[t, who, what])
                cases, nothing = cases + 1, nothing + (c is None)
                traced += c is not None and c[1] == "me" and abs(c[0] - said[by]) <= 1
                hours.append((t - said[by]) / 60)
    if not cases:
        raise IndexError("no raw records")
    N["late.n"], N["late.traced"], N["late.nothing"], N["late.hours"] = count(cases), count(traced), count(nothing), Number(np.mean(hours), "", 0)


def out_of_the_void(folder, N):
    """Summarise the lives with six weeks in the void followed by six weeks in the environment."""
    import exp_order as O

    rs = load(folder, "out_of_the_void")
    has = O.parts(rs)
    N["out.runs"], N["out.all"] = count(len(rs)), count(sum(all(x.values()) for x in has))
    N["out.mean"] = average([sum(x.values()) for x in has], "", 1)
    how_short(rs, has, O.numbers(rs), "short.out", N)
    missed = [(r["s"], [lower(PARTS[k][1]) for k, v in x.items() if not v]) for r, x in zip(rs, has) if not all(x.values())]
    N["out.missed"] = Number("; ".join(f"seed {s}: {', '.join(k)}" for s, k in missed) or "none")
    # First memory that each life tells.
    first = [next((w for p, w in r["ages"][-1]["life"] if p[0] == "first_memory"), "") for r in rs]
    N["out.first"] = Number("; ".join(first))


def the_twin(folder, N):
    """Summarise the twin test: the witness with the random numbers of the acting agent (exp_twin.py)."""
    rs = load(folder, "twin")
    N["twin.runs"], N["twin.days"] = count(len(rs)), count(rs[0]["days"])
    N["twin.same"] = count(sum(all(r["same"].values()) for r in rs))
    for key, what in (("acts", "the acts"), ("episodes", "the memories"), ("thoughts", "the thoughts"), ("links", "the causes"), ("words", "the words")):
        N[f"twin.{key}"] = count(sum(r["how many"][what] for r in rs))
    N["twin.claimed"] = count(sum(r["the twin: took as its own, and it was"][0] for r in rs))
    N["twin.actor.claimed"], N["twin.actor.right"] = (count(sum(r["the one who acts: took as its own, and it was"][k] for r in rs)) for k in (0, 1))


def the_thesis_before(folder, N):
    """Summarise the main evaluation of version 4.

    It has ten conditions, looser thresholds, and a hand-written rule for the attribution of reactions.
    """
    import exp_order as O
    import run_all as R

    runs = {arm: load(folder, os.path.join("thesis", arm)) for arm in R.CONDITIONS}
    n = len(runs["whole"])
    everything = {arm: sum(all(x.values()) for x in O.parts_before(rs)) for arm, rs in runs.items()}
    N["whole.runs"], N["whole.all"] = count(n), count(everything["whole"])
    N["whole.others.most"] = count(max(v for k, v in everything.items() if k != "whole"))
    right = total = 0
    for part, signs in R.EXPECTED.items():
        for arm, sign in zip(R.CONDITIONS, signs):
            if sign != "?":
                k = sum(x[part] for x in O.parts_before(runs[arm]))
                right, total = right + (k >= math.ceil(10 * n / 12) if sign == "+" else k <= 2 * n // 12), total + 1
    N["cells.right"], N["cells.total"] = count(right), count(total)
    for arm in ("whole", "hours"):
        N[f"{arm}.choice"] = average(np.array([r["choice"]["ours"][0] - r["choice"]["prior only"][0] for r in runs[arm] if "ours" in r["choice"]]), "+")
    t = runs["open_loop"]
    N["open.claimed"] = count(sum(r["reaction"][2] for r in t))
    N["open.learned"] = count(sum(r["causes"].get("by me", 0) for r in t))
    N["open.reactions"] = count(sum(r["causes"].get("hers caused", 0) for r in t))
    for k, (_, f) in enumerate(R.THESIS_CRITERIA, 1):
        ok = f(folder)[0]
        N[f"crit.T{k}"] = Number("not measured" if ok is None else "met" if ok else "**not met**")


def the_sixth(folder, N):
    """Summarise the main evaluation of version 6.

    It has thirteen parts, and the order of the events and that of the reactions are shuffled together.
    """
    import exp_order as O
    import run_all as R

    runs = {arm: load(folder, os.path.join("thesis", arm)) for arm in R.OF_THE_THESIS + R.NOT_NAMED}
    n = len(runs["whole"])
    has = {arm: O.parts_of_thirteen(rs) for arm, rs in runs.items()}
    everything = {arm: sum(all(x.values()) for x in lives) for arm, lives in has.items()}
    N["whole.runs"], N["whole.all"] = count(n), count(everything["whole"])
    N["whole.others.most"] = count(max(everything[arm] for arm in R.OF_THE_THESIS if arm != "whole"))
    N["all.no_routines"], N["all.no_feeling"] = count(everything["no_routines"]), count(everything["no_feeling"])
    out = O.parts_of_thirteen(load(folder, "out_of_the_void"))
    N["out.runs"], N["out.all"] = count(len(out)), count(sum(all(x.values()) for x in out))
    own = next(part for part, (key, _) in PARTS.items() if key == "effects")
    N["part.whole.effects"] = count(sum(x[own] for x in has["whole"]))
    right, total = collections.Counter(), collections.Counter()
    for part, signs in R.EXPECTED_IN_THIRTEEN.items():
        for arm, sign in zip(R.OF_THE_THESIS, signs):
            if arm != "whole" and sign in "+-":
                k = sum(x[part] for x in has[arm])
                total[sign] += 1
                right[sign] += k >= math.ceil(10 * n / 12) if sign == "+" else k <= 2 * n // 12
    for sign, key in (("-", "goes"), ("+", "stays")):
        N[f"cells.{key}.total"], N[f"cells.{key}.right"] = count(total[sign]), count(right[sign])
    above = {arm: {r["s"]: r["choice"]["ours"][0] - r["choice"]["chance"][0] for r in runs[arm] if "ours" in r["choice"]} for arm in ("whole", "hours")}
    N["whole.choice.over_chance"] = average(np.array(list(above["whole"].values())), "+")
    N["hours.cost"] = average(np.array([above["whole"][s] - x for s, x in above["hours"].items() if s in above["whole"]]), "+")
    for k, (_, f) in enumerate(R.CRITERIA_OF_THIRTEEN, 1):
        ok = f(folder)[0]
        N[f"crit.N{k}"] = Number("not measured" if ok is None else "met" if ok else "**not met**")


def when_each_part_arrives(folder, N):
    """Count in how many of the same lives, at younger ages, each part is already present."""
    import exp_order as O
    import run_all as R

    lives = {days: load(folder, os.path.join("ages", str(days))) for days, _ in R.AGES}
    lives[42] = load(folder, os.path.join("thesis", "whole"))
    has = {days: O.parts(rs) for days, rs in lives.items()}
    enough = {days: O.enough_cases(rs) for days, rs in lives.items()}
    n = len(lives[42])
    N["ages.runs"] = count(n)
    for days, xs in has.items():
        N[f"ages.{days}.all"] = count(sum(all(x.values()) for x in xs))
        N[f"ages.{days}.mean"] = average([sum(x.values()) for x in xs], "", 1)
    rows = ["| | " + " | ".join(f"Day {days}" for days in has) + " |", "|---|" + "---|" * len(has)]
    for part, (key, title) in PARTS.items():
        cells = []
        for days, xs in has.items():
            N[f"ages.{days}.{key}"] = count(sum(x[part] for x in xs))
            # Telling the same life takes three life stories, a week apart, and some parts ask for a number of
            # cases that a young life has not had.
            missing = sum(not x[part] for x in enough[days])
            cells.append("–" if missing == n else N[f"ages.{days}.{key}"].text() + (f" ({missing})" if missing else ""))
        rows.append(f"| {title} | " + " | ".join(cells) + " |")
    rows.append("| **Parts in a life, on average** | " + " | ".join(f"**{N[f'ages.{days}.mean'].text()}**" for days in has) + " |")
    N["table.ages"] = Number("\n".join(rows))
    for days, rs in lives.items():
        T = O.numbers(rs)
        for key, name in (("right", "says it right"), ("I", "of itself, as I"), ("cause", "caused, right"), ("with_words", "with words")):
            N[f"at.{days}.{key}"] = ratio(T[name])
        d = np.array([r["choice"]["ours"][0] - r["choice"]["prior only"][0] for r in rs if "ours" in r["choice"]])
        if len(d):
            N[f"at.{days}.choice"] = average(d, "+")


def what_it_really_says(folder, N):
    """Compare the value of what the agent says with that of its other options at the same minute.

    Also, by recomputing the choice without one act, how often the first choice of the agent, and that of a
    ridge regression, depends on the act that weighed most.
    """
    rs = [r for r in load(folder, "utterances") if r["n"]]
    v = lambda k: np.array([r["value"][k] for r in rs])
    N["said.runs"], N["said.n"] = count(len(rs)), count(sum(r["n"] for r in rs))
    N["said.options"] = Number(float(np.mean([r["options"] for r in rs])), "", 0)
    names = {"did": "did", "learned": "learned from life", "push": "with the push", "prior": "prior only", "ridge": "ridge", "chance": "at random", "best": "the best"}
    for key, name in names.items():
        N[f"said.{key}"] = average(v(name))
    for a, b in (("did", "prior"), ("learned", "prior"), ("did", "learned"), ("did", "ridge"), ("ridge", "prior"), ("did", "chance")):
        d = v(names[a]) - v(names[b])
        N[f"said.{a}-{b}"], N[f"said.{a}-{b}.ahead"] = average(d, "+"), count(int((d > 0).sum()))
    for key, name in (("agent", "on paper, the agent"), ("ridge", "on paper, the ridge")):
        N[f"paper.{key}.top"] = ratio([(r[name][0], r[name][2]) for r in rs])
        N[f"paper.{key}.other"] = ratio([(r[name][1], r[name][2]) for r in rs])


def verdict(f, folder):
    """Return whether a criterion is met, or None if the runs that it reads do not exist."""
    import run_all as R
    return None if any(not load(folder, x) for x in R.NEEDS[f]) else f(folder)[0]


def criteria(folder, N):
    verdicts = []
    full = CRITERIA_FULL if os.path.isdir(os.path.join(folder, "interoception")) else ()
    for k, (title, f) in enumerate(CRITERIA + full, 1):
        ok = verdict(f, folder)
        verdicts.append(ok)
        N[f"crit.{k}"] = Number("not measured" if ok is None else "met" if ok else "**not met**")
    recorded = glob.glob(os.path.join(folder, "**", "*.json"), recursive=True)
    N["runs.total"] = count(len(recorded))
    N["runs.thesis"] = count(sum(len(glob.glob(os.path.join(folder, *x, "*.json"))) for x in (("thesis", "*"), ("out_of_the_void",), ("twin",))))
    N["crit.total"] = count(sum(x is not None for x in verdicts))
    N["crit.passed"] = count(sum(x is True for x in verdicts))
    if os.path.isdir(os.path.join(folder, "every_episode")):
        import run_all as R
        for k, (_, f) in enumerate(R.REASON_CRITERIA, 1):
            ok = verdict(f, folder) if load(folder, "every_episode")[0]["r"][0].get("remade") is not None else None
            N[f"crit.R{k}"] = Number("not measured" if ok is None else "met" if ok else "**not met**")
    those = lambda v: Number(", ".join(str(k) for k, x in enumerate(verdicts, 1) if x is v) or "none")
    N["crit.failed"], N["crit.unmeasured"] = those(False), those(None)


PLEASED, TOLD_OFF = ("thanked", "liked it", "laughed"), ("doubted", "complained", "found out")


def by_fortnight(r, k):
    """Return the value of the first choice, and the acts, in fortnight `k` (from 0) of one long life."""
    choice, acts = r["choice"][str(k)], r["acts"].get(str(k), {"utterances": 0, "answers": {}, "experiment": 0, "manners": {}})
    answered = lambda names: sum(acts["answers"].get(x, 0) for x in names)
    return {
        "choice": choice["ours"][0] - choice["chance"][0], "said": acts["utterances"], "pleased": answered(PLEASED),
        "told_off": answered(TOLD_OFF), "curious": acts["experiment"], "manners": acts["manners"],
    }


def more_whole_lives(folder, N):
    """Summarise further lives of the whole agent, run to estimate its rate of complete lives better.

    They were run after the main criterion had been evaluated and not met, and have no criterion.
    """
    import exp_order as O

    runs, first = load(folder, "more_whole"), load(folder, os.path.join("thesis", "whole"))
    if not runs:
        raise IndexError("no runs of this part")
    has, before = O.parts(runs), O.parts(first)
    k, n, k0, n0 = sum(all(x.values()) for x in has), len(runs), sum(all(x.values()) for x in before), len(first)
    N["more.runs"], N["more.all"], N["more.both.runs"], N["more.both.all"] = count(n), count(k), count(n + n0), count(k + k0)
    low, high = exact(k + k0, n + n0)
    N["more.both.rate"], N["more.both.low"], N["more.both.high"] = Number((k + k0) / (n + n0), "%", 0), Number(low, "%", 0), Number(high, "%", 0)
    N["more.mean"] = average([sum(x.values()) for x in has], "", 1)
    N["more.missed"] = Number("; ".join(f"seed {r['s']}: {', '.join(lower(PARTS[p][1]) for p, v in x.items() if not v)}" for r, x in zip(runs, has) if not all(x.values())) or "none")
    short = [sum(not v for v in x.values()) for x in has + before if not all(x.values())]
    N["more.both.short"], N["more.both.one"] = count(len(short)), count(sum(m == 1 for m in short))
    tally = collections.Counter(p for x in has + before for p, v in x.items() if not v)
    N["more.tally"] = Number("; ".join(f"{lower(PARTS[p][1])} ({c})" for p, c in tally.most_common()) or "none")


def a_longer_life(folder, N):
    """Summarise development runs of twenty weeks: which measures still grow after the sixth week.

    They have no criterion.
    """
    runs = load(folder, "long_lives")
    if not runs:
        raise IndexError("no runs of this part")
    N["long.runs"], N["long.weeks"] = count(len(runs)), count(runs[0]["days"] // 7)
    shown = [k for k in (0, 1, 2, 4, 6, 9) if k < min(len(r["portraits"]) for r in runs)]
    at = {k: [by_fortnight(r, k) for r in runs] for k in shown}
    face = {k: [r["portraits"][k] for r in runs] for k in shown}
    lines = {
        "Says it right, %": lambda k: 100 * np.mean([x["says"]["right"] / x["says"]["n"] for x in face[k]]),
        "Events traced to the right cause, %": lambda k: 100 * np.mean([r["causes known"][str(k)][0] / r["causes known"][str(k)][1] for r in runs]),
        "First choice, points above chance": lambda k: 100 * np.mean([x["choice"] for x in at[k]]),
        "Things said a day": lambda k: np.mean([x["said"] for x in at[k]]) / 14,
        "Of them, liked, %": lambda k: 100 * sum(x["pleased"] for x in at[k]) / max(1, sum(x["said"] for x in at[k])),
        "Of them, said to see what happens, %": lambda k: 100 * sum(x["curious"] for x in at[k]) / max(1, sum(x["said"] for x in at[k])),
        "Turning points it finds in its life": lambda k: np.mean([x["turning points"] for x in face[k]]),
        "Sentences in the life it tells": lambda k: np.mean([len(x["life"]) for x in face[k]]),
        "Episodes still remembered": lambda k: np.mean([x["memories"] for x in face[k]]),
    }
    whole = ("Says it right, %", "Events traced to the right cause, %", "Of them, liked, %", "Of them, said to see what happens, %", "Episodes still remembered")
    rows = ["| | " + " | ".join(f"Week {2 * k + 2}" for k in shown) + " |", "|---|" + "---|" * len(shown)]
    for title, f in lines.items():
        rows.append(f"| {title} | " + " | ".join(f"{f(k):,.{0 if title in whole else 1}f}" for k in shown) + " |")
    N["table.long"] = Number("\n".join(rows))
    for name, k in (("sixth", 2), ("last", shown[-1])):
        N[f"long.{name}.choice"] = average([x["choice"] for x in at[k]], "+")
        N[f"long.{name}.liked"] = Number(sum(x["pleased"] for x in at[k]) / max(1, sum(x["said"] for x in at[k])), "%", 0)
        N[f"long.{name}.curious"] = Number(sum(x["curious"] for x in at[k]) / max(1, sum(x["said"] for x in at[k])), "%", 0)
        N[f"long.{name}.right"] = Number(np.mean([x["says"]["right"] / x["says"]["n"] for x in face[k]]), "%", 0)


def scaffolds_put_back(folder, N):
    """Summarise six-week development runs with one hand-written prior restored at a time."""
    arms = {"none": "None: the agent as it is", "guess": "The guess about the person", "script": "The answers in imagined scenes",
            "two_ways": "Two ways of withdrawing", "what_moved_it": "A rule for why it feels as it does"}
    runs = {a: load(folder, os.path.join("scaffolds", a)) for a in arms}
    if not all(runs.values()):
        raise IndexError("no runs of this part")
    N["scaffold.runs"] = count(len(runs["none"]))
    rows = ["| Put back | First choice, points above chance, weeks 1–2 | Weeks 5–6 | Liked | Told off | Warnings | Stories | Lies |", "|---|" + "---|" * 7]
    for a, title in arms.items():
        lives = [[by_fortnight(r, k) for k in range(3)] for r in runs[a]]
        total = lambda f: np.mean([sum(f(x) for x in life) for life in lives])
        manner = lambda m: total(lambda x: x["manners"].get(m, 0))
        cells = [100 * np.mean([life[0]["choice"] for life in lives]), 100 * np.mean([life[2]["choice"] for life in lives]),
                 total(lambda x: x["pleased"]), total(lambda x: x["told_off"]), manner("warning"), manner("fiction"), manner("lie")]
        rows.append(f"| {title} | " + " | ".join(f"{x:.{0 if j in (2, 4, 5, 6) else 1}f}" for j, x in enumerate(cells)) + " |")
        N[f"scaffold.{a}.start"], N[f"scaffold.{a}.end"] = (average([life[k]["choice"] for life in lives], "+") for k in (0, 2))
    N["table.scaffolds"] = Number("\n".join(rows))


def numbers(folder):
    """Return every number of the paper from the runs in this folder.

    The numbers of the earlier versions are added if their runs are in folders beside this one, with the
    prefix "before." (version 3), "fourth." or "sixth.".
    """
    N = {}
    for name, prefix, parts in (("version-3", "before.", (own_exploration, order_of_a_life)), ("version-4", "fourth.", (the_thesis_before,)), ("version-6", "sixth.", (the_sixth, every_deletion, criteria))):
        beside = os.path.join(os.path.dirname(os.path.abspath(folder)), name)
        if os.path.isdir(beside) and os.path.abspath(folder) != beside:
            N.update({prefix + k: v for k, v in numbers_of(beside, parts).items()})
    return {**N, **numbers_of(folder, EVERYTHING)}


def numbers_of(folder, parts):
    import run_all as R

    N = {}
    # The criteria of the earlier versions keep the interval with which they were first evaluated.
    R.TRUE_INTERVAL["on"] = os.path.isdir(os.path.join(folder, "thesis", "house"))
    # Experiments that only some of the versions have, with the folder of their runs.
    only_before = {
        own_exploration: "exploration", order_of_a_life: "order", silences: "two_silences", after_the_verdict: "deletion",
        memory_span: "memory_span", more_whole_lives: "more_whole", a_longer_life: "long_lives", found_out_later: "raw", scaffolds_put_back: "scaffolds",
    }
    for f in parts:
        if not os.path.isdir(os.path.join(folder, only_before.get(f, ""))):
            continue
        try:
            f(folder, N)
        except (IndexError, KeyError, ZeroDivisionError, ValueError) as x:
            print(f"{f.__name__}: not enough runs yet ({type(x).__name__}: {x})", file=sys.stderr)
    return N


EVERYTHING = (
    deletion, every_deletion, longer_scales, choosing, fair_choice, explaining_the_world, links,
    telling_a_life, silences, after_the_verdict, what_it_says, inner_reasons, where_reasons_come_from,
    new_kinds, language, to_whom, baselines, memory_span, own_exploration, order_of_a_life, the_thesis, out_of_the_void, the_twin,
    when_each_part_arrives, found_out_later, more_whole_lives, a_longer_life, scaffolds_put_back, what_it_really_says, who_it_says_it_is, three_lives, words_of_its_own, a_stretch_of_thought, criteria,
)


def fill(text, N):
    missing = set()

    def one(m):
        k, _, how = m.group(1).partition("|")
        if k not in N:
            missing.add(k)
            return m.group(0)
        return N[k].text(how)
    out = re.sub(r"\{\{([^{}]+)\}\}", one, text)
    return out, sorted(missing)


if __name__ == "__main__":
    N = numbers(sys.argv[1])
    if len(sys.argv) > 3:
        text, missing = fill(open(sys.argv[2], encoding="utf-8").read(), N)
        open(sys.argv[3], "w", encoding="utf-8", newline="\n").write(text)
        print("filled", sys.argv[3], "| not available yet:", ", ".join(missing) or "nothing")
    else:
        for k, v in N.items():
            print(f"{k:28s} {v.text('ci')}")
