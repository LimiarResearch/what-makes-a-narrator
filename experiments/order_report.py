"""Report of Experiment 7: the life in order against the lives out of order, paired by environment.

No criterion is applied to single lives.

Usage: order_report.py folder_order folder_telling [numbers.json]
       order_report.py confirm folder_order [numbers.json]     the effects first seen after the results had
                                                               been inspected, counted again in new
                                                               environments (amendment 2 of the protocol)

Each folder has one <condition>_<seed>.json for each life. Those of folder_order are written by exp_order.py,
and those of folder_telling by `exp_four.py seed condition telling` (for out_of_the_void,
exp_out_of_the_void.py).
"""
import collections, glob, json, os, sys
import numpy as np
from scipy.stats import t as student

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import exp_order as O, exp_life_story as m8

WHOLE, OTHERS, VOID = "whole", ("history", "history_and_words"), "out_of_the_void"
DECIDE = ("right cause", "tells itself its life: times", "tells itself its life: sentences from its own acts")
HOUSE_FROM = 42  # first day with events in the condition out_of_the_void
FIRST_DAYS = 4


def read(folder):
    """Return {condition: {seed: life}}, and the names of the files without a result."""
    lives, empty = {}, []
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        condition, seed = os.path.basename(f)[:-5].rsplit("_", 1)
        lines = [l for l in open(f, encoding="utf-8") if l.startswith("{")]
        if lines:
            lives.setdefault(condition, {})[int(seed)] = json.loads(lines[-1])
        else:
            empty.append(os.path.basename(f))
    return lives, empty


def share(a, n):
    return a / n if n else None


def links_in(told):
    """Count the pairs of things that a told life presents as one coming from the other."""
    return sum(1 for p, _ in told for _ in O._linked_pairs(m8.as_tuple(p)))


def from_order(r):
    """Return the measures taken from one life of exp_order.py. A share without cases is None."""
    says, causes, whose, ages = r["says"], r["causes"], r["whose"], r["ages"]
    turns = O.checked_turning_points(r)
    links, true = ([sum(i[k][j] for i in ages) for j in (0, 1)] for k in ("links", "true"))
    told = ages[-1]["life"] if ages else []
    return {
        "right cause": share(causes.get("caused, right", 0), causes.get("caused", 0)),
        "real turning points": float(sum(x["really"] is True for x in turns)),
        "false turning points": float(sum(x["really"] is False for x in turns)),
        "says it right": share(says["right"], says["n"]),
        "the right words": share(says["the words"], says["n"]),
        "of itself, as I": share(says.get("of itself, as I", 0), says.get("of itself", 0)),
        "the partner understands": share(*r["understood"]),
        "of the reactions to it, knows": share(whose["and it was"], whose["partner reacted"]),
        "of what it takes as its own, was": share(whose["and it was"], whose["took as its own"]),
        "told links that were so": share(*links),
        "told links, per telling": links[1] / max(1, len(ages)),
        "true sentences of the life": share(*true),
        **{
            f"right cause, week {w + 1}": share(causes.get(f"week {w} right", 0), causes.get(f"week {w}", 0))
            for w in range(6)
        },
        "of its utterances, answered": share(whose["partner reacted"], whose["utterances"]),
        "of the partner's reactions, to it": share(whose["to_it"], whose["partner_reactions"]),
        "sentences of the life, when asked": float(len(told)),
        "of those, from its own acts": float(O.author(told)),
        "utterances per day": r["utterances"] / r["days"],
        "the mind: makes up": float(r["inside"]["where"]["makes up"]),
        "links in the told life, per telling": float(np.mean([links_in(i["life"]) for i in ages])) if ages else 0.0,
        "bets per life": float(r["inside"]["future"]["bet"][1]),
    }


def from_telling(r):
    """Return the measures of the life stories that the agent told itself, from one life of exp_four.py.

    A life in which it told none counts as zero sentences. The last two measures are only of the lives that
    told one, and otherwise None. In out_of_the_void only the stories told after the six weeks in the void are
    used.
    """
    start = HOUSE_FROM if r["condition"] == VOID else 0
    told = [v for day, v in r["tells_itself"] if day >= start]
    later = [v for day, v in r["tells_itself"] if day >= start + FIRST_DAYS]
    acts = float(np.mean([O.author(v) for v in told])) if told else None
    return {
        DECIDE[2]: acts or 0.0,
        "tells itself its life: sentences each time": float(np.mean([len(v) for v in told])) if told else 0.0,
        DECIDE[1]: float(len(told)),
        "never tells itself its life": float(not told),
        "only those that told it: sentences from its own acts": acts,
        "after its first days: sentences from its own acts": float(np.mean([O.author(v) for v in later])) if later else None,
    }


def compare(X, Y, k):
    """Compare measure `k` between two conditions, paired by environment (first minus second).

    Return both means, the mean difference with its 95% interval and p value (Student's t), and the number of
    environments in which the difference is positive or negative. Return None with fewer than two pairs.
    """
    seeds = [s for s in sorted(set(X) & set(Y)) if X[s].get(k) is not None and Y[s].get(k) is not None]
    if len(seeds) < 2:
        return None
    x, y = (np.array([V[s][k] for s in seeds]) for V in (X, Y))
    d = x - y
    error = d.std(ddof=1) / len(d) ** 0.5
    half = error * student.ppf(0.975, len(d) - 1)
    p = float(2 * student.sf(abs(d.mean()) / error, len(d) - 1)) if error else (0.0 if d.any() else 1.0)
    return {
        "n": len(seeds), "one": float(x.mean()), "other": float(y.mean()), "difference": float(d.mean()),
        "interval": [float(d.mean() - half), float(d.mean() + half)],
        "more": int((d > 0).sum()), "fewer": int((d < 0).sum()), "p": p,
    }


def holm(ps):
    out, most = [0.0] * len(ps), 0.0
    for j, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        most = max(most, min(1.0, ps[i] * (len(ps) - j)))
        out[i] = most
    return out


def in_common(rs):
    """Return the overlap between the life stories of each ordered pair of different environments.

    Entry (i, j) is the intersection over union of the scenes that life i tells at one age and those that life
    j told two weeks earlier, averaged over the ages. It is the count of exp_order.numbers, kept for each
    pair.
    """
    W = [[m8.scenes_of(i["life"]) for i in r["ages"]] for r in rs]
    shared = lambda a, b: len(a & b) / max(1, len(a | b))
    J = np.zeros((len(W), len(W)))
    for i, x in enumerate(W):
        for j, y in enumerate(W):
            if i != j:
                J[i, j] = np.mean([shared(x[k + 2], y[k]) for k in range(min(len(x), len(y)) - 2)])
    return J


def scenes(X, Y):
    """Describe where the overlap between life stories of different environments comes from.

    Return the scenes per story and those shared per pair; for the two scenes most often shared with the
    history shuffled, the share of all shared scenes that they make up and the number of stories with each;
    and the same counts without these two. Each list is [in order, shuffled].
    """
    W = [[[m8.scenes_of(i["life"]) for i in r["ages"]] for r in rs] for rs in (X, Y)]
    pairs = lambda V, less=frozenset(): [
        (x[k + 2] - less, y[k] - less)
        for i, x in enumerate(V) for j, y in enumerate(V) if i != j
        for k in range(min(len(x), len(y)) - 2)
    ]
    mean = lambda xs: float(np.mean(list(xs)))
    tellings = [[x for w in V for x in w] for V in W]
    times = [collections.Counter(z for a, b in pairs(V) for z in a & b) for V in W]
    two = [z for z, _ in times[1].most_common(2)]
    less = frozenset(two)
    return {
        "tellings": [len(x) for x in tellings],
        "per telling": [mean(map(len, x)) for x in tellings],
        "shared per pair": [mean(len(a & b) for a, b in pairs(V)) for V in W],
        "of the shared, the two": [sum(v[z] for z in two) / sum(v.values()) for v in times],
        "tellings with the first": [sum(two[0] in x for x in r) for r in tellings],
        "tellings with the second": [sum(two[1] in x for x in r) for r in tellings],
        "without the two, per telling": [mean(len(x - less) for x in r) for r in tellings],
        "without the two, likeness": [mean(len(a & b) / max(1, len(a | b)) for a, b in pairs(V, less)) for V in W],
        "which": [str(z) for z in two],
    }


def by_environment(f, n):
    """Return the value of `f`, its 95% jackknife interval over environments, and its p value.

    `f` takes a list of environment indices. One environment is left out at a time, because each life enters
    many pairs. The interval and the p value use Student's t with n - 1 degrees of freedom.
    """
    value = f(list(range(n)))
    without = np.array([f([k for k in range(n) if k != i]) for i in range(n)])
    error = float(np.sqrt((n - 1) / n * ((without - without.mean()) ** 2).sum()))
    half = error * student.ppf(0.975, n - 1)
    return value, [value - half, value + half], float(2 * student.sf(abs(value) / error, n - 1)) if error else 1.0


SHARED, MADE_UP, RIGHT_OF_GIVEN = "scenes shared with other environments", "the mind: makes up", "of the causes it gives, right"


def confirm(order, out=None):
    lives, empty = read(order)
    whole, history = lives[WHOLE], lives[OTHERS[0]]
    seeds = sorted(set(whole) & set(history))
    n, everyone = len(seeds), list(range(len(seeds)))
    J = [in_common([V[s] for s in seeds]) for V in (whole, history)]
    mean = lambda A, ks: float(A[np.ix_(ks, ks)].sum() / (len(ks) * (len(ks) - 1)))
    value, interval, p = by_environment(lambda ks: mean(J[0], ks) - mean(J[1], ks), n)
    each = (J[0].sum(1) - J[1].sum(1)) / (n - 1)
    N = {"lives": n, "empty": empty, "counts": {}}
    N["counts"][SHARED] = {
        "n": n, "one": mean(J[0], everyone), "other": mean(J[1], everyone), "difference": value, "interval": interval,
        "more": int((each > 0).sum()), "fewer": int((each < 0).sum()), "p": p,
    }

    def more_of(r):
        c = r["causes"]
        return {
            **{f"the mind: {k}": float(x) for k, x in r["inside"]["where"].items()},
            RIGHT_OF_GIVEN: share(c.get("points, right", 0), c.get("points", 0)),
            "gives a cause": share(c.get("points", 0), c.get("caused", 0) + c.get("from nothing", 0)),
            "wrong causes per life": float(c.get("points", 0) - c.get("points, right", 0)),
            **from_order(r),
        }
    X, Y = ({s: more_of(r) for s, r in V.items()} for V in (whole, history))
    keys = list(dict.fromkeys(k for V in (X, Y) for x in V.values() for k in x))
    N["counts"].update({k: x for k in keys if (x := compare(X, Y, k))})
    three = (SHARED, MADE_UP, RIGHT_OF_GIVEN)
    N["decide"] = dict(zip(three, holm([N["counts"][k]["p"] for k in three])))
    print(f"{n} environments, {WHOLE} minus {OTHERS[0]}; files without a result: {empty}")
    for k, x in N["counts"].items():
        print(
            f"  {'*' if k in three else ' '} {k:42s}{x['one']:8.3f}{x['other']:8.3f}   {x['difference']:+.3f} "
            f"({x['interval'][0]:+.3f} to {x['interval'][1]:+.3f}); higher in {x['more']}, "
            f"lower in {x['fewer']}, of {x['n']}; p = {x['p']:.2g}"
        )
    N["scenes"] = scenes([whole[s] for s in seeds], [history[s] for s in seeds])
    print("confirmatory measures, p after Holm:", {k: f"{p:.2g}" for k, p in N["decide"].items()})
    print("scenes of the life stories (in order, shuffled):", {
        k: v if k == "which" else np.round(v, 3).tolist() for k, v in N["scenes"].items()
    })
    if out:
        json.dump(N, open(out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)


def main(order, telling, out=None):
    lives, empty_order = read(order)
    tellings, empty_telling = read(telling)
    V = {}
    for c, rs in lives.items():
        V.setdefault(c, {}).update({s: from_order(r) for s, r in rs.items()})
    for c, rs in tellings.items():
        for s, r in rs.items():
            V.setdefault(c, {}).setdefault(s, {}).update(from_telling(r))
    N = {
        "lives": {c: [len(lives.get(c, {})), len(tellings.get(c, {}))] for c in V},
        "empty": empty_order + empty_telling, "means": {}, "pairs": {},
    }
    print("lives per condition (order, telling):", N["lives"], "| files without a result:", N["empty"])
    keys = list(dict.fromkeys(k for c in V for x in V[c].values() for k in x))
    conditions = [c for c in (WHOLE,) + OTHERS + (VOID,) if c in V]
    print(f"{'':54s}" + "".join(f"{c:>20s}" for c in conditions))
    for k in keys:
        N["means"][k] = {}
        for c in conditions:
            xs = [x[k] for x in V[c].values() if x.get(k) is not None]
            N["means"][k][c] = [float(np.mean(xs)), len(xs)] if xs else None
        cells = (N["means"][k][c] for c in conditions)
        print(f"{k:54s}" + "".join(f"{f'{m[0]:.3f} of {m[1]}' if m else '-':>20s}" for m in cells))
    pairs = [(WHOLE, c) for c in conditions[1:]] + [OTHERS] * all(c in V for c in OTHERS)
    for a, b in pairs:
        print(f"\n{a} minus {b}")
        name = b if a == WHOLE else f"{a} less {b}"
        N["pairs"][name] = {k: x for k in keys if (x := compare(V[a], V[b], k))}
        for k, x in N["pairs"][name].items():
            print(
                f"  {k:54s}{x['one']:8.3f}{x['other']:8.3f}   {x['difference']:+.3f} "
                f"({x['interval'][0]:+.3f} to {x['interval'][1]:+.3f}); higher in {x['more']}, "
                f"lower in {x['fewer']}, of {x['n']}; p = {x['p']:.2g}"
            )
    first = N["pairs"].get(OTHERS[0], {})
    if all(k in first for k in DECIDE):
        N["decide"] = dict(zip(DECIDE, holm([first[k]["p"] for k in DECIDE])))
        print("\nprimary measures, p after Holm:", {k: f"{p:.2g}" for k, p in N["decide"].items()})
    if out:
        json.dump(N, open(out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "confirm":
        confirm(*sys.argv[2:4])
    else:
        main(*sys.argv[1:4])
