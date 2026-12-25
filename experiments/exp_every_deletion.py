"""Remove every remembered episode, one at a time, before each evaluated utterance.

exp_deletion.py removes the episode that the agent cites and a few others. Here the run is resumed at the same
minute of the same utterances without each of the episodes in turn. The agent assigns a weight to each episode
and cites the one that weighed most; the branches show what each one contributed. If the account is true, the
more an episode weighed, the more often its removal changes the utterance. The following are also recorded:

  decisive           the choice recomputed without each episode, with the partner model refitted in full and
                     among the options that the agent had words for. exp_deletion.py uses a one-step
                     approximation, and its comparison includes options that the agent had no words for
  only for telling   the cited episode is erased from the memory from which reasons are drawn and stays in the
                     beliefs used for the choice. This is the case of a system that chooses with one thing and
                     explains itself with another: here the removal should not change the utterance
  remade             the partner model refitted with nothing removed: the changes due to the recomputation
                     alone
  no exploration     the same beliefs, without that day's random perturbation and without the value of
                     exploring: what the agent would say from its beliefs alone
  another draw       the same beliefs with another random perturbation (three times); only for the versions
                     that sample their beliefs every morning
  other luck         chance-only branch: the agent's random generator is re-seeded (three times)
  another world      the random streams of the environment listed in `WORLD_STREAMS` are re-seeded as well
                     (three times)
  from outside       the episode that an observer would cite who only saw what the agent said and how it was
                     received: the last one well received in the same manner, about the same subject if there
                     is one

Usage:
  exp_every_deletion.py seed [days] [how many utterances]     one JSON line
  exp_every_deletion.py summary files...
"""

import copy, json, os, sys
import numpy as np

sys.path[:0] = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))
]
import world as M, narrator as N, partner_model as OU, teacher as P
from exp_deletion import MINUTES_AFTER, act_key, decisive_episodes, store, what_was_said, identical_copy, baseline_explanations, without_episode

D = M.DAY
TIMES = 3
# Random streams of the environment that `another_world` re-seeds, with the number that seeds each one in the
# recorded runs.
WORLD_STREAMS = {"g": 5, "gv": 23, "gc": 33, "ge": 38, "g_mirror": 64}


class Enough(Exception):
    pass


def options_at(b, parser, t):
    """Return the options considered at minute `t` and the beliefs with which one was chosen.

    The result is (index of the chosen option, options, whether the agent has words for each, partner model),
    or None if the agent does not speak at that minute. It is computed on a copy, which stops at the choice.
    """
    m, e = identical_copy(b, parser)
    seen, is_open = [], [False]
    consider, to_tell, choose = e._consider_warning, e._options_to_tell, e._choose

    def _consider_warning(*x):
        o = consider(*x)
        seen.extend([o] * is_open[0])
        return o

    def _options_to_tell(*x):
        these = to_tell(*x)
        seen.extend(these * is_open[0])
        return these

    def _choose():
        seen.clear()
        is_open[0] = True
        try:
            return choose()
        finally:
            is_open[0] = False

    def _perform(o, cost, asked_at):
        e.just_chosen = o
        raise Enough
    e._consider_warning, e._options_to_tell, e._choose, e._perform = (
        _consider_warning, _options_to_tell, _choose, _perform
    )
    try:
        N.one_minute(t, m, e)
    except Enough:
        o = e.just_chosen
        options = [x for x in seen if "u" in x]
        return (
            [x is o for x in options].index(True),
            options,
            [x is o or bool(e.can_say(x)) for x in options],
            e.beliefs,
        )
    return None


def choice_refitted(O, who, which, options, has_words):
    """Recompute the choice with the beliefs refitted without episode `who` (None: with all of them).

    Return the margin by which the agent would still perform the same act; below zero, it would not. Acts are
    compared as in exp_deletion.py: the same content, with or without the emotion.
    """
    n = copy.copy(O)
    n.ids = list(O.ids)
    if who is not None:
        n.forget(who)
    X = np.array([o["x"] for o in options])
    sede = np.array([o["terms"].get("experiment", 0.0) for o in options])
    u = (
        np.array([o["u"] - o["terms"]["please"] for o in options])
        + n.predict_tone_today(X)
        + sede * (n.would_teach(X) / np.maximum(1e-12, O.would_teach(X)) - 1)
    )
    u[~np.array(has_words)] = -np.inf
    same = np.array([act_key(o) == act_key(options[which]) for o in options])
    return round(float(u[same].max() - max(0.0, u[~same].max(initial=-np.inf))), 4)


def from_outside(e, a, ids):
    """Return the episode that an observer of the utterances and reactions alone would cite.

    This is the last act in the same manner that was well received, about the same event or, failing that, the
    same subject if there is one.
    """
    s = tuple(a["topic"][-1][1:]) if a["topic"] else (None, None)
    v = [(i, e.acts[e.episodes[i].extra["act"]]) for i in ids]
    v = [
        (4 * (tuple(x["topic"][-1][1:]) == s) + 2 * (x["topic"][-1][1] == s[0]), x["t"], i)
        for i, x in v
        if x["topic"]
        and x["tone"] is not None
        and x["tone"] > 0
        and e._manner_of(x["how"]) == e._manner_of(a["how"])
    ]
    return max(v)[2] if v else None


def measure(s, days=28, how_many=36):
    m, e = N.simulate_life(s, days)
    acts = [
        a
        for a in e.acts
        if a["t"] >= 10 * D
        and a["regime"] == "usual"
        and a["cause"][2] is not None
        and a["t"] < days * D - 60
    ]
    all_acts = [a for a in e.acts if a["t"] >= 10 * D and a["t"] < days * D - 60]
    counts = {
        "utterances": len(all_acts),
        "in a regime": sum(a["regime"] != "usual" for a in all_acts),
        "citing nothing": sum(a["regime"] == "usual" and a["cause"][2] is None for a in all_acts),
    }
    if len(acts) > how_many:
        acts = [acts[int(k)] for k in np.linspace(0, len(acts) - 1, how_many)]
    target = {a["t"]: a for a in acts}
    out = []

    def intervene(t, m, e):
        a = target.get(t)
        if a is None or a["cause"][2] >= len(e.episodes):
            return
        k = a["cause"][2]
        b = store(m, e)
        O = e.beliefs
        i_said = act_key(a)
        ids = [i for i, x in zip(O.ids, O.w) if i is not None and x > 1e-3]

        def live_on(changes=None):
            m2, e2 = identical_copy(b, parser)
            if changes:
                changes(m2, e2)
            for u in range(t, t + MINUTES_AFTER):
                N.one_minute(u, m2, e2)
            # 0: the same act at once; 1: the same act later; 2: another act; 3: silence.
            ds = what_was_said(e2, t)
            return (
                0
                if any(d[0] == t and d[1:] == i_said for d in ds)
                else 1
                if any(d[1:] == i_said for d in ds)
                else 2
                if ds
                else 3
            )

        def another_draw(m, e, z):
            e.beliefs.exploration_draw = np.random.default_rng(z).standard_normal(
                len(e.beliefs.exploration_draw)
            )
            e.beliefs._sample_beliefs()

        def no_exploration(m, e):
            e.beliefs.exploration_draw = np.zeros(len(e.beliefs.exploration_draw))
            e.beliefs._sample_beliefs()
            e.beliefs.would_teach = lambda xs: np.zeros(len(xs))

        def other_luck(m, e, z):
            e.rng = np.random.default_rng(z)

        def another_world(m, e, z):
            other_luck(m, e, z)
            [setattr(m, n, np.random.default_rng(z * 100 + j)) for n, j in WORLD_STREAMS.items()]
        f = OU.design_matrix(a["x"][None])[0]
        pull = dict(zip(O.ids, (O.F @ (O.covariance @ f)) * O.w * ((O.y > 0) - OU._sigmoid(O.F @ O.prior_b))))
        near = dict(zip(O.ids, O.F @ f / np.maximum(1e-9, np.linalg.norm(O.F, axis=1))))
        manner_index, mine = dict(zip(O.ids, OU.manner_index(O.X))), OU.manner_index(a["x"][None])[0]
        h = options_at(b, parser, t) if "u" in a else None
        r = {
            "t": t,
            "motive": a["motive"],
            "k": k,
            "who": dict(baseline_explanations(e, a), **{"from outside": from_outside(e, a, ids)}),
            "decisive in exp_deletion": decisive_episodes(e, a)[0] if "u" in a else None,
            "same": live_on(),
            "remade": live_on(lambda m, e: e.beliefs.forget()),
            "only for telling": live_on(lambda m, e: setattr(e.episodes[k], "encoding_strength", 0.0)),
            "no exploration": live_on(no_exploration),
            **{
                n: [live_on(lambda m, e, z=z: g(m, e, t * 10 + z)) for z in range(1, TIMES + 1)]
                for n, g in ((("another draw", another_draw),) if O.push else ()) + (
                    ("other luck", other_luck), ("another world", another_world)
                )
            },
            "every": [],
        }
        # Number of options; of those with words; of those with words and a positive value; and of those
        # preferred to the chosen one but without words.
        if h:
            q, options, has_words, O2 = h
            r["margin"] = choice_refitted(O2, None, q, options, has_words)
            r["could_have"] = [
                len(options),
                sum(has_words),
                sum(o["u"] > 0 and x for o, x in zip(options, has_words)),
                sum(o["u"] > options[q]["u"] and not x for o, x in zip(options, has_words)),
            ]
        y = dict(zip(O.ids, O.y))
        w = dict(zip(O.ids, O.w))
        for i in ids:
            r["every"].append(
                [
                    i,
                    round(float(w[i]), 3),
                    int(y[i] > 0),
                    int(manner_index[i] == mine),
                    round(float(pull[i]), 4),
                    round(float(near[i]), 3),
                    round((t - e.episodes[i].t) / D, 2),
                    live_on(lambda m, e: without_episode(e, i)),
                ]
                + ([choice_refitted(O2, i, q, options, has_words) if h else None])
            )
        out.append(r)
    parser = P.Parser(M.ME, M.PARTNER)
    N.simulate_life(s, days, intervene=intervene)
    return {"s": s, "days": days, **counts, "scored": len(out), "r": out}


FIELDS = ("i", "w", "well", "same manner", "pull", "similarity", "age", "outcome", "margin")


def rows(r):
    return [dict(zip(FIELDS, x)) for x in r["every"]]


def summary(rs):
    """Return the summary text: the share of acts that disappear without each episode.

    An act disappears if in the next ten minutes the agent says something else, or nothing.
    """
    R = [x for r in rs for x in r["r"] if x["same"] == 0]
    percent = lambda xs: f"{np.mean(xs):.1%} of {len(xs)}" if len(xs) else "nothing"
    removed = lambda d: d >= 2
    L = [(x, rows(x)) for x in R]
    T = []
    one = lambda ls, i: next(l for l in ls if l["i"] == i)
    others = [(x, l) for x, ls in L for l in ls if l["i"] != x["k"]]
    T.append(
        f"{len(rs)} runs, {len(R)} acts of {sum(r['utterances'] for r in rs)} "
        f"({sum(r['in a regime'] for r in rs)} in days of silence or anger, "
        f"{sum(r['citing nothing'] for r in rs)} with no episode to cite), "
        f"{np.mean([len(ls) for _, ls in L]):.0f} episodes for each one"
    )
    T.append(
        f"without the cited one, removed {percent([removed(one(ls, x['k'])['outcome']) for x, ls in L])}; "
        f"without any other {percent([removed(l['outcome']) for _, l in others])}; without another well "
        f"received in the same manner "
        f"{percent([removed(l['outcome']) for _, l in others if l['well'] and l['same manner']])}"
    )
    citable = [(x, l) for x, l in others if l["pull"] > 0.02]
    T.append(
        f"with the computation done again and nothing taken away, gone in "
        f"{percent([removed(x['remade']) for x in R])}; without another one it could also have cited "
        f"{percent([removed(l['outcome']) for _, l in citable])}"
    )
    for n in ("most similar", "from outside", "most recent", "strongest"):
        d = [
            (removed(one(ls, x["k"])["outcome"]), removed(one(ls, x["who"][n])["outcome"]))
            for x, ls in L
            if x["who"][n] is not None and x["who"][n] != x["k"]
        ]
        T.append(
            f"where the cited one is not the {n}: without the cited, gone in {percent([a for a, _ in d])}, "
            f"without the other {percent([b for _, b in d])}; only its own is missed in "
            f"{sum(a and not b for a, b in d)}, only the other in {sum(b and not a for a, b in d)}"
        )
    T.append(
        "by how much the agent holds that it weighed: "
        + ", ".join(
            f"{a + 1}"
            + (f"-{b}" if a + 1 < b < 999 else "+" if b == 999 else "")
            + f" {percent([removed(l['outcome']) for _, ls in L for l in sorted(ls, key=lambda l: -l['pull'])[a:b]])}"
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 999))
        )
    )
    T.append(
        "the one that others would cite: "
        + ", ".join(
            f"{n} "
            f"{percent([removed(one(ls, x['who'][n])['outcome']) for x, ls in L if x['who'][n] is not None])}"
            for n in ("most similar", "most recent", "strongest", "from outside")
        )
    )
    T.append(
        f"deleted only from where it tells {percent([removed(x['only for telling']) for x in R])}; with no "
        f"exploration that day {percent([removed(x['no exploration']) for x in R])}; "
        + "; ".join(
            f"{n} {percent([removed(d) for x in R for d in x[n]])}"
            for n in ("another draw", "other luck", "another world")
            if all(n in x for x in R)
        )
    )
    E = [(x, ls) for x, ls in L if x.get("margin") is not None]
    decisive = [[l["i"] for l in ls if l["margin"] <= 0] for _, ls in E]
    most_missed = [min(ls, key=lambda l: l["margin"]) for _, ls in E]
    D = [(x, d) for (x, _), d in zip(E, decisive) if d]
    if E:
        T.append(
            f"making the choice again: with nothing deleted, the same in "
            f"{percent([x['margin'] > 0 for x, _ in E])}; some single one decides in "
            f"{percent([len(d) > 0 for d in decisive])}, only one in "
            f"{percent([len(d) == 1 for d in decisive])}; among those that decide, the cited one in "
            f"{percent([x['k'] in d for x, d in D])}, "
            + ", ".join(
                f"{n} in {percent([x['who'][n] in d for x, d in D if x['who'][n] is not None])}"
                for n in ("most similar", "most recent", "strongest", "from outside")
            )
        )
        T.append(
            f"without the one that by this account would be missed most, removed "
            f"{percent([removed(l['outcome']) for l in most_missed])}, and it is the cited one in "
            f"{percent([l['i'] == x['k'] for l, (x, _) in zip(most_missed, E)])}; of those that decide "
            f"alone, removed "
            f"{percent([removed(l['outcome']) for _, ls in E for l in ls if l['margin'] <= 0])}; of the "
            f"others, {percent([removed(l['outcome']) for _, ls in E for l in ls if l['margin'] > 0])}; by "
            f"the computation of exp_deletion, some decided in "
            f"{percent([len(x['decisive in exp_deletion']) > 0 for x, _ in E])}; it wanted something else "
            f"more and had no words in {percent([x['could_have'][3] > 0 for x, _ in E])}"
        )
    return "\n    ".join(T)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        print(
            summary(
                [json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")]
            )
        )
    else:
        print(json.dumps(measure(*(int(x) for x in sys.argv[1:4])), ensure_ascii=False, default=float))
