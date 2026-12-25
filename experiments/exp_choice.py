"""Measure whether what the agent has learned about the partner improves its choices.

At the same moments of the same run and with the same options, the script records the true value (the
probability of being well received, known only to the simulator) of the option that would be ranked first:

  ours                 with the current beliefs of the agent
  shuffled reactions   with beliefs refitted after shuffling the remembered reactions among the acts
  prior only           with the initial prior
  ceiling              by an observer that knows the partner's taste completely but, like the agent, cannot
                       see what the partner has seen
  no forgetting        with the agent's own rule and every act remembered in full
  linear bandit        by a contextual bandit (ridge regression without a prior)
  ten most similar     by the mean outcome of the ten most similar past acts
  mean per manner      by the mean outcome of each manner of speaking

"chance" is the mean and "oracle" the maximum over the options. The last four learners receive the same acts
and the same reactions as the agent, all remembered in full; they never act, they only choose in its place.
The measure does not depend on how much the agent speaks.

Usage: exp_choice.py seed [days] [arm]

`arm` is "full" or the components to remove, separated by commas.
"""

import collections, itertools, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import world as M, partner_model as O, run_life as V

D = M.DAY
N_SHUFFLES = 4


def taste_oracle(m, e, o):
    """Return the probability of being well received for an observer that knows the partner's taste.

    The observer knows everything about the taste and fatigue of the partner, except what they saw.
    """
    t = m.t + 1
    only = o["topic"]
    tale = o["kind"] == "told"
    _, is_new = m._remaining_interest(only, o["fiction_told"], t)
    if o["fiction_told"]:
        return m._amusement(only, o["felt"], t, is_new)
    if not tale:
        return float(o["x"][O.IX["novelty"]])
    did_not_happen = [f for f in only if f not in m.happened]
    v = 1.0
    ps = []
    for f in only:
        j = e.place.get((e.graph.unit_index.get(tuple(f[1:])), f[0]))
        saw = e.seen_by_partner.get(j)
        ps.append(
            1.0
            if tuple(f) in e.told_to_partner or f[1] in ("me", "partner")
            else m.attention
            if saw and f not in did_not_happen
            else 0.0
        )
    r = 0.0
    for knows in itertools.product((0, 1), repeat=len(only)):
        p = float(np.prod([a if k else 1 - a for a, k in zip(ps, knows)]))
        new_facts = [f for f, k in zip(only, knows) if not k]
        if p > 0 and new_facts:
            r += p * m._interest(only, new_facts, o["felt"], t, is_new)
    return r * (1 - 0.5 * m.attention) ** len(did_not_happen)


def measure(s, days=28, without=()):
    z = np.random.default_rng(s)
    R = collections.defaultdict(list)
    T = {}
    G = []

    def shuffle_reactions(e):
        """Return copies of the beliefs refitted with the reactions shuffled among the remembered acts."""
        o = e.beliefs
        out = []
        w = np.array(
            [
                e.count_weight(e.strength(e.episodes[i])) * (1.0 if e.episodes[i].regime == "usual" else 0.05)
                if i is not None
                else 1.0
                for i in o.ids
            ]
        )
        for _ in range(N_SHUFFLES):
            n = o.newborn()
            n.refit(o.X, z.permutation(o.y), w, o.ids)
            out.append(n)
        return out

    def neighbours(e):
        """Fit the comparison learners to the same acts and return their scoring functions."""
        ms = [x for x in e.episodes if x.kind == "act" and x.extra.get("y") is not None]
        X, y = np.array([x.extra["x"] for x in ms]), np.array([x.extra["y"] for x in ms])
        o = e.beliefs
        F = O.design_matrix(X)
        good = (y > 0).astype(float)
        n = o.newborn()
        n.refit(X, y, np.ones(len(y)), [x.id for x in ms])
        b = np.linalg.solve(F.T @ F + np.eye(F.shape[1]), F.T @ good)
        j = O.manner_index(X)
        mean_value = np.array([(good[j == k].sum() + good.mean()) / ((j == k).sum() + 1) for k in range(4)])

        def most_similar(xs):
            f = O.design_matrix(xs)
            d = ((f[:, None] - F[None]) ** 2).sum(2)
            return np.array([good[np.argsort(q, kind="stable")[:10]].mean() for q in d])
        return {
            "no forgetting": n.predict_tone,
            "linear bandit": lambda xs: O.design_matrix(xs) @ b,
            "ten most similar": most_similar,
            "mean per manner": lambda xs: mean_value[O.manner_index(xs)],
        }

    def intervene(t, m, e):
        day = t // D
        if day < 14 or t % 15 or not e.present or t < 15 * D and not e.acts:
            return
        keep = e.t
        e.t = t
        options = (
            [o for x in e._what_to_tell() for o in e._options_to_tell(x, 0.0, False)]
            + [
                dict(e._consider_warning(f, 0.0), fiction_told=False, felt=False)
                for f in e.threads
                if f.value_of > 0.15 and t - f.spoken > 20
            ]
        )
        e.t = keep
        if len(options) < 4 or len(e.beliefs.y) < 10:
            return
        if day not in T:
            T.clear()
            T[day] = shuffle_reactions(e), neighbours(e)
        X = np.array([o["x"] for o in options])
        P = np.array([m.chance_of_liking(o["topic"], o["fiction_told"], o["felt"]) for o in options])
        pe = lambda b: P[int(np.argmax(b))]
        R["ours"].append(pe(e.beliefs.predict_tone(X)))
        R["shuffled reactions"].append(np.mean([pe(n.predict_tone(X)) for n in T[day][0]]))
        [R[k].append(pe(f(X))) for k, f in T[day][1].items()]
        R["prior only"].append(pe(e.beliefs._tone_of(X, e.beliefs.prior_b)))
        R["chance"].append(P.mean())
        R["oracle"].append(P.max())
        R["ceiling"].append(pe([taste_oracle(m, e, o) for o in options]))
    m, e = V.simulate_life(s, days, without=without, intervene=intervene)
    o = e.beliefs
    c = {
        a: (float(o.b[O.G + O.MAX_THINGS + k]), m.likes[a])
        for a, k in e.codes.items()
        if a in M.WORKSHOP.AGENTS
    }
    v = {x: (float(o.b[O.G + k]), M.INTEREST[x]) for x, k in e.codes.items() if x in M.INTEREST}
    return {
        "s": s,
        "n": len(R["ours"]),
        "value": {k: round(float(np.mean(x)), 4) for k, x in R.items()},
        "agents": c,
        "verbs": v,
        "a_story": (float(o.b[1 + O.TASTE_FEATURES.index("is fiction")]), m.likes["fiction"]),
        "appraisal": (float(o.b[1 + O.TASTE_FEATURES.index("says what it felt")]), m.likes["feeling"]),
        "utterances": len(e.acts),
        "effects": sum(
            x[2] in ("useful", "liked it", "false, liked", "fiction, laughed") for x in m.listening_record
        ),
        "motives": dict(collections.Counter(a["motive"] for a in e.acts)),
        "how": dict(collections.Counter(a["how"] for a in e.acts)),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            measure(
                int(sys.argv[1]),
                int(sys.argv[2]) if len(sys.argv) > 2 else 28,
                tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[3] != "full" else (),
            ),
            ensure_ascii=False,
            default=float,
        )
    )
