"""Measure how much of the past the agent's choices need.

At the same moments of the same run and with the same options, the script records the true value (the
probability of being well received, known only to the simulator) of the option that the agent would rank first
if, of the acts that it remembers that morning, only those of the last N days counted, and if only those
before them did. The rest of the computation is that of the agent, with the same weights. It also reports the
age of the episodes that the agent cites when it acts.

Usage:
  exp_memory_span.py seed [days]     one JSON line
  exp_memory_span.py summary files...
"""

import collections, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import world as M, partner_model as O, run_life as V

D = M.DAY
SPANS = (1, 2, 4, 7, 14)


def measure(s, days=28):
    R = collections.defaultdict(list)
    T = {}

    def partial_beliefs(e, t):
        """Refit the current beliefs with only a part of the remembered acts.

        Return the scoring functions for the acts of the last `d` days and for those before them, for each `d`
        in `SPANS`, and for all of them.
        """
        o = e.beliefs
        ms = [e.episodes[i] if i is not None else None for i in o.ids]
        age_in_days = np.array([(t - m.t) / D if m else 0.0 for m in ms])
        w = np.array(
            [e.count_weight(e.strength(m)) * (1.0 if m.regime == "usual" else 0.05) if m else 1.0 for m in ms]
        )
        out = {}

        def refit_with(which):
            n = o.newborn()
            n.refit(o.X[which], o.y[which], w[which], [i for i, q in zip(o.ids, which) if q])
            return n.predict_tone
        for d in SPANS:
            out[f"last {d}"] = refit_with(age_in_days < d)
            out[f"before the last {d}"] = refit_with(age_in_days >= d)
        out["everything"] = refit_with(age_in_days >= 0)
        return out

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
            T[day] = partial_beliefs(e, t)
        X = np.array([o["x"] for o in options])
        P = np.array([m.chance_of_liking(o["topic"], o["fiction_told"], o["felt"]) for o in options])
        chance_of_first = lambda b: P[int(np.argmax(b))]
        R["ours"].append(chance_of_first(e.beliefs.predict_tone(X)))
        [R[k].append(chance_of_first(f(X))) for k, f in T[day].items()]
        R["prior only"].append(chance_of_first(e.beliefs._tone_of(X, e.beliefs.prior_b)))
        R["chance"].append(P.mean())
    m, e = V.simulate_life(s, days, intervene=intervene)
    age = [
        (a["t"] - e.episodes[a["cause"][2]].t) / D
        for a in e.acts
        if a["t"] >= 10 * D and a["cause"][2] is not None
    ]
    return {
        "s": s,
        "n": len(R["ours"]),
        "value": {k: round(float(np.mean(x)), 4) for k, x in R.items()},
        "age": [round(float(x), 2) for x in age],
    }


def summary(rs):
    z = np.random.default_rng(0)
    ks = list(rs[0]["value"])
    v = lambda k: np.array([r["value"][k] for r in rs])

    def ic(d):
        b = d[z.integers(0, len(d), (10000, len(d)))].mean(1)
        return (
            f"{d.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}] above in "
            f"{int((d > 0).sum())} of {len(d)}"
        )
    for k in ks:
        print(
            f"  {k:12s} {v(k).mean():.3f}   the agent minus this {ic(v('ours') - v(k))}   this minus the "
            f"prior alone {ic(v(k) - v('prior only'))}"
        )
    i = np.array([x for r in rs for x in r["age"]])
    print(
        f"  cited episode: {len(i)} acts, half are older than {np.median(i):.1f} days; older than 1 day "
        f"{np.mean(i > 1):.1%}, than 7 {np.mean(i > 7):.1%}, than 14 {np.mean(i > 14):.1%}"
    )


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary([json.loads(open(f, encoding="utf-8").readline()) for f in sys.argv[2:]])
    else:
        print(
            json.dumps(
                measure(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 28),
                ensure_ascii=False,
                default=float,
            )
        )
