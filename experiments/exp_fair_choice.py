"""Compare the agent's choice with learners that have the same information and tuned settings.

The three common learners of exp_choice.py learn from the same acts as the agent, but without one feature that
the agent uses: how much of the content is new to the partner. Without it, the reaction "already knew" teaches
them that the partner does not like the content. Their settings were not tuned either. Here, at the same
moments of the same run and with the same options:

  ridge                     ridge regression with the novelty as a feature, alone or also multiplied by the
                            others
  ridge from the prior      the same, fitted to the difference from the agent's initial prior
  logistic                  logistic regression with the novelty and without a prior
  nearest                   the mean outcome of the k most similar acts, with the novelty as part of the
                            distance
  nearest from the prior    the prior plus the mean difference from it over the k most similar acts

The settings (strength of the shrinkage, number of acts, weight of the novelty) are selected on development
runs and then fixed.

Usage:
  exp_fair_choice.py seed [days] [settings in json]     one JSON line
  exp_fair_choice.py tune files...                      the best settings of each learner
  exp_fair_choice.py summary files...
"""

import collections, itertools, json, os, sys
import numpy as np

sys.path[:0] = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))
]
import world as M, partner_model as O, run_life as V

D = M.DAY
GRID = {
    "ridge": [(j, l) for j in ("alone", "times") for l in (0.3, 1, 3, 10, 30, 100)],
    "ridge from the prior": [(j, l) for j in ("alone", "times") for l in (1, 3, 10, 30, 100, 300)],
    "logistic": [(j, l) for j in ("alone", "times") for l in (0.3, 1, 3, 10, 30)],
    "nearest": [(c, k) for c in (1, 2, 4, 8, 16) for k in (1, 2, 3, 5, 10, 20, 40)],
    "nearest from the prior": [(c, k) for c in (1, 2, 4, 8, 16) for k in (5, 10, 20, 40, 80)],
}


def novelty_of(X):
    return 1 - O.already_knew_prior(X)


def columns(X, how):
    F, n = O.design_matrix(X), novelty_of(X)[:, None]
    return np.hstack([F, n]) if how == "alone" else np.hstack([F, n, F * n])


def learners(X, liked, prior, which):
    """Fit every learner to the same acts and return, for each, a function that scores new options.

    `which` maps each learner to the list of its settings; `prior` gives the initial probability of a positive
    reaction.
    """
    p0 = prior(X)
    f = {}
    C = {j: columns(X, j) for j in ("alone", "times")}
    for name, settings in which.items():
        for r in settings:
            if name.startswith("ridge"):
                j, l = r
                F = C[j]
                y = liked - (p0 if "prior" in name else 0.0)
                P = np.full(F.shape[1], float(l))
                P[0] = 1e-3 if "prior" not in name else l
                b = np.linalg.solve(F.T @ F + np.diag(P), F.T @ y)
                f[name, r] = lambda xs, j=j, b=b, q="prior" in name: columns(xs, j) @ b + (
                    prior(xs) if q else 0.0
                )
            elif name == "logistic":
                j, l = r
                F = C[j]
                P = np.full(F.shape[1], float(l))
                P[0] = 1e-3
                b = np.zeros(F.shape[1])
                for _ in range(12):
                    mu = O._sigmoid(F @ b)
                    b = (
                        b
                        + np.linalg.solve(
                            (F * (mu * (1 - mu) + 1e-6)[:, None]).T @ F + np.diag(P),
                            F.T @ (liked - mu) - P * b,
                        )
                    )
                f[name, r] = lambda xs, j=j, b=b: columns(xs, j) @ b
            else:
                c, k = r
                q = "prior" in name
                y = liked - (p0 if q else 0.0)
                F = np.hstack([O.design_matrix(X), c * novelty_of(X)[:, None]])

                def nearest(xs, F=F, y=y, c=c, k=k, q=q):
                    G = np.hstack([O.design_matrix(xs), c * novelty_of(xs)[:, None]])
                    d = ((G[:, None] - F[None]) ** 2).sum(2)
                    return (
                        np.array([y[np.argsort(z, kind="stable")[:k]].mean() for z in d])
                        + (prior(xs) if q else 0.0)
                    )
                f[name, r] = nearest
    return f


def measure(s, days=28, which=None):
    which = {k: [tuple(r) for r in v] for k, v in (which or GRID).items()}
    R = collections.defaultdict(list)
    T = {}

    def intervene(t, m, e):  # same moments and same options as in exp_choice.py
        day = t // D
        if day < 14 or t % 15 or not e.present or t < 15 * D and not e.acts:
            return
        kept = e.t
        e.t = t
        options = (
            [o for x in e._what_to_tell() for o in e._options_to_tell(x, 0.0, False)]
            + [
                dict(e._consider_warning(f, 0.0), fiction_told=False, felt=False)
                for f in e.threads
                if f.value_of > 0.15 and t - f.spoken > 20
            ]
        )
        e.t = kept
        if len(options) < 4 or len(e.beliefs.y) < 10:
            return
        o = e.beliefs
        prior = lambda xs: o.reaction_probabilities(xs, o.prior_b)[0]
        # The learners are refitted after every reaction, as the agent's beliefs are.
        ms = [x for x in e.episodes if x.kind == "act" and x.extra.get("y") is not None]
        if len(ms) not in T:
            T.clear()
            T[len(ms)] = learners(
                np.array([x.extra["x"] for x in ms]),
                (np.array([x.extra["y"] for x in ms]) > 0).astype(float),
                prior,
                which,
            )
        X = np.array([o["x"] for o in options])
        P = np.array([m.chance_of_liking(o["topic"], o["fiction_told"], o["felt"]) for o in options])
        pe = lambda b: P[int(np.argmax(b))]
        R["ours"].append(pe(o.predict_tone(X)))
        R["ours, by the chance of pleasing alone"].append(pe(o.reaction_probabilities(X)[0]))
        R["the prior, by the chance of pleasing alone"].append(pe(prior(X)))
        [R[json.dumps([n, *r], ensure_ascii=False)].append(pe(f(X))) for (n, r), f in T[len(ms)].items()]
    V.simulate_life(s, days, intervene=intervene)
    return {"s": s, "n": len(R["ours"]), "value": {k: round(float(np.mean(x)), 4) for k, x in R.items()}}


def tune(rs):
    m = {k: float(np.mean([r["value"][k] for r in rs])) for k in rs[0]["value"]}
    print({k: round(v, 3) for k, v in m.items() if not k.startswith("[")})
    best = {}
    for n in GRID:
        v = sorted(
            ((x, json.loads(k)[1:]) for k, x in m.items() if k.startswith("[") and json.loads(k)[0] == n),
            key=lambda z: -z[0],
        )
        best[n] = [v[0][1]]
        print(n, [(r, round(x, 3)) for x, r in v[:4]], "... worst", round(v[-1][0], 3))
    print(json.dumps(best, ensure_ascii=False))


def summary(rs):
    """Return the summary text: the value of each learner's first choice and the agent's lead over it.

    The intervals are 95% bootstrap intervals over runs.
    """
    v = lambda k: np.array([r["value"][k] for r in rs])
    e = v("ours")
    T = [f"{len(rs)} runs, {sum(r['n'] for r in rs)} moments; ours {e.mean():.3f}"]
    for k in rs[0]["value"]:
        if k != "ours":
            d = e - v(k)
            z = np.random.default_rng(1).integers(len(d), size=(4000, len(d)))
            T.append(
                f"{' '.join(map(str, json.loads(k))) if k.startswith('[') else k} {v(k).mean():.3f} (ours "
                f"{d.mean():+.3f}, from {np.percentile(d[z].mean(1), 2.5):+.3f} to "
                f"{np.percentile(d[z].mean(1), 97.5):+.3f}; ahead in {int((d > 0).sum())})"
            )
    return "; ".join(T)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        print(
            summary(
                [json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")]
            )
        )
    elif sys.argv[1] == "tune":
        tune([json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")])
    else:
        print(
            json.dumps(
                measure(
                    int(sys.argv[1]),
                    int(sys.argv[2]) if len(sys.argv) > 2 else 28,
                    json.loads(sys.argv[3]) if len(sys.argv) > 3 else None,
                ),
                ensure_ascii=False,
                default=float,
            )
        )
