"""Compare the causes named by the agent with those of a multivariate Hawkes process on the same runs.

The Hawkes process is the standard model for events that trigger events. Here it has histogram kernels and a
background rate that depends on the hour, and it is fitted by EM every night on everything seen so far. All
methods receive the same events and answer the same question at the same time: which event caused this one,
and which occurrence of it, or whether it had no cause.

  hawkes               the usual version, in which every pair of event types stands alone
  assisted hawkes      a version given two facts about the environment that are built into the agent: what
                       holds for one service counts as evidence for the same role in another, and a wait for
                       the partner counts only the minutes in which the partner is present
  last event           the last event before this one
  most frequent pair   among the events of the last quarter of an hour, the one that co-occurs most with this
                       one (lift over chance)

The settings of the Hawkes process (how much of the weak links is cut, how strongly a rarely seen source is
shrunk, and the threshold below which the answer is "nothing") are tuned on the development runs and fixed for
the test.

Usage:
  exp_hawkes.py seed [days] [version,cut,shrinkage,threshold ...]     one JSON line
  exp_hawkes.py summary files...

Without explicit settings, the whole tuning grid is evaluated.
"""

import collections, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import world as M, run_life as V
from exp_reasons import Observed
from recorded_names import in_order
from appraisal import TONES

D = M.DAY
W = D
PRESENCE_WINDOW = 480
DELAY_EDGES = np.array([1, 2, 3, 5, 8, 13, 21, 34, 55, 90, 150, 240, 400, 700, 1440])
WIDTHS = np.diff(np.r_[0, DELAY_EDGES]).astype(float)
B = len(DELAY_EDGES)
THRESHOLDS = tuple(4.0 ** k for k in range(-1, 11))
GRID = (
    [("hawkes", a, b) for a in (0.0, 0.5, 1.0) for b in (0.0, 10.0, 30.0, 100.0)]
    + [("assisted hawkes", a, b) for a in (0.0, 0.5, 1.0, 2.0) for b in (3.0, 10.0, 30.0, 100.0)]
)


def fit_hawkes(P, n1, pair, pair_b, n_index, u, h, K, days, cut, shrinkage=0.0, role=None, rounds=25):
    """Fit the Hawkes process to the first `n1` events by EM.

    Each round divides every event between the background and the events before it, and re-estimates the
    background and the strength and delay kernel of every pair. `cut` removes weak links (sparse EM).
    `shrinkage` pulls the strength of rarely seen sources towards zero or, if `role` is given, towards the
    mean strength of the same role.
    """
    A, G, MU = P
    m = np.searchsorted(n_index, n1)
    q, qb, ni = pair[:m], pair_b[:m], n_index[:m]
    uu, hh = u[:n1], h[:n1]
    Nj = np.maximum(np.bincount(uu, minlength=K), 1)
    for _ in range(rounds):
        w = A[q] * G[qb]
        w0 = MU[uu, hh]
        denominator = w0 + np.bincount(ni, w, n1) + 1e-300
        r = w / denominator[ni]
        r0 = w0 / denominator
        S = np.bincount(q, r, K * K)
        Sb = np.bincount(qb, r, K * K * B).reshape(K * K, B)
        base = np.zeros(K * K)
        kernel_prior = 0.5 * WIDTHS / W
        if role is not None:
            R = role.max() + 1
            counts = np.repeat(Nj, K)
            base = (np.bincount(role, S, R) / np.bincount(role, counts, R))[role]
            x = np.zeros((R, B))
            np.add.at(x, role, Sb)
            kernel_prior = kernel_prior + 2 * (x / (x.sum(1, keepdims=True) + 1e-9))[role]
        A = (np.maximum(0, S - cut) + shrinkage * base) / (np.repeat(Nj, K) + shrinkage)
        G = Sb + kernel_prior
        G = (G / G.sum(1, keepdims=True) / WIDTHS).ravel()
        R = np.zeros((K, 24))
        np.add.at(R, (uu, hh), r0)
        tot = R.sum(1, keepdims=True)
        MU = (R + 2.0 * (tot + 0.01) / 24) / (tot + 2.0 * (tot + 0.01)) * (tot + 0.01) / (days * 60)
    return A, G, MU


def candidate_pairs(t, x, other_clock, u, K):
    """Return, for every event, the events before it up to one day back, with their pairs and delay bins.

    Where `other_clock` holds, the delay is measured in `x`, the time during which the partner is present, up
    to `PRESENCE_WINDOW` minutes back.
    """
    lo = np.where(
        other_clock, np.searchsorted(x, x - PRESENCE_WINDOW, "left"), np.searchsorted(t, t - W, "left")
    )
    c = np.searchsorted(t, t, "left") - lo
    start = np.cumsum(c) - c
    n = np.repeat(np.arange(len(t)), c)
    i = np.arange(c.sum()) - np.repeat(start, c) + np.repeat(lo, c)
    pair = u[i] * K + u[n]
    return (
        c,
        start,
        n,
        i,
        pair,
        pair * B + np.searchsorted(DELAY_EDGES, np.where(other_clock[n], x[n] - x[i], t[n] - t[i]), "left"),
    )


def role_ids(names):
    """Return the role of each pair of event types, as defined in the agent's own learner.

    Examples are "a service that starts finishes" and "a service that asks for help is answered by the
    partner". Pairs without a role share index 0.
    """
    ids = {None: 0}
    out = []
    for qa, oa in names:
        for qb, ob in names:
            r = (
                None
                if (qa, oa) == (qb, ob) or M.ME in (qa, qb)
                else ("same", oa, ob)
                if qa == qb
                else ("to", oa, ob)
                if qb == M.PARTNER
                else ("from", oa, ob)
                if qa == M.PARTNER
                else None
            )
            out.append(ids.setdefault(r, len(ids)))
    return np.array(out)


def measure(s, days=28, which_ones=None):
    m, e = V.simulate_life(s, days, agent_class=Observed(s))
    H = [x for x in m.record]
    names = in_order({x[1:3] for x in H})
    unit_index = {a: k for k, a in enumerate(names)}
    K = len(names)
    order = sorted(range(len(H)), key=lambda k: H[k][0])
    t = np.array([H[k][0] for k in order])
    u = np.array([unit_index[H[k][1:3]] for k in order])
    h = (t % D) // 60
    N = len(t)
    causes = collections.defaultdict(set)
    [causes[x[:3]].add(None if x[3] is None else tuple(H[x[3]][:3])) for x in H]
    r = collections.defaultdict(collections.Counter)
    target = []
    # Queries: the events that the agent attributed as they occurred, from the second week on.
    for i, (c, nothing) in e.stated_causes.items():
        f = e.event_at(i)
        if f[1] in (M.ME, "clock") or f[0] < 7 * D or f not in causes:
            continue
        top = c[0] if c and c[0][0] >= nothing else None
        means = (
            None
            if top is None or e.unit_name(top[1])[0] == "clock"
            else (top[2] - (e.unit_name(top[1])[0] == M.ME),) + e.unit_name(top[1])
        )
        target.append(
            (
                f,
                "nothing"
                if None in causes[f]
                else "reactions"
                if f[2] in TONES and f[1] == M.PARTNER
                else "rest",
                means,
            )
        )

    def tally(who, f, k, means):
        r[who][k] += 1
        r[who][k + " right"] += means in causes[f]
    for f, k, means in target:
        tally("ours", f, k, means)
    place = {}
    [place.setdefault((int(t[n]),) + names[u[n]], n) for n in range(N)]
    target = sorted((place[f], f, k) for f, k, _ in target)
    tt, _, tx = np.array(e.graph.occurrences).T
    presence_time = tx[np.maximum(0, np.searchsorted(tt, t, "right") - 1)]
    waits_for_partner = np.array([q == M.PARTNER and o not in ("arrived", "left") for q, o in names])[u]
    c, start, n_index, i_index, pair, pair_b = usual = candidate_pairs(
        t, presence_time, waits_for_partner & False, u, K
    )
    for n, f, k in target:  # simple baselines: the last event and the most frequent pair
        a = start[n]
        tally(
            "last event",
            f,
            k,
            None if not c[n] else (int(t[i_index[a + c[n] - 1]]),) + names[u[i_index[a + c[n] - 1]]],
        )
        # The lift has to exceed 1.5; otherwise the answer is "nothing".
        ks = [j for j in i_index[a:a + c[n]] if t[n] - t[j] <= 15]
        previous = slice(0, a)
        near = (t[n_index[previous]] - t[i_index[previous]]) <= 15
        best = (1.5, None)
        for j in ks:
            together = float((pair[previous][near] == u[j] * K + u[n]).sum())
            expected_value = float((u[:n] == u[j]).sum()) * float((u[:n] == u[n]).sum()) * 15 / max(
                1.0, float(t[n] - t[0])
            )
            x = (together + 0.5) / (expected_value + 0.5)
            if together >= 3 and x > best[0]:
                best = (x, (int(t[j]),) + names[u[j]])
        tally("most frequent pair", f, k, best[1])
    grid = which_ones or [g + (lim,) for g in GRID for lim in THRESHOLDS]
    assisted, role = candidate_pairs(t, presence_time, waits_for_partner, u, K), role_ids(names)
    for version, cut, shrinkage in dict.fromkeys(g[:3] for g in grid):
        (c, start, n_index, i_index, pair, pair_b), pp = (
            (assisted, role) if version == "assisted hawkes" else (usual, None)
        )
        thresholds = [g[3] for g in grid if g[:3] == (version, cut, shrinkage)]
        P = (np.full(K * K, 0.5 / K), np.tile(1 / WIDTHS / B, K * K), np.full((K, 24), 0.001))
        t0 = time.time()
        for d in range(1, days + 1):
            n0, n1 = np.searchsorted(t, d * D + 181), np.searchsorted(t, (d + 1) * D + 181)
            if n0 > 20:
                P = fit_hawkes(P, n0, pair, pair_b, n_index, u, h, K, d + 0.125, cut, shrinkage, pp)
            A, G, MU = P
            for n, f, k in target:
                if not n0 <= n < n1:
                    continue
                a, b = start[n], start[n] + c[n]
                w = A[pair[a:b]] * G[pair_b[a:b]]
                w0 = MU[u[n], h[n]]
                j = int(np.argmax(w)) if b > a else None
                for lim in thresholds:
                    tally(
                        f"{version} {cut:g} {shrinkage:g} {lim:g}",
                        f,
                        k,
                        None
                        if j is None or w[j] < lim * w0
                        else (int(t[i_index[a + j]]),) + names[u[i_index[a + j]]],
                    )
        r[f"{version} {cut:g} {shrinkage:g} {thresholds[0]:g}"]["seconds"] = round(time.time() - t0)
    return {"s": s, "days": days, "kinds": K, "who": {k: dict(v) for k, v in r.items()}}


def summary(rs):
    T = collections.defaultdict(collections.Counter)
    [T[q].update(v) for r in rs for q, v in r["who"].items()]
    f = lambda c, k: c[k + " right"] / max(1, c[k])
    g = lambda c: (
        sum(c[k + " right"] for k in ("reactions", "rest")) / max(1, c["reactions"] + c["rest"])
        + f(c, "nothing")
    ) / 2
    print(
        len(rs),
        "runs |",
        {k: T["ours"][k] for k in ("reactions", "rest", "nothing")},
        "| reactions, the rest, what came from nothing; and the mean of cause and nothing",
    )
    for q, c in sorted(T.items(), key=lambda z: -g(z[1])):
        print(
            f"  {q:26s} {f(c, 'reactions'):6.1%} {f(c, 'rest'):6.1%} {f(c, 'nothing'):6.1%}   {g(c):.1%}",
            f"{c['seconds']}s" if c["seconds"] else "",
        )
    return {q: g(c) for q, c in T.items()}


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary([json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")])
    else:
        print(
            json.dumps(
                measure(
                    int(sys.argv[1]),
                    int(sys.argv[2]) if len(sys.argv) > 2 else 28,
                    [(y[0],) + tuple(map(float, y[1:])) for y in (x.split(",") for x in sys.argv[3:])] or None,
                ),
                ensure_ascii=False,
                default=float,
            )
        )
