"""Evaluate the causal links that the agent learns against the ground truth of the simulator.

One run per process. The ground truth is the simulator's record, which is not available to the agent.

Usage: python exp_causes.py <seed> <days> [no_causes]

The script prints one JSON line. With `no_causes`, the environment is the control in which each consequence
comes at a random minute of the next 24 hours.
"""

import bisect, collections, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import world as M, event_graph as T

# An enabling condition, not a cause: the code only starts when the partner is present.
ENABLING = {(("partner", "arrived"), ("code", "started"))}


def whole_life(graph):
    """Return the links found when chance is the frequency over the whole run, ignoring the hour.

    This is the method of an earlier version, kept for comparison only.
    """
    n = graph.t + 1
    U = len(graph.names)
    F = np.zeros((U, n), np.int32)
    for t, v, _ in graph.occurrences:
        F[v, t] = 1
    C = np.zeros((U, n + 1), np.int32)
    C[:, 1:] = np.cumsum(F, 1)
    X = []
    for lo, hi in T.DELAY_RANGES:
        cov = (C[:, hi + 1:n + 1] - C[:, lo:n - hi + lo]) > 0
        p = np.clip(cov.mean(1), 1e-6, 1 - 1e-6)[:, None]
        q = T.ODDS_MULTIPLIERS * p / (1 + (T.ODDS_MULTIPLIERS - 1) * p)
        G = F[:, :n - hi]
        H = (G.astype(np.float32) @ cov.T.astype(np.float32))
        N = G.sum(1)
        X.append(
            H[:, :, None] * np.log(q / p)[None]
            + (N[:, None] - H)[:, :, None] * np.log((1 - q) / (1 - p))[None]
        )
    X = np.concatenate(X, 2)
    mx = X.max(2)
    E = mx + np.log(np.exp(X - mx[..., None]).mean(2))
    E[np.arange(U), np.arange(U)] = -1e9
    return {(a, b) for a, b in zip(*np.nonzero(E > T.LINK_THRESHOLD)) if graph.names[a][0] != T.CLOCK}


def measure(seed, days, control=None):
    t0 = time.time()
    m = M.World(seed, control=control)
    graph = T.EventGraph()
    pq = {}
    for t in range(days * 1440):
        ac, world_state = m.live()
        ids, _ = graph.live(t, ac, world_state["present"])
        for i in ids:
            if graph.names[graph.occurrences[i][1]][0] != T.CLOCK:
                c, r0 = graph.cause_of(i)
                pq[i] = (c[0] if c and c[0][0] >= r0 else None)
        if t % 1440 == 180:
            graph.reconsider()
    graph.reconsider()
    nm = graph.names
    v = M.true_causes(m.record)
    direct = {(nm[a], nm[b]): l for (a, b), l in graph.links.items() if l["direct"]}
    kind = lambda q: "right_one" if q in v else "hour" if q[0][
        0
    ] == T.CLOCK else "enables" if q in ENABLING else "wrong"
    c = collections.Counter(kind(q) for q in direct)
    shown = [q for q, n in v.items() if n >= 5]
    old_ones = {(nm[a], nm[b]) for a, b in whole_life(graph)}
    ca = collections.Counter(kind(q) for q in old_ones)
    # The cause of each individual event; the totals are counted from the second week on.
    hist = collections.defaultdict(list)
    for h in m.record:
        hist[h[:3]].append(h)
    parents = collections.defaultdict(list)
    for a, b in old_ones:
        parents[b].append(a)
    by_week = collections.defaultdict(lambda: [0, 0])
    r = {k: collections.Counter() for k in ("ours", "last", "previous learner")}
    seq = [(t, nm[u]) for t, u, _ in graph.occurrences if nm[u][0] != T.CLOCK]
    ts = [x[0] for x in seq]
    for i, top in pq.items():
        t, u, _ = graph.occurrences[i]
        hs = hist.get((t,) + nm[u])
        if not hs:
            continue
        causes = [None if h[3] is None else (m.record[h[3]][0],) + m.record[h[3]][1:3] for h in hs]
        mine = None if top is None or nm[top[1]][0] == T.CLOCK else (top[2],) + nm[top[1]]
        k = bisect.bisect_left(ts, t) - 1
        latest = (
            {(ts[k],) + seq[j][1] for j in range(max(0, k - 5), k + 1) if ts[j] == ts[k]} if k >= 0 else set()
        )
        a = k
        previous = None
        while a >= 0 and t - ts[a] <= 120:
            if seq[a][1] in parents[nm[u]]:
                previous = (ts[a],) + seq[a][1]
                break
            a -= 1
        root = None in causes
        w = by_week[t // (7 * 1440)]
        if not root:
            w[0] += 1
            w[1] += mine in causes
        if t < 7 * 1440:
            continue
        for who_answers, reply_given in (
            ("ours", {mine}), ("last", latest or {None}), ("previous learner", {previous})
        ):
            r[who_answers]["root" if root else "has cause"] += 1
            if reply_given & set(causes):
                r[who_answers]["right root" if root else "right cause"] += 1
            elif not root and any(x and x[1:] in [y[1:] for y in causes if y] for x in reply_given):
                r[who_answers]["right kind, other occurrence"] += 1
            elif not root and reply_given == {None}:
                r[who_answers]["does not know"] += 1
    # Calibration: the learned probability of each true link against its frequency in the simulator's record,
    # for causes with at least 20 occurrences.
    done_ones = collections.Counter(h[1:3] for h in m.record)
    errors = [
        abs(l["p"] - v[q] / done_ones[q[0]]) for q, l in direct.items() if q in v and done_ones[q[0]] >= 20
    ]
    return {
        "seed": seed,
        "days": days,
        "control": control,
        "seconds": round(time.time() - t0, 1),
        "direct_links": dict(c),
        "old_links": dict(ca),
        "shown": len(shown),
        "found": sum(q in direct for q in shown),
        "cause": {k: dict(x) for k, x in r.items()},
        "per_week": [round(x[1] / max(1, x[0]), 2) for _, x in sorted(by_week.items())],
        "calibration_error": round(float(np.mean(errors)), 3) if errors else None,
        "wrong_links": [
            [" ".join(a), " ".join(b), round(direct[(a, b)]["p"], 2)]
            for a, b in direct
            if kind((a, b)) == "wrong"
        ],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            measure(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None),
            ensure_ascii=False,
        ),
        flush=True,
    )
