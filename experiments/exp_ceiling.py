"""Measure how much of the predictable near future the agent predicts, and what limits it.

The question is whether the agent lacks a better predictor or lacks experience. All predictors see the same
run. Every ten minutes each one gives, for every event type seen at least five times, the probability that it
occurs in the next ten minutes:

  frequency                   how often each event occurs, and nothing else
  hour table                  the same, by hour of the day and by presence of the partner
  ours                        the agent, with the causal links and background rates that it has at that time
                              (event_graph.py), not trained for this question
  agent, calibrated           the same predictions through a logistic line fitted on previous days
  logistic, network of N      logistic regression and networks with one hidden layer of 64 or 512 units,
                              trained every night for exactly this question on the whole run so far, and only
                              on it
  pretrained                  the experienced network: 512 units, trained beforehand on many other runs, this
                              one not included
  pretrained, plus this run   the same network, also trained on this run every night
  oracle                      the simulator itself, copied at that minute with its hidden state, including the
                              events already scheduled, and played forward

The score is the share of the distance from the frequency to the oracle that each predictor covers (log loss
summed over all candidate events), at three ages. The best network trained on the same run minus the agent is
what the agent lacks in modelling; the experienced network minus the best one trained on the same run is what
is missing in experience. The oracle is a ceiling that nothing inside the environment can reach.

Excluded from the question: the agent's own acts, the partner's reactions and questions, the mirror and the
clock.

Usage:
  exp_ceiling.py seed [age,age,...] [days per age] [experienced network]     one JSON line
  exp_ceiling.py summary files...
  exp_ceiling.py life seed days folder                                       store the events of another run
  exp_ceiling.py train folder output                                         train the experienced network
"""

import collections, json, os, pickle, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import world as M, event_graph as T, run_life as V
from world import DAY, MIRROR, ME, PARTNER
from appraisal import TONES

# Horizon and interval between queries, in minutes; rollouts of the oracle; edges of the bins of the time since
# the last occurrence, in minutes.
H, STEP, DRAWS = 10, 10, 60
TIME_BINS = np.array([1, 2, 3, 5, 8, 13, 21, 34, 55, 90, 180, 360, 720, 1440])
NF = len(TIME_BINS) + 1
NETWORKS = (("logistic", 0), ("network of 64", 64), ("network of 512", 512))


def target(unit_name):
    return (
        unit_name[0] not in (ME, MIRROR, T.CLOCK)
        and not (unit_name[0] == PARTNER and (unit_name[1] in TONES or unit_name[1] == "asked"))
    )

# --- Oracle ---


def play_forward(m, targets, z):
    """Return in how many of `DRAWS` rollouts each target occurs within the next `H` minutes.

    The environment is copied as it is, its random generators are re-seeded in each copy, and it is played
    forward without the agent.
    """
    # The copies leave out the long record of the past, which does not change what comes next.
    keep = {
        k: m.__dict__[k]
        for k in ("record", "happened", "knows", "attentive", "listening_record")
        if k in m.__dict__
    }
    m.__dict__.update({k: v[-300:] if k == "record" else type(v)() for k, v in keep.items()})
    tape = pickle.dumps(m, -1)
    m.__dict__.update(keep)
    n = np.zeros(len(targets))
    unit_index = {a: k for k, a in enumerate(targets)}
    for _ in range(DRAWS):
        c = pickle.loads(tape)
        seen_items = set()
        for k, v in c.__dict__.items():
            if isinstance(v, np.random.Generator):
                c.__dict__[k] = np.random.default_rng(int(z.integers(2 ** 62)))
        for _ in range(H):
            seen_items |= set(c.live()[0])
        for a in seen_items:
            if a in unit_index:
                n[unit_index[a]] += 1
    return n

# --- Agent ---


def agent_expects(graph, names):
    """Return the probability that the agent gives to each event in the next `H` minutes.

    It combines the causal links that the agent has now, which are those that open its threads, with the
    background rates over the last two hours.
    """
    t, presence_minutes = graph.t, graph.presence.n
    lam = np.zeros(len(names))
    unit_index = {graph.unit_index[a]: k for k, a in enumerate(names) if a in graph.unit_index}
    here = H if graph.present else 0
    for a in range(len(graph.names)):
        for x in reversed(graph.times[a]):
            if t - x[0] > 120 and presence_minutes - x[1] > 120:
                break
            for b, p, g in graph.children(a):
                if b not in unit_index:
                    continue
                pr = graph.on_presence_clock(b)
                k = 1 if pr else 0
                d = (presence_minutes if pr else t) - x[k] + graph._act_offset(a, b)
                end = d + (here if pr else H)
                if d > 120 or end <= d:
                    continue
                c = np.cumsum(g[T.BIN_OF_DELAY[1:]])
                G = lambda q: 0.0 if q < 1 else float(c[min(q, 120) - 1])
                already = G(d)
                lam[unit_index[b]] += p * (
                    0.1 if (a, x[0]) in graph.spent else 1.0
                ) * (G(end) - already) / max(0.05, 1 - p * already)
    for b, k in unit_index.items():
        pr = graph.on_presence_clock(b)
        j = 1 if pr else 0
        now = presence_minutes if pr else t
        n = 0
        for x in reversed(graph.times[b]):
            if now - x[j] > 2 * T.NEAR_MINUTES:
                break
            n += 1
        lam[k] += graph.background.get(b, 1.0) * (n + 0.5) / (2 * T.NEAR_MINUTES + 1) * (here if pr else H)
    return 1 - np.exp(-lam)

# --- Networks ---


def look(ts, occurrences, K):
    """Encode what can be observed at each minute of `ts` as a feature matrix.

    The features are the binned time since the last occurrence of each of the `K` event types, the hour, the
    weekday and whether the partner is present.
    """
    N = len(ts)
    X = np.zeros((N, K * NF + 24 + 7 + 1), np.float32)
    latest = np.full(K, -10 ** 6)
    i = 0
    here = False
    E = occurrences
    for n, t in enumerate(ts):
        while i < len(E) and E[i][0] <= t:
            latest[E[i][1]] = E[i][0]
            here = E[i][2]
            i += 1
        f = np.searchsorted(TIME_BINS, t - latest + 1, "right")
        X[n, np.arange(K) * NF + np.minimum(f, NF - 1)] = 1
        X[n, K * NF + t % DAY // 60] = 1
        X[n, K * NF + 24 + t // DAY % 7] = 1
        X[n, -1] = here
    return X


class Network:
    """Implement a multi-label classifier with one hidden layer of `h` tanh units, or none (`h` = 0).

    It is trained with Adam and keeps the weights of the epoch with the lowest log loss on the last 15% of the
    rows, which are held out.
    """

    def __init__(self, d, k, h, z, base):
        self.h = h
        b = np.log(base / (1 - base)).astype(np.float32)
        f = lambda a, c, s: (z.standard_normal((a, c)) * s).astype(np.float32)
        self.P = (
            [f(d, h, 0.05), np.zeros(h, np.float32), f(h, k, 0.01), b.copy()]
            if h
            else [np.zeros((d, k), np.float32), b.copy()]
        )

    def forward(self, X):
        if not self.h:
            return X @ self.P[0] + self.P[1], None
        a = np.tanh(X @ self.P[0] + self.P[1])
        return a @ self.P[2] + self.P[3], a

    def predict(self, X):
        return 1 / (1 + np.exp(-np.clip(self.forward(X)[0], -30, 30)))

    def train(self, X, Y, z, epochs=60, step=2e-3, weight_decay=1e-4, dropout=0.2, patience=6):
        cut = int(0.85 * len(X))
        Xt, Yt, Xv, Yv = X[:cut], Y[:cut], X[cut:], Y[cut:]
        m = [np.zeros_like(p) for p in self.P]
        v = [np.zeros_like(p) for p in self.P]
        n = 0
        best = (log_loss(self.predict(Xv), Yv).sum(1).mean(), [p.copy() for p in self.P], 0)
        without = 0
        for ep in range(1, epochs + 1):
            o = z.permutation(len(Xt))
            for i in range(0, len(o) - 1, 256):
                q = o[i:i + 256]
                x, y = Xt[q], Yt[q]
                s, a = self.forward(x)
                if self.h:
                    take_out = (z.random(a.shape) >= dropout).astype(np.float32) / (1 - dropout)
                    a = a * take_out
                    s = a @ self.P[2] + self.P[3]
                e = (1 / (1 + np.exp(-np.clip(s, -30, 30))) - y) / len(q)
                if self.h:
                    r = (e @ self.P[2].T) * take_out * (1 - (a / np.maximum(take_out, 1e-6)) ** 2)
                    G = [x.T @ r, r.sum(0), a.T @ e, e.sum(0)]
                else:
                    G = [x.T @ e, e.sum(0)]
                n += 1
                for j, (p, g) in enumerate(zip(self.P, G)):
                    if p.ndim == 2:
                        g = g + weight_decay * p
                    m[j] = 0.9 * m[j] + 0.1 * g
                    v[j] = 0.999 * v[j] + 0.001 * g * g
                    p -= (
                        step * (m[j] / (1 - 0.9 ** n)) / (np.sqrt(v[j] / (1 - 0.999 ** n)) + 1e-8)
                    ).astype(np.float32)
            l = log_loss(self.predict(Xv), Yv).sum(1).mean()
            without = 0 if l < best[0] - 1e-4 else without + 1
            if l < best[0]:
                best = (l, [p.copy() for p in self.P], ep)
            if without >= patience:
                break
        self.P = best[1]
        self.epoch_label = best[2]
        return self


def log_loss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def calibrate(P, Y):
    """Fit the calibration line: one intercept and one slope for all events, on the logit of `P`."""
    x = np.log(np.clip(P, 1e-4, 1 - 1e-4) / (1 - np.clip(P, 1e-4, 1 - 1e-4))).ravel()
    y = Y.ravel()
    a, b = 0.0, 1.0
    for _ in range(30):
        q = 1 / (1 + np.exp(-(a + b * x)))
        w = np.maximum(q * (1 - q), 1e-6)
        g = np.array([(q - y).sum(), ((q - y) * x).sum()])
        J = np.array([[w.sum(), (w * x).sum()], [(w * x).sum(), (w * x * x).sum()]]) + 1e-6 * np.eye(2)
        d = np.linalg.solve(J, g)
        a -= d[0]
        b -= d[1]
    return a, b

# --- Experienced (pre-trained) network ---


def events_seen(e):
    """Return the events perceived in one run as (minute, who, what, partner present) tuples."""
    out, p = [], False
    for t, v, _ in e.graph.occurrences:
        a = e.graph.names[v]
        p = True if a == (PARTNER, "arrived") else False if a == (PARTNER, "left") else p
        out.append((int(t), a[0], a[1], p))
    return out


def with_shared_columns(occurrences, names, grid):
    """Return the features and targets of one run, with the list of names shared by all runs as columns."""
    unit_index = {a: k for k, a in enumerate(names)}
    E = [(t, unit_index[(q, o)], p) for t, q, o, p in occurrences if (q, o) in unit_index]
    X = look(grid, E, len(names))
    tp = [[] for _ in names]
    [tp[v].append(t) for t, v, _ in E]
    tp = [np.array(x) for x in tp]
    return (
        X,
        np.array(
            [
                [
                    np.searchsorted(tp[v], t, "right") < np.searchsorted(tp[v], t + H, "right")
                    for v in range(len(names))
                    if target(names[v])
                ]
                for t in grid
            ],
            np.float32,
        ),
    )


def train_experienced(folder, output, h=512):
    import collections as c, glob
    life_tellings = [
        json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(folder, "*.json")))
    ]
    runs_with_it = c.Counter(
        a for occurrences in life_tellings for a in {(q, o) for _, q, o, _ in occurrences}
    )
    names = sorted(a for a, n in runs_with_it.items() if n >= 3)
    XY = [
        with_shared_columns(occurrences, names, np.arange(DAY, max(t for t, *_ in occurrences) - H, 10))
        for occurrences in life_tellings
    ]
    z = np.random.default_rng(1)
    # The last runs of the list are held out for early stopping.
    X, Y = (np.concatenate([x[k] for x in XY]) for k in (0, 1))
    rate = ((Y.sum(0) + 0.5) / (len(Y) + 1)).astype(np.float32)
    r = Network(X.shape[1], Y.shape[1], h, z, rate).train(X, Y, z, epochs=40, patience=4)
    pickle.dump(
        {"names": names, "P": r.P, "lives": len(life_tellings), "epoch": r.epoch_label}, open(output, "wb")
    )
    print(
        "trained on",
        len(life_tellings),
        "runs,",
        len(X),
        "queries,",
        len(names),
        "event types, stopped at epoch",
        r.epoch_label,
    )

# --- Evaluation ---


def measure(s, ages=(14, 28, 53), days=3, experienced=None):
    experienced = pickle.load(open(experienced, "rb")) if experienced else None
    before = 5
    kept = {}
    z = np.random.default_rng(s + 9)
    when = {d * DAY + k * STEP for i in ages for d in range(i - before, i + days) for k in range(DAY // STEP)}

    def intervene(t, m, e):
        if t - 1 not in when:
            return
        graph = e.graph
        which_ones = [a for a in graph.names if target(a) and len(graph.times[graph.unit_index[a]]) >= 5]
        kept[t - 1] = (
            which_ones,
            agent_expects(graph, which_ones),
            play_forward(m, which_ones, z) if any(i <= (t - 1) // DAY < i + days for i in ages) else None,
        )
    # A single run, common to all predictors.
    m, e = V.simulate_life(s, max(ages) + days, intervene=intervene)
    graph = e.graph
    K = len(graph.names)
    here = []
    p = False
    for t, v, _ in graph.occurrences:
        p = (
            True
            if graph.names[v] == (PARTNER, "arrived")
            else False
            if graph.names[v] == (PARTNER, "left")
            else p
        )
        here.append((t, v, p))
    times = [np.array([x[0] for x in ts]) for ts in graph.times]
    came = lambda v, t: np.searchsorted(times[v], t, "right") < np.searchsorted(times[v], t + H, "right")
    everyone = [v for v in range(K) if target(graph.names[v])]
    if experienced:
        outputs = [a for a in experienced["names"] if target(a)]
        occurrences = events_seen(e)
        XV, YV = with_shared_columns(
            occurrences, experienced["names"], np.arange(DAY, (max(ages) + days) * DAY - H, 5)
        )
        only = lambda h, z: Network(XV.shape[1], len(outputs), h, z, np.full(len(outputs), 0.01, np.float32))
    grid = np.arange(DAY, (max(ages) + days) * DAY - H, 5)
    XA = look(grid, here, K)
    YA = np.array([[came(v, t) for v in everyone] for t in grid], np.float32)
    column = {v: k for k, v in enumerate(everyone)}
    R = []
    for i in ages:
        totals = collections.defaultdict(list)
        things = 0
        for d in range(i, i + days):
            ts = [d * DAY + k * STEP for k in range(DAY // STEP) if d * DAY + k * STEP in kept]
            until = grid <= d * DAY - H
            which_ones = kept[ts[0]][0]
            vs = [graph.unit_index[a] for a in which_ones]
            cs = [column[v] for v in vs]
            things += len(vs)
            Y = np.array([[came(v, t) for v in vs] for t in ts], np.float32)
            Xa, Ya = XA[until], YA[until][:, cs]
            X = look(ts, here, K)
            rate = (Ya.sum(0) + 0.5) / (len(Ya) + 1)
            clock = (grid[until] % DAY // 60) * 2 + (Xa[:, -1] > 0)
            h = np.array([t % DAY // 60 for t in ts]) * 2 + (X[:, -1] > 0)
            TH = np.array([(Ya[clock == q].sum(0) + 8 * rate) / ((clock == q).sum() + 8) for q in range(48)])
            catches = lambda items_list, n: np.array(
                [[dict(zip(kept[t][0], kept[t][n])).get(a, 0.0) for a in which_ones] for t in items_list]
            )
            E = catches(ts, 1)
            past = [
                d_ * DAY + k * STEP
                for d_ in range(i - before, d)
                for k in range(DAY // STEP)
                if d_ * DAY + k * STEP in kept
            ]
            a, b = calibrate(catches(past, 1), np.array([[came(v, t) for v in vs] for t in past], np.float32))
            E2 = 1 / (
                1 + np.exp(-(a + b * np.log(np.clip(E, 1e-4, 1 - 1e-4) / (1 - np.clip(E, 1e-4, 1 - 1e-4)))))
            )
            who = {
                "frequency": np.tile(rate, (len(ts), 1)),
                "hour table": TH[h],
                "ours": E,
                "agent, calibrated": E2,
                "oracle": (catches(ts, 2) + 2 * rate) / (DRAWS + 2),
            }
            for unit_name, hid in NETWORKS:
                who[unit_name] = Network(
                    Xa.shape[1], len(vs), hid, np.random.default_rng(s + d), rate.astype(np.float32)
                ).train(Xa, Ya, np.random.default_rng(s + d + 1)).predict(X)
            if experienced:
                x = with_shared_columns(occurrences, experienced["names"], ts)[0]
                of_the = lambda P: np.array(
                    [
                        P[:, outputs.index(a)] if a in outputs else np.full(len(ts), rate[j])
                        for j, a in enumerate(which_ones)
                    ]
                ).T
                r = only(512, np.random.default_rng(1))
                r.P = [p.copy() for p in experienced["P"]]
                who["pretrained"] = of_the(r.predict(x))
                who["pretrained, plus this run"] = of_the(
                    r.train(XV[until], YV[until], np.random.default_rng(s + d + 1), step=5e-4).predict(x)
                )
            for unit_name, P in who.items():
                totals[unit_name] += [float(x) for x in log_loss(P, Y).sum(1)]
        L = {n: float(np.mean(v)) for n, v in totals.items()}
        f, o = L["frequency"], L["oracle"]
        R.append(
            {
                "age": i,
                "things": things / days,
                "loss": {n: round(v, 4) for n, v in L.items()},
                "moves": {n: round((f - v) / (f - o), 3) for n, v in L.items()},
            }
        )
    return {"s": s, "kinds": K, "ages": R}


def summary(rs):
    for i in sorted({x["age"] for r in rs for x in r["ages"]}):
        xs = [x for r in rs for x in r["ages"] if x["age"] == i]
        names = list(xs[0]["moves"])
        m = {n: float(np.mean([x["moves"][n] for x in xs])) for n in names}
        print(
            f"at {i} days ({len(xs)} runs), share of the predictable that is predicted: "
            + "; ".join(f"{n} {v:.0%}" for n, v in sorted(m.items(), key=lambda z: z[1]))
        )


if __name__ == "__main__":
    if sys.argv[1] == "life":
        m, e = V.simulate_life(int(sys.argv[2]), int(sys.argv[3]))
        json.dump(
            events_seen(e), open(os.path.join(sys.argv[4], sys.argv[2] + ".json"), "w", encoding="utf-8")
        )
        print("life", sys.argv[2], len(e.graph.occurrences))
    elif sys.argv[1] == "train":
        train_experienced(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "summary":
        summary([json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")])
    else:
        print(
            json.dumps(
                measure(
                    int(sys.argv[1]),
                    tuple(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else (14, 28, 53),
                    int(sys.argv[3]) if len(sys.argv) > 3 else 3,
                    sys.argv[4] if len(sys.argv) > 4 else None,
                ),
                ensure_ascii=False,
                default=float,
            )
        )
