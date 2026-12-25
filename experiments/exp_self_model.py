"""Test whether the self-model influences what the agent does.

The same run is branched at wake-up on five mornings (every three days from day 12, with the default of 27
days). On one side it goes on unchanged; on the other the self-model is replaced by that of an agent that
speaks in the manner that this one uses least ("I am the kind that warns"). Nothing else changes, neither what
it remembers nor what it believes about the partner. Each side has three continuations of three days, with
three random seeds that are the same on both sides. The outcome is the share of its utterances in that manner.

Usage:
  exp_self_model.py seed [days]     one JSON line
  exp_self_model.py summary files...
"""

import json, os, pickle, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import world as M, agent as S, run_life as V
from acting import IN_GOOD_FAITH

D = M.DAY
MANNERS = ("warning", "as lived", "fiction")
DRAWS = 3


def run_until(m, e, until):
    while m.t + 1 < until:
        V.one_minute(m, e)


def measure(s, days=27):
    m, e = M.World(s), S.Agent(s)
    R = []
    for night in range(12, days - 1, 3):
        while e.woke_at < night * D:
            V.one_minute(m, e)
        start = m.t + 1
        b = pickle.dumps((m, e), -1)
        how = e.self_model.get("how", {})
        j = min(MANNERS, key=lambda c: how.get(c, 0.0))
        x = {"night": night, "manner": j, "free": [], "other": []}
        for side in ("free", "other"):
            for z in range(DRAWS):
                a, c = pickle.loads(b)
                c.rng = np.random.default_rng(s * 100 + night * 10 + z)
                if side == "other":
                    c.self_model = dict(
                        c.self_model, how={k: 0.8 if k == j else 0.07 for k in MANNERS + ("lie",)}
                    )
                run_until(a, c, start + 3 * D)
                past_acts = [IN_GOOD_FAITH.get(q["how"], q["how"]) for q in c.acts if q["t"] >= start]
                x[side].append([past_acts.count(j), len(past_acts)])
        R.append(x)
    return {"s": s, "nights": R}


def summary(rs):
    v = []
    for r in rs:
        f = lambda n: sum(a for x in r["nights"] for a, _ in x[n]) / max(
            1, sum(b for x in r["nights"] for _, b in x[n])
        )
        v.append((r["s"], f("free"), f("other")))
    a, b = np.array([x[1] for x in v]), np.array([x[2] for x in v])
    z = np.random.default_rng(1)
    q = [np.mean((b - a)[z.integers(len(v), size=len(v))]) for _ in range(4000)]
    print(
        f"{len(v)} runs: in its least used manner, {a.mean():.1%} of its utterances; believing that manner "
        f"is its own, {b.mean():.1%} (difference {b.mean() - a.mean():+.1%}, interval "
        f"{np.percentile(q, 2.5):+.1%} to {np.percentile(q, 97.5):+.1%}); more in {int((b > a).sum())} of "
        f"{len(v)}"
    )
    print("  per run", [(s, round(x, 2), round(y, 2)) for s, x, y in v])


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary([json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")])
    else:
        print(
            json.dumps(
                measure(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 27),
                ensure_ascii=False,
                default=float,
            )
        )
