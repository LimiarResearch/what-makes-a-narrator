"""Runs longer than six weeks, and runs with one hand-written prior of the earlier versions restored.

The environment and the partner are those of the other experiments. Near the end of each fortnight a copy of
the agent is questioned, which leaves the life unchanged. Measured for each fortnight:

  says         language test (exp_order.speech): of 250 sentences to be said, how many are said correctly
  causes       of the events with a cause, how many the agent linked to the true one when they happened
  choice       probability that the partner likes the agent's first choice, against the mean of the available
               options (chance), the first choice of the prior alone, and the best option
  acts         number of utterances and their manners, the reactions that the agent attributed to them, and
               how many had the motive "experiment"
  life         the sentences of the life story, and the number of turning points found
  memories     number of episodes with a strength above 0.05, and the day of the oldest

Usage: exp_long_life.py seed [days] [scaffold]     -> one line of json
  scaffold   the hand-written prior to restore: guess (of the partner model), script (of the partner's
             reactions in imagined scenes), two ways (in which the partner withdraws) or what moved it most
             (as the cause of an internal state)
"""

import collections, json, os, pickle, sys
import numpy as np

sys.path[:0] = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))
]
import exp_order as A, world as M

D = M.DAY
FORTNIGHT = 14 * D


def portrait(e, t):
    """Question a copy of the agent at minute `t`, so that the life itself is not altered."""
    b = pickle.loads(pickle.dumps(e, -1))
    says, _ = A.speech(b, np.random.default_rng(5))
    alive = [x.t for x in b.episodes if b.strength(x) > 0.05]
    return {
        "day": round(t / D, 1),
        "says": says,
        "life": [" ".join(ws) for _, ws in b.tell_life()],
        "turning points": len(b.turning_points()),
        "memories": len(alive),
        "oldest": round(min(alive, default=t) / D, 1),
        "templates": len(b.templates),
    }


def measure(s, days=140, scaffold=None):
    choices, portraits, due = {}, [], [False]
    A.SINCE_WORDS = 3 * D

    def watch(t, m, e):
        if t // FORTNIGHT not in choices:
            choices[t // FORTNIGHT] = A.watch_choice(None)
        choices[t // FORTNIGHT][1](t, m, e)
        due[0] |= t % FORTNIGHT == FORTNIGHT - 600
        if due[0] and not e.asleep:
            due[0] = False
            portraits.append(portrait(e, t))
    m, e = A.simulate_life(s, days, (), watch, A.Watched(s, (), (scaffold,) if scaffold else ()))
    known = A.what_the_world_knows(m)
    causes_known, acts_by = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(list)
    for i, (c, nothing) in e.stated_causes.items():
        t, q, o = e.event_at(i)
        true_causes = known.get((t, q, o))
        if q in (M.ME, "clock") or not true_causes or None in true_causes:
            continue
        top = c[0] if c and c[0][0] >= nothing else None
        k = causes_known[t // FORTNIGHT]
        k[1] += 1
        k[0] += (
            top is not None
            and (top[2] - (e.unit_name(top[1])[0] == M.ME),) + e.unit_name(top[1]) in true_causes
        )
    for a in e.acts:
        acts_by[a["t"] // FORTNIGHT].append(a)
    return {
        "s": s,
        "days": days,
        "scaffold": scaffold,
        "portraits": portraits,
        "choice": {
            q: {k: [round(float(np.mean(v)), 4), len(v)] for k, v in R.items()}
            for q, (R, _) in choices.items()
        },
        "causes known": dict(causes_known),
        "regimes": [(x.kind, round(x.beginning / D, 1)) for x in e.all_regimes],
        "acts": {
            q: {
                "utterances": len(v),
                "answers": dict(collections.Counter(a.get("reaction") or "nothing" for a in v)),
                "experiment": sum(a["motive"] == "experiment" for a in v),
                "manners": dict(collections.Counter(a["how"] for a in v)),
            }
            for q, v in acts_by.items()
        },
    }


if __name__ == "__main__":
    print(
        json.dumps(
            measure(
                int(sys.argv[1]),
                int(sys.argv[2]) if len(sys.argv) > 2 else 140,
                sys.argv[3] if len(sys.argv) > 3 else None,
            ),
            ensure_ascii=False,
            default=float,
        )
    )
