"""Twin test: the witness run with the same random numbers as the acting agent.

In the open-loop condition the witness normally has a random seed of its own. Here it has the seed of the
acting agent: it perceives the same life, and nothing that it does reaches the environment. At the end of the
run everything that the two agents hold is compared: the acts, the reaction attributed to each act, the
memories and their strength, the causal links, the partner model, the words, the thoughts, the goals, the life
story and the self-description. The reactions that each agent attributed to its own acts are also counted,
with how many of them the simulator's record confirms. For the twin this number is zero by construction.

Usage: exp_twin.py seed [days]     -> one line of json
"""

import json, os, sys
import numpy as np

sys.path[:0] = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))
]
import exp_order as A


def everything_it_keeps(e):
    """Return what an agent holds, part by part, in a form that can be compared between agents."""
    rounded = lambda x: round(float(x), 9)
    as_link = lambda l: (l["direct"], rounded(l["p"]))
    return {
        "the acts": [(a["t"], a["how"], a["motive"], str(a["topic"]), a["cause"][2]) for a in e.acts],
        "what it thinks the partner answered": [a.get("reaction") for a in e.acts],
        "the memories": [
            (m.t, m.kind, str(m.facts), rounded(m.encoding_strength), rounded(e.strength(m)))
            for m in e.episodes
        ],
        "the causes": sorted(
            (e.unit_name(a), e.unit_name(b), as_link(l)) for (a, b), l in e.graph.links.items()
        ),
        "what it thinks of the partner": [rounded(x) for x in e.beliefs.b],
        "the words": sorted((str(w), str(x)) for w, x in e.owner.items()),
        "the thoughts": [(f[0], f[1], str(f[2]), f[3]) for f in e.diary],
        "what it wants": [str(sorted(w.items(), key=str)) for w in e.goals],
        "the life it tells": [" ".join(ws) for _, ws in e.tell_life()],
        "who it says it is": [str(x) for x in e.who_am_i()],
    }


def measure(s, days=21):
    before, A.ANOTHER_SEED = A.ANOTHER_SEED, 0
    try:
        m, e = A.simulate_life(s, days, ("open_loop",), None, A.Watched(s), who_acts=A.Watched(s))
    finally:
        A.ANOTHER_SEED = before
    o = m.who_acts
    x, y = everything_it_keeps(e), everything_it_keeps(o)
    taken = lambda q: [a["t"] for a in q.acts if a.get("reaction") and a["reaction"] != "found out"]
    listener = {z[0] - 1 for z in m.listening_record if z[2] in A.FACE_OF}
    return {
        "s": s,
        "days": days,
        "same": {k: x[k] == y[k] for k in x},
        "how many": {k: len(x[k]) for k in x},
        "the one who acts: took as its own, and it was": [len(taken(o)), sum(t in listener for t in taken(o))],
        "the twin: took as its own, and it was": [len(taken(e)), 0],
        "the life of both": x["the life it tells"],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            measure(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 21), ensure_ascii=False
        )
    )
