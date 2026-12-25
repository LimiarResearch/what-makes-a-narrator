"""Measure from whose speech the agent learns "eu" (I) and "você" (you).

The teaching, the sentences and the kinds of sentence are the same in three arms:

  overhears          as in the arm "full" of exp_language.py: the teacher and the partner talk to each other
                     and the agent listens
  two_speak_to_it    the same talk, in the same amount, but each sentence is addressed to the agent, by one or
                     by the other
  one_speaks_to_it   the same, with every sentence addressed to the agent by the teacher

Only the questions are lost in the last two arms: a question addressed to the agent is for the agent to
answer, and it learns nothing from it.

At five ages the agent is given random things to say to the partner. For those about itself, the script
records what it calls itself; for those about the partner, what it calls the partner.

Usage:
  exp_overheard.py seed days arm      one JSON line
  exp_overheard.py summary files...
"""

import collections, json, os, sys
import numpy as np

sys.path[:0] = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))
]
import world as M, narrator as N, teacher as P
from world import DAY, ME, PARTNER
import exp_language as L5

ARMS = {
    "overhears": {}, "two_speak_to_it": {"only_to_the_agent": 1}, "one_speaks_to_it": {"only_to_the_agent": 2}
}


def what_it_calls(e, z, n=250):
    """Count how the agent refers to itself and to the partner in sentences to the partner.

    Up to `n` random propositions are tested for each of the two.
    """
    G = P.Teacher(97)
    L = P.Parser()
    found_events = [
        ("event",) + e.unit_name(x[1])
        for x in e.graph.occurrences[-400:]
        if e.unit_name(x[1])[0] in P.ARTICLE or e.unit_name(x[1])[0] == PARTNER
    ]
    r = {q: collections.Counter() for q in ("of itself", "of the partner")}
    for k in range(n * 8):
        if k % 8 == 0:
            G.recent.extend((0, found_events[int(z.integers(len(found_events)))], None) for _ in range(8))
        # Only propositions about exactly one of the two are used.
        p = G._random_topic(ME, PARTNER)
        q = (
            "of itself"
            if p[1:2] == (ME,) and PARTNER not in p[2:]
            else "of the partner"
            if p[1:2] == (PARTNER,) and ME not in p[2:]
            else None
        )
        if q is None or r[q]["n"] >= n:
            continue
        ws = e.say(p)
        s = " ".join(ws) if ws else None
        r[q]["n"] += 1
        r[q]["went silent"] += s is None
        if s is None:
            continue
        w = set(s.split())
        me, you, she = (
            bool(w & {"eu", "mim", "minha", "comigo"}), "você" in w, bool(w & {"ela", "dela", "ele", "dele"})
        )
        r[q][
            "says both"
            if me and you
            else "says I"
            if me
            else "says you"
            if you
            else "says she"
            if she
            else "says neither"
        ] += 1
        r[q]["right"] += p in L.parse(s)
        if len(r[q].setdefault("sentences", [])) < 6 and k % 3 == 0:
            r[q]["sentences"].append(s)
    return {q: dict(x) for q, x in r.items()}


def measure(s, days, arm):
    remaining = [d for d in L5.AGES if d < days]
    out = {"s": s, "arm": arm, "ages": {}}
    nights = []

    class RecordingNarrator(N.Narrator):
        def study(self):
            super().study()
            nights.append("".join(sorted(self.found)))

    def intervene(t, m, e):
        # The tests are run in the morning, from 9:00 on, once the agent is awake.
        if not remaining or t < remaining[0] * DAY + 9 * 60 or e.asleep or e.t != t - 1:
            return
        remaining.pop(0)
        g = e.z_speech.bit_generator.state
        r, _ = L5.language_test(e, np.random.default_rng(5), set())
        out["ages"][t // DAY] = {
            "was_told": len(e.heard_sentences),
            "overheard": sum(o.to != ME for o in e.heard_sentences),
            "templates": sum(len(c) for c in e.templates.values()),
            "says": r,
            **what_it_calls(e, np.random.default_rng(6)),
        }
        e.used = []
        e.z_speech.bit_generator.state = g
    N.simulate_life(s, days, school=ARMS[arm], intervene=intervene, agent_class=RecordingNarrator(s))
    out["found something"] = {
        k: next((n + 1 for n, x in enumerate(nights) if all(k in y for y in nights[n:])), None) for k in "FO"
    }
    return out


def summary(rs):
    percent = lambda a, b: f"{a / max(1, b):.1%}"
    for b in dict.fromkeys(r["arm"] for r in rs):
        R = [r for r in rs if r["arm"] == b]
        print(
            f"{b} ({len(R)} runs); the night on which it found, for good, who speaks and who listens: "
            f"{[(r['found something']['F'], r['found something']['O']) for r in R]}"
        )
        for i in sorted({int(k) for r in R for k in r["ages"]}):
            X = [r["ages"].get(str(i)) or r["ages"].get(i) for r in R]
            d = collections.Counter()
            [d.update(x["says"]) for x in X]
            print(
                f"  day {i:2d}: heard {[x['was_told'] for x in X]}, "
                f"{percent(sum(x['overheard'] for x in X), sum(x['was_told'] for x in X))} between the "
                f"others; says right {percent(d['right'], d['n'])}"
            )
            for q in ("of itself", "of the partner"):
                c = {
                    k: sum(x[q].get(k, 0) for x in X)
                    for k in (
                        "n",
                        "went silent",
                        "says I",
                        "says you",
                        "says both",
                        "says she",
                        "says neither",
                        "right",
                    )
                }
                print(
                    f"      things {q} ({c['n']}): "
                    + ", ".join(
                        f"{k} {percent(c[k], c['n'])}"
                        for k in (
                            "says I",
                            "says you",
                            "says both",
                            "says she",
                            "says neither",
                            "went silent",
                            "right",
                        )
                    )
                )
        for q in ("of itself", "of the partner"):
            print(
                "     ", q, [f for r in R for f in list(r["ages"].values())[-1][q].get("sentences", [])][:8]
            )


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary([json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")])
    else:
        print(
            json.dumps(
                measure(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]), ensure_ascii=False, default=float
            )
        )
