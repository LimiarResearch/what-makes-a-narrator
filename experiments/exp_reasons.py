"""Evaluate causal attribution, prediction of the partner's visits and source memory in one run.

  causes     for each event, when it happens, the cause that the agent gives, against the simulator's record.
             The partner's reactions are counted separately. The baseline always names the last event before
             it
  tomorrow   every night before sleeping, whether the partner will come the next day. The agent is not told
             that weeks exist
  source     how much of what the agent imagined it judges to have been lived, and how much of what it lived
             it judges to have been imagined, by age of the episode

Usage:
  exp_reasons.py seed [days] [without]     one JSON line
  exp_reasons.py summary files...
"""

import collections, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import world as M, run_life as V, agent as S
from appraisal import TONES

D = M.DAY


class Observed(S.Agent):
    """Log the cause that the agent gives to each event as it happens; its behaviour is unchanged."""

    def _on_event(self, i, world_state):
        self.__dict__.setdefault("stated_causes", {})[i] = self.graph.cause_of(i)
        return super()._on_event(i, world_state)


def measure(s, days=28, without=()):
    nights = []

    def intervene(t, m, e):
        if len(e.day_stories) > len(nights):
            nights.append((e.woke_at // D + 1, float(e.partner_comes())))
    m, e = V.simulate_life(s, days, without=without, intervene=intervene, agent_class=Observed(s, without))
    hist = collections.defaultdict(list)
    r = collections.Counter()
    for h in m.record:
        hist[h[:3]].append(h)
    for i, (c, nothing) in e.stated_causes.items():
        t, q, o = e.event_at(i)
        if q in (M.ME, "clock") or t < 7 * D or not hist.get((t, q, o)):
            continue
        hs = hist[(t, q, o)]
        k = "reactions" if o in TONES and q == M.PARTNER else "rest"
        top = c[0] if c and c[0][0] >= nothing else None
        mine = (
            None
            if top is None or e.unit_name(top[1])[0] == "clock"
            else (top[2] - (e.unit_name(top[1])[0] == M.ME),) + e.unit_name(top[1])
        )
        causes = [None if h[3] is None else tuple(m.record[h[3]][:3]) for h in hs]
        root = None in causes
        j = next(
            (
                j
                for j in range(i - 1, max(-1, i - 60), -1)
                if (n := e.unit_name(e.graph.occurrences[j][1])[0]) != "clock"
                and (e.graph.occurrences[j][0] < t or n == M.ME)
            ),
            None,
        )
        latest = (
            None
            if j is None
            else (e.graph.occurrences[j][0] - (e.unit_name(e.graph.occurrences[j][1])[0] == M.ME),)
            + e.unit_name(e.graph.occurrences[j][1])
        )
        r[k, "nothing" if root else "cause"] += 1
        r[k, "nothing right" if root else "right cause"] += mine in causes
        r[k, "last" if not root else "last nothing"] += latest in causes
    came = e._days_partner_came()
    weeks = [
        [
            sum((p > .5) == (k in came) for k, p in nights if w * 7 <= k < w * 7 + 7 and k < days),
            sum(1 for k, _ in nights if w * 7 <= k < w * 7 + 7 and k < days),
        ]
        for w in range(days // 7)
    ]
    I = collections.defaultdict(lambda: [0, 0])
    for x in e.episodes:
        if x.kind in ("turning point", "held_back", "act", "question") or x.level:
            continue
        k = (
            ("lived" if x.source == "lived" else "idea")
            + ("<7" if e.t - x.t < 7 * D else "<21" if e.t - x.t < 21 * D else ">21")
        )
        I[k][0] += (e.judge_source(x) == "lived") != (x.source == "lived")
        I[k][1] += 1
    return {
        "s": s,
        "days": days,
        "without": list(without),
        "causes": {" ".join(k): v for k, v in r.items()},
        "tomorrow": weeks,
        "source": dict(I),
        "utterances": len(e.acts),
    }


def summary(rs):
    for without in sorted({tuple(r["without"]) for r in rs}):
        v = [r for r in rs if tuple(r["without"]) == without]
        T = collections.Counter()
        O = collections.defaultdict(lambda: [0, 0])
        [T.update(r["causes"]) for r in v]
        f = lambda a, b: f"{T[a]}/{T[b]} ({T[a] / max(1, T[b]):.1%})"
        for r in v:
            for k, (a, n) in r["source"].items():
                O[k][0] += a
                O[k][1] += n
        print(len(v), "lives", "without " + ",".join(without) if without else "whole")
        print(
            "  the partner's reaction, to the right act",
            f("reactions right cause", "reactions cause"),
            "| blaming the last event",
            f("reactions last", "reactions cause"),
        )
        print(
            "  the rest, to the right cause",
            f("rest right cause", "rest cause"),
            "| blaming the last event",
            f("rest last", "rest cause"),
            "| from nothing",
            f("rest nothing right", "rest nothing"),
        )
        print(
            "  per run, the partner's reaction:",
            [
                round(
                    r["causes"].get("reactions right cause", 0) / max(
                        1, r["causes"].get("reactions cause", 0)
                    ),
                    2,
                )
                for r in v
            ],
        )
        W = [[sum(r["tomorrow"][w][k] for r in v) for k in (0, 1)] for w in range(len(v[0]["tomorrow"]))]
        print("  will the partner come tomorrow? by week:", [f"{a}/{b} ({a / max(1, b):.0%})" for a, b in W])
        print("  source confused:", {k: f"{a}/{n} ({a / max(1, n):.1%})" for k, (a, n) in sorted(O.items())})


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary([json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")])
    else:
        print(
            json.dumps(
                measure(
                    int(sys.argv[1]),
                    int(sys.argv[2]) if len(sys.argv) > 2 else 28,
                    tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else (),
                ),
                ensure_ascii=False,
                default=float,
            )
        )
