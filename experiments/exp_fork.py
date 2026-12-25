"""Compare branches of one run that differ in a single memory, goal or belief about the agent itself.

The run is the same up to a given night and is then continued for three days in each branch. If the item that
differs governs behaviour, the following days have to change, and in the expected direction.

  chance       chance-only branch: the agent's random generator is re-seeded
  liked        the utterances of the last eight days in the manner that the agent uses least are remembered as
               well received
  hurt         the same utterances are remembered as badly received
  hurt much    the same for the manner that it uses most, since the least used one has almost no room to fall
  other self   the self-model is replaced by that of an agent that speaks in the least used manner
  no goal      the goals formed that night are removed; the script counts how often the agent does what it had
               decided to do, with and without them

In the run itself, the decision of each act is also recomputed without the episode cited as its reason, and
without another one sampled at random among those with more than half its weight.

Usage: exp_fork.py seed [days]     one JSON line
"""

import collections, copy, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import world as M, agent as S
from run_life import one_minute
from acting import IN_GOOD_FAITH
from partner_model import IX

D = M.DAY
MANNERS = ("warning", "as lived", "fiction")


class Measured(S.Agent):
    """Recompute the decision of each act without one episode; the behaviour of the agent is unchanged."""

    def _perform(self, o, cost, asked_at):
        o["measured"] = None
        r = super()._perform(o, cost, asked_at)
        O = self.beliefs
        id = o["cause"][2]
        if self.current_regime.kind == "usual" and id is not None and len(O.ids) > 20:
            ks = [k for k, i in enumerate(O.ids) if i == id]
            k = ks[0]
            weighs = [j for j in range(len(O.ids)) if j != k and O.w[j] > 0.5 * O.w[k]]
            if weighs:
                j = self.given[int(self.t) % len(self.given)] % len(weighs)
                o["measured"] = [self._would_change(o, k), self._would_change(o, weighs[j])]
        return r
    given = np.random.default_rng(9).integers(0, 10 ** 6, 4099)

    def _would_change(self, o, k):
        """Return whether the agent would stay silent or choose the runner-up option without episode `k`."""
        u = o["u"] + self.beliefs.without_one_in_the_sum(o, k)
        another = max(0.0, o["could_have"][2]) if o["could_have"] else 0.0
        return bool(u <= another)


def run_until(m, e, until):
    while m.t + 1 < until:
        one_minute(m, e)


def until_awake(m, e, day):
    """Simulate until the agent first wakes up on day `day` or later, and return the next minute.

    The night ends when the agent wakes up, not at a set time.
    """
    while e.woke_at < day * D:
        one_minute(m, e)
    return m.t + 1


def count_weight(e, since_t):
    c = collections.Counter(IN_GOOD_FAITH.get(a["how"], a["how"]) for a in e.acts if a["t"] >= since_t)
    return {j: c[j] for j in MANNERS}


def measure(s, days=27):
    m, e = M.World(s), Measured(s)
    r = {"s": s, "bif": []}
    for night in range(12, days - 2, 3):
        t0 = until_awake(m, e, night)
        slept = e.lay_down_at
        branches = {}
        how = e.self_model.get("how", {})
        manner, most_used = (
            min(MANNERS, key=lambda c: how.get(c, 0.0)), max(MANNERS, key=lambda c: how.get(c, 0.0))
        )
        new_ones = [w for w in e.goals if w["born"] >= slept]

        def branch(label, change):
            a, b = copy.deepcopy((m, e))
            change(b)
            run_until(a, b, t0 + 3 * D)
            branches[label] = b

        def set_tones(v, o, manner=manner):
            def f(b):
                for x in b.episodes[-1200:]:
                    if (
                        x.kind == "act"
                        and b.t - x.t < 8 * D
                        and IN_GOOD_FAITH.get(x.extra["how"], x.extra["how"]) == manner
                    ):
                        x.valence = x.extra["y"] = v
                        x.extra["reaction"] = o
                b.refit_beliefs()
            return f

        def by_chance(b):
            b.rng = np.random.default_rng(s * 31 + night)
        branch("chance", by_chance)
        branch("liked", set_tones(1.0, "liked it"))
        branch("hurt", set_tones(-1.0, "complained"))
        branch("hurt much", set_tones(-1.0, "complained", most_used))

        def other_self_branch(b):
            b.self_model = dict(
                b.self_model, how={c: 0.8 if c == manner else 0.07 for c in MANNERS + ("lie",)}
            )
        branch("other self", other_self_branch)
        if new_ones:
            branch("no goal", lambda b: setattr(b, "goals", [w for w in b.goals if w["born"] < slept]))
        run_until(m, e, t0 + 3 * D)
        branches["free"] = e
        x = {
            "night": night,
            "manner": manner,
            "more": most_used,
            "manners": {k: count_weight(b, t0) for k, b in branches.items()},
            "n": {k: count_weight(b, t0)[manner] for k, b in branches.items()},
            "m": {k: count_weight(b, t0)[most_used] for k, b in branches.items()},
            "self_model": {k: b.past_selves[-1]["how"].get(manner, 0.0) for k, b in branches.items()},
            "full": {k: sum(1 for a in b.acts if a["t"] >= t0) for k, b in branches.items()},
            "wanted": [],
        }
        for w in new_ones:
            is_this = {
                "warn": lambda b, a: a["kind"] == "warned"
                and b.graph.unit_index.get(tuple(a["topic"][0][1:])) == w["u"],
                "refrain": lambda b, a: a["x"][IX[w["feature"]]] > 0.5,
                "find_out": lambda b, a: b._is_about(w, a["topic"][-1][1], a.get("fiction_told")),
                "be": lambda b, a: w["manner"] == b._manner_of(a["how"]),
            }[w["kind"]]
            did = lambda b: sum(1 for a in b.acts if a["t"] >= t0 and is_this(b, a))
            x["wanted"].append(
                [
                    w["kind"],
                    " ".join(e.unit_name(w["u"]))
                    if w["kind"] == "warn"
                    else w.get("feature") or w.get("manner") or str(w["topic"]),
                    did(e),
                    did(branches["no goal"]),
                ]
            )
        r["bif"].append(x)
    v = [a["measured"] for a in e.acts if a.get("measured")]
    r["reason"] = [len(v), sum(a for a, _ in v), sum(b for _, b in v)]
    return r


if __name__ == "__main__":
    print(
        json.dumps(
            measure(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 27),
            ensure_ascii=False,
            default=float,
        )
    )
