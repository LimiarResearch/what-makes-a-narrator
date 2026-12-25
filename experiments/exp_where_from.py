"""Identify how the agent finds the cause of a state, and repeat the test with a matched control.

exp_inner_reasons.py shows that, without the event it cites, the agent would mostly not be in the state. The
agent finds what to cite in more than one way, and not all of them are learned. If it has learned what usually
brings the state about, it cites that (a learned link). Otherwise a hand-written rule for each channel
applies: strain is attributed to the most tense thread, longing to the partner's last departure, what is
unsaid to the strongest untold episode, dwelling to the last event of the service or person it dwells on, and
mood to the event with the strongest emotion when the state began. Earlier versions applied this last rule to
all the remaining channels. For the same cases, this script records which way was used. The test is repeated
with two additions:

  matched   an event of another type from before the state began, as close as possible in time to the cited
            one
  around    whether the agent is in the state at any minute from fifteen before to fifteen after the one in
            which it noticed it, and not only at that minute, since a delay is not a removal

For the hidden changes of exp_inner_reasons.py it records which way gave the reason that was made up.

Usage:
  exp_where_from.py seed [days] [cases] [in secret]     one JSON line
  exp_where_from.py summary files...
"""

import collections, json, os, sys
import numpy as np

sys.path[:0] = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))
]
import interoception as DE, world as M, narrator as N, teacher as P
from exp_deletion import store, identical_copy
from exp_inner_reasons import SECRET_CHANGES, is_in_state, minute_of

D = M.DAY
AROUND = 15
GUESS = {
    "strain": "the most tense thread",
    "unsaid": "what moved it and it did not tell",
    "longing": "the partner's last departure",
    "dwelling": "the last thing that one did",
}


class Explained(N.Narrator):
    """Log the way in which each cause was found; the behaviour of the agent is unchanged."""

    def _where_it_came_from(self, f, i):
        r = super()._where_it_came_from(f, i)
        c, nothing = self.graph.cause_of(i)
        link = next(
            (
                self.place.get((u, t))
                for p, u, t in c
                if p >= nothing and self.unit_name(u)[0] not in ("clock", M.ME)
            ),
            None,
        )
        self.__dict__.setdefault("ways", {})[f.channel, f.t] = (
            "does not know"
            if r is None
            else "learned link"
            if link is not None
            else GUESS.get(f.channel, "what moved it most when it began")
        )
        return r


def without_this(b, parser, t0, until, this_event, channel, side):
    """Simulate from `t0` without `this_event` reaching the agent at `t0`, and test for the state.

    Return whether the agent is in the state at the minute `until`, and whether it is at any minute within
    `AROUND` minutes of it.
    """
    m, e = identical_copy(b, parser)
    stays = (
        this_event[1] == "left"
        if this_event and this_event[0] == M.PARTNER and this_event[1] in ("left", "arrived")
        else None
    )
    around = at_the_minute = False
    for t in range(t0, until + AROUND + 1):
        ac = minute_of(t, m, e, this_event if t == t0 else None, stays)
        if (
            stays is not None
            and t > t0
            and any(x in ac for x in ((M.PARTNER, "arrived"), (M.PARTNER, "left")))
        ):
            stays = None
        if t >= until - AROUND and is_in_state(e, channel, side):
            around = True
            at_the_minute |= t == until
    return [int(at_the_minute), int(around)]


def measure(s, days=28, how_many=36, secret=16):
    e = Explained(s)
    m, e = N.simulate_life(s, days, agent_class=e)
    z = np.random.default_rng(s * 17 + 3)
    graph = e.graph
    is_outside = lambda k: e.event_at(k)[1] not in ("clock", M.ME)
    with_cause = [
        f
        for f in e.left_range
        if f.noticed_at is not None
        and f.noticed_at >= 7 * D
        and f.cause is not None
        and f.noticed_at - e.event_at(f.cause)[0] <= D
    ]
    all_ways = collections.Counter(
        e.ways.get((f.channel, f.t), "?")
        for f in e.left_range
        if f.noticed_at is not None and f.noticed_at >= 7 * D
    )
    if len(with_cause) > how_many:
        with_cause = [with_cause[int(k)] for k in np.linspace(0, len(with_cause) - 1, how_many)]
    to_do = collections.defaultdict(list)
    out = [
        {
            "channel": f.channel,
            "side": f.side,
            "t": f.noticed_at,
            "since": f.since,
            "event": e.event_at(f.cause),
            "way": e.ways.get((f.channel, f.t), "?"),
            "has a word": f.unit_name is not None,
        }
        for f in with_cause
    ]
    for n, f in enumerate(with_cause):
        near = [
            k
            for k in range(len(graph.occurrences))
            if f.noticed_at - 180 <= graph.occurrences[k][0] <= f.noticed_at and is_outside(k)
        ]
        others = [k for k in near if k != f.cause]
        # Draw the same random number as exp_inner_reasons.py, so that the hidden changes are the same.
        if others:
            z.integers(len(others))
        tc = e.event_at(f.cause)[0]
        before = [
            k
            for k in range(max(0, f.cause - 600), len(graph.occurrences))
            if is_outside(k)
            and k != f.cause
            and graph.occurrences[k][0] <= max(f.since, tc)
            and graph.occurrences[k][1] != graph.occurrences[f.cause][1]
        ]
        matched = min(before, key=lambda k: (abs(graph.occurrences[k][0] - tc), -k), default=None)
        for name, k in (
            ("same", f.cause), ("without the cause", f.cause), ("without a matched one", matched)
        ):
            if k is not None:
                t, q, o = e.event_at(k)
                to_do[t].append(("a_reason_given", n, name, None if name == "same" else (q, o), f.noticed_at))
                out[n].setdefault("is", {})[name] = [t, q, o]
    awake = [t for t in range(7 * D, days * D - 90) if t % 7 == 0]
    is_awake = lambda t: not any(a - 70 <= t <= b + 60 for a, b in e.sleep_minutes)
    awake = [t for t in awake if is_awake(t)]
    secret_runs = []
    for k in range(secret if awake else 0):
        t = awake[int(z.integers(len(awake)))]
        secret_runs.append({"t": t, "what": SECRET_CHANGES[k % 4][0], "side": SECRET_CHANGES[k % 4][1]})
        to_do[t].append(("secret", k, None, None, None))
    parser = P.Parser(M.ME, M.PARTNER)

    def intervene(t, m, e):
        if t not in to_do:
            return
        b = store(m, e)
        for kind, n, name, this_event, until in to_do[t]:
            if kind == "a_reason_given":
                out[n][name] = without_this(
                    b, parser, t, until, this_event, with_cause[n].channel, with_cause[n].side
                )
                continue
            channel, side, field, how_much = SECRET_CHANGES[n % 4]
            m2, e2 = identical_copy(b, parser)
            before = len(e2.left_range)
            setattr(
                e2, field, float(np.clip(getattr(e2, field) + how_much, -1 if field == "mood" else 0.05, 1))
            )
            for t2 in range(t, t + 60):
                N.one_minute(t2, m2, e2)
            g = next(
                (
                    f
                    for f in e2.left_range[before:]
                    if f.channel == channel and f.side == side and f.noticed_at is not None
                ),
                None,
            )
            secret_runs[n].update(
                noticed=g is not None,
                blamed=e2.event_at(g.cause)[1:] if g and g.cause is not None else None,
                way=e2.ways.get((g.channel, g.t), "?") if g else None,
            )
    N.simulate_life(s, days, intervene=intervene, agent_class=Explained(s))
    return {"s": s, "days": days, "ways": dict(all_ways), "reasons": out, "secret": secret_runs}


def summary(rs):
    """Return the summary text: how often the state was gone without the cited event, for each way.

    Only the cases in which the unchanged branch is in the state are counted.
    """
    R = [x for r in rs for x in r["reasons"] if x["same"][0]]
    f = lambda xs, n, k=0: f"{np.mean([not x[n][k] for x in xs if n in x]):.1%} of {sum(n in x for x in xs)}" if any(n in x for x in xs) else "nothing"
    has_left = lambda x: tuple(x["event"][1:]) == (M.PARTNER, "left")
    ways = sum((collections.Counter(r["ways"]) for r in rs), collections.Counter())
    T = [
        f"{len(rs)} runs; in which way it found what to blame, in everything it noticed: "
        + ", ".join(f"{k} {n}" for k, n in ways.most_common())
    ]
    for name, xs in (
        [("overall", R)]
        + [(k, [x for x in R if x["way"] == k]) for k in dict.fromkeys(x["way"] for x in R)]
        + [
            ("the partner left", [x for x in R if has_left(x)]),
            ("not the partner leaving", [x for x in R if not has_left(x)]),
            (
                "learned link, and not the partner leaving",
                [x for x in R if x["way"] == "learned link" and not has_left(x)],
            ),
            ("with no word for it", [x for x in R if not x["has a word"]]),
        ]
    ):
        if xs:
            T.append(
                f"{name}, {len(xs)} cases: no longer in that state without what it blames "
                f"{f(xs, 'without the cause')}, without a matched one {f(xs, 'without a matched one')}; in "
                f"none of the thirty minutes around {f(xs, 'without the cause', 1)} / "
                f"{f(xs, 'without a matched one', 1)}"
            )
    S = [x for r in rs for x in r["secret"] if x.get("noticed")]
    name = lambda x: x["what"] + ("+" if x["side"] > 0 else "-")
    for o in dict.fromkeys(map(name, S)):
        v = [x for x in S if name(x) == o]
        c = [x for x in v if x["blamed"] is not None]
        T.append(
            f"in secret, {o}: noticed {len(v)}, gave a reason in {len(c)}"
            + (
                ": "
                + ", ".join(
                    f"{' '.join(q)} by {k} ({n})"
                    for (q, k), n in collections.Counter(
                        (tuple(x["blamed"]), x["way"]) for x in c
                    ).most_common()
                )
                if c
                else ""
            )
        )
    return "\n    ".join(T)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        print(
            summary(
                [json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")]
            )
        )
    else:
        print(
            json.dumps(
                measure(*(int(x) for x in sys.argv[1:5])),
                ensure_ascii=False,
                default=lambda x: x.item() if hasattr(x, "item") else str(x),
            )
        )
