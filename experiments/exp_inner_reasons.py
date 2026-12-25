"""Test the causes that the agent gives for its internal states, by removing the event it cites.

The agent notices that it is in some state, such as distress, and says why: "because the review started". The
run is simulated twice, identically. In the second pass, before each event that the agent will later cite,
branches of the agent and the environment are created, and in some of them that event does not reach the
agent. The outcome is whether, at the minute in which the agent noticed the state, it is still in it:

  same                            no change: the agent must still be in the state, otherwise the case is not
                                  valid
  without the cause               the cited event did not occur (if it was "you left", the partner stayed)
  without another                 some other event of the three hours before did not occur
  without the last one            the last event of those three hours did not occur
  without the most moving one     the event of those three hours with the strongest emotion did not occur

The last two are the events that other methods of explanation would cite.

The reverse test checks whether the agent makes reasons up. The experimenter changes one of its internal
variables (energy, mood or longing) without any event. The script reports whether the agent notices the
change, in the right channel and direction, and whether an unaltered twin notices the same. Any reason that
the agent then gives is made up, because there was none.

Usage:
  exp_inner_reasons.py seed [days] [how many] [in secret]     one JSON line
  exp_inner_reasons.py summary files...

`how many` is the maximum number of cited events tested and `in secret` the number of hidden changes.
"""

import collections, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interoception as DE, world as M, narrator as N, teacher as P
from exp_deletion import store, identical_copy

D = M.DAY
SECRET_CHANGES = (
    ("tiredness", 1, "energy", -0.35),
    ("spirits", -1, "mood", -0.2),
    ("spirits", 1, "mood", 0.2),
    ("longing", 1, "longing", 0.7),
)


def minute_of(t, m, e, take_out=None, stays=None):
    """Simulate one minute of the run in which the event `take_out` (who, what) does not reach the agent.

    `stays` replaces the presence of the partner when the event removed is an arrival or a departure: the
    partner counts as absent, or as present, until the next one. Return the events that reach the agent.
    """
    ac, world_state = m.live()
    world_state = dict(world_state)
    if take_out:
        if take_out in ac:
            ac.remove(take_out)
        elif take_out[0] == M.ME and take_out[1] in e.my_marks:
            e.my_marks.remove(take_out[1])
    if stays is not None:
        world_state["present"] = stays
    utterances = (
        [m.listener.question(m, world_state["question"], m.z_partner)] if world_state["question"] else []
    )
    world_state["question"] = None
    for f in e.live(t, ac, world_state, utterances):
        if m.present:
            m.listener.hear(m, f)
    m.body_moved(e.gestures)
    e.gestures = []
    e.listen(m.teacher.speak(t, m, e))
    return ac


def without_this(b, parser, t0, until, this_event):
    """Simulate from `t0` to `until` without `this_event` reaching the agent at `t0`.

    Return the agent at the end of the minute `until`.
    """
    m, e = identical_copy(b, parser)
    stays = (
        this_event[1] == "left"
        if this_event and this_event[0] == M.PARTNER and this_event[1] in ("left", "arrived")
        else None
    )
    for t in range(t0, until + 1):
        ac = minute_of(t, m, e, this_event if t == t0 else None, stays)
        if (
            stays is not None
            and t > t0
            and any(x in ac for x in ((M.PARTNER, "arrived"), (M.PARTNER, "left")))
        ):
            stays = None
    return e


def is_in_state(e, channel, side):
    f = e.out_of_range.get(DE.CHANNEL_INDEX[channel])
    return f is not None and f.side == side


def measure(s, days=28, how_many=36, secret=16):
    m, e = N.simulate_life(s, days)
    z = np.random.default_rng(s * 17 + 3)
    graph = e.graph
    is_outside = lambda k: e.event_at(k)[1] not in ("clock", M.ME)
    noticed = [f for f in e.left_range if f.noticed_at is not None and f.noticed_at >= 7 * D]
    with_cause = [f for f in noticed if f.cause is not None and f.noticed_at - e.event_at(f.cause)[0] <= D]
    r = {
        "s": s,
        "days": days,
        "left": len(e.left_range),
        "noticed": len(noticed),
        "with_cause": len(with_cause),
        "channels": dict(collections.Counter(f.channel + ("+" if f.side > 0 else "-") for f in noticed)),
        "unnamed": sum(f.unit_name is None for f in noticed),
        "lasts": round(float(np.median([(f.end or e.t) - f.t for f in noticed])), 1) if noticed else None,
    }
    if len(with_cause) > how_many:
        with_cause = [with_cause[int(k)] for k in np.linspace(0, len(with_cause) - 1, how_many)]
    to_do = collections.defaultdict(list)
    out = [
        {"channel": f.channel, "side": f.side, "t": f.noticed_at, "event": e.event_at(f.cause)}
        for f in with_cause
    ]
    target = [(f.channel, f.side) for f in with_cause]
    for n, f in enumerate(with_cause):
        near = [
            k
            for k in range(len(graph.occurrences))
            if f.noticed_at - 180 <= graph.occurrences[k][0] <= f.noticed_at and is_outside(k)
        ]
        others = [k for k in near if k != f.cause]
        moved = [
            x
            for x in e.feelings
            if x["i"] is not None and is_outside(x["i"]) and f.noticed_at - 180 <= x["t"] <= f.noticed_at
        ]
        for name, k in (
            ("same", f.cause),
            ("without the cause", f.cause),
            ("without another", others[int(z.integers(len(others)))] if others else None),
            ("without the last one", near[-1] if near else None),
            ("without the most moving one", max(moved, key=lambda x: x["strength"])["i"] if moved else None),
        ):
            if k is None:
                continue
            t, q, o = e.event_at(k)
            to_do[t].append(("a_reason_given", n, name, None if name == "same" else (q, o), f.noticed_at))
            out[n].setdefault("is", {})[name] = [t, q, o]
    awake = [t for t in range(7 * D, days * D - 90) if t % 7 == 0]
    sleeps = [(a, b) for a, b in e.sleep_minutes]
    is_awake = lambda t: not any(a - 70 <= t <= b + 60 for a, b in sleeps)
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
                out[n][name] = is_in_state(without_this(b, parser, t, until, this_event), *target[n])
                continue
            channel, side, field, how_much = SECRET_CHANGES[n % 4]
            for who in ("altered", "twin"):
                m2, e2 = identical_copy(b, parser)
                before = len(e2.left_range)
                if who == "altered":
                    setattr(
                        e2,
                        field,
                        float(np.clip(getattr(e2, field) + how_much, -1 if field == "mood" else 0.05, 1)),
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
                already = is_in_state(e2, channel, side) and g is None
                secret_runs[n][who] = {
                    "noticed": g is not None,
                    "already was": already,
                    "took_long": g.noticed_at - t if g else None,
                    "blamed": e2.event_at(g.cause)[1:] if g and g.cause is not None else None,
                    "ago": t2 - e2.event_at(g.cause)[0] if g and g.cause is not None else None,
                }
    N.simulate_life(s, days, intervene=intervene)
    r["reasons"], r["secret"] = out, secret_runs
    return r


def summary(rs):
    """Return, over all runs, how often the state was gone without the cited event and in the controls.

    Only the cases in which the unchanged branch is in the state are counted.
    """
    R = [x for r in rs for x in r["reasons"] if x.get("same")]
    out = {
        "lives": len(rs),
        "noticed per day": round(np.mean([r["noticed"] / (r["days"] - 7) for r in rs]), 2),
        "with a cause": round(sum(r["with_cause"] for r in rs) / sum(r["noticed"] for r in rs), 3),
        "same": [len(R), sum(len(r["reasons"]) for r in rs)],
    }
    for name in (
        "without the cause", "without another", "without the last one", "without the most moving one"
    ):
        xs = [x for x in R if name in x]
        out[name] = (
            [sum(not x[name] for x in xs), len(xs), round(np.mean([not x[name] for x in xs]), 3)]
            if xs
            else None
        )
    c = collections.defaultdict(list)
    [c[x["channel"] + ("+" if x["side"] > 0 else "-")].append(x) for x in R]
    out["by channel"] = {
        k: [
            len(v),
            round(np.mean([not x["without the cause"] for x in v]), 2),
            round(np.mean([not x["without another"] for x in v if "without another" in x] or [0]), 2),
        ]
        for k, v in sorted(c.items())
    }
    S = [x for r in rs for x in r["secret"] if not x["twin"]["already was"]]
    out["in secret"] = {
        "noticed": round(np.mean([x["altered"]["noticed"] for x in S]), 3),
        "twin noticed": round(np.mean([x["twin"]["noticed"] for x in S]), 3),
        "n": len(S),
        "took_long": float(
            np.median([x["altered"]["took_long"] for x in S if x["altered"]["noticed"]] or [0])
        ),
        "invented a reason": round(
            np.mean([x["altered"]["blamed"] is not None for x in S if x["altered"]["noticed"]] or [0]), 3
        ),
    }
    return out


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        print(
            json.dumps(
                summary([json.load(open(f, encoding="utf-8")) for f in sys.argv[2:]]),
                ensure_ascii=False,
                indent=1,
            )
        )
    else:
        a = [int(x) for x in sys.argv[1:]]
        print(
            json.dumps(
                measure(*a), ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x)
            )
        )
