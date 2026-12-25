"""Evaluate the agent's stream of thought: continuity, words, and relation to what happens.

While the agent is awake each thought is followed by another, at no fixed rate. This holds by construction.
The following is measured:

  thread            the share of waking time spent in thoughts that the previous one led to; and how often a
                    thought shares an element with the previous one, against another thought of the same day
                    sampled at random
  voice             how many thoughts are put into words; of these, how many sentences express the intended
                    proposition; and of those that link one lived event to another, how many links are true
  where             the share of time spent in the present, in what was lived, in what could have been, in
                    what may come and in what is made up; on how many days all five occur; and the share of
                    time with other items at the margin of the workspace
  could have been   when the agent imagines another ending for something it lived, whether the environment
                    brings about that ending from that beginning, against the same beginnings with an ending
                    sampled from all those that it brings about; and when it regrets the manner in which it
                    spoke, whether the imagined alternative would have been better received, against any other
                    manner at the same utterances
  may come          whether what the agent fears, hopes and bets will happen does happen within twice the
                    imagined time, against the same event at the same hour on the other days

Whether goals change behaviour is measured in exp_order.py, by re-running without them. The logging used here
does not change the run.

Usage:
  exp_stream.py seed [arm] [days]            one JSON line with these measures only
  exp_stream.py summary files...
  exp_stream.py seed stretch day from to     the thoughts of that day between those minutes, in order
"""

import collections, json, os, sys
import numpy as np

sys.path[:0] = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))
]
import world as M, narrator as N, teacher as P

# The environment of the current run. Evaluation only; not available to the agent.
D = M.DAY
THE_WORLD = {}
LIVED = (
    "thread", "act", "day", "landmark", "question", "a_bet", "long story", "project", "found out", "held_back"
)
PLACE_OF = {
    "rework": "could have been",
    "what_if": "could have been",
    "fear": "may come",
    "hope": "may come",
    "plan": "may come",
    "rehearse": "may come",
    "bet": "may come",
    "invent": "makes up",
    "dream": "makes up",
}
PLACES = ("now", "lived", "could have been", "may come", "makes up")
OTHER_MANNER = {"true": "as lived", "as lived": "as lived", "fiction": "fiction"}


class WithDiary(N.Narrator):
    """Log the stream of thought of the agent, whose behaviour is unchanged.

    `diary` holds, for each thought: its start, its kind, the kind of the episode it refers to, the
    associative step that led to it from the previous thought (or None), whether other items were at the
    margin of the workspace, its elements (who, which event and which emotion), the index of its words in
    `inside` (or None) and the time of the episode. `would_be_received` holds, for each utterance, the
    probability that the partner receives it well and, by manner, the mean of that probability over the
    options available at that minute.
    """

    def _enter_workspace(self, encoding_strength, kind, x):
        previous, n = self.scene, len(self.inside)
        step = (
            next((k for k, o in previous.steps_from_here if o and o[2] is x and o[1] == kind), None)
            if previous is not None
            else None
        )
        c = super()._enter_workspace(encoding_strength, kind, x)
        target = c.target if c.kind in ("remembering", "imagining", "something to tell") else None
        self.__dict__.setdefault("diary", []).append(
            (
                c.starts,
                c.kind,
                target and target.kind,
                step,
                bool(self.margin),
                frozenset(
                    [("q", self.unit_name(u)[0]) for u in c.us]
                    + [("u", u) for u in c.us]
                    + [("s", c.feel)] * bool(c.feel)
                ),
                n if len(self.inside) > n else None,
                target.t if target else c.starts,
            )
        )
        return c

    def _perform(self, o, *a):
        m = THE_WORLD.get("m")
        if m is not None:
            s, c = self.rng.bit_generator.state, dict(self.codes)
            options = [p for x in self._what_to_tell() for p in self._options_to_tell(x, 0.0, False)]
            self.rng.bit_generator.state, self.codes = s, c
            v = collections.defaultdict(list)
            received = lambda p: 0.0 if m.__dict__.get("who_acts") else m.chance_of_liking(
                p["topic"], bool(p.get("fiction_told")), bool(p.get("felt"))
            )
            for p in options:
                v[p["how"]].append(received(p))
            self.__dict__.setdefault("would_be_received", {})[self.t] = (
                received(o), {k: float(np.mean(x)) for k, x in v.items()}
            )
        return super()._perform(o, *a)


def where_it_is(kind, that):
    return (
        "may come"
        if kind == "waiting for"
        else PLACE_OF.get(that, "lived")
        if kind in ("remembering", "imagining")
        else "now"
    )


def the_thread(e, since, z):
    F = [f for f in e.diary if f[0] >= since and f[1] != "sleepiness"]
    if len(F) < 50:
        return None
    d = np.array([min(b[0] - a[0], 12.0) for a, b in zip(F, F[1:])] + [1.0])
    T = float(d.sum())
    place = collections.Counter()
    days, by_day = collections.defaultdict(set), collections.defaultdict(list)
    threads_seen, n = [], 1
    shares = lambda a, b: bool(a[5] & b[5])
    that = collections.Counter()
    [that.update({f[1]: float(x)}) for f, x in zip(F, d)]
    for f, x in zip(F, d):
        k = where_it_is(f[1], f[2])
        place[k] += float(x)
        days[int(f[0] // D)].add(k)
        by_day[int(f[0] // D)] += [f] * bool(f[5])
    for f in F[1:]:
        if f[3]:
            n += 1
        else:
            threads_seen.append(n)
            n = 1
    threads_seen.append(n)
    following = [shares(a, b) for a, b in zip(F, F[1:]) if a[5] and b[5]]
    by_lot = [
        shares(xs[int(i)], xs[int(j)])
        for xs in by_day.values()
        if len(xs) > 20
        for i, j in z.integers(0, len(xs), (200, 2))
        if i != j
    ]
    return {
        "thoughts": len(F),
        "waking_hours": round(T / 60, 1),
        "led_to": round(float(sum(x for f, x in zip(F, d) if f[3])) / T, 4),
        "thread": round(float(np.mean(threads_seen)), 2),
        "steps": dict(collections.Counter(f[3] for f in F if f[3])),
        "has of the previous": [int(sum(following)), len(following)],
        "has of another": [int(sum(by_lot)), len(by_lot)],
        "where": {k: round(place[k] / T, 4) for k in PLACES},
        "what it is on": {k: round(x / T, 4) for k, x in that.most_common() if x >= 0.005 * T},
        "days": [sum(set(PLACES) <= x for x in days.values()), len(days)],
        "together": round(float(sum(x for f, x in zip(F, d) if f[4])) / T, 4),
        "with words": [sum(f[6] is not None for f in F), len(F)],
    }


def the_voice(e, since, came_from, linked_pairs):
    """Evaluate the words of the thoughts: the intended meaning and the links they state.

    Return how many sentences the parser can read as the intended proposition and how many of the links stated
    between lived events are true in the simulator's record, each with its total, and a sample of sentences.
    """
    L = P.Parser(M.ME, M.PARTNER)
    memo = {}
    n_certain = n = n_right = n_linked = 0
    sample = []
    for f in e.diary:
        if f[0] < since or f[6] is None:
            continue
        _, kind, p, ws = e.inside[f[6]]
        k = (p, tuple(ws))
        if k not in memo:
            memo[k] = p in L.parse(ws)
        n += 1
        n_certain += memo[k]
        if kind == "saw" or kind == "remembering" and f[2] in LIVED:
            vs = [v for b, a in linked_pairs(p) if (v := came_from(f[7], a, b)) is not None]
            n_right += sum(vs)
            n_linked += len(vs)
        if n % 997 == 1:
            sample.append(" ".join(ws))
    return {"right words": [n_certain, n], "linked right": [n_right, n_linked], "sample": sample[:12]}


def could_have(e, law, since):
    """Evaluate counterfactual episodes: imagined endings and imagined manners of speaking.

    `law` counts how often each beginning brought each ending in the simulator's record; an imagined ending is
    possible if the pair is in it. The baseline pairs the same beginnings with endings drawn from all those
    that the environment produced, in proportion to their frequency (computed in expectation). Exchanging the
    imagined endings among themselves would not be a baseline, since an agent that always imagines the same
    ending would be compared with itself. For utterances, count how often the imagined manner would have been
    better received than the one used, and the same for the remaining manners.
    """
    ps, improved, other_way, would_be_received = [], [0, 0], [0.0, 0], e.__dict__.get("would_be_received", {})

    def better(t, j):
        a, v = would_be_received[t]
        return v[j] > a if j in v else None
    for m in e.episodes:
        if m.t < since - 2 * D or m.kind not in ("what_if", "rework") or not m.facts:
            continue
        if m.kind == "rework":
            ps.append((tuple(m.facts[0][1:]), tuple(m.facts[-1][1:])))
            continue
        o = e.episodes[m.extra["from"]]
        k = len(o.facts) - 1
        if o.kind != "act":
            ps += [(tuple(m.facts[k - 1][1:]), tuple(m.facts[k][1:]))] if 0 < k < len(m.facts) else []
        elif (
            (j := OTHER_MANNER.get(m.extra.get("instead")))
            and o.t in would_be_received
            and (g := better(o.t, j)) is not None
        ):
            improved[0] += g
            improved[1] += 1
            q = [better(o.t, x) for x in would_be_received[o.t][1] if x not in (j, o.extra["how"])]
            if q:
                other_way[0] += float(np.mean(q))
                other_way[1] += 1
    endings_seen = collections.Counter()
    [endings_seen.update({y: n}) for (_, y), n in law.items()]
    everyone = sum(endings_seen.values())
    count_weight = lambda ps: (
        [sum(p in law for p in ps), len(ps)],
        [sum(n for x, _ in ps for y, n in endings_seen.items() if (x, y) in law), len(ps) * everyone],
    )
    # Also reported without the partner's answers to the teacher: this is the beginning that the agent imagines
    # most often, and almost any answer is possible after it.
    (came_true, by_lot), (came_true_apart, by_lot_apart) = (
        count_weight(ps), count_weight([p for p in ps if p[0] != (M.TEACHER_AS_SEEN, "told")])
    )
    return {
        "could_have": came_true,
        "exchanged": by_lot,
        "could_have, without the teacher": came_true_apart,
        "exchanged, without the teacher": by_lot_apart,
        "would have been better": improved,
        "other manner": other_way,
    }


def futures(e, since, end, arrived_at):
    """Evaluate anticipated events: whether they occurred, against the same hour on other days.

    An event anticipated in a fear, a hope or a bet has to occur within twice the imagined delay, and at least
    ten minutes are allowed. Return for each kind [occurred, total, sum of the baseline rates].
    """
    r = {k: [0, 0, 0.0] for k in ("fear", "hope", "bet")}
    for x in e.episodes:
        if x.kind not in r or not since <= x.t < end - D or x.before is not None:
            continue
        k = next((k for k, f in enumerate(x.facts) if f[0] > x.t and f[1] != M.ME), None)
        if k is None:
            continue
        t1, q, o = x.facts[k]
        W = max(10, 2 * (t1 - x.t))
        us = arrived_at.get((q, o), ())
        comes = lambda t: bool(np.searchsorted(us, t + W, "right") > np.searchsorted(us, t, "right"))
        s = [comes(t) for j in range(-60, 61) if j and since <= (t := x.t + j * D) < end - W]
        if s:
            a = r[x.kind]
            a[0] += comes(x.t)
            a[1] += 1
            a[2] += float(np.mean(s))
    return {k: [a, n, round(c, 3)] for k, (a, n, c) in r.items()}


def measure(m, e, days, since, linked_pairs):
    """Compute all the measures of this module on a finished run.

    `m` is the environment of exp_order.py and `linked_pairs` extracts from a proposition the links it states.
    Return None if fewer than 50 thoughts were logged from the minute `since` on.
    """
    f = the_thread(e, since, np.random.default_rng(11))
    if f is None:
        return None
    H = m.record
    when = (
        (lambda k: m.public[m.place_of[k]][0] if k in m.place_of else None)
        if m.shuffle_reactions
        else lambda k: H[k][0]
    )
    place = collections.defaultdict(list)
    for k, h in enumerate(H):
        if (t := when(k)) is not None:
            place[h[1:3]].append((t, k))

    def descends(k, a):
        c, n = H[k][3], 0
        while c is not None and n < 6:
            if H[c][1:3] == a:
                return True
            c, n = H[c][3], n + 1
        return False

    def came_from(t, a, b):
        return (
            None
            if a[0] != "event" or b[0] != "event" or M.ME in (a[1], b[1])
            else any(
                abs(u - t) <= 0.5 * D and descends(k, tuple(a[1:])) for u, k in place.get(tuple(b[1:]), ())
            )
        )
    return dict(
        f,
        **the_voice(e, since, came_from, linked_pairs),
        past=could_have(e, M.true_causes(H), since),
        future=futures(
            e, since, days * D, {k: np.sort(np.array([t for t, _ in v])) for k, v in place.items()}
        ),
    )


def stretch_of_thought(s, day, since, until):
    """Return the thoughts of one day between the minutes `since` and `until`, in order.

    Each item holds the minute, the kind of thought, the kind of the episode it refers to, the step that led
    to it from the previous thought, its words and the proposition they express.
    """
    import exp_order as O
    _, e = O.simulate_life(s, day + 1, (), lambda t, m, e: THE_WORLD.update(m=m), WithDiary(s))
    said_inside = lambda f: e.inside[f[6]] if f[6] is not None else (0, 0, None, ())
    return [
        [round(f[0] - day * D, 1), f[1], f[2], f[3], " ".join(said_inside(f)[3]) or None, said_inside(f)[2]]
        for f in e.diary
        if day * D + since <= f[0] < day * D + until
    ]


def summary(rs):
    B = list(dict.fromkeys(r["arm"] for r in rs))
    pc = lambda a, b: f"{a / b:.1%} of {b:.0f}" if b else "-"
    mean_of = lambda f: lambda x: f"{np.mean([f(r) for r in x]):.1%}"
    only = lambda f: lambda x: pc(*(sum(f(r)[j] for r in x) for j in (0, 1)))
    rows = (
        [
            ("led to by the previous one", mean_of(lambda r: r["led_to"])),
            ("thread", lambda x: f"{np.mean([r['thread'] for r in x]):.1f}"),
            ("has of the previous", only(lambda r: r["has of the previous"])),
            ("has of another of the day", only(lambda r: r["has of another"])),
        ]
        + [("is in: " + k, mean_of(lambda r, k=k: r["where"][k])) for k in PLACES]
    )
    rows += [
        ("days on which it goes to all", only(lambda r: r["days"])),
        ("more than one thing", mean_of(lambda r: r["together"])),
        ("with words", only(lambda r: r["with words"])),
        ("right words", only(lambda r: r["right words"])),
        ("linked right", only(lambda r: r["linked right"])),
        ("could have been", only(lambda r: r["past"]["could_have"])),
        ("  with the ends exchanged", only(lambda r: r["past"]["exchanged"])),
        ("would have been better", only(lambda r: r["past"]["would have been better"])),
        ("  any other manner", only(lambda r: r["past"]["other manner"])),
    ]
    for t in ("fear", "hope", "bet"):
        rows += [
            (t + ": came", only(lambda r, t=t: r["future"][t][:2])),
            ("  same hour, another day", only(lambda r, t=t: (r["future"][t][2], r["future"][t][1]))),
        ]
    print(f"{'':28s}" + "".join(f"{b:>18s}" for b in B))
    for n, f in rows:
        print(
            f"{n:28s}"
            + "".join(
                f"{f(x) if (x := [r['inside'] for r in rs if r['arm'] == b and r['inside']]) else '-':>18s}"
                for b in B
            )
        )


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary([json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")])
    elif sys.argv[2:3] == ["stretch"]:
        print(
            json.dumps(
                {
                    "s": int(sys.argv[1]),
                    "day": int(sys.argv[3]),
                    "stretch": stretch_of_thought(int(sys.argv[1]), *(int(x) for x in sys.argv[3:6])),
                },
                ensure_ascii=False,
            )
        )
    else:
        import exp_order as O
        s, b, days = (
            int(sys.argv[1]),
            sys.argv[2] if len(sys.argv) > 2 else "whole",
            int(sys.argv[3]) if len(sys.argv) > 3 else 42,
        )
        m, e = O.simulate_life(s, days, O.BREAKS[b], lambda t, m, e: THE_WORLD.update(m=m), WithDiary(s))
        print(
            json.dumps(
                {
                    "s": s,
                    "arm": b,
                    "days": days,
                    "inside": measure(m, e, days, min(14, days // 2) * D, O._linked_pairs),
                },
                ensure_ascii=False,
                default=float,
            )
        )
