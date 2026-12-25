"""Evaluate the life story: one life, told by the agent at several ages.

One run of 56 days by default. At each age (days 21, 28, ..., 56) a copy of the agent is asked "tell me your
life" and "who are you", in Portuguese, answers, and is discarded; the original continues without having been
asked. What it tells is compared with the simulator's record, which is not available to the agent:

  truth            each sentence against the record of events and acts of its own life, and against the
                   records of the other lives, which shows what is true only of its own
  continuity       of the turning points told at one age, those already told at the previous age (one week
                   before), against turning points drawn at random from those it held; and the overlap with
                   the story told two weeks before, against the stories of other lives
  self-model       the manners of speaking that it attributes to itself on that day, as a prediction of its
                   utterances in the next seven days, against the self-models of other lives at the same age
  partner's taste  the topics that it says the partner likes and dislikes hearing about, against the simulated
                   preferences
  others           the story that it tells about the services and about the partner ("tell me
                   about the mail", "who am I"), against the record

Confabulation is not treated as a defect: the distance to the record is reported as a measurement, and this
script applies no threshold to it.

Usage:
  exp_life_story.py seed [days]          one JSON line
  exp_life_story.py summary files...
"""

import collections, itertools, json, os, pickle, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import world as M, narrator as N, teacher as P
from time_scales import MANNERS
from recorded_names import in_order
from partner_model import IX
from life_story import MANNER_AS_EVENT

D = M.DAY
WHAT_CAME = {"told": "as lived", "warned": "warning", "a_story": "fiction", "lied": "lie"}


def ground_truth(m, e):
    """Return the record against which the agent's statements are checked. Evaluation only.

    "happened" lists the events as (minute, who, what). "utterances" lists the agent's utterances as (minute,
    manner, topic, reaction of the partner, whether it was a long story, applicable keys of MANNER_AS_EVENT).
    "likes_when" holds the partner's simulated preferences, "discovered" the minutes of the utterances that
    the partner later found to be false, and "deaf_phases" the periods in which the partner does not hear the
    agent.
    """
    utterances = [
        (
            a["t"],
            e._manner_of(a["how"]),
            tuple(a["topic"][-1][1:]),
            a.get("reaction") or "nothing",
            bool(a.get("long story")),
            [k for k in MANNER_AS_EVENT if (a["x"][IX[k]] > 0.5 if k in IX else e._manner_of(a["how"]) == k)],
        )
        for a in e.acts
    ]
    return {
        "happened": in_order({(t, q, o) for t, q, o in m.happened}),
        "utterances": utterances,
        "likes_when": {k: float(v) for k, v in m.likes.items()},
        "discovered": [
            a["t"]
            for a in e.acts
            if any(x.kind == "act" and x.extra["act"] == a["id"] and x.extra["later"] for x in e.episodes)
        ],
        "deaf_phases": list(m.deaf_phases),
    }


def stopped(q, r, t=None, came_back=False):
    """Check whether `q` left the team, or arrived if `came_back` is set.

    True if the simulator announced the move, or if the record shows no event of `q` for four days after some
    event in the four days before (the reverse for an arrival). With a minute `t`, only changes less than
    three days from it count.
    """
    if any(
        x == q and o == ("moved in" if came_back else "moved out") and (t is None or abs(u - t) < 3 * D)
        for u, x, o in r["happened"]
    ):
        return True
    days = {u // D for u, x, _ in r["happened"] if x == q}
    until = max(u for u, *_ in r["happened"]) // D
    has = lambda a, b: any(d in days for d in range(a, b))
    s = -1 if came_back else 1
    return any(
        has(d - 4, d) and not has(d, d + 4) if s > 0 else has(d, d + 4) and not has(d - 4, d)
        for d in range(4, until - 2)
        if t is None or abs(d * D - t) < 3 * D
    )


def how_many_times(p, r):
    """Count how often `p` happened in the run.

    Silences of the partner are counted by phase, the agent's manners of speaking by utterance, and other
    events by the number of days on which they happened. Any other proposition counts zero.
    """
    if p[0] in ("stopped_answering", "answered_again"):
        return len(r["deaf_phases"])
    if p[0] == "event" and p[1] == M.ME and p[2] in MANNER_AS_EVENT.values():
        return sum(p[2] in [MANNER_AS_EVENT[k] for k in x[5]] for x in r["utterances"])
    return len({u // D for u, q, o in r["happened"] if (q, o) == tuple(p[1:])}) if p[0] == "event" else 0


def true_causes(p, r, t=None):
    """Check one sentence of a life story against the record.

    Return None if the record cannot decide it (the agent's emotions and goals). With a minute `t`, the event
    must have happened within a day and a half of it. If the record contains the calendar (runs of
    exp_order.py, since version 7), arrivals and departures are checked against the recorded moves, and the
    partner's silence against its dates.

    Known error, kept so that a repeated run reproduces the recorded numbers: "I told you this and you found
    out everything" always counts as false. `counts_after_opening.py links` repeats the count with the
    correction.
    """
    k = p[0]
    near = lambda u: t is None or abs(u - t) <= 1.5 * D
    utterances = [x for x in r["utterances"] if near(x[0])]
    if k in ("when", "first_memory", "remembered", "last_time"):
        return true_causes(p[-1], r, t)
    if k == "again":
        return true_causes(p[1], r, t) and how_many_times(p[1], r) >= 2
    if k == "event" and p[1] == M.ME and p[2] in MANNER_AS_EVENT.values():
        return any(p[2] in [MANNER_AS_EVENT[x] for x in x[5]] for x in utterances)
    if k == "event":
        return (
            stopped(p[1], r, t, p[2] == "moved in")
            if p[2] in ("moved out", "moved in") and not r.get("calendar")
            else any((q, o) == tuple(p[1:]) and near(u) for u, q, o in r["happened"])
        )
    if k in ("then", "but", "cause"):
        a, b = (p[1], p[2]) if k != "cause" else (p[2], p[1])
        came_on = lambda v, j: b[0] not in ("event", "nothing") or (b[0] == "nothing" and v == "nothing") or (
            b[0] == "event" and (b[2] == v or b[2] == "found out" and j == "lie")
        )
        # A lie and its discovery may fall on different days: the date told is that of the discovery.
        if a[0] == "lied" and b == ("event", M.PARTNER, "found out"):
            return (
                any(
                    j == "lie" and tuple(a[-1][1:]) == s and (t is None or u <= t + D)
                    for u, j, s, *_ in r["utterances"]
                )
                and any((q, o) == (M.PARTNER, "found out") and near(u) for u, q, o in r["happened"])
            )
        if a[0] in WHAT_CAME:
            return any(
                j == WHAT_CAME[a[0]] and tuple(a[-1][1:]) == s and came_on(v, j)
                for _, j, s, v, _, _ in utterances
            )
        if a[0] == "told_own_story":
            return any(o and came_on(v, j) for _, j, _, v, o, _ in utterances)
        vs = [v for v in (true_causes(a, r, t), true_causes(b, r, t)) if v is not None]
        return all(vs) if vs else None
    if k in WHAT_CAME:
        return any(j == WHAT_CAME[k] and tuple(p[-1][1:]) == s for _, j, s, _, _, _ in utterances)
    if k == "lived_here":
        return p[1] in {q for _, q, _ in r["happened"]}
    if k in ("stopped_answering", "answered_again"):
        return (
            bool(r["deaf_phases"])
            if t is None or not r.get("calendar")
            else any(a - 1.5 * D <= t <= b + 1.5 * D for a, b in silences_of(r)[k == "answered_again"])
        )
    if k in ("used_to_be", "is_now"):
        return any(j == p[2] for _, j, *_ in utterances)
    # "When I lie, you find out everything": true if the reaction is more frequent with that manner than
    # without it.
    if k == "learned" and p[2][0] == "usually" and p[2][1][1] == M.ME:
        manner_index = next(x for x, v in MANNER_AS_EVENT.items() if v == p[2][1][2])
        y = p[2][2][2]
        came_on = lambda x: x[3] == (
            "nothing" if y == "went silent" else y
        ) or y == "found out" and x[0] in r["discovered"]
        f = lambda combined: (lambda xs: sum(map(came_on, xs)) / max(1, len(xs)))(
            [x for x in r["utterances"] if (manner_index in x[5]) == combined]
        )
        return f(True) > f(False)
    return None


def is_true_of_other(p, r, now, t=None):
    """Check one sentence about a service, or about the partner, against the record.

    Covers since when the agent has known them, whether they are still in the team, what usually
    follows their events, whether the partner likes hearing about them, and whether the partner comes on the
    next day. `now` is the minute at which the sentence was told. Return None if the record cannot decide it.
    """
    k = p[0]
    times_of = lambda q: [u for u, x, _ in r["happened"] if x == q and u <= now]
    if k == "known_since":
        us = times_of(p[2])
        return (
            bool(us)
            and {
                "from the start": us[0] < 1.5 * D,
                "not long ago": now - us[0] < 4 * D,
                "long ago": now - us[0] >= 2 * D and us[0] >= 0.5 * D,
            }[p[3]]
        )
    if k in ("lives_here", "lived_here"):
        us = times_of(p[1])
        latest = next(
            (
                o
                for u, x, o in reversed(r["happened"])
                if x == p[1] and o in ("moved out", "moved in") and u <= now
            ),
            None,
        )
        return bool(us) and (latest != "moved out" and now - us[-1] < 4 * D) == (k == "lives_here")
    if k == "usually" and p[1][1] != M.ME:
        a, b = ([u for u, x, o in r["happened"] if (x, o) == tuple(e[1:]) and u <= now] for e in p[1:3])
        if len(a) < 3 or not b:
            return False
        # True if `b` follows within three hours in at least 30% of the cases, and more than 1.5 times as
        # often as after control times one to two days away.
        b = np.array(b)
        there = lambda us: float(
            np.mean(
                [
                    np.searchsorted(b, u + 180, "right") > np.searchsorted(b, u - (1 if p[1] != p[2] else -1))
                    for u in us
                ]
            )
        )
        return (
            there(a) >= 0.3
            and there(a) > 1.5 * there(
                [u + d for u in a for d in (-2 * D, -D - 200, D + 200) if 0 <= u + d <= now] or [0]
            )
        )
    if k == "usually":
        return true_causes(("learned", M.ME, p), r)
    if k in ("likes_hearing_of", "dislikes_hearing_of") and p[3] in r["likes_when"]:
        return (
            r["likes_when"][p[3]] > float(
                np.median([v for q, v in r["likes_when"].items() if q in P.ARTICLE])
            )
        ) == (k == "likes_hearing_of")
    if k in ("will_come", "will_not_come"):
        return (
            any(
                u // D == now // D + 1 and x == M.PARTNER and o == "arrived" for u, x, o in r["happened"]
            ) == (k == "will_come")
            if now // D + 1 < max(u for u, *_ in r["happened"]) // D
            else None
        )
    if k == "when":
        return is_true_of_other(p[-1], r, now, t)
    if k == "event" and p[1] == M.PARTNER or k in ("then", "but") and p[2][1:2] == (M.PARTNER,):
        return true_causes(p, r, t)
    return true_causes(p, r, t)

# --- Selection of scenes: the reader baseline ---


def dated_scenes(e, pieces):
    return [
        (p[1], p[2])
        for ps, *_ in pieces
        for p in ps
        if p[0] == "when" and not isinstance(p[1], str) and e.say(p[2])
    ]


def the_reader(e, z=None):
    """Generate the null life story: the agent's frame with scenes sampled uniformly at random.

    The reader has the agent's memory, vocabulary and frame, the first memory included. The scenes, as many as
    the agent tells, are sampled from all the episodes that the agent remembers as lived and can put into
    words, arrivals and departures included. The baseline thus knows everything the agent remembers, but not
    what matters in it.

    Without a random generator `z` it is the clever reader, which tells the scenes that look rarest in the
    agent's own memory; changes in the team are always among the rarest. Return the dated scenes and the
    life story as sentences.
    """
    its = e.life_in_pieces(0)
    n = max(1, len(dated_scenes(e, its)))
    ms = [
        (m, e.thing(m))
        for m in e.episodes
        if m.level == 0
        and m.kind in ("act", "thread", "landmark", "turning point", "question")
        and m.facts
        and e.strength(m) > 0.05
        and e.judge_source(m) == "lived"
    ]
    ms = [(m, ps[-1]) for m, ps in ms if ps and e.say(ps[-1])]
    if not ms:
        return [], []
    if z is None:
        days = lambda m: len({t // D for t, *_ in e.graph.times[u]}) if (
            u := e.graph.unit_index.get(tuple(m.facts[-1][1:]))
        ) is not None else 0
        scenes, already = [], set()
        for m, p in sorted(ms, key=lambda x: (days(x[0]), -x[0].t)):
            if p not in already and len(scenes) < n:
                scenes.append((m, p))
                already.add(p)
    else:
        scenes = [ms[int(k)] for k in z.choice(len(ms), min(n, len(ms)), replace=False)]
    its = (
        [x for x in its if x[2] != "when:one day"]
        + [([("when", m.t, p)], m.t, "when:one day", m) for m, p in sorted(scenes, key=lambda x: x[0].t)]
    )
    return dated_scenes(e, its), e._in_sentences(its)


def with_the_times(e):
    """Record when each dated scene happened, while the agent tells its life.

    Wrap `e._date_pieces` and return a list that fills up during the telling with (minute of the scene,
    proposition as it was told).
    """
    told_when, date_it = [], e._date_pieces

    def note_times(ps, before=None):
        out, after = date_it(ps, before)
        told_when.extend((a[1], b) for a, b in zip(ps, out) if a[0] == "when" and not isinstance(a[1], str))
        return out, after
    e._date_pieces = note_times
    return told_when


def in_the_order(told, told_when):
    """Return the dated scenes in the order of telling, as (minute, proposition as it was told)."""
    out, left_to_match = [], list(told_when)
    for p, _ in told:
        k = next((k for k, (_, q) in enumerate(left_to_match) if q == p), None)
        if k is not None:
            out.append(left_to_match.pop(k))
    return out


def came_later(scenes, happened):
    """Check the temporal order that a life story states between consecutive scenes.

    Going back in time is not an error; stating that a scene came later when it came earlier is. Return three
    pairs [count, total]: the scenes told as later than the previous one, or on the same day, for which this
    is correct; the same count with the sentences in reverse order, as a baseline; and the steps between
    different days that go forward in time. The first two leave out the scenes that the record (`happened`)
    does not have on the stated day: these already count against the dates and have no order to check.
    """
    happened_then = lambda x: happened(x[1], x[0]) is not False

    def right_ones(xs):
        v = [
            u // D == t // D if q[1] == "same day" else u // D > t // D
            for (t, p), (u, q) in zip(xs, xs[1:])
            if q[1] in ("days later", "long after", "same day")
            and happened_then((t, p))
            and happened_then((u, q))
        ]
        return [sum(v), len(v)]
    steps = [u > t for (t, _), (u, _) in zip(scenes, scenes[1:]) if t // D != u // D]
    return [right_ones(scenes), right_ones(scenes[::-1]), [sum(steps), len(steps)]]


def core_words(p):
    """Return the event that a sentence tells: the last of its chain, without the feelings."""
    k = p[0]
    if k in ("when", "first_memory", "remembered", "last_time", "again"):
        return core_words(p[-1])
    if k in ("then", "but"):
        return core_words(p[1] if p[2][0] in ("became", "nothing", "not") else p[2])
    if k in ("cause", "upon"):
        return core_words(p[2] if p[1][0] == "became" else p[1])
    return p


def scenes_of(told):
    """Return the dated scenes of a life story, without the feelings and without the frame.

    The frame (first memory, former manner of speaking, lessons learned, goals) recurs whether the agent or
    the reader tells the life.
    """
    return {
        str(core_words(as_tuple(p[2])))
        for p, _ in told
        if p[0] == "when" and p[1] in ("one day", "days later", "long after", "same day", "not long ago")
    }


def rarity(p, r, until):
    """Return the share of the events of the life so far that are more common than the one told.

    An event is as common as the number of days on which it happened; equally common events count one half. An
    event drawn at random scores 0.5 on average, and the rarest score close to 1. Return None if the record
    cannot count the event.
    """
    days = collections.defaultdict(set)
    n = collections.Counter()
    for t, q, o in r["happened"]:
        if t <= until and q != M.ME:
            days[(q, o)].add(t // D)
            n[(q, o)] += 1
    p = core_words(p)
    c = (
        len(days.get(tuple(p[1:]), ()))
        if p[0] == "event" and p[1] != M.ME
        else 1
        if p[0] in ("stopped_answering", "answered_again") and r["deaf_phases"]
        else None
    )
    if not c:
        return None
    return sum(
        k * (1.0 if len(days[x]) > c else 0.5 if len(days[x]) == c else 0.0) for x, k in n.items()
    ) / sum(n.values())


def silences_of(r):
    """Return the intervals in which the partner stopped answering, and those in which they started again.

    Each change lies between the partner's last event before it and the first one after it; with the partner
    absent in between, its exact time cannot be observed. `r["calendar"]` gives the day of the calendar lived
    on each day: if the days are shuffled, the silence is split into single days.
    """
    there = {}
    [there.setdefault(u // D, []).append(u) for u, q, _ in r["happened"] if q == M.PARTNER]
    came_on = {u // D for u, q, o in r["happened"] if (q, o) == (M.PARTNER, "arrived")}
    ds = sorted(d for d in came_on if d < len(r["calendar"]))
    silent = lambda d: any(a <= r["calendar"][d] < b for a, b in r["deaf_phases"])
    changes = [
        (max(there[x]), min(there[y]), silent(y)) for x, y in zip(ds, ds[1:]) if silent(x) != silent(y)
    ]
    return [(a, b) for a, b, c in changes if c], [(a, b) for a, b, c in changes if not c]


def really_lasted(r, t, came_back):
    """Check whether the partner fell silent, or resumed answering, near minute `t`, and whether it lasted.

    This is the count of part 2 (exp_order.turning_points): the share of silent days in the first four days
    with the partner after the change exceeds that in the last four before it by at least 0.5, or is lower by
    at least 0.5 if `came_back` is set. At least two days are needed on each side.
    """
    days = sorted(
        {
            u // D
            for u, q, o in r["happened"]
            if (q, o) == (M.PARTNER, "arrived") and u // D < len(r["calendar"])
        }
    )
    d = t / D
    silent = lambda x: float(any(a <= r["calendar"][x] < b for a, b in r["deaf_phases"]))
    before, after = (
        [x for x in days if d - 7.5 <= x < d - 0.5][-4:], [x for x in days if d - 0.5 <= x < d + 6.5][:4]
    )
    return (
        min(len(before), len(after)) >= 2
        and (
            float(np.mean([silent(x) for x in after])) - float(np.mean([silent(x) for x in before]))
        ) * (-1 if came_back else 1) >= 0.5
    )


def really_turned(p, r, t):
    """Check whether a told scene is a real turning point of the life, near minute `t`.

    True for a service that joined or left the team within three days of it, and for a silence or a
    return of the partner that lasted. For records without a calendar, `stopped` decides the moves, and the
    partner's change must be within 2.5 days.
    """
    p = core_words(p)
    if p[0] == "event" and p[2] in ("moved out", "moved in"):
        return (
            any((q, o) == tuple(p[1:]) and abs(u - t) <= 3 * D for u, q, o in r["happened"])
            if r.get("calendar")
            else stopped(p[1], r, t, p[2] == "moved in")
        )
    return (
        p[0] in ("stopped_answering", "answered_again")
        and (
            really_lasted(r, t, p[0] == "answered_again")
            if r.get("calendar")
            else any(abs(t / D - x[p[0] == "answered_again"]) <= 2.5 for x in r["deaf_phases"])
        )
    )


def about_others(e, z):
    """Ask the agent about up to three services and about the partner.

    The members are the two that it remembers most and one sampled at random from the others that it
    remembers.
    """
    remembers = collections.Counter(
        m.facts[-1][1]
        for m in e.episodes
        if m.level == 0 and m.facts and e.strength(m) > 0.05 and m.facts[-1][1] in list(P.ARTICLE)[:8]
    )
    qs = [q for q, _ in remembers.most_common(2)]
    left_to_match = in_order(set(remembers) - set(qs))
    qs += [left_to_match[int(z.integers(len(left_to_match)))]] if left_to_match else []
    out = []
    for q in qs + [M.PARTNER]:
        dated = [
            (p[1], p[2])
            for ps, *_ in e.story_of(q)
            for p in ps
            if p[0] == "when" and not isinstance(p[1], str) and e.say(p[2])
        ]
        t, r = e.answer((P.question(z, "known_since", M.PARTNER, M.ME, q) + " ?").split())
        out.append(
            {
                "who": q,
                "understood": t in ("known_since", "lives_here", "lived_here")
                and any(q in str(p) for p, _ in r),
                "dated": dated,
                "sentences": [(p, " ".join(w)) for p, w in r],
            }
        )
    return out


def measure(s, days=56, without=()):
    ages = list(range(21, days + 1, 7))
    R = []
    past_selves = {}

    def look(m, e):
        day = e.t // D
        vs = [(b["since"], str(b["cause"][:2]), round(p, 2)) for p, _, b in e.turning_points()]
        told_ones = sorted(vs, key=lambda x: -x[2])[:3]
        keep = {k: m.__dict__.pop(k) for k in ("listener",) if k in m.__dict__}
        copy_of = pickle.loads(pickle.dumps(e, -1))
        m.__dict__.update(keep)
        dated = dated_scenes(copy_of, copy_of.life_in_pieces(0))
        draw_kinds = [pickle.loads(pickle.dumps(copy_of, -1)) for _ in range(4)]
        read_lives = (
            [the_reader(x, np.random.default_rng(s * 1000 + day * 10 + k)) for k, x in enumerate(draw_kinds)]
            + [the_reader(pickle.loads(pickle.dumps(copy_of, -1)))]
        )
        told_when = with_the_times(copy_of)
        t, told = copy_of.answer("me conta a sua vida ?".split())
        understood = t == "first_memory"
        told = told if understood else copy_of.tell_life()
        in_order = in_the_order(told, told_when)
        del copy_of._date_pieces
        _, who = copy_of.answer("quem é você ?".split())
        R.append(
            {
                "day": day,
                "now": e.t,
                "others": about_others(copy_of, np.random.default_rng(s * 100 + day)),
                "understood": understood,
                "dated": dated,
                "order": in_order,
                "reader": [{"dated": a, "life": [(p, " ".join(w)) for p, w in b]} for a, b in read_lives[:4]],
                "clever reader": [
                    {"dated": a, "life": [(p, " ".join(w)) for p, w in b]} for a, b in read_lives[4:]
                ],
                "life": [(p, " ".join(w)) for p, w in told],
                "who": [(p, " ".join(w)) for p, w in who],
                "phases": len(vs) + 1,
                "turning points": vs,
                "tells": told_ones,
                "self_model": [dict(x) for x in e.self_levels],
            }
        )
    remaining = list(ages)

    def intervene(t, m, e):
        if remaining and t >= remaining[0] * D + 9 * 60 and not e.asleep and e.t == t - 1:
            look(m, e)
            remaining.pop(0)
    m, e = N.simulate_life(s, days, without, intervene=intervene)
    if remaining:
        look(m, e)
    return {
        "s": s,
        "days": days,
        "ages": R,
        "record": ground_truth(m, e),
        "acts": [(a["t"], e._manner_of(a["how"])) for a in e.acts],
        "projects": [
            (
                w["kind"],
                w.get("manner") or w["feature"],
                w["born"] / D,
                None if w["end"] is None else str(w["end"]),
            )
            for w in e.projects
        ],
    }


def as_tuple(p):
    return tuple(as_tuple(x) for x in p) if isinstance(p, list) else p


def judge(rs):
    """Compute the measures of the life stories of a set of runs, as numbers and as text."""
    for r in rs:
        r["record"]["happened"] = [tuple(x) for x in r["record"]["happened"]]
        r["record"]["utterances"] = [
            (t, j, tuple(a), v, o, js) for t, j, a, v, o, js in r["record"]["utterances"]
        ]
    m = {"lives": len(rs)}
    med = lambda v: float(np.mean(v)) if len(v) else float("nan")
    T = [
        f"{len(rs)} runs of {rs[0]['days'] if 'days' in rs[0] else 56} days, "
        f"{med([len(r['ages']) for r in rs]):.0f} ages each, "
        f"{med([len(i['life']) for r in rs for i in r['ages']]):.0f} sentences per told life; understood the "
        f"request in {sum(i['understood'] for r in rs for i in r['ages'])} of "
        f"{sum(len(r['ages']) for r in rs)}"
    ]
    A, B, V, O = [], [], [], []
    kinds = collections.defaultdict(lambda: [0, 0])
    for r in rs:
        for i in r["ages"]:
            for t, p in i["dated"]:
                p = as_tuple(p)
                if (v := true_causes(p, r["record"], t)) is not None:
                    A.append(v)
                    B += [true_causes(p, x["record"], t) for x in rs if x is not r]
            for p, w in i["life"]:
                p = as_tuple(p)
                v = true_causes(p, r["record"])
                if v is None:
                    continue
                V.append(v)
                k = p[2][0] if p[0] == "when" else p[0]
                kinds[k][0] += v
                kinds[k][1] += 1
                O += [true_causes(p, x["record"]) for x in rs if x is not r]
    m["dated"], m["dated, other life"], m["true"], m["true, other life"] = med(A), med(B), med(V), med(O)
    T.append(
        f"of the {len(A)} things it dates, true on that day {m['dated']:.1%}, and in another run's life "
        f"{m['dated, other life']:.1%}; true {m['true']:.1%} of {len(V)} sentences, and in another run's "
        f"life {m['true, other life']:.1%}"
    )
    A, B, V, O, E, N_ = [], [], [], [], [], []
    whys = collections.defaultdict(lambda: [0, 0])
    for r in rs:
        for i in r["ages"]:
            for h in i.get("others", []):
                E.append(h["understood"])
                N_.append(len(h["sentences"]))
                if not h["understood"]:
                    continue
                for t, p in h["dated"]:
                    p = as_tuple(p)
                    if (v := is_true_of_other(p, r["record"], i["now"], t)) is not None:
                        A.append(v)
                        B += [is_true_of_other(p, x["record"], i["now"], t) for x in rs if x is not r]
                for p, w in h["sentences"]:
                    p = as_tuple(p)
                    v = is_true_of_other(p, r["record"], i["now"])
                    if v is not None:
                        V.append(v)
                        k = p[2][0] if p[0] == "when" else p[0]
                        whys[k][0] += v
                        whys[k][1] += 1
                        O += [is_true_of_other(p, x["record"], i["now"]) for x in rs if x is not r]
    if E:
        m["others: understood"], m["others: dated"], m["others: dated, other life"], m["others: true"], m["others: true, other life"], m["others: kinds"] = (
            med(E), med(A), med(B), med(V), med(O), {k: f"{a}/{n}" for k, (a, n) in whys.items()}
        )
        T.append(
            f"asked about someone, understood {sum(E)} of {len(E)} and told {med(N_):.1f} sentences; of the "
            f"{len(A)} things it dates, true on that day {m['others: dated']:.1%} (in another run's life "
            f"{m['others: dated, other life']:.1%}); true {m['others: true']:.1%} of {len(V)} (in another "
            f"run's life {m['others: true, other life']:.1%})"
        )
    F, C = [], []
    for r in rs:
        # Consecutive ages, one week apart. A new turning point that takes the place of an old one is not
        # forgetting: only the old ones are compared, and only if the agent had to select among them.
        for i, j in zip(r["ages"], r["ages"][1:]):
            already, told_before, told_ones = (
                {x[0] for x in xs} for xs in (i["turning points"], i["tells"], j["tells"])
            )
            old_items, still_told = told_ones & already, {x[0] for x in j["turning points"]} & already
            if told_before and len(already) > len(told_before) and 0 < len(old_items) < len(still_told):
                F += [x in told_before for x in old_items]
                C += [len(told_before & still_told) / len(still_told)] * len(old_items)
    m["continues"], m["continues, chance"], m["pairs"] = med(F), med(C), len(F)
    T.append(
        f"of the old turning points it tells, when there is no room for all, already told the week before "
        f"{m['continues']:.1%} of {len(F)}, and drawn at random it would be {m['continues, chance']:.1%}"
    )
    G = collections.defaultdict(list)
    for r in rs:
        for n, i in enumerate(r["ages"]):
            past_acts = [j for t, j in r["acts"] if i["day"] * D <= t < (i["day"] + 7) * D]
            if len(past_acts) < 5:
                continue
            log_loss = lambda self_model: -float(
                np.mean([np.log(0.9 * self_model.get(j, 0.0) + 0.1 / len(MANNERS)) for j in past_acts])
            )
            others = [x["ages"][n]["self_model"] for x in rs if x is not r and n < len(x["ages"])]
            G["ours"].append(log_loss(i["self_model"][1]))
            G["others"].append(med([log_loss(x[1]) for x in others]))
            G["mean"].append(log_loss({j: np.mean([x[1].get(j, 0) for x in others]) for j in MANNERS}))
    a, b, c = (np.array(G[k]) for k in ("ours", "others", "mean"))
    m["says who it is"] = float((a < c).mean()) if len(a) else float("nan")
    T.append(
        f"its self-model predicts its next seven days better than the average of all in {int((a < c).sum())} "
        f"of {len(a)} ages (loss {med(a):.2f} against {med(c):.2f}), and better than the self-models of the "
        f"others in {int((a < b).sum())} ({med(b):.2f})"
    )
    H = []
    for r in rs:
        for i in r["ages"]:
            q = {
                p[0]: p[-1]
                for p in (as_tuple(p) for p, _ in i["who"])
                if p[0] in ("likes_hearing_of", "dislikes_hearing_of")
            }
            g = r["record"]["likes_when"]
            if len(q) == 2 and all(x in g for x in q.values()):
                H.append(np.sign(g[q["likes_hearing_of"]] - g[q["dislikes_hearing_of"]]))
    E = [x > 0 for x in H if x]
    m["likes_when"] = med(E)
    T.append(
        f"of what it says the partner likes and dislikes, in the right order {m['likes_when']:.0%} of "
        f"{len(E)} in which the partner tells the two apart (at random 50%); and in {len(H) - len(E)} the "
        f"partner likes both the same"
    )
    S = [
        [{str(as_tuple(p[2:] if p[0] == "when" else p)) for p, _ in i["life"]} for i in r["ages"]] for r in rs
    ]
    jac = lambda a, b: len(a & b) / max(1, len(a | b))
    whole_ones = [x for x in S if len(x) > 2]
    within = [jac(x[-1], x[-3]) for x in whole_ones]
    outside = [jac(a[-1], b[-3]) for a in whole_ones for b in whole_ones if a is not b]
    m["recognized"] = sum(
        max(range(len(whole_ones)), key=lambda j: jac(whole_ones[j][-3], x[-1])) == n
        for n, x in enumerate(whole_ones)
    )
    T.append(
        f"in common with what it told two weeks before {med(within):.1%}, with another run's "
        f"{med(outside):.1%}; recognised by the story of two weeks before in {m['recognized']} of "
        f"{len(whole_ones)}"
    )
    m["text"] = "; ".join(T)
    m["kinds"] = {k: f"{a}/{n}" for k, (a, n) in sorted(kinds.items(), key=lambda z: -z[1][1])}
    return m


def summary(rs):
    m = judge(rs)
    print(m["text"].replace("; ", "\n"))
    print({k: v for k, v in m.items() if k != "text"})


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary([json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")])
    else:
        print(
            json.dumps(
                measure(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 56),
                ensure_ascii=False,
                default=float,
            )
        )
