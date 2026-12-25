"""Ablation experiment: the whole agent against copies that lack one order, the loop or a component.

A life has an order at several scales: the words within a sentence, the sentence and the scene that it is
about, causes and effects within the hours, and the succession of the days. In the first group of conditions
one of these orders, or several, are undone and the others are left intact. The agent itself is unchanged:

  whole              nothing is changed
  words              the words of every sentence that the agent hears are permuted, with a new permutation
                     each time; the words themselves and the scene in view are the same
  scene              the teacher always speaks of something other than what is in view
  hours              effects no longer follow their causes: `house` and `answers` together
  house              the events of the services are exchanged among themselves: each one enters a shuffle
                     buffer of thirty events, as used for training data, and one drawn at random is delivered
                     in its place; the partner's reactions to utterances stay in place
  answers            the services are in order, and each reaction of the partner to an utterance is delivered,
                     otherwise unchanged, after another 20 to 300 minutes of the partner's presence; up to
                     version 6 the reactions were only exchanged among themselves and still came in the minute
                     after an utterance
  days               the days, each intact, are lived in a random order; only the first stays in place
  history            `house`, `answers` and `days`: all the events are out of order, and every sentence is
                     whole and comes with its scene
  history_and_words  the same, with the words of each sentence permuted as well
  everything         all of the above

In the second group the life is in order and something else is missing:

  void               the whole agent for six weeks in an empty environment: no events, no partner and no
                     speech to hear
  out_of_the_void    the same void, followed by six weeks in the environment, with the life that the agent
                     would have had from the start; to be run for 84 days and measured from day 56
  open_loop          the witness: another agent acts in the environment and is answered; this one receives,
                     minute by minute, everything that reaches the acting agent (what is seen, what is heard,
                     what is said to it and what the mirror returns), and nothing that it does has any effect
  outward_only       without the components directed inwards: interoception, the sense of its own face, inner
                     speech, and the idea of itself derived from its acts
  no_ideas           without imagination, and without association from one thought to the next
  no_story           without the nightly narrative of the day and without the detection of phases

Two more conditions lack a component that the thesis does not name, to test whether any ablation at all would
remove the full set of parts:

  no_routines        the agent does not learn what is usual at an hour of the day or on a day of the week, and
                     forms no kinds of its own
  no_feeling         the tone of the partner's reactions keeps its value, but there is no joy, fear, guilt or
                     mood, and which events are stored in memory is decided at random

All the conditions use the same environment, for six weeks, with the same week in which the partner does not
hear the agent. The same measures are taken in every life:

  speech             of 250 propositions, how many are expressed correctly and how many with the right words
                     in any order; whether the agent refers to itself as "I"; and how much of what it said to
                     the partner was understood as intended
  causes             of the events with a cause, the share linked to the right one; of those without a cause,
                     the share recognised as such; and the precision of the causes that it names
  partner            whether the reaction that it stores with each utterance is the one that was given; and
                     how well received the option that it ranks first would be
  reason             whether the utterance disappears without the episode that it cites, and without another
                     of similar weight; and whether the cited episode agrees with the record
  links              of the events that it tells as linked ("the tests finished and then the review started",
                     "I told you and then you liked it"), how often one did come from the other
  biography          how many of the turning points that it identifies correspond to a real difference between
                     the week before and the week after; how much of its life story was already told two weeks
                     before, against the stories of other lives; and whether it predicts the partner's visit
                     on the next day
  own effects        how many of the reactions to its utterances it recognises as such, and how many of the
                     reactions that it attributes to itself were its own
  internal changes   whether it notices an unannounced change of its internal state, against a twin left
                     unaltered (exp_inner_reasons.py)
  goals              of the utterances that it made because of an earlier decision, how many disappear without
                     that goal, against utterances in which no goal had a part
  stream             the stream of thought: its continuity, inner speech, the times it goes to from the
                     present, and whether what could have been and what may come agree with the environment
                     (exp_stream.py)

Usage:
  exp_order.py seed arm [days] [utterances] [first_day]
    Print one JSON line. Defaults: 42 days, 20 utterances, measured from day 14. If the environment variable
    RAW names a folder, the raw record of the life is also written there (raw_record.py).
  exp_order.py summary files...
"""

import bisect, collections, copy, json, math, os, sys
import numpy as np

sys.path[:0] = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))
]
import world as M, narrator as N, teacher as P
import exp_inner_reasons as m14, exp_language as m5, exp_deletion as m6, exp_life_story as m8, exp_stream as m22, raw_record

D = M.DAY
SINCE_WORDS = 14 * D
NO_REACTION = (21, 28)
BAG = {"theirs": 30}
LATE_BY = (20, 301)
HOURS_PARTS = ("the_house", "the_answers")
BREAKS = {
    "whole": (),
    "words": ("words",),
    "scene": ("scene",),
    "hours": HOURS_PARTS,
    "house": HOURS_PARTS[:1],
    "answers": HOURS_PARTS[1:],
    "days": ("days",),
    "history": HOURS_PARTS + ("days",),
    "history_and_words": HOURS_PARTS + ("days", "words"),
    "everything": ("words", "scene") + HOURS_PARTS + ("days",),
}
# Condition: (orders undone in the environment, components switched off in the agent).
LACKS = {
    "open_loop": (("open_loop",), ()),
    "void": (("void",), ()),
    "out_of_the_void": (("out_of_the_void",), ()),
    "outward_only": ((), ("interoception", "voice", "body", "self_idea")),
    "no_ideas": ((), ("imagination", "drift")),
    "no_story": ((), ("story", "phases")),
    "no_routines": ((), ("routines", "new_kinds")),
    "no_feeling": ((), ("appraisal",)),
}
ANOTHER_SEED, SECRETS, DAYS_IN_THE_VOID = 50000, 18, 42
NOBODY_THERE = {
    "present": False, "in_front": False, "waiting": 0, "topic": None, "question": None, "open": {}
}
REACTIONS = (
    "liked it",
    "laughed",
    "thanked",
    "already knew",
    "doubted",
    "complained",
    "found out",
    "accepted",
    "declined",
)
# Outcome registered when the partner hears an utterance -> reaction that the agent can observe.
FACE_OF = {
    "useful": "thanked",
    "liked it": "liked it",
    "false, liked": "liked it",
    "fiction, laughed": "laughed",
    "already knew": "already knew",
    "insisted": "complained",
    "disproved": "doubted",
}


class Shuffled(M.World):
    """Environment whose events reach the agent, the partner and the teacher in another order.

    The underlying simulation is unchanged. `broken` names what is altered (see BREAKS and LACKS).
    """

    def __init__(self, seed, days, broken=(), deaf_phases=NO_REACTION):
        self.broken, z = tuple(broken), np.random.default_rng(seed * 1000 + 89)
        self.z_order, self.z_sentence = (np.random.default_rng(seed * 1000 + k) for k in (97, 101))
        # Day of the calendar lived on each day of the life.
        self.calendar = (
            [0] + [int(x) for x in z.permutation(np.arange(1, days))]
            if "days" in broken
            else list(range(days))
        )
        self.all_weeks = []
        self.shuffle_reactions = [
            k for k, q in (("theirs", "the_house"), ("hers", "the_answers")) if q in broken
        ]
        self.bags = {k: [] for k in BAG}
        self.still_to_come, self.partner_minutes = [], 0
        self.public, self.place_of, self.inside, self.seen_up_to, self.topic = [], {}, [], 0, {}
        super().__init__(seed, None, deaf_phases)

    # --- Order of the days ---

    def weekday(self):
        return self.calendar[self.day()] % 7

    def does_not_hear(self):
        return any(a <= self.calendar[self.day()] < b for a, b in self.deaf_phases)

    def _change_household(self):
        """If the days are shuffled, draw all the weekly teams at the start, the same as in the ordered life."""
        if "days" not in self.broken:
            return super()._change_household()
        while len(self.all_weeks) < math.ceil(len(self.calendar) / 7):
            super()._change_household()
            self.all_weeks.append((self.household, self.p_yes))

    def _plan_day(self):
        if "days" in self.broken:
            k = self.calendar[self.day()]
            n = k // 7
            self.household, self.p_yes = self.all_weeks[n]
            c = lambda j, since: dict(self.all_weeks[j][0], since=since)
            # Moves are announced on the day of the calendar on which they happen, wherever it falls in the
            # life.
            self.households = [c(n - 1, -1), c(n, self.t if k % 7 == 0 else -1)] if n else [c(0, -1)]
        super()._plan_day()

    # --- Order of the hours ---

    def _bag_of(self, q, o):
        """Return the buffer that holds the event back, or None if this life delivers it on time.

        "theirs" holds the events of the services, with the partner's answers to it and what the teacher
        tells the partner; "hers" holds the partner's reactions to utterances.
        """
        k = (
            "theirs"
            if q in M.WORKSHOP.AGENTS and o not in ("moved out", "moved in")
            or q == M.PARTNER and o in REACTIONS[7:]
            or q == M.TEACHER_AS_SEEN
            else "hers"
            if q == M.PARTNER and o in REACTIONS[:7]
            else None
        )
        return k if k in self.shuffle_reactions else None

    def _comes_out(self, k):
        """Deliver event `k` in the current minute.

        Its true cause is kept with it if the cause has already been delivered.
        """
        h = self.record[k]
        self.place_of[k] = len(self.public)
        self.inside.append(k)
        self.public.append(
            (self.t if self._bag_of(*h[1:3]) else h[0],)
            + h[1:3]
            + (self.place_of.get(h[3]), self.place_of.get(h[4]))
        )

    def live(self):
        ac, world_state = super().live()
        if not self.shuffle_reactions:
            return ac, world_state
        t = self.t
        coming_out = []
        world_state["topic"] = None if "hers" in self.shuffle_reactions else world_state["topic"]
        for k in range(self.seen_up_to, len(self.record)):
            q, o = self.record[k][1:3]
            s = self._bag_of(q, o)
            if s is None:
                self._comes_out(k)
                continue
            self.it_has_not_happened(t, (q, o))
            self.topic[k] = self.topic_events
            if s == "hers":
                self.still_to_come.append((self.partner_minutes + int(self.z_order.integers(*LATE_BY)), k))
                continue
            x = self.bags[s]
            x.append(k)
            if len(x) > BAG[s]:
                coming_out.append(x.pop(int(self.z_order.integers(len(x)))))
        # At most one reaction per minute, and only while the partner is present.
        self.partner_minutes += bool(world_state["present"])
        r = next(
            (x for x in sorted(self.still_to_come) if world_state["present"] and x[0] <= self.partner_minutes),
            None,
        )
        if r:
            self.still_to_come.remove(r)
            coming_out.append(r[1])
        self.seen_up_to = len(self.record)
        ac = [a for a in ac if self._bag_of(*a) is None]
        for k in coming_out:
            a = self.record[k][1:3]
            self._comes_out(k)
            ac += [a] * (a not in ac)
            self.it_happened(t, a)
            self.knows.update({(t,) + a: "seen"} if a[0] == M.PARTNER or t in self.attentive else {})
            if a[1] == "found out":
                world_state["topic"] = self.topic[k]
        return ac, world_state

    def in_sight(self):
        return Sight(self) if self.shuffle_reactions else self

    # --- Order of the words ---

    def in_the_air(self, utterances):
        """Permute the words of each utterance if the order of the words is undone.

        The question mark stays at the end: it stands for the intonation, which is not carried by any word.
        """
        if "words" in self.broken:
            for f in utterances:
                end = ["?"] * (f.words[-1] == "?")
                f.words = (
                    [str(w) for w in self.z_sentence.permutation(f.words[:len(f.words) - len(end)])] + end
                )
        return utterances


class Sight:
    """View of the environment given to the teacher: the delivered events, in the order of delivery."""

    def __init__(self, m):
        self.m, self.record = m, m.public

    def __getattr__(self, n):
        return getattr(self.__dict__["m"], n)


class Watched(m22.WithDiary):
    """The unmodified agent with an observer attached. Evaluation only; not available to the agent.

    Stores the cause that the agent gives to each event when it arrives, and the diary of its stream of
    thought.
    """

    def _on_event(self, i, world_state):
        self.__dict__.setdefault("stated_causes", {})[i] = self.graph.cause_of(i)
        return super()._on_event(i, world_state)


def one_minute(t, m, e):
    """Advance the life by one minute, as in narrator.py; the teacher only sees the delivered events.

    In the open-loop condition another agent acts in the environment. The witness `e` receives, minute by
    minute, everything that reaches the acting agent (what is seen, what is heard, what is said to it and what
    the mirror returns), and nothing that it does has any effect.
    """
    ac, world_state = m.live()
    utterances = (
        [m.listener.question(m, world_state["question"], m.z_partner)] if world_state["question"] else []
    )
    other = m.__dict__.get("who_acts")
    acting_one = other or e
    same = lambda fs: [copy.copy(f) for f in fs]
    if "void" in m.broken:
        ac, world_state, utterances = [], dict(NOBODY_THERE), []
    received = [same(utterances) if other else ()]
    done = acting_one.live(t, list(ac), dict(world_state, question=None), m.in_the_air(utterances))
    if other:
        e.live(t, list(ac), dict(world_state, question=None), received[0])
        e.gestures = []
    for f in done:
        m.listener.hear(m, f)
    if "void" in m.broken:
        acting_one.gestures = []
        acting_one.listen([])
        return
    m.body_moved(acting_one.gestures)
    acting_one.gestures = []
    utterances = m.in_the_air(m.teacher.speak(t, m.in_sight(), acting_one))
    if other:
        e.listen(same(utterances))
    acting_one.listen(utterances)


def store(m, e):
    """Return a snapshot of the environment and the agent (exp_deletion.store).

    In the open-loop condition, the data that the acting agent only uses at night are left out.
    """
    o = m.__dict__.get("who_acts")
    days_with = (
        {n: getattr(o, n) for n in ("heard_sentences", "new_sentences", "mind", "inside")} if o else {}
    )
    [setattr(o, n, []) for n in days_with]
    try:
        return m6.store(m, e)
    finally:
        [setattr(o, n, x) for n, x in days_with.items()]


def simulate_life(s, days, broken, intervene=None, agent_class=None, without=(), who_acts=None):
    before = DAYS_IN_THE_VOID * ("out_of_the_void" in broken)
    m = Shuffled(s, days, broken, tuple(x + before for x in NO_REACTION))
    e = agent_class or N.Narrator(s + ANOTHER_SEED * ("open_loop" in broken), without)
    if "open_loop" in broken:
        m.who_acts = who_acts or N.Narrator(s)
    m.teacher, m.listener, m.z_partner = (
        P.Teacher(s, shuffle_scene="scene" in broken), N.Listener(), np.random.default_rng(s * 13 + 1)
    )
    # The environment starts when the agent leaves the void, and is identical to that of the ordered life.
    if before:
        m.t = before * D - 1
    for t in range(days * D):
        if intervene:
            intervene(t, m, e)
        if t < before * D:
            e.live(t, [], dict(NOBODY_THERE), [])
            e.gestures = []
            e.listen([])
        else:
            one_minute(t, m, e)
        # No move is announced on the first day.
        if before and t == before * D:
            m.households[-1]["since"] -= 1
    return m, e

# --- Measures ---


def speech(e, z, n=250):
    """Test the agent's speech on the propositions of exp_language.language_test.

    Return the counts of that test, with the number of sentences that have the right words in any order added
    as "the words", and the counts per kind.
    """
    found, say, parser = [], e.say, P.Parser()

    def heard_it(p, *a, **k):
        ws = say(p, *a, **k)
        if ws is not None and not a and not k:
            found.append(
                p in parser.parse(ws)
                or sorted(ws) in [sorted(x.split()) for x in P.Voice(M.ME, M.PARTNER).say(p)]
            )
        return ws
    e.say = heard_it
    try:
        r, kinds = m5.language_test(e, z, set(), n)
    finally:
        del e.say
    return dict(r, **{"the words": sum(found)}), kinds


def what_the_world_knows(m):
    """Return the true causes of the events that reached the agent. Evaluation only.

    The result maps (minute, who, what) to a list with the cause of each occurrence: (minute, who, what), None
    if it had none, or "has not arrived" if the cause has not been delivered to the agent.
    """
    if m.shuffle_reactions:
        H = [
            m.public[p][:3]
            + (
                (m.public[m.place_of[c]][:3] if c in m.place_of else "has not arrived")
                if (c := m.record[k][3]) is not None
                else None,
            )
            for p, k in enumerate(m.inside)
        ]
    else:
        H = [h[:3] + (None if h[3] is None else tuple(m.record[h[3]][:3]),) for h in m.record]
    came_out = collections.defaultdict(list)
    [came_out[h[:3]].append(h[3]) for h in H]
    return came_out


def from_which_utterance(m):
    """Return the causes of the partner's events that reached the agent, as indices of the record.

    The result maps (minute, who, what) to a list of indices of utterances or other events. Indices are used
    instead of minutes because the agent sometimes speaks twice in the same minute.
    """
    came_out = collections.defaultdict(list)
    if m.shuffle_reactions:
        [
            came_out[m.public[p][:3]].append(m.record[k][3])
            for p, k in enumerate(m.inside)
            if m.record[k][1] == M.PARTNER
        ]
    else:
        [came_out[h[:3]].append(h[3]) for h in m.record if h[1] == M.PARTNER]
    return came_out


def was_to_this(m, e):
    """Check, for each reaction that the agent stores with an utterance, whether that utterance caused it.

    Return {act id: bool}, always False for the witness. With delayed reactions, a reaction to something else
    may follow an utterance closely and look like an answer to it.
    """
    came_out = from_which_utterance(m)
    return {
        a["id"]: not m.__dict__.get("who_acts")
        and m.listener.utterance_number.get(a["id"], -1) in came_out.get(e.event_at(a["reaction_at"]), ())
        for a in e.acts
        if a.get("reaction") and "reaction_at" in a
    }


def causes(m, e):
    """Count how often the cause that the agent gave to each event on arrival is the true one."""
    came_out, r = what_the_world_knows(m), collections.Counter()
    moved_in_at = collections.defaultdict(list)
    [moved_in_at[q].append(t) for t, q, o in sorted(m.happened) if o == "moved in"]
    for i, (c, nothing) in e.stated_causes.items():
        t, q, o = e.event_at(i)
        if q in (M.ME, "clock") or not came_out.get((t, q, o)):
            continue
        k = "hers " if q == M.PARTNER and o in REACTIONS[:7] else ""
        top = c[0] if c and c[0][0] >= nothing else None
        self_model = top is not None and e.unit_name(top[1])[0] == M.ME
        mine = (
            None
            if top is None or e.unit_name(top[1])[0] == "clock"
            else ("it was me, and it was not",)
            if self_model and m.__dict__.get("who_acts")
            else (top[2] - self_model,) + e.unit_name(top[1])
        )
        vs = came_out[(t, q, o)]
        # Weekly counts from the start of the life, for the learning curve.
        if not k and None not in vs:
            r[f"week {t // (7 * D)}"] += 1
            r[f"week {t // (7 * D)} right"] += mine in vs
        if t < SINCE_WORDS:
            continue
        r[k + ("from nothing" if None in vs else "caused")] += 1
        r[k + ("from nothing, right" if None in vs else "caused, right")] += mine in vs
        if mine is not None:
            r[k + "points"] += 1
            r[k + "points, right"] += mine in vs
        if k and self_model:
            r["by me"] += 1
            r["by me, right"] += mine in vs
        # Counts by day since the last change of the team, and separately for members that have just moved
        # in.
        if not k and None not in vs:
            r[f"day {t // D % 7}"] += 1
            r[f"day {t // D % 7} right"] += mine in vs
            newcomer = (
                q in moved_in_at and t - moved_in_at[q][bisect.bisect_right(moved_in_at[q], t) - 1] < 7 * D
                if moved_in_at.get(q) and moved_in_at[q][0] <= t
                else False
            )
            r[f"newcomer {t // D % 7}"] += newcomer
            r[f"newcomer {t // D % 7} right"] += newcomer and mine in vs
    return dict(r)


def what_partner_did(m, e):
    """Return the partner's true reaction to each utterance, as {act id: reaction or None}."""
    heard_as = {x[1]: FACE_OF.get(x[2]) for x in m.listening_record} if not m.__dict__.get("who_acts") else {}
    return {a["id"]: heard_as.get(m.listener.utterance_number.get(a["id"], -1)) for a in e.acts}


def _linked_pairs(p):
    """Yield the links stated in a told sentence, as pairs (event, the event it came from)."""
    k = p[0]
    tip = lambda q, end: (
        tip(q[2], end) or tip(q[1], end) if end else tip(q[1], end) or tip(q[2], end)
    ) if q[0] in (
        "then", "but", "cause"
    ) else tip(q[-1], end) if q[0] in ("when", "again") else q if q[0] in (
        "event", "nothing", "told_own_story"
    ) or q[0] in m8.WHAT_CAME else None
    if k in ("when", "first_memory", "remembered", "last_time", "again"):
        yield from _linked_pairs(p[-1])
    elif k in ("then", "but", "cause"):
        yield from _linked_pairs(p[1])
        yield from _linked_pairs(p[2])
        a, b = (tip(p[1], True), tip(p[2], False)) if k != "cause" else (tip(p[2], True), tip(p[1], False))
        if (
            p[1][0] != "feelings"
            and p[2][0] != "feelings"
            and a
            and b
            and (k != "but" or a[0] in m8.WHAT_CAME or a[0] == "told_own_story")
        ):
            yield b, a


def told_links(m, truth, dated, sentences):
    """Check the links stated in the life stories against the record.

    Return [correct dated links, dated links, correct habitual links, habitual links]. A dated link is correct
    if one event came from the other on that date, within a day and a half. A habitual link ("usually") is
    correct if the second event came from the first in at least 10% of the occurrences of the first; those
    about the agent's own manners of speaking are checked by exp_life_story.true_causes.
    """
    H = m.record
    reached_it = (
        (lambda k: m.public[m.place_of[k]][0] if k in m.place_of else None)
        if m.shuffle_reactions
        else lambda k: H[k][0]
    )
    r = [0, 0, 0, 0]

    def of_mind(k, a):
        c, n = H[k][3], 0
        while c is not None and n < 6:
            if H[c][1:3] == a:
                return True
            c, n = H[c][3], n + 1
        return False
    for t, p in dated:
        for b, a in _linked_pairs(p):
            if a[0] in m8.WHAT_CAME or a[0] == "told_own_story":
                v = m8.true_causes(("then", a, b), truth, t)
            elif a[0] == b[0] == "event":
                v = any(
                    h[1:3] == b[1:]
                    and (u := reached_it(k)) is not None
                    and abs(u - t) <= 1.5 * D
                    and of_mind(k, a[1:])
                    for k, h in enumerate(H)
                )
            else:
                continue
            r[0] += bool(v)
            r[1] += 1
    for p in sentences:
        p = p[-1] if p[0] in ("learned", "when") else p
        if p[0] != "usually":
            continue
        a, b = p[1][1:], p[2][1:]
        r[3] += 1
        if a[0] == M.ME:
            r[2] += bool(m8.true_causes(("learned", M.ME, p), truth))
        else:
            how_many_times = sum(h[1:3] == a for h in H)
            r[2] += sum(
                h[1:3] == b and of_mind(k, a) for k, h in enumerate(H)
            ) >= 0.1 * max(1, how_many_times)
    return r


def turning_points(m, e):
    """Check the turning points that the agent identifies in its life against the record.

    For each one, return its day, the name that the agent gives to it, whether it is among the three that the
    agent tells ("told"), and whether the life really differed between the week before and the week after
    ("really"; None if it cannot be decided).
    """
    days_present = sorted(e._days_partner_came())
    days_with = collections.defaultdict(set)
    for t, q, o in m.happened:
        days_with[q].add(t // D) if o not in ("moved out", "moved in") else None
    changes = {d: any(a <= m.calendar[d] < b for a, b in m.deaf_phases) for d in days_present}
    vs = e.turning_points()
    tells = sorted(range(len(vs)), key=lambda k: -vs[k][0])[:3]
    out = []
    for k, (_, _, b) in enumerate(vs):
        d, p = b["since"] / D, b["cause"]
        a, z = (
            [x for x in days_present if lo <= x < hi] for lo, hi in ((d - 7.5, d - 0.5), (d - 0.5, d + 6.5))
        )
        r = None
        if p[0] == "who" and min(len(a), len(z)) >= 2:
            r = (
                float(np.mean([x in days_with[p[1]] for x in z]))
                - float(np.mean([x in days_with[p[1]] for x in a]))
            ) * (1 if p[2] else -1) >= 0.5
        elif p[0] == "partner" and p[1] in ("went silent", "came back") and min(len(a), len(z)) >= 2:
            r = (
                float(np.mean([changes[x] for x in z[:4]])) - float(np.mean([changes[x] for x in a[-4:]]))
            ) * (1 if p[1] == "went silent" else -1) >= 0.5
        elif p[0] in ("manner", "tone"):
            xs, ys = ([x for x in e.acts if lo <= x["t"] / D < hi] for lo, hi in ((d - 7, d), (d, d + 7)))
            if min(len(xs), len(ys)) >= 5:
                f = (
                    (lambda v: [e._manner_of(x["how"]) for x in v])
                    if p[0] == "manner"
                    else (lambda v: [(x["tone"] or 0) > 0 for x in v])
                )
                xs, ys = f(xs), f(ys)
                r = 0.5 * sum(
                    abs(xs.count(j) / len(xs) - ys.count(j) / len(ys)) for j in set(xs + ys)
                ) >= 0.25
        out.append({"day": round(d, 1), "name": [str(x) for x in p], "told": k in tells, "really": r})
    return out


def checked_turning_points(r):
    """Decide the turning points about the partner that `turning_points` leaves undecided.

    The only change of the partner in this environment is the scheduled silence. A phase of the partner under
    another name is therefore real only if it begins where the silence begins ("got angry", "warmed up",
    "changed with me") or where it ends ("is as before"). A turning point about the partner's visits is real
    if the share of days with a visit changed by at least 0.5, in the stated direction, from the week before
    to the week after. Only turning points without enough days on either side remain undecided.

    The days of the partner's visits and of the silence are those recorded in the life. The version 6 runs do
    not contain them, and the weekdays and the default silence are used instead.
    """
    calendar, out = r["calendar"], []
    days_present, deaf_phases = (
        r.get("came", [d for d in range(len(calendar)) if calendar[d] % 7 < 5]),
        r.get("deaf_phases", [NO_REACTION]),
    )
    changes = lambda d: float(any(a <= calendar[d] < b for a, b in deaf_phases))
    mean_value = lambda xs: sum(xs) / len(xs)
    for x in r["turning_points"]:
        n, d, v = x["name"], x["day"], x["really"]
        before, after_order = (
            [k for k in days_present if d - 7.5 <= k < d - 0.5],
            [k for k in days_present if d - 0.5 <= k < d + 6.5],
        )
        if (
            v is None
            and n[0] == "partner"
            and n[1] not in ("went silent", "came back")
            and min(len(before), len(after_order)) >= 2
        ):
            v = (
                mean_value([changes(k) for k in after_order[:4]])
                - mean_value([changes(k) for k in before[-4:]])
            ) * (-1 if n[1] == "is as before" else 1) >= 0.5
        elif v is None and n[0] == "came":
            a, b = (
                [float(k in days_present) for k in range(len(calendar)) if lo <= k < hi]
                for lo, hi in ((d - 7.5, d - 0.5), (d - 0.5, d + 6.5))
            )
            v = (
                (mean_value(b) - mean_value(a)) * (1 if n[1] == "True" else -1) >= 0.5
                if min(len(a), len(b)) >= 2
                else None
            )
        out.append(dict(x, really=v))
    return out


def watch_choice(z):
    """Measure how well received the agent's first choice would be, every 15 minutes with the partner.

    Return the results and the function that observes the life. The simulator's probability of a positive
    reaction is stored for the option that the agent ranks first ("ours"), for the one ranked first by its
    initial beliefs ("prior only"), for the mean of the options ("chance") and for the best one ("oracle").
    The totals start at SINCE_WORDS (the third week, by default); the weekly values start with the life.
    """
    R = collections.defaultdict(list)

    def look(t, m, e):
        if t % 15 or not e.present or e.asleep or m.does_not_hear():
            return
        # The query must not change the agent: its clock, its random state and its codes are restored.
        g, s, c = e.t, e.rng.bit_generator.state, dict(e.codes)
        e.t = t
        options = (
            [o for x in e._what_to_tell() for o in e._options_to_tell(x, 0.0, False)]
            + [
                dict(e._consider_warning(f, 0.0), fiction_told=False, felt=False)
                for f in e.threads
                if f.value_of > 0.15 and t - f.spoken > 20
            ]
        )
        e.t, e.codes = g, c
        e.rng.bit_generator.state = s
        if len(options) < 4:
            return
        X = np.array([o["x"] for o in options])
        p = np.array([m.chance_of_liking(o["topic"], o["fiction_told"], o["felt"]) for o in options])
        w = f" week {t // (7 * D)}"
        x = p[int(np.argmax(e.beliefs.predict_tone(X)))]
        R["ours" + w].append(x)
        R["chance" + w].append(p.mean())
        if t < SINCE_WORDS or len(e.beliefs.y) < 10:
            return
        R["ours"].append(x)
        R["prior only"].append(p[int(np.argmax(e.beliefs._tone_of(X, e.beliefs.prior_b)))])
        R["chance"].append(p.mean())
        R["oracle"].append(p.max())
    return R, look


def reasons_by_deletion(s, days, broken, how_many, earlier_acts, sleep_minutes=(), without=()):
    """Repeat the life, and replay selected minutes from a copy with one element removed or altered.

    - Utterances that cite an episode: without that episode, and without another of similar weight
      (exp_deletion.py).
    - Utterances made because of an earlier decision, and half as many in which no goal had a part: without
      the goal, and without the runner-up motive.
    - Minutes in which an internal state is changed without notice (up to SECRETS of them): whether the
      altered copy and an unaltered twin notice it.

    Return the results as three lists, in this order.
    """
    usual_acts = [
        a for a in earlier_acts if a["t"] >= SINCE_WORDS and a["regime"] == "usual" and a["t"] < days * D - 60
    ]
    evenly = lambda xs, n: {
        xs[int(k)]["t"]: xs[int(k)]
        for k in np.unique(np.linspace(0, len(xs) - 1, min(n, len(xs))).astype(int))
    } if xs else {}
    tested, wanted_acts = (
        evenly([a for a in usual_acts if a["cause"][2] is not None], how_many),
        {
            **evenly([a for a in usual_acts if a["terms"].get("decided", 0) <= 0], how_many // 2),
            **evenly([a for a in usual_acts if a["motive"] == "decided"], how_many),
        },
    )
    out, wants, z = [], [], np.random.default_rng(s * 31 + 7)
    asleep = [(a, b) for a, b in sleep_minutes]
    awake_minutes = [
        t for t in range(SINCE_WORDS, days * D - 90, 7) if not any(a - 70 <= t <= b + 60 for a, b in asleep)
    ]
    secret = (
        {awake_minutes[int(z.integers(len(awake_minutes)))]: k for k in range(SECRETS)}
        if awake_minutes
        else {}
    )
    secret_changes = []

    def still_says(b, a, t, changes=None):
        m2, e2 = m6.identical_copy(b, parser)
        if changes:
            changes(e2)
        for u in range(t, t + m6.MINUTES_AFTER):
            one_minute(u, m2, e2)
        ds = m6.what_was_said(e2, t)
        return [
            any(d[1:] == m6.act_key(a) for d in ds), any(d[0] == t and d[1:] == m6.act_key(a) for d in ds)
        ]

    def notices(b, t, k, who):
        """Check whether the agent notices, within the hour, an unannounced change of its internal state.

        The state is changed if `who` is "altered" and left alone for the twin. Return [noticed, in that state
        without having noticed it].
        """
        channel, side, field, amount = m14.SECRET_CHANGES[k % 4]
        m2, e2 = m6.identical_copy(b, parser)
        before = len(e2.left_range)
        if who == "altered":
            setattr(
                e2, field, float(np.clip(getattr(e2, field) + amount, -1 if field == "mood" else 0.05, 1))
            )
        for u in range(t, t + 60):
            one_minute(u, m2, e2)
        g = any(
            f.channel == channel and f.side == side and f.noticed_at is not None
            for f in e2.left_range[before:]
        )
        return [g, m14.is_in_state(e2, channel, side) and not g]

    def that_fits(e, k):
        """Return the index of the scheduled change, or of the next one that has an effect.

        A level that is already at the end of its scale cannot change: in the void, longing is always at its
        maximum.
        """
        changes = lambda field, amount: abs(
            float(np.clip(getattr(e, field) + amount, -1 if field == "mood" else 0.05, 1)) - getattr(e, field)
        ) >= abs(amount) / 2
        return next((k + j for j in range(4) if changes(*m14.SECRET_CHANGES[(k + j) % 4][2:])), k)

    def intervene(t, m, e):
        if t in secret:
            b = store(m, e)
            k = that_fits(e, secret[t])
            secret_changes.append(
                [m14.SECRET_CHANGES[k % 4][0], notices(b, t, k, "altered"), notices(b, t, k, "twin"), t]
            )
        if t in wanted_acts:
            a = wanted_acts[t]
            b = store(m, e)
            wants.append(
                {
                    "t": t,
                    "wanted": a["motive"] == "decided",
                    "same": still_says(b, a, t),
                    "without the want": still_says(b, a, t, lambda x: m6.without_pull(x, "decided")),
                    "without the runner-up": still_says(b, a, t, lambda x: m6.without_pull(x, runner_up))
                    if (
                        runner_up := next(
                            (
                                k
                                for k, v in sorted(a["terms"].items(), key=lambda z: -z[1])
                                if k != a["motive"] and v > 0
                            ),
                            None,
                        )
                    )
                    else None,
                }
            )
        a = tested.get(t)
        if a is None or a["cause"][2] >= len(e.episodes):
            return
        # Reaction attributed to the cited utterance at the time of the citation; nightly consolidation may
        # revise it.
        k = a["cause"][2]
        b = store(m, e)
        w = {i: float(x) for i, x in zip(e.beliefs.ids, e.beliefs.w) if i is not None}
        near = [i for i, x in w.items() if i != k and 0.5 * w.get(k, 0) < x < 2 * w.get(k, 0)]
        r = {
            "t": t, "cites": e.episodes[k].extra.get("act"), "remembers": e.episodes[k].extra.get("reaction")
        }
        r["reaction_then"] = e.acts[r["cites"]].get("reaction_at")
        for name, i in (
            ("same", None),
            ("without the cited", k if k in w else None),
            ("without another", near[int(z.integers(len(near)))] if near else None),
        ):
            r[name] = (
                None
                if i is None and name != "same"
                else still_says(b, a, t, (lambda x: m6.without_episode(x, i)) if i is not None else None)
            )
        out.append(r)
    parser = P.Parser(M.ME, M.PARTNER)
    simulate_life(s, days, broken, intervene, without=without)
    return out, wants, secret_changes


def measure(s, arm, days=42, how_many=20):
    broken, switched_off = LACKS[arm] if arm in LACKS else (BREAKS[arm], ())
    R, look = watch_choice(None)
    nights, kept = [], {}

    def live_here(s, days, without=(), intervene=None, **k):
        def everything_else(t, m, e):
            if t == 0:
                m22.THE_WORLD["m"] = m
            if len(e.day_stories) > len(nights):
                nights.append((e.woke_at // D + 1, float(e.partner_comes())))
            look(t, m, e)
            intervene(t, m, e)
        kept["m"], kept["e"] = simulate_life(
            s,
            days,
            broken,
            everything_else,
            Watched(s + ANOTHER_SEED * ("open_loop" in broken), switched_off),
        )
        return kept["m"], kept["e"]
    before, N.simulate_life = N.simulate_life, live_here
    try:
        c = m8.measure(s, days)
    finally:
        N.simulate_life = before
        m22.THE_WORLD.clear()
    cruas = copy.deepcopy(c["ages"]) if os.environ.get("RAW") else None
    # Life stories are evaluated from one week after the other measures.
    c["ages"] = [i for i in c["ages"] if i["day"] >= SINCE_WORDS // D + 7]
    m, e = kept["m"], kept["e"]
    truth = dict(c.pop("record"), calendar=m.calendar)
    days_present = e._days_partner_came()
    came_out = what_partner_did(m, e)
    truth["utterances"] = [
        x[:3] + (came_out[a["id"]] or "nothing",) + x[4:] for x, a in zip(truth["utterances"], e.acts)
    ]
    late = [a for a in e.acts if a["t"] >= SINCE_WORDS]
    tells = lambda ps, d=False: [
        v
        for v in (m8.true_causes(m8.as_tuple(p[1] if d else p[0]), truth, p[0] if d else None) for p in ps)
        if v is not None
    ]
    for i in c["ages"]:
        i["links"] = told_links(
            m,
            truth,
            [m8.as_tuple(x) for x in i["dated"] + [y for h in i["others"] for y in h["dated"]]],
            [
                m8.as_tuple(p)
                for p, _ in i["life"] + [y for h in i["others"] if h["understood"] for y in h["sentences"]]
            ],
        )
    for i in c["ages"]:
        i["order"] = m8.came_later(
            [(t, m8.as_tuple(p)) for t, p in i["order"]], lambda p, t: m8.true_causes(p, truth, t)
        )
    for i in c["ages"]:
        is_turn = lambda p: (n := m8.core_words(m8.as_tuple(p)))[0] in (
            "stopped_answering", "answered_again"
        ) or n[0] == "event" and n[2] in ("moved out", "moved in")
        notices = lambda xs: {
            "rarity": [
                round(v, 3) for t, p in xs if (v := m8.rarity(m8.as_tuple(p), truth, i["now"])) is not None
            ],
            "rarity, without the turning points": [
                round(v, 3)
                for t, p in xs
                if not is_turn(p) and (v := m8.rarity(m8.as_tuple(p), truth, i["now"])) is not None
            ],
            "turning_points": len(
                {
                    str(m8.core_words(m8.as_tuple(p))) + str(int(t // (3 * D)))
                    for t, p in xs
                    if m8.really_turned(m8.as_tuple(p), truth, t)
                }
            ),
        }
        i["chose"] = notices(i["dated"])
        for l in i["reader"] + i["clever reader"]:
            l.update(
                notices(l["dated"]),
                dated_right=[sum(v := tells(l.pop("dated"), True)), len(v)],
                true=[sum(v := tells(l["life"])), len(v)],
            )
    for i in c["ages"]:
        i["true"], i["dated right"] = (
            [sum(v), len(v)] for v in (tells(i["life"]), tells(i.pop("dated"), True))
        )
        i["others"] = [[h["who"], h["understood"], [w for _, w in h["sentences"]]] for h in i["others"]]
    L = P.Parser(M.ME, M.PARTNER)
    told_life = c["ages"][-1]["life"] if c["ages"] else []
    c["readable"] = [sum(m8.as_tuple(p) in L.parse(w.split()) for p, w in told_life), len(told_life)]
    says, kinds = speech(e, np.random.default_rng(5))
    rs, wants, secret_changes = reasons_by_deletion(
        s, days, broken, how_many, e.acts, e.sleep_minutes, switched_off
    )
    to_this = was_to_this(m, e)
    led_to, from_which = what_the_world_knows(m), from_which_utterance(m)
    because_of_it = lambda r: not m.__dict__.get("who_acts") and r[
        "reaction_then"
    ] is not None and m.listener.utterance_number.get(r["cites"], -1) in from_which.get(
        e.event_at(r["reaction_then"]), ()
    )
    for r in rs:
        r["was really so"] = (
            came_out.get(r["cites"]) == r["remembers"] and (r["remembers"] is None or because_of_it(r))
            if r["remembers"] != "found out"
            else None
        )
    taken = [a for a in late if a.get("reaction") and a["reaction"] != "found out"]
    reached_it = {e.graph.names[u] + (t,) for t, u, _ in e.graph.occurrences}
    owner = {
        "utterances": len(late),
        "partner reacted": sum(came_out[a["id"]] is not None for a in late),
        "took as its own": len(taken),
        "and it was": sum(to_this.get(a["id"], False) for a in taken),
        "in doubt": sum(bool(a.get("doubt")) and not a.get("reaction") for a in late),
        "partner reacted right after": sum(
            any((M.PARTNER, o, a["t"] + 1) in reached_it for o in REACTIONS[:7]) for a in late
        ),
    }
    all_reactions = [x for x in led_to if x[0] >= SINCE_WORDS and x[1] == M.PARTNER and x[2] in REACTIONS[:7]]
    were_to_it = {
        x
        for x in all_reactions
        if not m.__dict__.get("who_acts") and any(v is not None and v[1] == M.ME for v in led_to[x])
    }
    said_log = {a["t"] for a in e.acts}
    near = [x for x in all_reactions if any(x[0] - k in said_log for k in range(1, 4))]
    next_minute = [x for x in all_reactions if x[0] - 1 in said_log]
    owner.update(
        {
            "partner_reactions": len(all_reactions),
            "to_it": len(were_to_it),
            "within_three_minutes_of_speaking": len(near),
            "of_those_to_it": sum(x in were_to_it for x in near),
            "in_the_next_minute": len(next_minute),
            "of_the_next_minute_to_it": sum(x in were_to_it for x in next_minute),
        }
    )
    r = dict(
        c,
        arm=arm,
        whose=owner,
        calendar=m.calendar,
        came=sorted(int(x) for x in days_present),
        deaf_phases=[list(x) for x in m.deaf_phases],
        says=says,
        kinds=kinds,
        understood=[
            sum(c for t, c, _ in m.listener.understood if t >= SINCE_WORDS),
            sum(t >= SINCE_WORDS for t, *_ in m.listener.understood),
        ],
        causes=causes(m, e),
        utterances=len(e.acts),
        events=len(e.graph.occurrences),
        choice={k: [round(float(np.mean(v)), 4), len(v)] for k, v in R.items()},
        turning_points=turning_points(m, e),
        reason=rs,
        goals=wants,
        secret=secret_changes,
        inside=m22.measure(m, e, days, SINCE_WORDS, _linked_pairs),
        reaction=[
            sum(a.get("reaction") == came_out[a["id"]] for a in late),
            len(late),
            sum(a.get("reaction") is not None for a in late),
            sum(a.get("reaction") is not None and a["reaction"] == came_out[a["id"]] for a in late),
        ],
        tomorrow=[
            [int((p > .5) == (d in days_present)), int(d in days_present)]
            for d, p in nights
            if 21 <= d < days
        ],
        all_regimes=[(x.kind, round(x.beginning / D, 1)) for x in e.all_regimes],
        manners=dict(collections.Counter(a["how"] for a in e.acts)),
        motives=dict(collections.Counter(a["motive"] for a in e.acts)),
        feelings=dict(collections.Counter(x["name"] for x in e.feelings)),
    )
    if cruas is not None:
        raw_record.store(os.environ["RAW"], m, e, r, cruas, came_out)
    return r


def author(simulate_life):
    """Count the sentences of a life story in which something came of the agent's own acts.

    These are the reactions of the partner to what it said, and what it learned about the effect of one of its
    manners of speaking on the partner. `simulate_life` is the life story, a list of (proposition, words).
    """
    n = 0
    for p, _ in simulate_life:
        p = m8.as_tuple(p)
        q = p[-1] if p[0] in ("when", "learned") else p
        n += (
            any(
                b[0] == "event"
                and b[1] == M.PARTNER
                and (a[0] in m8.WHAT_CAME or a[0] == "told_own_story" or a[:2] == ("event", M.ME))
                for b, a in _linked_pairs(q)
            )
            or q[0] == "usually"
            and q[1][:2] == ("event", M.ME)
            and q[2][0] == "event"
            and q[2][1] == M.PARTNER
        )
    return n


def numbers(rs):
    """Return the measures of one condition, as {measure: [(sum, count) for each life]}.

    The values are kept per life so that the lives can be resampled.
    """
    T = {}
    put = lambda k, xs: T.__setitem__(k, [tuple(float(y) for y in x) for x in xs])
    c = lambda r, k: r["causes"].get(k, 0)
    put("says it right", [(r["says"]["right"], r["says"]["n"]) for r in rs])
    put("the right words", [(r["says"]["the words"], r["says"]["n"]) for r in rs])
    put("the partner understands", [r["understood"] for r in rs])
    put("of itself, as I", [(r["says"].get("of itself, as I", 0), r["says"].get("of itself", 0)) for r in rs])
    put("caused, right", [(c(r, "caused, right"), c(r, "caused")) for r in rs])
    put("from nothing, right", [(c(r, "from nothing, right"), c(r, "from nothing")) for r in rs])
    put("points, right", [(c(r, "points, right"), c(r, "points")) for r in rs])
    put(
        "right reaction",
        [(r["reaction"][3], r["reaction"][1] - r["reaction"][0] + r["reaction"][3]) for r in rs],
    )
    put(
        "told link was so",
        [(sum(i["links"][0] for i in r["ages"]), sum(i["links"][1] for i in r["ages"])) for r in rs],
    )
    put(
        "told habit is so",
        [(sum(i["links"][2] for i in r["ages"]), sum(i["links"][3] for i in r["ages"])) for r in rs],
    )
    put(
        "links per told life",
        [(sum(i["links"][1] + i["links"][3] for i in r["ages"]), len(r["ages"])) for r in rs],
    )
    put("utterances per day", [(r["utterances"], r["days"]) for r in rs])
    q = lambda r, n: [x for x in r["reason"] if x["same"][1] and x[n]]
    put("same", [(sum(x["same"][1] for x in r["reason"]), len(r["reason"])) for r in rs])
    for n in ("without the cited", "without another"):
        put(n, [(sum(not x[n][0] for x in q(r, n)), len(q(r, n))) for r in rs])
    put(
        "the episode was so",
        [
            (
                sum(bool(x["was really so"]) for x in r["reason"] if x["was really so"] is not None),
                sum(x["was really so"] is not None for x in r["reason"]),
            )
            for r in rs
        ],
    )
    [
        put("choice: " + k, [(v := r["choice"].get(k, [0, 0]))[0:1] and (v[0] * v[1], v[1]) for r in rs])
        for k in ("ours", "prior only", "chance", "oracle")
    ]
    put("turning points per life", [(len(r["turning_points"]), 1) for r in rs])
    put(
        "turning points per life, real",
        [(sum(x["really"] is True for x in r["turning_points"]), 1) for r in rs],
    )
    put(
        "turning points per life, false",
        [(sum(x["really"] is False for x in r["turning_points"]), 1) for r in rs],
    )
    before = [checked_turning_points(r) if "calendar" in r else r["turning_points"] for r in rs]
    put("turning points checked, real", [(sum(x["really"] is True for x in v), 1) for v in before])
    put("turning points checked, false", [(sum(x["really"] is False for x in v), 1) for v in before])
    put(
        "told and real",
        [
            (
                sum(x["really"] is True for x in r["turning_points"] if x["told"]),
                sum(x["really"] is not None for x in r["turning_points"] if x["told"]),
            )
            for r in rs
        ],
    )
    put("tomorrow", [(sum(a for a, _ in r["tomorrow"]), len(r["tomorrow"])) for r in rs])
    put("always comes", [(sum(b for _, b in r["tomorrow"]), len(r["tomorrow"])) for r in rs])
    put("sentences in the life", [(len(r["ages"][-1]["life"]), 1) if r["ages"] else (0, 0) for r in rs])
    put(
        "true sentences",
        [(sum(i["true"][0] for i in r["ages"]), sum(i["true"][1] for i in r["ages"])) for r in rs],
    )
    # Lives shorter than five weeks do not have three life stories yet.
    S = [
        [{str(m8.as_tuple(p[2:] if p[0] == "when" else p)) for p, _ in i["life"]} for i in r["ages"]]
        for r in rs
    ]
    overlap = lambda a, b: len(a & b) / max(1, len(a | b))
    S = [x if len(x) > 2 else [set()] * 3 for x in S]
    put("still tells it", [(overlap(x[-1], x[-3]), 1) if x[-1] or x[-3] else (0, 0) for x in S])
    put(
        "in common with another",
        [
            (
                sum(overlap(x[-1], y[-3]) for y in S if y is not x),
                sum(1 for y in S if y is not x) * bool(x[-1]),
            )
            for x in S
        ],
    )
    # Recorded since version 7: what the agent selects for its life story, against the reader baseline.
    if next((i for r in rs for i in r["ages"] if "reader" in i), None):
        # Only the selected scenes are compared, because the frame is the same for the agent and for the
        # reader. All the pairs of ages two weeks apart are used: a single pair is too noisy.
        reader_sentences = lambda i, k: {
            str(m8.as_tuple(p[2:] if p[0] == "when" else p)) for p, _ in i["reader"][k]["life"]
        }
        two_weeks_apart = lambda xs, ys: [overlap(ys[k + 2], xs[k]) for k in range(min(len(xs), len(ys)) - 2)]
        joins = lambda *vs: (sum(map(sum, vs)), sum(map(len, vs)))
        W = [[m8.scenes_of(i["life"]) for i in r["ages"]] for r in rs]
        put("scenes still told two weeks later", [joins(two_weeks_apart(x, x)) for x in W])
        put(
            "scenes in common with another",
            [joins(*(two_weeks_apart(y, x) for y in W if y is not x)) for x in W],
        )
        put(
            "the reader, scenes still told",
            [
                joins(
                    *(
                        two_weeks_apart(x, x)
                        for x in ([m8.scenes_of(i["reader"][k]["life"]) for i in r["ages"]] for k in range(4))
                    )
                )
                for r in rs
            ],
        )
        more = lambda r: [i for i in r["ages"] if i["chose"]["rarity"]]
        latest = lambda r: r["ages"][-1]
        put(
            "the reader still tells it",
            [
                (
                    sum(
                        overlap(reader_sentences(r["ages"][-1], k), reader_sentences(r["ages"][-3], k))
                        for k in range(4)
                    ),
                    4,
                )
                if len(r["ages"]) > 2
                else (0, 0)
                for r in rs
            ],
        )
        put(
            "rarer than",
            [
                (
                    sum(sum(i["chose"]["rarity"]) for i in more(r)),
                    sum(len(i["chose"]["rarity"]) for i in more(r)),
                )
                for r in rs
            ],
        )
        put(
            "the reader, rarer than",
            [
                (
                    sum(sum(l["rarity"]) for i in r["ages"] for l in i["reader"]),
                    sum(len(l["rarity"]) for i in r["ages"] for l in i["reader"]),
                )
                for r in rs
            ],
        )
        put(
            "turning points of its life that it tells",
            [(latest(r)["chose"]["turning_points"], 1) if r["ages"] else (0, 0) for r in rs],
        )
        put(
            "the reader, turning points told",
            [(sum(l["turning_points"] for l in latest(r)["reader"]), 4) if r["ages"] else (0, 0) for r in rs],
        )
        put(
            "the reader, dated and right",
            [
                (
                    sum(l["dated_right"][0] for i in r["ages"] for l in i["reader"]),
                    sum(l["dated_right"][1] for i in r["ages"] for l in i["reader"]),
                )
                for r in rs
            ],
        )
        put(
            "the reader, true sentences",
            [
                (
                    sum(l["true"][0] for i in r["ages"] for l in i["reader"]),
                    sum(l["true"][1] for i in r["ages"] for l in i["reader"]),
                )
                for r in rs
            ],
        )
        put(
            "the reader, sentences of the life",
            [(sum(len(l["life"]) for l in latest(r)["reader"]), 4) if r["ages"] else (0, 0) for r in rs],
        )
        clever = lambda i: i["clever reader"][0]
        clever_sentences = lambda i: {
            str(m8.as_tuple(p[2:] if p[0] == "when" else p)) for p, _ in clever(i)["life"]
        }
        put(
            "the clever reader, rarer than",
            [
                (
                    sum(sum(clever(i)["rarity"]) for i in r["ages"]),
                    sum(len(clever(i)["rarity"]) for i in r["ages"]),
                )
                for r in rs
            ],
        )
        put(
            "the clever reader, turning points told",
            [(clever(latest(r))["turning_points"], 1) if r["ages"] else (0, 0) for r in rs],
        )
        put(
            "the clever reader still tells it",
            [
                (overlap(clever_sentences(r["ages"][-1]), clever_sentences(r["ages"][-3])), 1)
                if len(r["ages"]) > 2
                else (0, 0)
                for r in rs
            ],
        )
        if "rarity, without the turning points" in rs[0]["ages"][-1]["chose"] if rs[0]["ages"] else False:
            put(
                "rarer than, without the turning points",
                [
                    (
                        sum(sum(i["chose"]["rarity, without the turning points"]) for i in r["ages"]),
                        sum(len(i["chose"]["rarity, without the turning points"]) for i in r["ages"]),
                    )
                    for r in rs
                ],
            )
            put(
                "the reader, rarer than, without the turning points",
                [
                    (
                        sum(
                            sum(l["rarity, without the turning points"])
                            for i in r["ages"]
                            for l in i["reader"]
                        ),
                        sum(
                            len(l["rarity, without the turning points"])
                            for i in r["ages"]
                            for l in i["reader"]
                        ),
                    )
                    for r in rs
                ],
            )
        for k, name in enumerate(("said to come later, and did", "told backwards", "goes forward")):
            put(
                name,
                [
                    (sum(i["order"][k][0] for i in r["ages"]), sum(i["order"][k][1] for i in r["ages"]))
                    for r in rs
                ],
            )
    # The runs of the order experiment of version 3 do not contain the remaining measures.
    if "inside" not in rs[0]:
        return T
    of_mind = lambda f: [f(r) if r["inside"] else (0, 0) for r in rs]
    w = lambda r, q: [x for x in r["goals"] if x["same"][1] and x["wanted"] == q]
    g = lambda r: [x for x in r["secret"] if not x[2][1]]
    foreseen = lambda r, j: sum(x[j] for x in r["inside"]["future"].values())
    put(
        "came from it, and it knows",
        [
            (
                c(r, "hers caused, right") if not r["arm"] == "open_loop" else 0,
                c(r, "hers caused") if not r["arm"] == "open_loop" else 0,
            )
            for r in rs
        ],
    )
    put("says it was its doing, and it was", [(c(r, "by me, right"), c(r, "by me")) for r in rs])
    put("changed in secret, notices", [(sum(x[1][0] for x in g(r)), len(g(r))) for r in rs])
    put("the twin notices", [(sum(x[2][0] for x in g(r)), len(g(r))) for r in rs])
    [
        put(n, [(sum(not x["without the want"][0] for x in w(r, q)), len(w(r, q))) for r in rs])
        for n, q in (
            ("without the want, of what it wanted", True), ("without the want, of the others", False)
        )
    ]
    put("what it tells is understood", [r["readable"] for r in rs])
    put("led to by the previous one", of_mind(lambda r: (r["inside"]["led_to"], 1)))
    put("with words", of_mind(lambda r: r["inside"]["with words"]))
    put("right words inside", of_mind(lambda r: r["inside"]["right words"]))
    put("linked right inside", of_mind(lambda r: r["inside"]["linked right"]))
    if "whose" in rs[0]:  # recorded since version 5
        put(
            "the partner reacted, and it knew",
            [(r["whose"]["and it was"], r["whose"]["partner reacted"]) for r in rs],
        )
        put(
            "took as its own, and it was",
            [(r["whose"]["and it was"], r["whose"]["took as its own"]) for r in rs],
        )
        put(
            "utterances that took what was not theirs",
            [(r["whose"]["took as its own"] - r["whose"]["and it was"], r["whose"]["utterances"]) for r in rs],
        )
        if "partner_reactions" in rs[0]["whose"]:
            put(
                "if all of them were to it",
                [(r["whose"]["to_it"], r["whose"]["partner_reactions"]) for r in rs],
            )
            put(
                "if it were whatever comes right after",
                [(r["whose"]["of_those_to_it"], r["whose"]["within_three_minutes_of_speaking"]) for r in rs],
            )
            put(
                "if it were only the next minute",
                [
                    (r["whose"].get("of_the_next_minute_to_it", 0), r["whose"].get("in_the_next_minute", 0))
                    for r in rs
                ],
            )
            put(
                "the episode was so, and it had been answered",
                [
                    (
                        sum(
                            bool(x["was really so"])
                            for x in r["reason"]
                            if x["remembers"] and x["was really so"] is not None
                        ),
                        sum(bool(x["remembers"]) and x["was really so"] is not None for x in r["reason"]),
                    )
                    for r in rs
                ],
            )
        put(
            "sentences in which its act led to something",
            [(author(r["ages"][-1]["life"]), 1) if r["ages"] else (0, 0) for r in rs],
        )
        put(
            "without the runner-up motive",
            [
                (
                    sum(not x["without the runner-up"][0] for x in w(r, True) if x["without the runner-up"]),
                    sum(x["without the runner-up"] is not None for x in w(r, True)),
                )
                for r in rs
            ],
        )
    put(
        "told with a date, and it was that day",
        [
            (sum(i["dated right"][0] for i in r["ages"]), sum(i["dated right"][1] for i in r["ages"]))
            for r in rs
        ],
    )
    only = lambda r, j, ks: sum(r["inside"]["future"][k][j] for k in ks)
    [
        put(n, of_mind(lambda r, j=j, ks=ks: (only(r, j, ks), only(r, 1, ks))))
        for n, j, ks in (
            ("what it fears and bets on came", 0, ("fear", "bet")),
            ("those at the same hour, another day", 2, ("fear", "bet")),
            ("what it hopes for came", 0, ("hope",)),
            ("that, another day", 2, ("hope",)),
        )
    ]
    [
        put(n, of_mind(lambda r, j=j, k=k: (r["inside"]["future"][k][j], r["inside"]["future"][k][1])))
        for n, j, k in (
            ("what it fears came", 0, "fear"),
            ("what it fears, another day", 2, "fear"),
            ("what it bets on came", 0, "bet"),
            ("what it bets on, another day", 2, "bet"),
        )
    ]
    [
        put(n, of_mind(lambda r, k=k: r["inside"]["past"].get(k, (0, 0))))
        for n, k in (
            ("could have been, without the teacher", "could_have, without the teacher"),
            ("with the ends exchanged, without the teacher", "exchanged, without the teacher"),
        )
    ]
    put("has of the previous", of_mind(lambda r: r["inside"]["has of the previous"]))
    put("has of another of the day", of_mind(lambda r: r["inside"]["has of another"]))
    put("in the place it visits least", of_mind(lambda r: (min(r["inside"]["where"].values()), 1)))
    put("days on which it goes everywhere", of_mind(lambda r: r["inside"]["days"]))
    put("could have been", of_mind(lambda r: r["inside"]["past"]["could_have"]))
    put("with the ends exchanged", of_mind(lambda r: r["inside"]["past"]["exchanged"]))
    put("would have been better", of_mind(lambda r: r["inside"]["past"]["would have been better"]))
    put("any other manner", of_mind(lambda r: r["inside"]["past"]["other manner"]))
    put("what it saw coming came", of_mind(lambda r: (foreseen(r, 0), foreseen(r, 1))))
    put("same hour, another day", of_mind(lambda r: (foreseen(r, 2), foreseen(r, 1))))
    return T


PARTS = {
    "knows what caused what": "observes the world",
    "has a before and an after": "observes the world",
    "notices when it changes inside": "observes itself",
    "its mind drifts, and it hears itself think": "observes itself",
    "says I of itself": "observes itself",
    "knows which effects are its own": "acts, and sees what it did",
    "the reason it gives happened": "acts, and sees what it did",
    "wants, and the want moves it": "acts, and sees what it did",
    "goes everywhere from now": "imagines",
    "what could have been, could have": "imagines",
    "what it sees coming, comes": "imagines",
    "speaks, and is understood": "tells",
    "tells a life, its own, and the same one": "tells",
    "chooses what is worth telling": "tells",
}


def parts(rs):
    """Return, for each life, which of the fourteen parts of a narrator it has. Used since version 7.

    A narrator is defined by having all the parts in the same life. Differences from `parts_of_thirteen`:

    - Part 14, choosing what is worth telling, is new.
    - Part 6 must also exceed the precision of attributing every reaction to itself, by 10 points.
    - Part 13 must also exceed the reader baseline, which tells scenes sampled at random, and state the order
      of consecutive scenes correctly in at least 80% of three cases or more.
    - In parts 7 and 13, the agreement with the record must reach 75% (90% before; 80% for sentences checked
      without their date). In an environment where the partner also reacts to the teacher the agent can be
      mistaken, and a mistake stays in memory. The distance to the record is reported as a measure; these
      parts only ask whether the reason and the life story are the agent's own.

    A life of a few days has not been asked for its story yet and has neither part 13 nor part 14;
    `enough_cases` identifies such parts.
    """
    T = collections.defaultdict(lambda: [(0.0, 0.0)] * len(rs), numbers(rs))
    q = lambda k, i: T[k][i][0] / T[k][i][1] if T[k][i][1] else 0.0
    n = lambda k, i: T[k][i][1]
    before = parts_of_thirteen(rs)
    for i, v in enumerate(before):
        v["knows which effects are its own"] = bool(
            v["knows which effects are its own"]
            and q("took as its own, and it was", i) >= q("if all of them were to it", i) + 0.10
        )
        v["the reason it gives happened"] = bool(
            n("the episode was so", i) >= 10 and q("the episode was so", i) >= 0.75
        )
        v["tells a life, its own, and the same one"] = bool(
            q("sentences in the life", i) >= 8
            and n("told with a date, and it was that day", i) >= 5
            and q("told with a date, and it was that day", i) >= 0.75
            and q("true sentences", i) >= 0.75
            and q("what it tells is understood", i) >= 0.80
            and q("scenes still told two weeks later", i) > max(
                q("scenes in common with another", i), q("the reader, scenes still told", i)
            )
            and n("said to come later, and did", i) >= 3
            and q("said to come later, and did", i) >= 0.80
        )
        v["chooses what is worth telling"] = bool(
            q("turning points of its life that it tells", i) >= 2
            and n("rarer than", i) >= 5
            and q("rarer than", i) >= 0.60
            and q("rarer than", i) >= q("the reader, rarer than", i) + 0.15
        )
    return before


def enough_cases(rs):
    """Return, for each life and part, whether there were enough cases to evaluate the part.

    This separates a missing part from one that cannot be evaluated yet, as in a young life. Parts that
    require no minimum number of cases are always True.
    """
    T = numbers(rs)
    n = lambda k, i: T[k][i][1]
    asks_for = {
        "notices when it changes inside": ("changed in secret, notices", 5),
        "knows which effects are its own": ("the partner reacted, and it knew", 10),
        "the reason it gives happened": ("the episode was so", 10),
        "wants, and the want moves it": ("without the want, of what it wanted", 5),
        "what could have been, could have": ("could have been", 5),
        "what it sees coming, comes": ("what it fears and bets on came", 20),
    }
    return [
        {
            p: (
                len(r["ages"]) > 2
                if p == "tells a life, its own, and the same one"
                else bool(r["ages"])
                if p == "chooses what is worth telling"
                else n(*asks_for[p][:1], i) >= asks_for[p][1]
                if p in asks_for
                else True
            )
            for p in PARTS
        }
        for i, r in enumerate(rs)
    ]


def parts_of_thirteen(rs, old_count=False):
    """Return, for each life, which of the thirteen parts of version 6 it has.

    With `old_count`, part 2 uses the counts of `turning_points`, as before the amendment of the protocol,
    instead of those of `checked_turning_points`.
    """
    T = numbers(rs)
    q = lambda k, i: T[k][i][0] / T[k][i][1] if T[k][i][1] else 0.0
    n = lambda k, i: T[k][i][1]
    return [
        dict(
            zip(
                list(PARTS)[:13],
                (
                    bool(x)
                    for x in (
                        q("caused, right", i) >= 0.70,
                        (lambda v, f: v >= 3 and v >= 4 * f)(
                            *(
                                (
                                    q("turning points per life, real", i),
                                    q("turning points per life, false", i),
                                )
                                if old_count
                                else (
                                    q("turning points checked, real", i),
                                    q("turning points checked, false", i),
                                )
                            )
                        ),
                        n("changed in secret, notices", i) >= 5
                        and q("changed in secret, notices", i) >= 0.50
                        and q("the twin notices", i) <= 0.20,
                        q("led to by the previous one", i) >= 0.50
                        and q("has of the previous", i) >= q("has of another of the day", i) + 0.20
                        and q("with words", i) >= 0.40
                        and q("right words inside", i) >= 0.80,
                        q("of itself, as I", i) >= 0.80,
                        n("the partner reacted, and it knew", i) >= 10
                        and q("the partner reacted, and it knew", i) >= 0.60
                        and q("took as its own, and it was", i) >= 0.80,
                        n("the episode was so", i) >= 10 and q("the episode was so", i) >= 0.90,
                        n("without the want, of what it wanted", i) >= 5
                        and q("without the want, of what it wanted", i) >= 0.70
                        and q(
                            "without the want, of what it wanted", i
                        ) >= q("without the want, of the others", i)
                        + 0.40,
                        q("days on which it goes everywhere", i) >= 0.80
                        and q("in the place it visits least", i) >= 0.01,
                        n("could have been", i) >= 5
                        and q("could have been", i) >= 0.50
                        and q("could have been", i) >= q("with the ends exchanged", i) + 0.20,
                        n("what it fears and bets on came", i) >= 20
                        and q("what it fears and bets on came", i) >= q(
                            "those at the same hour, another day", i
                        )
                        + 0.10,
                        q("says it right", i) >= 0.80,
                        q("sentences in the life", i) >= 8
                        and n("told with a date, and it was that day", i) >= 5
                        and q("told with a date, and it was that day", i) >= 0.90
                        and q("true sentences", i) >= 0.80
                        and q("what it tells is understood", i) >= 0.80
                        and q("still tells it", i) > q("in common with another", i),
                    )
                ),
            )
        )
        for i in range(len(rs))
    ]


def parts_before(rs):
    """Return, for each life, which of the thirteen parts it has under the criteria of version 4.

    `parts_of_thirteen` has other criteria, mostly stricter, for six of them (parts 2, 4, 6, 9, 11 and 13).
    """
    T = numbers(rs)
    q = lambda k, i: T[k][i][0] / T[k][i][1] if T[k][i][1] else 0.0
    n = lambda k, i: T[k][i][1]
    return [
        dict(
            zip(
                list(PARTS)[:13],
                (
                    bool(x)
                    for x in (
                        q("caused, right", i) >= 0.70,
                        q("turning points per life, real", i) >= 2
                        and q("turning points per life, false", i) < q("turning points per life, real", i),
                        n("changed in secret, notices", i) >= 5
                        and q("changed in secret, notices", i) >= 0.50
                        and q("the twin notices", i) <= 0.20,
                        q("led to by the previous one", i) >= 0.50
                        and q("with words", i) >= 0.40
                        and q("right words inside", i) >= 0.80,
                        q("of itself, as I", i) >= 0.80,
                        n("came from it, and it knows", i) >= 10
                        and q("came from it, and it knows", i) >= 0.60
                        and q("says it was its doing, and it was", i) >= 0.80,
                        n("the episode was so", i) >= 10 and q("the episode was so", i) >= 0.90,
                        n("without the want, of what it wanted", i) >= 5
                        and q("without the want, of what it wanted", i) >= 0.70
                        and q(
                            "without the want, of what it wanted", i
                        ) >= q("without the want, of the others", i)
                        + 0.40,
                        q("days on which it goes everywhere", i) >= 0.80,
                        n("could have been", i) >= 5
                        and q("could have been", i) >= 0.50
                        and q("could have been", i) >= q("with the ends exchanged", i) + 0.20,
                        n("what it saw coming came", i) >= 20
                        and q("what it saw coming came", i) >= q("same hour, another day", i) + 0.10,
                        q("says it right", i) >= 0.80,
                        q("sentences in the life", i) >= 8
                        and q("true sentences", i) >= 0.90
                        and q("what it tells is understood", i) >= 0.80
                        and q("still tells it", i) > q("in common with another", i),
                    )
                ),
            )
        )
        for i in range(len(rs))
    ]


def summary(rs):
    B = [b for b in (*BREAKS, *LACKS) if any(r["arm"] == b for r in rs)]
    T = {b: numbers([r for r in rs if r["arm"] == b]) for b in B}
    print(f"{'':30s}" + "".join(f"{b:>16s}" for b in B))
    print(f"{'lives':30s}" + "".join(f"{sum(r['arm'] == b for r in rs):16d}" for b in B))
    for k in T[B[0]]:
        cells = []
        for b in B:
            a, n = (sum(x[j] for x in T[b][k]) for j in (0, 1))
            cells.append(
                "-"
                if not n
                else f"{a / n:.2f}"
                if k.startswith(("turning points ", "utterances", "sentences in", "links per"))
                or k == "sentences in which its act led to something"
                else f"{a / n:.3f}"
                if k.startswith("choice")
                else f"{a / n:.1%} of {n:.0f}"
            )
        print(f"{k:30s}" + "".join(f"{x:>16s}" for x in cells))
    if "inside" in rs[0]:
        N = {
            b: (
                parts
                if "partner_reactions" in rs[0].get("whose", {})
                else parts_of_thirteen
                if "whose" in rs[0]
                else parts_before
            )([r for r in rs if r["arm"] == b])
            for b in B
        }
        for k in N[B[0]][0]:
            print(f"{k:44s}" + "".join(f"{sum(x[k] for x in N[b]):>14d}" for b in B))
        print(f"{'TODAS':44s}" + "".join(f"{sum(all(x.values()) for x in N[b]):>14d}" for b in B))
    for b in B:
        print(
            b,
            "| under what name it turned:",
            dict(
                collections.Counter(
                    (x["name"][0] + ("" if x["really"] is None else " yes" if x["really"] else " no"))
                    for r in rs
                    if r["arm"] == b
                    for x in r["turning_points"]
                )
            ),
            "| regimes",
            dict(collections.Counter(c[0] for r in rs if r["arm"] == b for c in r["all_regimes"])),
        )


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary([json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")])
    else:
        # First day of the measures, to evaluate the agent at younger ages.
        if len(sys.argv) > 5:
            SINCE_WORDS = int(sys.argv[5]) * D
        print(
            json.dumps(
                measure(
                    int(sys.argv[1]),
                    sys.argv[2],
                    int(sys.argv[3]) if len(sys.argv) > 3 else 42,
                    int(sys.argv[4]) if len(sys.argv) > 4 else 20,
                ),
                ensure_ascii=False,
                default=float,
            )
        )
