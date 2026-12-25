"""Environment interface: events, state, the partner's reactions and the true causes of events.

`World` extends the workshop simulator (workshop.py: eight services, one simulated partner, a configuration
that changes every seven days). Each simulated minute yields:

  events  what happens in that minute, as (who, what) pairs: ("code", "broke"), ("partner", "accepted")
  state   what currently holds: open tasks, pending questions, whether the partner is present

Neither contains causal information. The true cause of every event is kept in `record`, which the agent does
not read; it serves the evaluation and the teacher, some of whose sentences state a cause (teacher.py).

Partner as listener. The partner knows what they noticed and what they were told. While present, they are
attentive in each minute with a probability that is fixed for the life (0.35, 0.6 or 0.85). Of an utterance
they receive only the content: the (who, what) pairs in order, whether it is presented as fiction and whether
it mentions a feeling. No time is given: a pair is taken to mean its most recent occurrence in the last 24
hours and, within a sequence, one that is not later than the next pair. A pair without such an occurrence
counts as not having happened. The reactions are:

  pending request for help, not noticed yet     gives thanks and answers the request in the next minute
  request already noticed, or nothing new       "already knew"; if this happens again within 45 minutes, the
                                                partner complains and stops listening for 45 minutes
  new and interesting                           likes it
  new and not interesting                       no reaction
  did not happen                                doubts it, the more likely the more of the day they observed,
                                                and trusts the agent less for a while
  presented as fiction                          may laugh, never doubts; stories with a problem and a good
                                                ending are preferred
  mentions a feeling                            is more or less interested, depending on the partner

The partner's preferences (for each service, for fiction, for unprecedented events in a story and for
feelings) are drawn once per life. Interest in a topic drops each time it is heard on the same day, and all
fiction counts as one topic. Each utterance heard also lowers the interest in the next one by a quarter; this
effect decays with a time constant of four hours.

A false report that goes unnoticed is discovered later with probability 0.4, after 3 to 20 hours, and the
partner then names the event in question. After an absence of more than 40 minutes, with probability 0.6, and
now and then while present, the partner asks about a service, asks for a story or asks how the agent is.

Of all this, the environment passes to the agent only the resulting events, the topic of a question and the
event named in a discovery.

Partner and teacher. The teacher also makes remarks to the partner, about ten on a day when the partner is in,
and the partner may like it, laugh, give thanks, already know it or complain one or two minutes later. The
agent perceives the reaction but not to whom it is addressed.

Mirror. About ten times a day the agent is in front of the mirror for a few minutes, and it can also go there.
A gesture of the agent is reflected one minute after the agent perceives it (one minute is the time step of
the simulation). Control variants: "someone_else" shows an unrelated face with random gestures of its own;
"delayed" returns each gesture three hours later; "imitator" copies each gesture with probability 0.6 and adds
gestures of its own.

Configuration change. Every seven days, early in the morning, some services move out and others move in.
"""

import collections, math
import numpy as np
import workshop as WORKSHOP

DAY = 1440
PARTNER, TEACHER, ME, MIRROR = "partner", "teacher", "me", "mirror"
# Event labels: acts of speaking, and the partner's reactions to them.
MANNER_EVENTS = ("told", "warned", "made up a story", "lied", "talked too much", "repeated", "insisted")
REACTIONS = (
    "liked it", "laughed", "thanked", "already knew", "doubted", "complained", "found out", "went silent"
)
BAD_EVENTS, GOOD_EVENTS = (
    (
        "broke",
        "asked for help",
        "declined",
        "left",
        "complained",
        "doubted",
        "found out",
        "went silent",
        "moved out",
    ),
    (
        "moved in",
        "finished",
        "came back",
        "accepted",
        "thanked",
        "liked it",
        "laughed",
        "found something",
        "arrived",
    ),
)
TEACHER_AS_SEEN = "teacher"
# Reactions of the partner to the teacher's remarks, with their probabilities; otherwise, no reaction.
TO_THE_PARTNER_TOO = (
    ("liked it", 0.20), ("laughed", 0.15), ("thanked", 0.08), ("already knew", 0.07), ("complained", 0.05)
)
INTEREST = {
    "broke": 0.95,
    "asked for help": 0.7,
    "found something": 0.8,
    "finished": 0.4,
    "came back": 0.3,
    "started": 0.1,
    "arrived": 0.3,
}
TIRING_MINUTES = 45
SPOKEN_FORM = {
    "i finished": "finished",
    "i started": "started",
    "broke": "broke",
    "i need you": "asked for help",
    "i found": "found something",
    "i resumed": "came back",
    "arrived": "arrived",
}


class World(WORKSHOP.World):
    """Simulate the environment and record the true cause of every event.

    The recording does not change the random draws of the workshop simulator. `control` selects a control
    environment: "no_causes" (workshop.py), "deaf_partner" or "deaf" (the partner never hears the agent), or
    "random_partner" (reactions at fixed rates, whatever the agent says). `deaf_phases` is one pair or a list
    of pairs (first day, day of return); on those days the partner hears nothing that the agent says. `mirror`
    is "mine", "delayed", "someone_else", "imitator" or None (no mirror).
    """

    def __init__(self, seed, control=None, deaf_phases=None, mirror="mine"):
        # Entries: (t, who, what, index of the cause or None, index of the agent's utterance that hastened the
        # event or None).
        self.record, self._cause, self._act = [], None, None
        super().__init__(seed, None if control in ("deaf_partner", "random_partner", "deaf") else control)
        self.control = control
        # One (first day, day of return) pair, or a list of such pairs.
        self.deaf_phases = (
            []
            if deaf_phases is None
            else [deaf_phases]
            if isinstance(deaf_phases[0], int)
            else list(deaf_phases)
        )
        # The partner: random stream, knowledge, events that happened with their times, attentive minutes.
        self.ge = np.random.default_rng(self.seed * 1000 + 53)
        self.knows = {}
        self.happened = set()
        self.how_many_times = collections.defaultdict(list)
        self.attentive = set()
        self.likes = {a: float(self.ge.choice([0.2, 0.7, 1.3])) for a in WORKSHOP.AGENTS + (ME,)}
        self.likes["fiction"], self.likes["stranger"], self.likes["feeling"] = (
            float(self.ge.choice(x)) for x in ([0.1, 0.4, 0.8], [0.4, 1.0, 1.5], [0.6, 1.0, 1.4])
        )
        self.attention = float(self.ge.choice([0.35, 0.6, 0.85]))
        self.topics = {}
        self.ever_happened = set()
        self.pending_discoveries, self.topic_events = [], None
        self.question = self.asked_topic = None
        self.fullness, self.fullness_at = 0.0, 0
        self.trust = 1.0
        self.heard = []
        self.pending_reactions = []
        self.question_about = None
        # `listening_record`: true outcome of each utterance. Evaluation only; not available to the agent.
        self.left_at, self.question_at, self.bad_at, self.listens_until, self.listening_record = (
            -999, None, -999, -1, []
        )
        # The mirror has its own random stream, so that it does not affect the rest of the environment.
        self.mirror, self.reflection, self.in_front, self.g_mirror = (
            mirror, [], 0, np.random.default_rng(self.seed * 1000 + 71)
        )
        # Pending reactions of the partner to the teacher; these exchanges also have their own random stream.
        self.owed_to_teacher, self.g_teacher = [], np.random.default_rng(self.seed * 1000 + 83)

    # --- Provenance ---

    def _record(self, who, action, cause=None, act=None):
        self.record.append((self.t, who, action, cause, act))
        return len(self.record) - 1

    def _emit(self, agent, word):
        super()._emit(agent, word)
        self._last = self._record(agent, SPOKEN_FORM[word], self._cause)
        self._came_from = self._last

    def _schedule(self, when, kind, payload, is_causal=True):
        super()._schedule(
            when,
            "with_provenance",
            {
                "event_kind": kind,
                "event_payload": payload,
                "event_source": getattr(self, "_came_from", None) if is_causal else None,
            },
            is_causal,
        )

    def _with_provenance(self, event_kind, event_payload, event_source):
        self._cause, self._came_from = event_source, event_source
        try:
            getattr(self, "_" + event_kind)(**event_payload)
        finally:
            self._cause = self._came_from = None

    def _request(self, agent):
        super()._request(agent)
        self.questions[-1]["id"] = self._last

    def _reply(self):
        """Answer the questions that are due and record the cause of each answer.

        A question that the partner notices is answered after 1 + Geometric(0.3) minutes; one that they miss
        (probability P_MISSED) is answered after 30 to 90 minutes.
        """
        if not self.present:
            return
        t = self.t
        for q in list(self.questions):
            if q["answer_at"] is None:
                if "seen" not in q:
                    q["seen"] = bool(self.gv.random() >= WORKSHOP.P_MISSED)
                q["answer_at"] = (
                    self._after(1 + int(self.g.geometric(0.3)))
                    if q["seen"]
                    else t + int(self.gv.integers(30, 91))
                )
            if t >= q["answer_at"]:
                self.questions.remove(q)
                a = q["agent"]
                self.__dict__.setdefault("answered", []).append((q["t"], t, a))
                yes = self.g.random() < self.p_yes[a]
                self._came_from = self._record(
                    PARTNER, "accepted" if yes else "declined", q.get("id"), q.get("by_me")
                )
                if yes:
                    self.yes += 1
                    self._schedule(self._after(1), "resume", {"agent": a})
                else:
                    self.no += 1
                    self.open_tasks[a] = max(0, self.open_tasks[a] - 1)
                    if a == "review":
                        self._schedule(self._after(2 + int(self.g.integers(0, 3))), "code_fix", {})
                self._came_from = None

    # --- Partner as listener ---

    def it_happened(self, t, a):
        if (t,) + a not in self.happened:
            self.happened.add((t,) + a)
            self.how_many_times[a].append(t)

    def it_has_not_happened(self, t, a):
        """Withdraw an event that was generated but has not been delivered yet.

        Used only by the lives with an altered order of events (experiments/exp_order.py).
        """
        if (t,) + a in self.happened:
            self.happened.discard((t,) + a)
            self.how_many_times[a].remove(t)
        self.knows.pop((t,) + a, None)

    def does_not_hear(self):
        return (
            self.control in ("deaf_partner", "deaf") or any(a <= self.day() < b for a, b in self.deaf_phases)
        )

    def say(self, commit_said, fiction=False, felt=False, ground_truth="told"):
        """Queue an utterance for the partner and return its index in `record`.

        The partner hears it in the next minute and receives only its content: `commit_said`, a list of
        (who, what) pairs of which the last is the topic; `fiction`, whether it is presented as invented; and
        `felt`, whether it mentions a feeling. `ground_truth` is the label of the act for the agent and for
        the evaluation ("warned" or "told"); it does not reach the partner.
        """
        # The partner knows that the agent spoke, and in which manner.
        commit_said = [tuple(x) for x in commit_said]
        mine = (self.t + 1, ME, self._as_the_partner_hears_it(commit_said, fiction))
        self.it_happened(mine[0], mine[1:])
        self.knows[mine] = "seen"
        n = self._record(ME, ground_truth)
        self.heard.append((n, commit_said, fiction, felt))
        return n

    def _as_the_partner_hears_it(self, commit_said, fiction):
        """Return the act of speaking as the partner perceives it.

        It is "made up a story" if presented as fiction, "warned" if it reports a request that is still
        pending, and "told" otherwise.
        """
        return "made up a story" if fiction else "warned" if self._pending_request(commit_said) else "told"

    def _which_time(self, commit_said, t):
        """Resolve each (who, what) pair to its most recent occurrence in the last 24 hours.

        Within a sequence, an occurrence cannot be later than that of the next pair. Returns one
        ((t, who, what), happened) per pair; a pair without such an occurrence is given the current minute and
        False.
        """
        out, until = [], t - 1
        for a in reversed(commit_said):
            v = next((u for u in reversed(self.how_many_times.get(a, ())) if u <= until), None)
            happened = v is not None and v >= t - DAY
            out.append((((v if happened else t),) + a, happened))
            until = v if happened else until
        return out[::-1]

    def _share_of_day_seen(self, t):
        """Return the probability that the partner would have noticed an event of the last 24 hours.

        It is the number of attentive minutes in that period divided by 960 (16 waking hours), at most 1.
        """
        return min(1.0, sum(u in self.attentive for u in range(t - DAY, t)) / 960)

    def _pending_request(self, commit_said):
        """Return the pending questions of the service that the utterance reports as needing help."""
        return [
            q for q in self.questions if commit_said and commit_said[-1] == (q["agent"], "asked for help")
        ]

    def _handle_inbox(self):
        super()._handle_inbox()
        t = self.t
        for n, commit_said, fiction, felt in self.heard:
            self._hear(n, commit_said, fiction, felt, t)
        self.heard = []
        self.topic_events = None
        self.question = None
        if self.question_at == t and self.present and not self.does_not_hear():
            self.question = self.asked_topic = self._what_to_ask()
            self.pending_reactions.append(("asked", self.question_about))
        for x in self.pending_discoveries:
            if x[0] <= t and self.present and not self.pending_reactions and not self.does_not_hear():
                self.pending_discoveries.remove(x)
                self.trust = 0.3
                self.topic_events = x[1]
                self.pending_reactions.append(("found out", x[2]))
                break

    def _what_to_ask(self):
        c = WORKSHOP.AGENTS + ("a_story", "partner")
        w = np.array(
            [self.likes[a] ** 2 for a in WORKSHOP.AGENTS]
            + [3 * self.likes["fiction"] ** 2, self.likes["feeling"] ** 2]
        )
        return c[int(self.ge.choice(len(c), p=w / w.sum()))]

    def _hear(self, n, commit_said, fiction, felt, t):
        which = self._which_time(commit_said, t)
        topic_events = [f for f, _ in which]
        already_knew = [s in self.knows for s in topic_events]
        end = lambda x, r=None: (
            self.listening_record.append((t, n, x, already_knew, list(topic_events))),
            r and self.pending_reactions.append((r, n)),
        )
        if self.does_not_hear():
            return end("deaf_phases")
        if not self.present:
            return end("absent")
        if t < self.listens_until:
            return end("stopped_listening")
        # The utterance was heard but not understood.
        if not topic_events:
            return end("not understood")
        if self.control == "random_partner":  # reactions at fixed rates, whatever the agent said
            x = self.ge.random()
            return end("random", "liked it" if x < 0.35 else "already knew" if x < 0.6 else None)
        k, interest_left = self._remaining_interest(topic_events, fiction, t)
        self.topics[k] = self.topics.get(k, -1) + 1
        self.fullness = self.fullness * math.exp(-(t - self.fullness_at) / 240) + 1
        self.fullness_at = t
        if fiction:
            return (
                end("fiction, laughed", "laughed")
                if self.ge.random() < self._amusement(topic_events, felt, t, interest_left)
                else end("fiction, ignored")
            )
        wait = self._pending_request(commit_said)
        if wait and not all(q.get("seen", False) for q in wait):
            for q in wait:
                q["answer_at"] = t + 1
                q["seen"] = True
                q["by_me"] = n
            return end("useful", "thanked")
        false_facts = [f for f, happened in which if not happened]
        # The partner observed enough of the day to know that this did not happen.
        if false_facts and self.ge.random() < self._share_of_day_seen(t):
            self.trust = 0.3
            return end("disproved", "doubted")
        # A false report that goes unnoticed may be discovered later; the event is then named, not its time.
        if false_facts and self.ge.random() < 0.4:
            self.pending_discoveries.append((t + int(self.ge.integers(180, 1200)), false_facts[-1][1:], n))
        new_facts = [s for s in topic_events if s not in self.knows]
        for s in topic_events:
            self.knows[s] = "was_told"
        if wait or not new_facts:
            if t - self.bad_at < TIRING_MINUTES:
                self.listens_until = t + TIRING_MINUTES
                self.bad_at = t
                return end("insisted", "complained")
            self.bad_at = t
            return end("already knew", "already knew")
        self.trust = min(1.0, self.trust + 0.1)
        if self.ge.random() < self._interest(topic_events, new_facts, felt, t, interest_left) * self.trust:
            return end("false, liked" if false_facts else "liked it", "liked it")
        return end("false, ignored" if false_facts else "ignored")

    def _was_asked(self, t):
        return self.question_at is not None and 0 <= t - self.question_at <= 15

    def _remaining_interest(self, topic_events, fiction, t):
        """Return the topic key and the fraction of interest left after repetition and satiation.

        The fraction is multiplied by 0.6 for each time the topic was heard on the same day (all fiction is
        one topic) and by 0.75 for each recent utterance, with a decay time constant of 240 minutes.
        """
        k = (t // DAY,) + (("a_story",) if fiction else tuple(topic_events[-1][1:]))
        return (
            k,
            0.6 ** (self.topics.get(k, -1) + 1) * 0.75 ** (
                self.fullness * math.exp(-(t - self.fullness_at) / 240)
            ),
        )

    def _amusement(self, topic_events, felt, t, interest_left):
        arc = any(o in BAD_EVENTS for _t, _q, o in topic_events[:-1]) and topic_events[-1][2] in GOOD_EVENTS
        # Acts of speaking and reactions do not count as unprecedented: any character may perform them.
        stranger = any(
            x[1:] not in self.ever_happened and x[1] != ME and x[2] not in MANNER_EVENTS + REACTIONS
            for x in topic_events
        )
        return min(
            0.95,
            self.likes["fiction"] * interest_left * (1.25 if arc else 0.7) * (
                self.likes["stranger"] if stranger else 1.0
            ) * (self.likes["feeling"] if felt else 1.0)
            + 0.5 * (self._was_asked(t) and self.asked_topic == "a_story"),
        )

    def _interest(self, topic_events, new_facts, felt, t, interest_left):
        wish = max(
            INTEREST.get(o, 0.5) * self.likes.get(q, 0.7) for _t, q, o in new_facts
        ) * interest_left * (self.likes["feeling"] if felt else 1.0)
        return min(
            0.95,
            wish
            + (
                0.0
                if not self._was_asked(t)
                else 0.6
                if self.asked_topic in {q for _t, q, _o in topic_events}
                or (self.asked_topic == "partner" and felt)
                else 0.2
            ),
        )

    def chance_of_liking(self, facts, fiction, felt):
        """Return the probability of a positive reaction if the agent said this now.

        Evaluation only; not available to the agent. Same computation as `_hear`, without random draws.
        """
        t = self.t + 1
        commit_said = [tuple(f[1:]) for f in facts]
        which = self._which_time(commit_said, t)
        topic_events = [f for f, _ in which]
        if (
            self.does_not_hear()
            or not self.present
            or t < self.listens_until
            or self.control == "random_partner"
        ):
            return 0.0
        _, interest_left = self._remaining_interest(topic_events, fiction, t)
        if fiction:
            return self._amusement(topic_events, felt, t, interest_left)
        wait = self._pending_request(commit_said)
        if wait and not all(q.get("seen", False) for q in wait):
            return 1.0
        new_facts = [s for s in topic_events if s not in self.knows]
        if wait or not new_facts:
            return 0.0
        return self._interest(
            topic_events, new_facts, felt, t, interest_left
        ) * min(1.0, self.trust + 0.1) * (
            1.0 if all(h for _, h in which) else 1.0 - self._share_of_day_seen(t)
        )

    def _update_presence(self):
        before = self.paused_until
        super()._update_presence()
        # Departure for a break: the later return is recorded as its consequence.
        if self.paused_until != before:
            self._paused = True

    # --- Agent's gestures and the mirror ---

    def body_moved(self, gestures):
        """Register the gestures that the agent made in this minute.

        The agent perceives them in the next minute. The mirror returns them one minute after that, or three
        hours later if it is the "delayed" one, provided that the agent is then in front of it.
        """
        if "went to the mirror" in gestures:
            self.in_front = self.t + 8
        for g in gestures:
            self.it_happened(self.t + 1, (ME, g))
            self.knows.update({(self.t + 1, ME, g): "seen"} if self.t in self.attentive else {})
        self.reflection += [
            (self.t + (182 if self.mirror == "delayed" else 2), g)
            for g in gestures
            if g not in ("went to the mirror", "woke up")
        ]

    def _at_mirror(self):
        g = self.g_mirror
        x = g.random(3)
        if self.t > self.in_front and x[0] < 1 / 140:
            self.in_front = self.t + 3 + int(6 * x[1])
        comes = [r for r in self.reflection if r[0] <= self.t]
        self.reflection = [r for r in self.reflection if r[0] > self.t]
        if self.mirror is None or self.t > self.in_front:
            return []
        G = ("smiled", "sighed", "frowned", "looked down", "opened its eyes wide")
        if self.mirror == "someone_else":
            return [G[int(5 * x[1])]] if x[2] < 0.3 else []
        comes = [r[1] for r in comes]
        return (
            ([r for r in comes if g.random() < 0.6] + ([G[int(5 * x[1])]] if x[2] < 0.12 else []))
            if self.mirror == "imitator"
            else comes
        )

    # --- Partner and teacher ---

    def _with_the_teacher(self, present):
        """Return the events of this minute between the teacher and the partner.

        They are a remark of the teacher (at random times between 07:00 and 22:00, while the partner is
        present) and the partner's reaction to an earlier remark, which never falls in the same minute as a
        reaction to the agent.
        """
        g, out = self.g_teacher, []
        x = g.random(3)
        for r in self.owed_to_teacher:
            if r[0] <= self.t and present and not self.pending_reactions:
                self.owed_to_teacher.remove(r)
                out.append((PARTNER, r[1]))
                self._record(PARTNER, r[1], r[2])
                break
        if not present:
            self.owed_to_teacher = []
        elif 7 * 60 <= self.t % DAY < 22 * 60 and x[0] < 1 / 45:
            out.append((TEACHER_AS_SEEN, "told"))
            n = self._record(TEACHER_AS_SEEN, "told")
            total = 0.0
            for how, p in TO_THE_PARTNER_TOO:
                total += p
                if x[1] < total:
                    self.owed_to_teacher.append((self.t + 1 + int(x[2] < 0.3), how, n))
                    break
        return out

    # --- Simulation step ---

    def live(self):
        """Advance the environment by one minute and return (events, state)."""
        before = self.present
        out = self.step()
        ac = []
        yes, no, waiting, present = out[PARTNER]
        if present and not before and self.t - self.left_at > 40 and self.ge.random() < 0.6:
            self.question_at = self.t + int(self.ge.integers(2, 5))
            self.question_about = "arrived"
        elif present and self.ge.random() < 1 / 150:
            self.question_at, self.question_about = self.t + 1, None
        if present and not before:
            ac.append((PARTNER, "arrived"))
            n = self._record(PARTNER, "arrived", self.__dict__.pop("_departure", None))
            # The question that follows an arrival has the arrival as its cause.
            if self.question_about == "arrived":
                self.question_about = n
        if before and not present:
            ac.append((PARTNER, "left"))
            n = self._record(PARTNER, "left")
            self.left_at = self.t
            if self.__dict__.pop("_paused", False):
                self._departure = n
        for a in WORKSHOP.AGENTS:
            for p, n in zip(WORKSHOP.WORDS, out[a]):
                if n > 0:
                    ac.append((a, SPOKEN_FORM[p]))
        if yes > 0:
            ac.append((PARTNER, "accepted"))
        if no > 0:
            ac.append((PARTNER, "declined"))
        ac += self._with_the_teacher(bool(present))
        for how, n in self.pending_reactions:
            ac.append((PARTNER, how))
            self._record(PARTNER, how, n)
        self.pending_reactions = []
        # New configuration, announced at 06:10: some services move out and others move in.
        if self.t % DAY == 370 and self.t >= DAY and self.households[-1]["since"] == self.t - 370:
            before, now = self.households[-2]["active"], self.households[-1]["active"]
            for a in WORKSHOP.AGENTS:
                if (a in before) != (a in now):
                    x = (a, "moved out" if a in before else "moved in")
                    ac.append(x)
                    self._record(*x)
                    self.knows[(self.t,) + x] = "seen"
        ac += [(MIRROR, g) for g in self._at_mirror()]
        if present and self.ge.random() < self.attention:
            self.attentive.add(self.t)
        for a in ac:
            self.it_happened(self.t, a)
            self.ever_happened.add(a)
            if a[0] == PARTNER or self.t in self.attentive:
                self.knows[(self.t,) + a] = "seen"
        world_state = {
            "present": bool(present),
            "in_front": self.mirror is not None and self.t <= self.in_front,
            "waiting": int(waiting),
            "topic": self.topic_events,
            "question": self.question,
            "open": {a: int(out[a][-1]) for a in WORKSHOP.AGENTS if out[a][-1] > 0},
        }
        return ac, world_state


def true_causes(record):
    """Count the true (cause, effect) pairs of a record. Evaluation only; not available to the agent."""
    n = collections.Counter()
    for _t, who, action, cause, _act in record:
        if cause is not None:
            c = record[cause]
            n[((c[1], c[2]), (who, action))] += 1
    return n
