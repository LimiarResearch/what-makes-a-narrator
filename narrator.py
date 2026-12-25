"""The complete agent, with language, and the partner's comprehension of its sentences.

Language changes three things with respect to agent.py: only content that the agent can put into words can
become an act; the partner receives the sentence and not the intended proposition; and the partner's questions
arrive as words that the agent has to interpret. A malformed sentence is not understood, or is understood as
something else.
"""

import numpy as np
from telling import Telling
from world import DAY, ME, PARTNER, TEACHER
from recorded_names import length
from language import Language
from teacher import Utterance, Parser, question
from agent import Agent
from inner_speech import InnerSpeech


class Narrator(InnerSpeech, Language, Telling, Agent):
    def __init__(self, seed, without=(), also=()):
        Agent.__init__(self, seed, without, also)
        self._init_language(seed)
        self._init_inner_speech()
        self.tale_order, self.life_tales = [], []

    def live(self, t, events, world_state, utterances=()):
        for f in utterances:
            if f.sender == PARTNER and f.to == ME and f.words[-1] == "?":
                world_state = dict(world_state, question=self._what_was_asked(f.words))
        r = super().live(t, events, world_state)
        self.listen(utterances)
        return r

    def sleep_and_consolidate(self):
        """Run the nightly consolidation, study the sentences heard, and put the day into words.

        The narrative uses the words learned up to this night. If a phase has just ended, the life story is
        told as well.
        """
        super().sleep_and_consolidate()
        self.study()
        self._search_kinds()
        if "story" not in self.without:
            self.tale_order.append((self.day_stories[-1].day, self.tell(self.day_stories[-1])))
        # A phase has just ended: tell the life story.
        if self.life_tellings and self.life_tellings[-1][0] == self.t:
            self.life_tales.append((self.t // DAY, self.tell_life()))

    def _what_was_asked(self, ws):
        """Return the topic of the partner's question as the agent understands it, or None.

        The topic is "a_story", "partner" (how the agent feels) or the name of a service.
        """
        r = self.what_is_asked(ws)
        t = r[0][1] if r else None
        return (
            "a_story"
            if t == "a_story"
            else "partner"
            if t == "is_feeling"
            else next((self.owner[w][1] for w in ws if self.owner.get(w, ("",))[0] == "who"), None)
        )

    def can_say(self, o):
        """Put option `o` into words and return whether it can be said.

        A long story spans several sentences and qualifies only if all of them can be said.
        """
        o["wanted"] = self.of_act(o)
        o["words"] = self.say(o["wanted"])
        o["rest"] = (
            [(p, self.say(p, ME, PARTNER, True)) for p in self.of_long_story(self.episodes[o["episode"]])[1:]]
            if o.get("long story")
            else []
        )
        return o["words"] is not None and all(ws for _, ws in o["rest"])

    def _perform(self, o, cost, asked_at):
        r = super()._perform(o, cost, asked_at)
        o["words"] = self.say_and_listen(o["wanted"]) or o["words"]
        self._register_use(o["wanted"], o["words"])
        self.commit_said()
        remainder = []
        for p, ws in o["rest"]:
            remainder.append((p, self.say_and_listen(p, passed=True) or ws))
            self.commit_said()
        o["rest"] = remainder
        return dict(r, words=o["words"], wanted=o["wanted"], rest=remainder)

    def register_answer(self, m):
        """Register episode `m`, told in answer to a question, as an act of the agent.

        The partner's reaction to it then enters the partner model, as for any other act.
        """
        fiction = m.kind == "long story" or self.judge_source(m) == "imagined"
        options = (
            [o for o in self._options_to_tell(m, self.recency, True) if o["fiction_told"] == fiction]
            if m.facts
            else []
        )
        if options:
            o = options[-1]
            o.update(terms={"was_asked": 1.0}, could_have=None)
            Agent._perform(self, o, 0.0, True)


# Operators that, at the start of a sentence, take scope over the rest of it.
OPENS = ("imagined", "dreamed", "remembered", "told", "warned", "a_story", "lied")


class Listener:
    """The partner's comprehension of the agent's sentences.

    Only what the partner understands from the words reaches the environment: neither the minute that the
    agent refers to nor its intention to warn or to report does. An ambiguous sentence is resolved by
    preferring, in this order, the reading with the fewest events outside the scope of an opening operator ("I
    imagined that this and then that": both are imagined), a reading whose main operator is not "then" or
    "but", and the shortest one.
    """

    @staticmethod
    def takes_it_as(rs):
        outside = lambda q, within=False: (0 if within else 1) if q[0] == "event" else sum(
            outside(x, within or q[0] in OPENS) for x in q[1:] if isinstance(x, tuple) and x
        )
        return min(rs, key=lambda q: (outside(q), q[0] in ("then", "but"), length(q))) if rs else None

    # was_heard: for each act, the manner and the events that the partner understood; the teacher hears the
    # same. understood, and utterance_number (index of each act in the environment's record): evaluation only.
    def __init__(self, new_ones=()):
        self.parser = Parser(ME, PARTNER, new_ones)
        self.understood, self.was_heard, self.utterance_number = [], {}, {}

    def hear(self, m, f):
        found_events, is_fiction, has_feeling = [], False, False
        for wanted, ws in [(f["wanted"], f["words"])] + f["rest"]:
            # Understood if the reading taken has the same content as the intended proposition.
            rs = self.parser.parse(ws)
            taken = open_run(self.takes_it_as(rs)) if rs else None
            self.understood.append((m.t, taken == open_run(wanted), bool(rs)))
            if rs:
                a, b, c = taken
                found_events, is_fiction, has_feeling = found_events + a, is_fiction or b, has_feeling or c
        # Without events, the environment treats the utterance as heard but not understood.
        found_events = [tuple(e) for e in found_events]
        self.was_heard[f["act"]] = (
            {"made up a story": "a_story"}.get(
                how := m._as_the_partner_hears_it(found_events, is_fiction), how
            ),
            found_events,
        )
        self.utterance_number[f["act"]] = m.say(
            found_events, is_fiction, has_feeling, "told" if f["tale"] else "warned"
        )

    @staticmethod
    def question(m, sender, z):
        """Return the partner's question as an utterance in words."""
        k = "a_story" if sender == "a_story" else "is_feeling" if sender == "partner" else "event"
        return Utterance(m.t, PARTNER, ME, question(z, k, PARTNER, ME, sender) + " ?", [], ("question", k))


def open_run(p):
    """Return what a proposition conveys: (events, whether it is fiction, whether it states a feeling).

    The events are (who, what) pairs in the order of occurrence that the sentence implies. Only feelings of
    the agent itself count.
    """
    t = p[0]
    if t == "event":
        return [p[1:]], False, False
    if t in ("became", "is_feeling", "was_feeling"):
        return [], False, p[1] == ME
    if t in ("cause", "upon", "two"):
        a, b = open_run(p[2]), open_run(p[1])
    elif t in ("then", "but"):
        a, b = open_run(p[1]), open_run(p[2])
    elif t in ("imagined", "dreamed", "told", "warned", "a_story", "lied", "remembered"):
        a = open_run(p[-1])
        return a[0], a[1] or t in ("imagined", "dreamed", "a_story"), a[2]
    elif t in ("when", "last_time", "in_the_end", "again"):
        return open_run(p[-1])
    else:
        return [], False, False
    return a[0] + b[0], a[1] or b[1], a[2] or b[2]


def simulate_life(
    seed, days, without=(), school=None, intervene=None, agent_class=None, also=(), **world_args
):
    """Simulate `days` days of a life with language and return (world, agent).

    The environment includes the teacher and a partner who interprets the agent's sentences. `without` lists
    the components to ablate. With "exploration" in `also`, which the main experiment did not use, the agent
    records which of its acts were exploratory and can give this as a reason.

    `school` holds the keyword arguments of `Teacher`, and `world_args` those of `World`. `intervene(t, world,
    agent)`, if given, is called before each minute. `agent_class` is an agent instance that replaces the
    default `Narrator(seed, without, also)`.
    """
    import world as M, teacher as P
    m = M.World(seed, **world_args)
    e = agent_class or Narrator(seed, without, also)
    m.teacher, m.listener, m.z_partner = (
        P.Teacher(seed, exploration="exploration" in e.also, **(school or {})),
        Listener((school or {}).get("new_ones", ())),
        np.random.default_rng(seed * 13 + 1),
    )
    for t in range(days * DAY):
        if intervene:
            intervene(t, m, e)
        one_minute(t, m, e)
    return m, e


def one_minute(t, m, e):
    """Advance the life by one minute.

    The order is: the environment, the partner's question (if any), the agent, the partner's comprehension of
    the agent's utterances, the agent's gestures, and the teacher's sentences about what the teacher saw.
    """
    ac, world_state = m.live()
    utterances = (
        [m.listener.question(m, world_state["question"], m.z_partner)] if world_state["question"] else []
    )
    for f in e.live(t, ac, dict(world_state, question=None), utterances):
        m.listener.hear(m, f)
    m.body_moved(e.gestures)
    e.gestures = []
    e.listen(m.teacher.speak(t, m, e))
