"""Episodic memory with decay, reconstructive retrieval and source monitoring.

An episode stores an event or a thought, the emotion felt, and traces of its origin. The parameters of the
partner model and the agent's description of itself are computed from the episodes that remain, without
separate counters: what fades from memory fades from them, and what enters memory, even if false, enters them.
Other learned quantities are kept elsewhere and do not fade with the episodes, among them the causal links
(event_graph.py), the vocabulary (language.py), the normal range of the internal channels (interoception.py),
the log of acts from which the agent describes how it used to be (time_scales.py), and the records of what the
partner has been told and has witnessed (partner_model.py).

An episode has no source label that the agent can read. It has two traces: vividness, which is higher for what
was perceived, and effort, which is higher for what was imagined. Both decay over days, effort faster. Each
retrieval refreshes vividness, also for events that never happened, but refreshes effort only while the agent
still judges the episode as imagined. Once an imagined episode has been judged as lived, each further
retrieval reinforces the error. This error is not programmed explicitly; only the decay of the traces is. The
attribute `source` holds the true origin, for evaluation only; it plays no part in the agent's decisions.
"""

import math
import numpy as np
from world import DAY


class Episode:
    __slots__ = (
        "id",
        "t",
        "kind",
        "facts",
        "source",
        "vividness",
        "effort_trace",
        "encoding_strength",
        "n_retrievals",
        "last_retrieved",
        "feel",
        "valence",
        "expected",
        "was_there",
        "told_at",
        "thread",
        "before",
        "regime",
        "corrected",
        "extra",
        "level",
        "contained",
        "part_of",
        "after_order",
    )

    def __init__(self, **k):
        for n in self.__slots__:
            setattr(self, n, k.get(n))
        self.n_retrievals = self.n_retrievals or 0
        self.told_at = self.told_at or []
        self.extra = self.extra if self.extra is not None else {}
        self.valence = self.valence or 0.0
        self.was_there = self.was_there or []
        self.level = self.level or 0


# Mean and standard deviation of the initial vividness and of the initial effort, by true source.
TRACES = {
    "lived": ((1.0, 0.15), (0.15, 0.1)),
    "imagined": ((0.35, 0.15), (0.8, 0.15)),
    "dreamed": ((0.5, 0.15), (0.6, 0.15)),
}
# Kinds of episode that do not describe an observable scene: acts, restraint, long stories, projects, internal
# states, turning points, questions, findings about the partner, and summaries of a day, a phase or the life.
NOT_A_SCENE = (
    "act",
    "held_back",
    "long story",
    "project",
    "saw_itself",
    "turning point",
    "question",
    "found out",
    "day",
    "phase",
    "life",
)


class Memory:
    def _init_memory(self):
        self.episodes, self.by_thing, self.by_people, self.by_feeling, self.source_criterion = (
            [], {}, {}, {}, 0.2
        )

    def strength(self, m, t=None):
        """Return the remaining strength of episode `m` at time `t` (by default, now).

        The strength decays exponentially from the last retrieval. The time constant is 3 days, plus 12 times
        the encoding strength, plus 2 for each retrieval.
        """
        t = self.t if t is None else t
        u = m.last_retrieved if m.last_retrieved is not None else m.t
        return m.encoding_strength * math.exp(
            -(t - u) / DAY / (3 + 12 * m.encoding_strength + 2 * m.n_retrievals)
        )

    def emotional_force(self, m):
        """Return the remaining intensity of the emotion of episode `m` (0 if it has none).

        The time constant of the decay is 30 days for a non-negative valence and 12 days for a negative one.
        """
        return (
            m.feel["strength"] * math.exp(-max(0.0, self.t - m.t) / DAY / (30 if m.valence >= 0 else 12))
            if m.feel
            else 0.0
        )

    def weight(self, m):
        return self.strength(m) * (0.3 + self.emotional_force(m))

    def store(self, source, encoding_strength, **k):
        (a, a_sd), (b, b_sd) = TRACES[source]
        z = self.rng
        m = Episode(
            id=len(self.episodes),
            t=k.pop("t", self.t),
            source=source,
            encoding_strength=min(1.3, encoding_strength),
            vividness=float(np.clip(z.normal(a, a_sd), 0, 1.4)),
            effort_trace=float(np.clip(z.normal(b, b_sd), 0, 1.2)),
            regime=self.current_regime.kind,
            **k,
        )
        self.episodes.append(m)
        # Internal state at encoding, for state-dependent retrieval (interoception.py).
        if self.out_of_range:
            m.extra["state"] = self._state_now()
        for f in m.facts:
            u = self.graph.unit_index.get(tuple(f[1:]))
            if u is not None:
                self.by_thing.setdefault(u, []).append(m)
        for q in dict.fromkeys(f[1] for f in m.facts):
            self.by_people.setdefault(q, []).append(m)
        if m.feel:
            self.by_feeling.setdefault(m.feel["name"], []).append(m)
        return m

    def retrieve(self, m, how_much=1.0):
        """Retrieve episode `m`: strengthen it, refresh its traces and possibly change its content.

        The effect is multiplied by 1 - exp(-2 * d), where d is the time in days since the last retrieval, so
        that massed retrievals have little effect and spaced ones consolidate. If d exceeds one day, the
        ending of an episode of kind "thread" may be replaced by one sampled from the usual consequences of
        the event that precedes it; the original content is kept in `extra["used_to_be"]`.
        """
        days = (self.t - (m.last_retrieved if m.last_retrieved is not None else m.t)) / DAY
        how_much *= 1 - math.exp(-2 * days)
        m.n_retrievals += how_much
        m.encoding_strength = min(1.5, m.encoding_strength + 0.03 * how_much)
        i_know = self.judge_source(m) == "lived"
        m.last_retrieved = self.t
        m.vividness += (0.06 if i_know else 0.03) * how_much * max(0.0, 1.4 - m.vividness)
        # The retrieval extends to the day or phase that contains the episode, with a factor of 0.3.
        if m.part_of is not None:
            self.retrieve(self.episodes[m.part_of], 0.3 * how_much)
        # The effort trace is refreshed only while the episode is judged imagined.
        if not i_know:
            m.effort_trace += 0.06 * how_much * max(0.0, 1.2 - m.effort_trace)
        if (
            days > 1
            and m.kind == "thread"
            and len(m.facts) > 1
            and self.rng.random() < 0.25 * (1 - math.exp(-days / (4 + 8 * m.encoding_strength)))
        ):
            u = self.graph.unit_index.get(tuple(m.facts[-2][1:]))
            fs = (
                [(v, p) for v, p, _ in self.graph.children(u) if p > 0.05 and self.unit_name(v)[0] != "me"]
                if u is not None
                else []
            )
            if fs:
                pr = np.array([p for _, p in fs])
                new_ending = (
                    (m.facts[-1][0],) + self.unit_name(fs[int(self.rng.choice(len(fs), p=pr / pr.sum()))][0])
                )
                if new_ending != tuple(m.facts[-1]):
                    m.extra.setdefault("used_to_be", list(m.facts))
                    m.facts = list(m.facts[:-1]) + [new_ending]

    # --- Source monitoring ---

    def remaining_traces(self, m):
        d = (self.t - m.t) / DAY
        return m.vividness * math.exp(-d / 25), m.effort_trace * math.exp(-d / 12)

    def judge_source(self, m):
        """Judge from the remaining traces whether episode `m` was "lived" or "imagined".

        An episode is judged lived if its vividness exceeds its effort by more than a criterion that the agent
        calibrates itself. Two rules take precedence: a correction received from the partner, and the
        exclusion of any scene in which an actor does something that it has never been observed to do. The
        second rule does not apply to the kinds in `NOT_A_SCENE`, which are judged from the traces alone.
        """
        if m.corrected:
            return m.corrected
        if m.kind not in NOT_A_SCENE and self.is_impossible(m.facts):
            return "imagined"
        n, f = self.remaining_traces(m)
        return "lived" if n - f > self.source_criterion * math.exp(-(self.t - m.t) / DAY / 25) else "imagined"

    def _calibrate_criterion(self):
        """Recalibrate the criterion of source monitoring with the episodes of the day.

        The traces of these episodes are fresh, so their judged sources are reliable. The criterion moves by
        30% towards the midpoint between the mean trace differences of the episodes judged lived and judged
        imagined. At least four episodes of each, never retrieved, are required.
        """
        today = [m for m in self.episodes[-250:] if m.t >= self.woke_at and m.n_retrievals == 0]
        a, b = (
            [m.vividness - m.effort_trace for m in today if (self.judge_source(m) == "lived") == v]
            for v in (True, False)
        )
        if len(a) > 3 and len(b) > 3:
            self.source_criterion = (
                0.7 * self.source_criterion + 0.3 * 0.5 * (float(np.mean(a)) + float(np.mean(b)))
            )
