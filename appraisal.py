"""Appraisal: the value of events for the agent and the emotions that they elicit.

Hand-set priors (INNATE). Each reaction of the partner has a fixed valence (`tone`), and the absence of a
reaction is slightly negative. The partner's company and being asked a question have positive value. Open
threads create tension, and one hour of waiting weighs as much as two laughs. Speaking has a cost, which rises
after a negative reaction. Longing, which grows without a positive reaction from the partner, favours
speaking, and so does an emotional episode that has not been told yet.

Learned values. No other event has a preset value; in particular, the agent is not told that a failure is
undesirable. An event is worth what usually follows from it, less the tension of waiting that it causes.

Emotions. An emotion reflects the difference between the value of an outcome and its expected value. Its
category depends on the sign of the difference, on whether the outcome was feared or hoped for, and on who
caused it. Repeated outcomes elicit weaker emotions. The names of the categories are assigned by hand; where
and when each one occurs is determined by the run.

Slow variables. Mood, longing, energy and efficacy change slowly and modulate retrieval, the cost of speaking
and the competition for the workspace.
"""

import math
import numpy as np
from world import DAY, ME, PARTNER

INNATE = {
    "tone": {
        "thanked": 1.0,
        "liked it": 1.0,
        "laughed": 1.0,
        "already knew": -0.4,
        "doubted": -0.9,
        "complained": -1.0,
        "found out": -1.2,
    },
    "silent_partner": -0.25,
    "company": 0.5,
    "searched": 0.6,
    "open_part": 1.0,
    "speaking_costs": 0.24,
    "shrink": 0.5,
    "waiting_weighs": 2.0,
    "alone": 0.3,
    "relief": 0.2,
}
TONES = INNATE["tone"]


class Appraisal:
    def _init_appraisal(self):
        self.valence = {}
        self.mood = self.longing = self.shrunk = 0.0
        self.energy, self.efficacy = 1.0, 0.5
        self.feelings = []
        self.usual_profile = {}
        self.freq = {}
        self.sum_of = {}
        self.last_pleased_at = 0
        self.how_it_felt = {}

    def value_of(self, u):
        """Return the value of unit `u`, a (who, what) pair.

        A unit that has no learned value yet, as is the case of all units before the first nightly
        consolidation, is worth half the tone of the reaction if it is a reaction of the partner, and zero
        otherwise.
        """
        if u in self.valence:
            return self.valence[u]
        q, o = self.unit_name(u)
        return 0.5 * TONES.get(o, 0.0) if q == PARTNER else 0.0

    def feel(self, feeling, encoding_strength, v, topic_events, i=None, cause=None):
        if "appraisal" in self.without or encoding_strength < 0.12:
            return None
        s = {
            "t": self.t,
            "name": feeling,
            "strength": round(float(min(1.0, encoding_strength)), 2),
            "v": round(float(v), 2),
            "topic": topic_events,
            "i": i,
            "cause": cause,
        }
        self.feelings.append(s)
        self._learn_to_feel(feeling, v, i)
        self._face(s)
        # Emotions consume energy in proportion to their strength.
        self.energy = max(0.05, self.energy - 0.006 * s["strength"])
        self.mood += 0.04 * (max(-1.0, min(1.0, v)) - self.mood)
        return s

    def _learn_to_feel(self, feeling, v, i):
        if i is not None and feeling != "surprise":
            for k in (
                self.unit_name(self.graph.occurrences[i][1]), self.unit_name(self.graph.occurrences[i][1])[1]
            ):
                d = self.how_it_felt.setdefault(k, {})
                d[feeling] = d.get(feeling, 0.0) + v

    def would_feel(self, q, o, good):
        """Return the emotion evoked by an imagined event.

        It is the emotion of the requested sign (`good`) that is most associated with this (who, what) pair so
        far or, failing that, with the same action by anyone. The default is "delight" or "sadness".
        """
        for k in ((q, o), o):
            d = {n: v if good else -v for n, v in self.how_it_felt.get(k, {}).items()}
            n = max(d, key=d.get, default=None)
            if n and d[n] > 0:
                return n
        return "delight" if good else "sadness"

    def _on_outcome(self, i, u, thread, before, nothing, by_me):
        """Appraise event `i` against what was expected and return (emotion, valence, surprise).

        `thread` is the open thread of the event's most likely cause, or None, and `before` holds the
        expectations of that thread (`Threads._expected`). `nothing` is the weight of the event having no
        known cause, and `by_me` tells whether the agent caused it. The emotion is None if the event is not
        significant.
        """
        q, o = self.unit_name(u)
        if thread:
            v = self.value_of(u) - before["event"]
            surprise = 1 - before["p"]
        else:
            v = self.value_of(u) * (0.2 + 0.5 * nothing)
            surprise = nothing
        if thread and v < -0.2:
            repeats = sum(
                1
                for z in self.feelings[-30:]
                if z["i"] is not None
                and self.graph.occurrences[z["i"]][1] == u
                and self.t - z["t"] < DAY / 2
                and z["v"] < 0
            )
            n = (
                "guilt"
                if by_me
                else "irritation"
                if repeats >= 2
                else "disappointment"
                if before["wish"] > 0.5
                else "sadness"
                if before["fear"] > 0.3
                else "startle"
            )
        elif thread and v > 0.2:
            n = "pride" if by_me else "relief" if before["fear"] > 0.3 or before["tension"] > 0.25 else "joy"
        elif thread and before["tension"] > 0.25 and self.value_of(u) > -0.1:
            return self.feel("relief", before["tension"], 0.5 * before["tension"], q, i), v, surprise
        # Surprise: a rare event (fewer than five occurrences), or more than five days since the last one.
        elif surprise > 0.8 and (self.freq[u] < 5 or self.time_since > 5 * DAY):
            s = self.feel("surprise", 0.6 * surprise, 0.1, q, i)
            if s and self.freq[u] == 1 or self.time_since > 5 * DAY:
                self.known_outcomes[i] = self.store(
                    "lived",
                    0.25 + 0.25 * (self.freq[u] == 1),
                    kind="landmark",
                    facts=[self.event_at(i)],
                    feel=s,
                    valence=0.1,
                    was_there=[self.present],
                    extra={"first_memory": self.freq[u] == 1},
                )
            return s, v, surprise
        elif abs(v) > 0.2:
            n = "joy" if v > 0 else "longing" if q == PARTNER and o == "left" else "sadness"
        else:
            return None, v, surprise
        c = self._habituation(u)
        return self.feel(n, abs(v) * c, v * c, q, i), v * c, surprise

    def _habituation(self, u):
        """Count one occurrence of `u` and return its habituation factor, 1 / (1 + 0.12 n).

        `n` is the number of previous occurrences, decayed with a time constant of three days.
        """
        a = self.usual_profile.get(u)
        n = a[0] * math.exp(-(self.t - a[1]) / (3 * DAY)) if a else 0.0
        self.usual_profile[u] = (n + 1, self.t)
        return 1 / (1 + 0.12 * n)

    def _did_not_come(self, f):
        """Appraise a thread that ended without an outcome: disappointment, relief or None."""
        d = sum(p * self.value_of(v) for v, p, _, _ in f.children)
        # Threads opened by the agent's own acts are appraised together with the act (acting.py).
        if f.value_of < 0.2 or abs(d) < 0.1 or f.mine:
            return None
        c = self._habituation(("what is unfinished", f.u))
        return (
            self.feel("disappointment", c * (d + f.tension / 2), -d * c, self.unit_name(f.u)[0])
            if d > 0.1
            else self.feel("relief", -d * c, -d * c, self.unit_name(f.u)[0])
            if d < -0.2
            else None
        )

    def _update_slow_levels(self):
        self._bedtime_habit(self.asleep)
        # Energy recovers during sleep and falls while awake, faster when open threads are tense.
        self.energy = (
            min(1.0, self.energy + 1 / 900)
            if self.asleep
            else max(0.05, self.energy - 0.0003 * (1 + min(1.0, sum(f.tension for f in self.threads))))
        )
        if "appraisal" not in self.without:
            self.mood *= 0.9997
            self.shrunk *= 0.985
        self.boredom = (
            0.0
            if self.asleep
            else min(1.0, self.boredom + 1 / 60)
            if not self.scene or self.scene.encoding_strength < 0.35
            else max(0.0, self.boredom - 0.02)
        )
        # Longing falls while the partner is present and has reacted positively within the last 24 hours;
        # otherwise it grows.
        near = self.present and self.t - self.last_pleased_at < DAY
        self.longing = max(0.0, self.longing - 0.03) if near else min(1.0, self.longing + 1 / 1400)
        if not self.asleep and self.rng.random() < min(0.05, self._sleepiness()):
            self._move_body("yawned")

    def _revalue(self):
        """Recompute the value of every unit during the nightly consolidation.

        The base value is the tone of the partner's reactions, plus company and being asked, minus the mean
        accumulated tension of the threads that the unit opened. It is propagated backwards along the direct
        causal links, weighted by their probability and a discount of 0.7. The result is centred, scaled and
        clipped, with units weighted by their frequency.
        """
        n = len(self.graph.names)
        base = np.zeros(n)
        w = np.array([self.freq.get(u, 0) for u in range(n)], float)
        for u in range(n):
            q, o = self.unit_name(u)
            a = self.sum_of.get(u, (0.0, 0.0))
            if q == PARTNER:
                base[u] = (
                    TONES.get(o, 0.0)
                    + INNATE["company"] * ((o == "arrived") - (o == "left"))
                    + INNATE["searched"] * (o == "asked")
                )
            if a[1] > 1:
                base[u] -= 0.6 * a[0] / a[1]
        A = [
            (a, b, l["p"])
            for (a, b), l in self.graph.links.items()
            if l["direct"] and self.unit_name(a)[0] != "clock"
        ]
        V = base.copy()
        for _ in range(25):
            N = base.copy()
            for a, b, p in A:
                N[a] += 0.7 * p * V[b]
            V = N
        if w.sum() == 0:
            return
        V = V - (w * V).sum() / w.sum()
        d = math.sqrt((w * V * V).sum() / w.sum())
        V = np.clip(V / max(d, 0.15) * 0.5, -1.5, 1.5)
        self.valence = {u: float(V[u]) for u in range(n) if w[u]}
