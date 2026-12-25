"""Imagination: composition of scenes that are not happening.

A single mechanism is used throughout. One part of a scene is held fixed, another is changed, and the rest is
completed with what usually follows, according to the learned causal links. The uses differ only in what is
held fixed and in the material they start from:

- fear, hope: how an open thread may end, for worse and for better.
- rework: after a costly wait in which the agent did not speak, how it would have gone had it warned the
  partner.
- what_if: a finished episode with another ending: a better one that did not come, or a worse one that was
  avoided.
- rehearse: while the partner is away, their return, what the agent tells them and the reaction that usually
  follows. The choice becomes the plan of the day.
- plan: a goal, imagined as being carried out.
- bet: one ending chosen for an open thread, only to see whether it comes.
- invent: when nothing else has a strong claim on the workspace, a usual beginning, one element out of place
  and what would follow. Of many candidates, the one with the highest predicted impact is kept.
- dream: at night, fragments of episodes joined by the emotions they aroused, not by causal order.
- remember: a detail lost from an episode is replaced by the usual one (memory.py).

Imagined scenes do not train the event graph, which learns only from lived events. They are stored as episodes
with their own source traces, and these fade. This has three consequences, for which there is no dedicated
rule:

- fiction: the agent knows that it imagined the scene and tells it as a story.
- lie: the agent knows that it imagined the scene and tells it as something that happened.
- confabulation: the agent no longer knows that it imagined the scene and tells it in good faith.

The three do not differ in the scene. They differ in what the agent knows about it and in what it leads others
to believe.
"""

import collections, math
import numpy as np
import event_graph as TC
from world import REACTIONS, DAY, MANNER_EVENTS, ME, MIRROR, PARTNER
from recorded_names import in_order
from partner_model import IX

PARTNER_WEIGHT = 1.0  # weight of the partner's predicted liking in the choice of an invention


class Imagination:
    def _init_imagination(self):
        self.impact_scale = (0, 0.0)
        self.already_invented = collections.Counter()

    # --- Composing a scene ---

    def _roll_forward(self, u, t, choose_from, steps=3):
        """Continue a scene from unit `u` at minute `t` by following the learned causal links.

        `choose_from` applies to the first step: "worse" and "oracle" take the consequence with the lowest and
        the highest product of probability and value, and "probability" samples one. The following steps are
        always sampled. Return the events as (minute, who, what) and the probability of the first step (1 if
        it was sampled).
        """
        scene, probability = [], 1.0
        for _ in range(steps):
            fs = [(v, p, g) for v, p, g in self.graph.children(u) if p > 0.04 and self.unit_name(v)[0] != ME]
            if not fs:
                break
            pr = np.array([min(p, 1.0) for _, p, _ in fs])
            if choose_from == "probability":
                k = int(self.rng.choice(len(fs), p=pr / pr.sum()))
            else:
                k = (min if choose_from == "worse" else max)(
                    range(len(fs)), key=lambda j: pr[j] * (self.value_of(fs[j][0]) + 1e-3 * j)
                )
                probability = float(pr[k] / max(1.0, pr.sum()))
            v, _, g = fs[k]
            w = g * TC.WIDTHS
            t = t + max(1, int(round(float((w / w.sum() * TC.BIN_CENTER).sum()))))
            scene.append((t,) + self.unit_name(v))
            u = v
            choose_from = "probability"
        return scene, probability

    def _what_they_would_do(self, manner, good=True):
        """Return the reaction expected from the partner to this manner, or None if none is remembered.

        Of the reactions with the requested sign (`good`) in the remembered acts of this manner, it is the one
        with the largest sum of memory strength times absolute tone. If there is none, the acts of all manners
        are used.
        """
        # Hand-written prior, used only by earlier versions.
        if "script" in self.also:
            return (
                {"warning": "thanked", "fiction": "laughed"}.get(manner, "liked it")
                if good
                else "already knew"
                if manner in ("warning", "as lived")
                else "complained"
            )
        this_way, last_of_all = collections.Counter(), collections.Counter()
        for m in self.episodes:
            if m.kind == "act" and m.extra["reaction"] and (m.extra["y"] > 0) == good:
                w = self.strength(m) * abs(m.extra["y"])
                last_of_all[m.extra["reaction"]] += w
                this_way[m.extra["reaction"]] += w * bool(self._done_this_way(manner, m))
        c = +this_way or last_of_all
        return max(c, key=c.get) if c else None

    def _how_it_goes(self, manner):
        """Return the mean tone of the remembered outcomes of this manner, weighted by memory strength."""
        ws = [
            (self.strength(m), m.extra["y"])
            for m in self.episodes
            if m.kind == "act" and self._done_this_way(manner, m)
        ]
        return sum(w * y for w, y in ws) / max(1e-9, sum(w for w, _ in ws)) if ws else 0.0

    def _has_ever_come(self):
        """Return whether the agent has seen the partner arrive; otherwise it cannot imagine an arrival."""
        return bool(self.freq.get(self.graph.unit_index.get((PARTNER, "arrived")))) or "script" in self.also

    def _with_the_answer(self, scene, manner, good=True):
        """Return the scene followed by the reaction expected from the partner, if one is remembered."""
        r = self._what_they_would_do(manner, good)
        return scene + ([(scene[-1][0] + 1, PARTNER, r)] if r else [])

    def imagine(self, kind, facts, valence, **k):
        """Store a scene as an imagined episode, with the emotion that it arouses."""
        # A scene of the same kind already imagined today is retrieved, which strengthens it, and not stored
        # again.
        if kind in ("fear", "hope", "plan", "rehearse"):
            already = next(
                (
                    m
                    for m in reversed(self.episodes[-250:])
                    if m.kind == kind
                    and m.t >= self.woke_at
                    and [f[1:] for f in m.facts] == [tuple(f[1:]) for f in facts]
                ),
                None,
            )
            if already is not None:
                already.extra["other_time"] = already.extra.get("other_time", 0) + 1
                already.thread = k.get("thread", already.thread)
                self.retrieve(already)
                return already
        feeling = (
            {
                "fear": "fear",
                "hope": "hope",
                "rework": "regret",
                "dream": "puzzlement",
                "rehearse": "hope",
                "what_if": "regret" if valence > 0 else "relief",
            }.get(kind)
            or self.would_feel(*facts[-1][1:], valence > 0)
        )
        # Imagined scenes arouse weaker emotions than lived ones, and repeated ones habituate.
        c = self._habituation(("idea",) + tuple(facts[-1][1:]))
        s = self.feel(feeling, 0.5 * abs(valence) * c, 0.3 * valence * c, facts[-1][1])
        return self.store(
            "dreamed" if kind == "dream" else "imagined",
            0.2 + 0.35 * min(1.0, abs(valence)),
            kind=kind,
            facts=[tuple(f) for f in facts],
            feel=s,
            valence=valence,
            **k,
        )

    def _imagine_ending(self, f):
        """Imagine how an open thread may end: first the worst ending and, at the next call, the best.

        Return the episode, or None after two attempts or if the value of the ending is too small.
        """
        if len(f.scenes) >= 2 or not f.children:
            return None
        which = "worse" if not f.scenes else "oracle"
        scene, probability = self._roll_forward(f.u, self.t, which)
        f.scenes.append(None)
        if not scene:
            return None
        v = self.value_of(self.graph.unit_index[scene[0][1:]]) * min(1.0, 1.5 * probability)
        if (v > -0.12) if which == "worse" else (v < 0.08):
            return None
        f.scenes[-1] = m = self.imagine(
            "fear" if which == "worse" else "hope",
            [self.event_at(f.i)] + scene,
            v,
            was_there=[bool(self.seen_by_partner.get(f.i, False)), False],
            thread=f.id,
        )
        return m

    def rework(self, f):
        """Imagine having warned the partner during a wait in which the agent did not speak.

        Warnings 2, 5, 10, 18 and 30 minutes into the wait are compared by the expected tone plus the value of
        a shorter wait. The best one is stored if it is worth at least 0.2.
        """
        if f.acts:
            return None
        q, o = self.unit_name(f.u)
        waited_for = (
            self.graph.occurrences[f.came][2] if f.came is not None else self.presence_minutes
        ) - f.presence_minutes_at_open
        best = None
        for k in (2, 5, 10, 18, 30):
            if k >= waited_for - 3:
                break
            x = self._situation_features(
                q,
                o,
                {
                    "warning": 1,
                    "moves me": f.value_of,
                    "overdue": self._lateness(f, k),
                    "novelty": 1
                    - max(
                        0.0,
                        (
                            self.partner_knows(self.event_at(f.i), f.i) - self._lateness(f, k)
                        ) / max(1e-6, 1 - self._lateness(f, k)),
                    ),
                    "partner asks about this": self.interest.get(q, 0.0),
                    "told this today": self._told_today(q, o),
                },
            )
            gain = (
                float(self.beliefs.predict_tone(x[None])[0])
                + min(1.0, (waited_for - k) / 60) * f.value_of * self.effect.predict_tone()
            )
            if best is None or gain > best[0] + 0.02:
                best = (gain, k)
        if best is None or best[0] < 0.2:
            return None
        # The ending is what came or, if nothing came, the best of the usual consequences.
        g, k = best
        t1 = f.t0 + k
        end = (
            self.event_at(f.came)[1:]
            if f.came is not None
            else (PARTNER, "accepted")
            if "script" in self.also
            else next((c[1:] for c in self._roll_forward(f.u, t1, "oracle", 1)[0]), None)
        )
        if end is None:
            return None
        return self.imagine(
            "rework",
            [self.event_at(f.i), (t1, ME, "warned"), (t1 + 2,) + end],
            min(1.0, g),
            was_there=[bool(self.seen_by_partner.get(f.i, False))],
            thread=f.id,
            extra={"minute": k, "gain": round(g, 2), "u": f.u, "instead": "warning"},
        )

    @staticmethod
    def _lateness(f, k):
        """Return the share of the delay distribution of thread `f` that has elapsed after `k` minutes."""
        return 1 - sum(
            p * (1 - float(G[min(k, 120)])) for _, p, G, _ in f.children
        ) / max(1e-6, sum(p for _, p, _, _ in f.children))

    def what_if(self, m):
        """Imagine a finished episode with another ending: better if it was negative, worse if positive.

        Of the agent's own utterances, only negative ones that told an episode are reconsidered. The
        alternatives are silence and the other manners of telling the same episode, valued by the reaction
        predicted today. Return None if no alternative differs enough.
        """
        m.extra["remade"] = True
        bad_day = m.valence < 0
        if m.kind == "act":  # own utterance: the alternative that the partner is now predicted to prefer
            how, x = m.extra["how"], m.extra["x"]
            if not bad_day or m.extra["kind"] != "told":
                return None
            options = [(0.0, "silence")]
            for f in (0, 1):
                y = x.copy()
                y[IX["is fiction"]] = f
                y[IX["is lie"]] = 0
                if (
                    (how == "lie" or f != (how == "fiction"))
                    and self._what_they_would_do("fiction" if f else "as lived")
                ):
                    options.append(
                        (
                            float(self.beliefs.predict_tone(y[None])[0]),
                            "fiction" if f else "true" if how == "lie" else "as lived",
                        )
                    )
            v, j = max(options)
            if v - m.valence < 0.3:
                return None
            k = next((k for k, g in enumerate(m.facts) if g[1] == ME and g[2] == "told"), len(m.facts))
            went = list(m.facts[:k])
            said = [(m.t, ME, "told")]
            facts = (
                went or said
                if j == "silence"
                else self._with_the_answer(
                    went + said if j == "fiction" else said, "fiction" if j == "fiction" else "as lived"
                )
            )
            return self.imagine(
                "what_if",
                facts,
                min(1.0, v - m.valence),
                was_there=list(m.was_there),
                extra={"from": m.id, "instead": j},
            )
        if len(m.facts) < 2:
            return None
        start, end = m.facts[-2], m.facts[-1]
        u = self.graph.unit_index.get(tuple(start[1:]))
        fs = (
            [
                (self.value_of(v), v)
                for v, p, _ in self.graph.children(u)
                if p > 0.04 and self.unit_name(v) != tuple(end[1:]) and self.unit_name(v)[0] != ME
            ]
            if u is not None
            else []
        )
        if not fs:
            return None
        v, w = (max if bad_day else min)(fs)
        if abs(v - self.value_of_idea(*end[1:])) < 0.2:
            return None
        scene, _ = self._roll_forward(w, end[0], "probability", 1)
        return self.imagine(
            "what_if",
            list(m.facts[:-1]) + [(end[0],) + self.unit_name(w)] + scene,
            max(-1.0, min(1.0, v - m.valence)),
            was_there=list(m.was_there),
            thread=m.thread,
            extra={"from": m.id},
        )

    def follow(self, m):
        """Continue an imagined episode with what would come next (the associative move `and_then`).

        Return the new episode, linked to the previous one, or None if nothing follows.
        """
        u = self.graph.unit_index.get(tuple(m.facts[-1][1:]))
        scene, _ = (
            self._roll_forward(u, m.facts[-1][0], "probability" if m.valence > 0 else "worse", 2)
            if u is not None
            else ([], 0)
        )
        if not scene:
            m.after_order = m.id
            return None
        n = self.imagine(
            m.kind,
            [m.facts[-1]] + scene,
            max(-1.0, min(1.0, 0.7 * self.value_of(self.graph.unit_index[scene[-1][1:]]))) or 0.05,
            before=m.id,
            was_there=list(m.was_there),
            thread=m.thread,
            extra=dict(m.extra),
        )
        m.after_order = n.id
        return n

    def rehearse(self):
        """Imagine the partner's return and what to tell them, which becomes the plan of the day.

        Of all the options to tell, lies excluded, the one with the best predicted reaction is rehearsed. If
        none is predicted to be well received, or if it is already the plan, only the return is imagined,
        provided that longing is at least 0.3. An agent that has never seen the partner arrive does not
        rehearse.
        """
        if not self._has_ever_come():
            return None
        t = self.t
        options = (
            [
                o
                for m in self._what_to_tell()
                for o in self._options_to_tell(m, 0.0, False)
                if o["how"] != "lie"
            ]
            if self._freshness("rehearsal", 180) > 0.5
            else []
        )
        if options:
            v = self.beliefs.predict_tone(np.array([o["x"] for o in options]))
            o = options[int(np.argmax(v))]
            v = float(v.max())
            if v > 0.05 and not (self.plan_of_day and self.plan_of_day["episode"] == o["episode"]):
                self.passed["rehearsal"] = self.clock
                self.plan_of_day = {"episode": o["episode"], "fiction_told": o["fiction_told"], "born": t}
                return self.imagine(
                    "rehearse",
                    self._with_the_answer(
                        [(t + 60, PARTNER, "arrived"), (t + 62, ME, "told")],
                        "fiction" if o["fiction_told"] else "as lived",
                    ),
                    min(1.0, v),
                    extra={"what": o["episode"], "fiction_told": o["fiction_told"]},
                )
        u = self.graph.unit_index.get((PARTNER, "arrived"))
        if u is None or self.longing < 0.3:
            return None
        scene, _ = self._roll_forward(u, t + 60, "oracle", 1)
        return self.imagine("hope", [(t + 60, PARTNER, "arrived")] + scene, 0.3 + 0.5 * self.longing)

    def plan(self, w):
        """Imagine the goal `w` being carried out: the occasion, the act and the reaction expected.

        For a goal to refrain from something, the scene is the act to avoid with its negative reaction.
        """
        # Imagining a goal strengthens it slightly.
        t = self.t + 60
        w["strength"] = min(0.45, w["strength"] + 0.02)
        w["times_seen"] = w.get("times_seen", 0) + 1
        if w["kind"] == "refrain":
            return self.imagine(
                "plan",
                self._with_the_answer([(t, PARTNER, "arrived"), (t + 2, ME, "told")], w["feature"], False),
                -0.5 if "script" in self.also else min(-0.1, self._how_it_goes(w["feature"])),
                extra={"wants": w["kind"]},
            )
        if w["kind"] == "be":
            f = w["manner"]
            return self.imagine(
                "plan",
                self._with_the_answer(
                    [(t, PARTNER, "arrived"), (t + 2, ME, "warned" if f == "warning" else "told")], f
                ),
                0.4 if "script" in self.also else max(0.1, self._how_it_goes(f)),
                extra={"wants": "be"},
            )
        if w["kind"] == "warn":
            q, o = self.unit_name(w["u"])
            k = {"warning": 1, "moves me": 0.5, "novelty": 1}
            does = "warned"
        else:
            q = w["topic"]
            o = max(
                (n[1] for n in self.graph.names if n[0] == q),
                key=lambda o: self.freq.get(self.graph.unit_index[(q, o)], 0),
            )
            k = {"moves me": 0.5, "novelty": 1}
            does = "told"
        v = float(self.beliefs.predict_tone(self._situation_features(q, o, k)[None])[0])
        return self.imagine(
            "plan",
            self._with_the_answer(
                [(t, q, o), (t + 2, ME, does)], "warning" if does == "warned" else "as lived", v > -0.1
            ),
            max(-1.0, min(1.0, v)) or 0.1,
            extra={"wants": w["kind"]},
        )

    # --- Betting ---

    def _what_to_bet_on(self):
        """Return the open thread with the most uncertain ending, among those without a bet, or None."""
        fs = [f for f in self.threads if f.log_bet is None and sum(w > 0.12 for w in f.remainder) >= 2]
        return max(fs, key=lambda f: 1 - max(f.remainder), default=None)

    def bet(self, f):
        """Bet on one ending of the open thread `f`; the thread then matters more to the agent.

        The ending is the one with the largest product of probability, a factor for its value and log-normal
        noise.
        """
        k = max(
            range(len(f.children)),
            key=lambda k: f.remainder[k] * (
                1 + 0.5 * self.value_of(f.children[k][0])
            ) * math.exp(0.7 * self.rng.standard_normal()),
        )
        f.log_bet = f.children[k][0]
        f.value_of = min(1.0, f.value_of + 0.2)
        return self.imagine(
            "bet",
            [self.event_at(f.i), (self.t + 5,) + self.unit_name(f.log_bet)],
            0.3,
            was_there=[bool(self.seen_by_partner.get(f.i, False)), False],
            thread=f.id,
        )

    def _settle_bet(self, f, i):
        """Store whether the bet on thread `f` was won, given the event `i` that closed the thread.

        Nothing is stored if the thread closed without an event.
        """
        if i is None:
            return
        won = self.graph.occurrences[i][1] == f.log_bet
        p = next((w for w, x in zip(f.remainder, f.children) if x[0] == f.log_bet), 0.5)
        self.bets_by_role[0] += 1
        self.bets_by_role[1] += won
        v = 0.5 * (1 - p) if won else -0.3 * p
        s = self.feel("pride" if won else "disappointment", abs(v), v, ME, i)
        self.store(
            "lived",
            0.25 + abs(v),
            kind="a_bet",
            facts=[self.event_at(f.i), self.event_at(i)],
            feel=s,
            valence=v,
            was_there=[bool(self.seen_by_partner.get(f.i, False)), self.present],
            thread=f.id,
            extra={"at": self.unit_name(f.log_bet), "won_the_bet": won},
        )

    # --- Inventing ---

    def value_of_idea(self, q, o):
        """Return the value of an event that may never have happened.

        If the event was never observed, it is 0.8 of the mean value of the same action by other agents, or 0
        if there is none.
        """
        u = self.graph.unit_index.get((q, o))
        if u is not None and self.freq.get(u):
            return self.value_of(u)
        vs = [self.value_of(k) for (_, b), k in self.graph.unit_index.items() if b == o and self.freq.get(k)]
        return 0.8 * float(np.mean(vs)) if vs else 0.0

    def impact(self, facts):
        """Return the impact of a scene on the agent, and the value of its ending.

        The impact is the sum of the largest rise or fall that leads to the ending, a term that peaks when
        exactly one transition is unusual, and a term for the agreement between the ending and the mood. It is
        reduced for transitions that the agent has already invented.
        """
        v = [self.value_of_idea(f[1], f[2]) for f in facts]
        end, before = v[-1], v[:-1] or [0.0]
        turns = max(end - min(before), max(before) - end)
        outside = 0.0
        already = 0
        for a, b in zip(facts, facts[1:]):
            u, w = self.graph.unit_index.get(tuple(a[1:])), self.graph.unit_index.get(tuple(b[1:]))
            l = self.graph.links.get((u, w))
            outside += 1 - min(1.0, 3 * (l["p"] if l and l["direct"] else 0.0))
            already += self.already_invented[(tuple(a[1:]), tuple(b[1:]))]
        return (
            (
                turns + 0.6 * math.exp(-(outside - 1) ** 2) + 0.4 * self.mood * end
            ) / (1 + 0.5 * already / max(1, len(facts) - 1)),
            end,
        )

    def _relative_impact(self, note):
        """Return an impact relative to the running mean of the stories invented so far, from 0.05 to 1."""
        n, m = self.impact_scale
        self.impact_scale = (n + 1, m + (note - m) / min(n + 1, 60))
        return max(0.05, min(1.0, 0.5 * note / max(0.2, self.impact_scale[1])))

    def _analogue(self, q, o):
        """Return a unit whose consequences can stand for those of (q, o), and the agent to substitute.

        If the event has occurred more than twice, this is its own unit and None. Otherwise it is the same
        action by another agent, chosen at random, and `q`.
        """
        u = self.graph.unit_index.get((q, o))
        if u is not None and self.freq.get(u, 0) > 2:
            return u, None
        us = [
            k
            for (a, b), k in self.graph.unit_index.items()
            if b == o and self.freq.get(k, 0) > 2 and a not in (ME, MIRROR)
        ]
        return (us[int(self.rng.integers(len(us)))], q) if us else (None, None)

    def _follow_causes_back(self, q, o, n):
        """Return what would follow from (q, o), up to `n` steps ahead, with `q` replacing its analogue."""
        u, is_new = self._analogue(q, o)
        if u is None:
            return []
        old = self.unit_name(u)[0]
        scene, _ = self._roll_forward(u, 0, "probability", n)
        return [(is_new if is_new and a == old else a, b) for _, a, b in scene]

    def invent(self, long_story=None, goes_up=None, how_many=14):
        """Invent a story: a usual beginning, one element out of place, and what would follow from it.

        Of `how_many` candidates, the one with the highest sum of impact on the agent and predicted liking of
        the partner is stored, whether or not the partner is present. To continue `long_story`, four times as
        many candidates start from where it stopped, its main character takes the element out of place, and
        `goes_up` sets the sign of the ending.
        """
        z = self.rng
        scenes = []
        ms = [
            m
            for m in self.episodes[-300:]
            if m.facts and self.judge_source(m) == "lived" and all(f[1] not in (MIRROR, ME) for f in m.facts)
        ]
        if len(ms) < 5 or not self.valence:
            return None
        us = [
            n
            for u, n in enumerate(self.graph.names)
            if n[0] not in (TC.CLOCK, MIRROR) and self.freq.get(u, 0) > 1 and not self._only_inside(u)
        ]
        who = in_order({q for q, _ in us if q != PARTNER} | {ME})
        that = in_order({(q == PARTNER, o) for q, o in us if o not in ("warned", "told")})
        thread = tuple(self.episodes[long_story["pieces"][-1]].facts[-1][1:]) if long_story else None
        for _ in range(how_many * (4 if long_story else 1)):
            # A usual beginning.
            a = max((ms[int(k)] for k in z.integers(0, len(ms), 3)), key=self.weight)
            start = thread or tuple(a.facts[0][1:])
            fs = [start] + self._follow_causes_back(*start, int(z.integers(0, 3)))
            q, o = (self._follow_causes_back(*fs[-1], 1) or [fs[-1]])[0]
            # The element out of place: another agent does what usually follows,
            if z.random() < 0.5 and q != PARTNER:
                q = who[int(z.integers(len(who)))]
            # or the same agent does something else.
            else:
                options = [b for p, b in that if p == (q == PARTNER)] or [b for _, b in that]
                o = (
                    options[int(z.integers(len(options)))]
                    if z.random() < 0.7
                    else that[int(z.integers(len(that)))][1]
                )
            if long_story and q != PARTNER:
                q = long_story["who"]
            fs += [(q, o)] + self._follow_causes_back(q, o, int(z.integers(1, 3)))
            fs = [f for j, f in enumerate(fs) if j == 0 or f != fs[j - 1]]
            if len(fs) < 2 or long_story and not any(q == long_story["who"] for q, _ in fs[1:]):
                continue
            note, end = self.impact([(0,) + f for f in fs])
            if goes_up is not None and (end > 0.1) != goes_up:
                continue
            scenes.append(
                (
                    note,
                    end,
                    fs,
                    a.id,
                    self._situation_features(
                        *fs[-1],
                        {
                            "is fiction": 1,
                            "moves me": min(1.0, 0.5 * abs(note)),
                            "ends well": end > 0.1,
                            "never seen": self.is_strange([(0,) + f for f in fs]),
                            "about me": any(q == ME for q, _ in fs),
                            "partner asks about this": self.interest.get("a_story", 0.0),
                        },
                    ),
                )
            )
        if not scenes:
            return None
        listener = self.beliefs.reaction_probabilities(np.array([c[4] for c in scenes]))[0]
        note, end, fs, origin_id, _ = scenes[
            int(np.argmax([c[0] + PARTNER_WEIGHT * p for c, p in zip(scenes, listener)]))
        ]
        t = self.t - int(z.integers(60, 600))
        scene = []
        for f in fs:
            scene.append((t,) + tuple(f))
            t += int(z.integers(2, 15))
        self.already_invented.update(zip(fs, fs[1:]))
        return self.imagine(
            "invent",
            scene,
            math.copysign(self._relative_impact(note), end if abs(end) > 0.05 else 1.0),
            extra={"from": origin_id, "impossible": self.is_impossible(scene), "end": round(end, 2)},
        )

    def is_impossible(self, facts):
        """Return whether the scene contains an event that the agent has never observed."""
        return any(not self.freq.get(self.graph.unit_index.get(tuple(f[1:]))) for f in facts)

    def is_strange(self, facts):
        """Return whether the scene contains a never-observed event other than a manner or a reaction.

        Manners of speaking and reactions do not count, because any character may lie or like what it hears.
        """
        return self.is_impossible([f for f in facts if f[2] not in MANNER_EVENTS + REACTIONS])

    def dream(self):
        """Compose a dream by joining the ends of two episodes, without regard to causal order.

        The first is the episode of greatest weight of the day. The second is an older one with the same
        emotion, or another of the strongest of the day.
        """
        today = sorted(
            (
                m
                for m in self.episodes[-250:]
                if m.t >= (self.day_stories[-1].since if self.day_stories else 0)
                and m.feel
                and m.kind != "dream"
            ),
            key=self.weight,
        )[-6:]
        if len(today) < 2:
            return None
        a = today[-1]
        old_items = [m for m in self.episodes[:-250] if m.feel and m.feel["name"] == a.feel["name"]][-30:]
        b = (
            old_items[int(self.rng.integers(len(old_items)))]
            if old_items and self.rng.random() < 0.5
            else today[int(self.rng.integers(len(today) - 1))]
        )
        fs = [tuple(f[1:]) for f in a.facts[-2:]] + [tuple(f[1:]) for f in b.facts[-2:]]
        t = self.t
        return self.imagine(
            "dream",
            [(t + k,) + f for k, f in enumerate(fs)],
            0.5 * (a.valence + b.valence) or 0.2,
            extra={"from": a.id, "feeling_now": a.feel["name"]},
        )
