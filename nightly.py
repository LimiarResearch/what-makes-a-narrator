"""Nightly consolidation: the agent generates the narrative of the day, which changes its behaviour.

The narrative starts from the episode that moved the agent most, goes back through its causes to a beginning
that needs no explanation, and forward to its outcome. It adds what happened with the partner, what was only
imagined, what was learned and what the agent wants for the next day.

The narrative has four effects. The episodes that entered it are strengthened and those left out are weakened;
its tone shifts the mood in which the agent wakes up; regret becomes a goal, such as warning earlier; and the
self-model is estimated from the acts that are still remembered.
"""

import collections
import numpy as np
from world import DAY, ME, PARTNER
from acting import IN_GOOD_FAITH
from partner_model import IX


class DayStory:
    __slots__ = (
        "day",
        "since",
        "t",
        "parts",
        "valence",
        "learned",
        "wished",
        "want",
        "with_partner",
        "feelings",
        "current_regime",
        "dropped_at",
        "tomorrow",
    )

    def __init__(self, **k):
        for n in self.__slots__:
            setattr(self, n, k.get(n))


class Nightly:
    def _init_nightly(self):
        self.day_stories = []
        self.self_model = {}
        self.past_selves = []

    def sleep_and_consolidate(self):
        """Run the consolidation of the night, in a fixed order.

        Causes, reactions, conditional links, values, the source criterion and the events attributed to the
        agent itself are revised first. The narrative of the day follows, with its effects, and then the day
        episode, the partner model and the self-model.
        """
        self.graph.reconsider()
        self._reread_the_reactions()
        self._search_when()
        self._revalue()
        self._calibrate_criterion()
        self._review_who_follows_me()
        h = self.tell_day()
        self.day_stories.append(h)
        if "story" not in self.without:
            self._feed_back(h)
        self._close_day(h)
        self.refit_beliefs()
        self.self_model = self.who_am_i() if "self_idea" not in self.without else {}
        self.past_selves.append(self.self_model)

    # --- Narrative of the day ---

    def tell_day(self):
        """Compose the narrative of the day from the episodes stored since the agent woke up."""
        today = [m for m in self.episodes[-400:] if m.t >= self.woke_at]
        lived = [m for m in today if m.facts and self.judge_source(m) == "lived" and m.kind != "held_back"]
        parts = []
        used_ones = set()

        def put(role, m):
            if m is not None and m.id not in used_ones:
                used_ones.add(m.id)
                parts.append((role, m.id))
        if lived:
            # Events at the centre of the last six narratives are no longer news and weigh less.
            already = collections.Counter(
                tuple(self.episodes[i].facts[-1][1:])
                for x in self.day_stories[-6:]
                for p, i in x.parts
                if p == "apex"
            )
            peak_episode = max(
                [m for m in lived if m.kind != "question"] or lived,
                key=lambda m: self.weight(m) / (1 + 0.6 * already[tuple(m.facts[-1][1:])]),
            )
            behind, m = [], peak_episode
            for _ in range(4):  # back through the causes
                previous = [
                    p
                    for p in lived
                    if p.t <= m.t
                    and p.id != m.id
                    and p.id not in {x.id for x in behind}
                    and tuple(p.facts[-1]) in [tuple(f) for f in m.facts[:-1]]
                ]
                if not previous:
                    break
                m = max(previous, key=lambda p: p.t)
                behind.append(m)
            for m in reversed(behind):
                put("came from", m)
            put("apex", peak_episode)
            m = peak_episode
            for _ in range(2):  # forward to the outcome
                deps = [
                    p
                    for p in lived
                    if p.id not in used_ones
                    and p.t >= m.t
                    and tuple(m.facts[-1]) in [tuple(f) for f in p.facts[:-1]]
                ]
                if not deps:
                    break
                m = min(deps, key=lambda p: p.t)
                put("led to", m)
            put(
                "with you",
                max(
                    (m for m in lived if m.kind == "act" and m.id not in used_ones),
                    key=self.weight,
                    default=None,
                ),
            )
            put("turning point", next((m for m in lived if m.kind == "turning point"), None))
            put(
                "but",
                max(
                    (m for m in lived if m.id not in used_ones and m.valence * peak_episode.valence < -0.02),
                    key=self.weight,
                    default=None,
                ),
            )
        ideas = [
            m
            for m in today
            if m.id not in used_ones
            and self.judge_source(m) == "imagined"
            and (m.kind in ("fear", "hope", "rework", "invent", "dream") or "instead" in m.extra)
        ]
        thread = lived and peak_episode.thread
        # Imagined scenes about the thread of the central episode have priority.
        put(
            "inside myself",
            max(
                ideas,
                key=lambda m: self.weight(m) + (0.6 if thread and m.thread == thread else 0.0),
                default=None,
            ),
        )
        if any(m.kind == "held_back" for m in today):
            put("held_back", next(m for m in reversed(today) if m.kind == "held_back"))
        s = [x for x in self.feelings[-400:] if x["t"] >= self.woke_at]
        end = [m.valence for m in lived[-5:]]
        valence = (
            0.6 * (self.episodes[next(i for p, i in parts if p == "apex")].valence if lived else 0.0)
            + 0.4 * (float(np.mean(end)) if end else 0.0)
        )
        recent_acts = [a for a in self.acts[-80:] if a["t"] >= self.woke_at]
        tone_counts = collections.Counter(
            "well" if (a["tone"] or 0) > 0 else "bad" if (a["tone"] or 0) < 0 else "nothing"
            for a in recent_acts
        )
        new_links = sorted(
            (
                (l["p"], a, b)
                for (a, b), l in self.graph.links.items()
                if l["born"] >= self.woke_at
                and l["direct"]
                and self.unit_name(a)[0] not in ("clock", ME)
                and self.unit_name(b)[0] != ME
            ),
            reverse=True,
        )[:3]
        return DayStory(
            day=self.woke_at // DAY,
            since=self.woke_at,
            t=self.t,
            parts=parts,
            valence=round(float(max(-1, min(1, valence))), 2),
            learned=[(self.unit_name(a), self.unit_name(b), round(p, 2)) for p, a, b in new_links],
            with_partner=dict(tone_counts),
            feelings=collections.Counter(x["name"] for x in s),
            current_regime=self.current_regime.id,
            want=[],
            dropped_at=[],
            tomorrow=self.tomorrow(),
        )

    # --- Effects of the narrative ---

    def _feed_back(self, h):
        """Apply the effects of the narrative `h` on memory, mood and goals."""
        in_story = {i for _, i in h.parts}
        for m in self.episodes[-400:]:
            if m.t < self.woke_at:
                continue
            if m.id in in_story:
                self.retrieve(m, 2.0)
                m.encoding_strength = min(1.5, m.encoding_strength + 0.15)
            else:
                m.encoding_strength *= 0.8
        if "appraisal" not in self.without:
            self.mood += 0.2 * (h.valence - self.mood)
        if "goals" not in self.without:
            h.dropped_at = self._drop_goals()
            self._review_project()
            h.want = self._form_goals()

    def _drop_goals(self):
        """Drop the goals that have expired or have been tried enough, and return those that were used.

        A goal to find out what the partner likes is tried enough after three uses. So is a goal to warn
        earlier if fewer than 40% of its uses succeeded. When a goal to find out is dropped after being used,
        the belief that resulted about the partner's taste, if any, is stored as an episode.
        """
        dropped = [
            w
            for w in self.goals
            if (
                w["uses"] >= 3
                and (w["kind"] == "find_out" or w["kind"] == "warn" and w["gave"] / w["uses"] < 0.4)
            )
            or self.t - w["until"] > 0
        ]
        self.goals = [w for w in self.goals if w not in dropped]
        for w in dropped:
            if w["kind"] == "find_out" and w["uses"]:
                b, _ = self.beliefs.of_agent(self.encode(w["topic"]))
                w["could_say"] = (
                    "likes_hearing_of" if b > 0.08 else "dislikes_hearing_of" if b < -0.08 else None
                )
                if w["could_say"]:
                    latest = next(
                        m
                        for m in reversed(self.episodes)
                        if m.kind == "act" and self._is_about(w, m.facts[0][1], m.extra["how"] == "fiction")
                        or m.id == 0
                    )
                    self.store(
                        "lived",
                        0.7,
                        kind="found out",
                        facts=list(latest.facts[:1]),
                        feel=self.feel(
                            "joy" if b > 0 else "disappointment", 0.3, 0.3 if b > 0 else -0.2, PARTNER
                        ),
                        valence=0.3 if b > 0 else -0.2,
                        extra={
                            "topic": w["topic"],
                            "could_say": w["could_say"],
                            "uses": w["uses"],
                            "gave": w["gave"],
                        },
                    )
        return [w for w in dropped if w["uses"]]

    def _form_goals(self):
        """Form new goals from imagined corrections, negative acts and gaps in the partner model.

        - warn: warn earlier about an event, if the warnings imagined for it in the last two days had a mean
          gain of at least 0.3. At most two are formed per night.
        - refrain: avoid a trait shared by negative acts of the day (one act is enough for lying, two for the
          others). At most one per night.
        - find_out: see `_what_i_do_not_know_about_partner`.
        """
        new_ones = []
        reworked = collections.defaultdict(list)
        for m in self.episodes[-600:]:
            if m.kind == "rework" and self.t - m.t < 2 * DAY:
                reworked[m.extra["u"]].append(m)
        for u, ms in sorted(reworked.items(), key=lambda z: -sum(m.extra["gain"] for m in z[1]))[:2]:
            g = float(np.mean([m.extra["gain"] for m in ms]))
            k = float(np.median([m.extra["minute"] for m in ms]))
            if g < 0.3:
                continue
            w = next((w for w in self.goals if w["kind"] == "warn" and w["u"] == u), None)
            if w:
                w["until"] = self.t + self.days_until(4) * DAY
                w["minute"] = 0.5 * (w["minute"] + k)
            else:
                w = {
                    "kind": "warn",
                    "u": u,
                    "minute": k,
                    "strength": round(min(0.4, 0.5 * g), 2),
                    "cause": ms[-1].id,
                    "born": self.t,
                    "until": self.t + self.days_until(4) * DAY,
                    "uses": 0,
                    "gave": 0,
                }
                self.goals.append(w)
                new_ones.append(w)
        # Negative acts of the day, provided that they are still remembered.
        hurt = [
            m
            for m in self.episodes[-400:]
            if m.kind == "act" and m.t >= self.woke_at and m.valence < -0.3 and self.strength(m) > 0.05
        ]
        for n in ("is lie", "told this today", "spoke recently", "spoke a lot", "is fiction"):
            j = IX[n]
            recent_acts = [m for m in hurt if m.extra["x"][j] > 0.5]
            if (
                len(recent_acts) >= (1 if n == "is lie" else 2)
                and not any(w["kind"] == "refrain" and w["feature"] == n for w in self.goals)
            ):
                w = {
                    "kind": "refrain",
                    "feature": n,
                    "strength": 0.3,
                    "cause": recent_acts[-1].id,
                    "born": self.t,
                    "until": self.t + self.days_until(3) * DAY,
                    "uses": 0,
                    "gave": 0,
                }
                self.goals.append(w)
                new_ones.append(w)
                break
        w = self._what_i_do_not_know_about_partner()
        if w:
            self.goals.append(w)
            new_ones.append(w)
        return new_ones

    def _what_i_do_not_know_about_partner(self):
        """Return a goal to find out whether the partner likes to hear about a service, or None.

        Of the services frequent in the threads of the last three days, it is the one about which the partner
        model is most uncertain. No such goal is formed in the first four days, outside the usual regime or
        while another one is open.
        """
        if (
            self.current_regime.kind != "usual"
            or self.t < 4 * DAY
            or any(w["kind"] == "find_out" for w in self.goals)
        ):
            return None
        n = collections.Counter(
            m.facts[-1][1] for m in self.episodes[-500:] if m.kind == "thread" and self.t - m.t < 3 * DAY
        )
        played = {
            m.extra["topic"]
            for m in self.episodes[-3000:]
            if m.kind == "found out" and self.t - m.t < 8 * DAY
        }
        options = [
            (self.beliefs.of_agent(self.encode(q))[1] * min(1.0, k / 6), q)
            for q, k in n.items()
            if q not in (PARTNER, ME, "clock") and q not in played and k >= 3
        ]
        if not options:
            return None
        d, q = max(options)
        return (
            {
                "kind": "find_out",
                "topic": q,
                "strength": 0.3,
                "cause": None,
                "born": self.t,
                "until": self.t + self.days_until(2) * DAY,
                "uses": 0,
                "gave": 0,
                "doubt": round(d, 2),
            }
            if d > 0.4
            else None
        )

    # --- The self-model ---

    def who_am_i(self):
        """Estimate what the agent believes about itself, only from what it remembers.

        The self-model is not computed from the log of the acts and may be wrong. It affects behaviour: the
        manners that the agent believes to be its own weigh in the choice of the next acts (acting.py).
        """
        acts = [(m, self.strength(m)) for m in self.episodes if m.kind == "act"]
        acts = [(m, w) for m, w in acts if w > 0.05]
        tot = sum(w for _, w in acts) or 1.0
        motive, how = collections.Counter(), collections.Counter()
        well = 0.0
        for m, w in acts:
            motive[m.extra["motive"]] += w / tot
            how[IN_GOOD_FAITH.get(m.extra["how"], m.extra["how"])] += w / tot
            well += w / tot * (m.valence > 0)
        has_feeling = collections.Counter()
        for m in self.episodes[-1500:]:
            if m.feel and m.kind not in ("invent", "dream"):
                has_feeling[m.feel["name"]] += self.strength(m) * self.emotional_force(m)
        # The manners of the previous self-model keep half of the weight, so that it changes gradually.
        if self.past_selves:
            how = collections.Counter(
                {
                    k: 0.5 * self.past_selves[-1]["how"].get(k, 0.0) + 0.5 * how[k]
                    for k in dict.fromkeys([*how, *self.past_selves[-1]["how"]])
                }
            )
        t = sum(has_feeling.values()) or 1.0
        z = self.beliefs.snapshot()
        z = {n if isinstance(n, str) else self.name_of(n[1]): v for n, v in z.items()}
        vs = sorted(
            (
                (v, self.unit_name(u))
                for u, v in self.valence.items()
                if self.freq.get(u, 0) > 8 and self.unit_name(u)[0] not in ("clock", ME)
            ),
            key=lambda x: x[0],
        )
        return {
            "t": self.t,
            "motives": {k: round(v, 2) for k, v in motive.most_common()},
            "how": {k: round(v, 2) for k, v in how.most_common()},
            "works_out": round(well, 2),
            "became": {k: round(v / t, 2) for k, v in has_feeling.most_common(6)},
            "dislikes": [(n, round(v, 2)) for v, n in vs[:3]],
            "likes_when": [(n, round(v, 2)) for v, n in vs[::-1][:3]],
            "about_partner": z,
            "attention": round(self.attention, 2),
            "mood": round(self.mood, 2),
        }
