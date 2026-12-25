"""Act selection: whether to speak, about what and in which manner, and the reason for each act.

At each moment the agent chooses between silence and the utterances prompted by the content of its workspace:
a warning about an open thread, or an episode told as a report or as fiction, with or without the emotion
felt. Silence is the default, because speaking has a cost. An utterance is made only if the partner is present
and if its predicted value exceeds that cost.

The value of an utterance is a sum of terms, among them the reaction predicted by the partner model
(partner_model.py). That model is refitted every night from the acts still in memory, each weighted by its
remaining strength.

The reason for an act is not reconstructed afterwards. It is the largest term of the decision, stored with the
act together with the expected reaction and the runner-up option. The reactions of the partner are later
attributed to acts through the learned causal links, and each act is stored as an episode with its outcome.
"""

import math
import numpy as np
from world import DAY, ME, PARTNER
from partner_model import CURIOSITY, IX, N, VERB_COL, AGENT_COL, Beliefs, Hastening
from appraisal import INNATE, TONES

HALF_STRENGTH = 0.05  # Memory strength at which a remembered act has half of the maximum weight.
# Time constant of recency and lifetime of an unanswered question, in minutes.
HOUR, IN_THE_AIR = 60.0, 30
SELF_PULL = 0.3  # Weight of the self-model in the choice of the manner of speaking.
# Kinds of episode that are not candidates for telling (finished long stories are added separately).
NOT_STORIES = (
    "act",
    "turning point",
    "held_back",
    "question",
    "found out",
    "day",
    "phase",
    "rehearse",
    "plan",
    "bet",
    "what_if",
    "long story",
    "saw_itself",
    "life",
    "project",
)
# False reports made in good faith: for the agent itself, they are reports of lived events.
IN_GOOD_FAITH = {"confabulation": "as lived", "altered memory": "as lived"}
TO_THE_PARTNER = {(ME, "warned"), (ME, "told")}  # Acts addressed to the partner.


class Acting:
    def _init_acting(self, seed):
        # Partner model, and model of how much a warning shortens a wait.
        self.beliefs, self.effect = (
            f(*x, "guess" in self.also)
            for f, x in ((Beliefs, (np.random.default_rng(seed * 7 + 5),)), (Hastening, ()))
        )
        self.acts, self.pending, self.my_marks, self.goals, self.held_back = [], [], [], [], -999
        self.tones_heard = []
        self.last_utterance_at, self.asked_at = -999, None
        self.got_angry = -999
        self.plan_of_day = None
        self.bets_by_role = [0, 0]

    def can_say(self, o):
        """Return whether option `o` can be expressed; always true without language (see narrator.py)."""
        return True

    def _told_today(self, q, o):
        """Return the saturating count n / (n + 1) of today's utterances on this topic.

        If `q` is None, today's utterances told as fiction are counted instead. The option "guess" (earlier
        versions only) uses 1 - 0.6 ** n.
        """
        n = sum(
            1
            for a in self.acts[-30:]
            if a["t"] >= self.woke_at
            and (
                a.get("fiction_told")
                if q is None
                else not a.get("fiction_told") and tuple(a["topic"][-1][1:]) == (q, o)
            )
        )
        return 1 - 0.6 ** n if "guess" in self.also else n / (n + 1)

    def _state_features(self, recency):
        """Return the features shared by all the options of the moment.

        They are the recency of the last utterance, the saturating count n / (n + 3) of today's utterances,
        and the recency of the partner's last strongly negative reaction.
        """
        # Option "guess" (earlier versions only): these constants are the ones that the simulator uses for the
        # partner's fatigue.
        if "guess" in self.also:
            n = sum(math.exp(-(self.t - a["t"]) / 240) for a in self.acts[-20:])
            return {
                "spoke recently": recency,
                "spoke a lot": 1 - 0.75 ** n,
                "partner got angry recently": math.exp(-(self.t - self.got_angry) / 45),
            }
        n = sum(1 for a in self.acts[-40:] if a["t"] >= self.woke_at)
        return {
            "spoke recently": recency,
            "spoke a lot": n / (n + 3),
            "partner got angry recently": math.exp(-(self.t - self.got_angry) / HOUR),
        }

    def _situation_features(self, q, o, k):
        """Return the feature vector of a candidate utterance, as used by the partner model.

        `q` and `o` are the actor and the action of its main event. `k` maps feature names to values; the
        features that it does not contain are zero.
        """
        x = np.zeros(N + 2)
        x[VERB_COL], x[AGENT_COL] = self.encode(o), self.encode(q)
        for n, v in k.items():
            x[IX[n]] = v
        return x

    # --- Available options ---

    def _wait_without_me(self, f):
        """Predict the course of open thread `f` if the agent stays silent.

        Return its expected tension, averaged over the next hour, and the probability that it ends by itself
        within 5 minutes.
        """
        T = sum(p for _, p, _, _ in f.children)
        r = lambda k: sum(
            p * (
                1
                - float(
                    G[
                        min(
                            max(
                                (
                                    (self.presence_minutes - f.presence_minutes_at_open)
                                    if pr
                                    else (self.t - f.t0)
                                )
                                + k
                                + f.mine,
                                0,
                            ),
                            120,
                        )
                    ]
                )
            )
            for _, p, G, pr in f.children
        )
        s0 = max(1e-6, r(0))
        return (
            sum(
                min(1.0, r(k) / s0) * f.value_of * (0.25 + max(0.0, 2 * (1 - r(k) / T) - 1))
                for k in range(1, 61, 10)
            ) / 6,
            1 - min(1.0, r(5) / s0),
        )

    def _tones_of(self, xs):
        """Return the predicted tone of the reaction to each option and the value of trying again.

        In the usual regime, the tone is that of the partner model and the second value is zero. In another
        regime, the tone is the mean tone of the regime plus the differences that the partner model predicts
        between the options, scaled by the share of the usual positive reactions that remains. The second
        value is then the gain expected if the regime is already over, times the probability that it is.
        """
        now = self.beliefs.predict_tone_today(xs)
        if self.current_regime.kind == "usual":
            return now, 0 * now
        phase = (
            np.full(len(xs), self.phase_tone)
            + (0.0 if self.with_scaffold else self.still_listens() * (now - now.mean()))
        )
        return phase, self.ended() * (now - phase)

    def _consider_warning(self, f, recency):
        q, o = self.unit_name(f.u)
        x = self._situation_features(
            q,
            o,
            {
                "warning": 1,
                "moves me": f.value_of,
                "overdue": f.late,
                "novelty": self.partner_missed_it(f),
                "partner asks about this": self.interest.get(q, 0.0),
                "told this today": self._told_today(q, o),
                **self._state_features(recency),
            },
        )
        (tone,), (retry_value,) = self._tones_of(x[None])
        pulls, alone = self._wait_without_me(f)
        listens = self.partner_listening()
        parts = {
            "thread": INNATE["waiting_weighs"] * pulls * self.effect.predict_tone() * listens,
            "please": tone,
            "try": retry_value,
            "longing": INNATE["alone"] * self.longing,
            "be myself": self._in_character("warning"),
        }
        if "guess" not in self.also:
            parts["experiment"] = CURIOSITY * float(self.beliefs.would_teach(x[None])[0]) * listens
        for w in self.goals:
            if (
                (
                    w["kind"] == "warn"
                    and w["u"] == f.u
                    and self.presence_minutes - f.presence_minutes_at_open >= w["minute"]
                )
                or self._is_about(w, q, False)
                or w["kind"] == "be" and w["manner"] == "warning"
            ):
                parts["decided"] = w["strength"] * listens
        return {
            "kind": "warned",
            "topic": [self.event_at(f.i)],
            "x": x,
            "terms": parts,
            "thread": f.id,
            "how": "warning",
            "waited": self.t - f.t0,
            "by_itself": alone,
        }

    def _options_to_tell(self, m, recency, asked_at):
        """Return the options for telling episode `m`: as a report or as fiction, with or without emotion.

        An episode judged lived can only be reported. An episode judged imagined can be told as fiction or, if
        it is not set in the future, as a report, which is then a lie. A long story is always fiction. Fiction
        carries no news, so its novelty is zero and its value depends on other features.
        """
        long_story = m.kind == "long story"
        facts = self.whole_long_story(m) if long_story else m.facts
        i_know = "imagined" if long_story else self.judge_source(m)
        q, o = facts[-1][1:]
        passed = not long_story and facts[-1][0] <= self.t
        options = []
        already_today = {False: self._told_today(q, o), True: self._told_today(None, None)}
        common = self._situation_features(
            q,
            o,
            {
                "moves me": m.feel["strength"] if m.feel else 0.0,
                "novelty": 0.0 if m.told_at else 1.0 if i_know == "imagined" else self.novelty(facts),
                "long ago": min(1.0, (self.t - m.t) / DAY),
                "ends well": self.value_of_idea(q, o) > 0.1,
                "never seen": self.is_strange(facts),
                "about me": any(f[1] == ME for f in facts),
                **self._state_features(recency),
            },
        )
        # Urgency to tell: the strength of the emotion, with a decay time constant of one day; for a finished
        # long story, its number of parts.
        urgency = (
            0.0
            if m.told_at or not m.feel
            else INNATE["relief"] * (
                len(m.contained) * min(1.0, self.strength(m))
                if long_story
                else m.feel["strength"] * math.exp(-(self.t - m.t) / DAY)
            )
        )
        for fiction in ((False,) if i_know == "lived" else (True, False) if passed else (True,)):
            for felt in ((False, True) if m.feel and not long_story else (False,)):
                x = common.copy()
                x[IX["is fiction"]] = fiction
                x[IX["novelty"]] *= not fiction
                x[IX["told this today"]] = already_today[fiction]
                x[IX["is lie"]] = i_know == "imagined" and not fiction
                x[IX["says what it felt"]] = felt
                x[IX["partner asks about this"]], x[IX["partner asked"]] = self.of_this(facts, fiction, felt)
                options.append(
                    {
                        "kind": "told",
                        "episode": m.id,
                        "long story": long_story,
                        "topic": list(facts),
                        "x": x,
                        "fiction_told": fiction,
                        "felt": felt,
                        "appraisal": m.feel["name"] if m.feel else None,
                        "i_know": i_know,
                        "source": m.source,
                        "how": "fiction"
                        if fiction
                        else "lie"
                        if i_know == "imagined"
                        else "confabulation"
                        if m.source != "lived"
                        else "altered memory"
                        if "used_to_be" in m.extra
                        else "as lived",
                    }
                )
        listens = self.partner_listening()
        X = np.array([o["x"] for o in options])
        thirst = CURIOSITY * self.beliefs.would_teach(X) * listens if "guess" not in self.also else None
        for k, (o, tone, retry_value) in enumerate(zip(options, *self._tones_of(X))):
            o["terms"] = {
                "please": tone,
                "unburden": urgency * (1.0 if o["felt"] else 0.5),
                "try": retry_value,
                "longing": INNATE["alone"] * self.longing,
                "be myself": self._in_character(o["how"]),
            }
            if thirst is not None:
                o["terms"]["experiment"] = float(thirst[k])
            # After a question, an option is rewarded for answering what was asked.
            if asked_at:
                o["terms"]["was_asked"] = 0.3 * o["x"][IX["partner asked"]]
            for w in self.goals:
                if (
                    self._is_about(w, q, o["fiction_told"]) and not m.told_at
                    or w["kind"] == "be" and w["manner"] == self._manner_of(o["how"])
                ):
                    o["terms"]["decided"] = w["strength"] * listens
            # The agent had already planned to tell this episode in this way (imagination.py).
            if (
                self.plan_of_day
                and self.plan_of_day["episode"] == m.id
                and self.plan_of_day["fiction_told"] == o["fiction_told"]
            ):
                o["terms"]["decided"] = max(o["terms"].get("decided", 0.0), 0.25 * listens)
        return options

    @staticmethod
    def _is_about(w, q, fiction):
        """Return whether goal `w` is to learn the partner's interest in `q`; fiction does not serve it."""
        return w["kind"] == "find_out" and w["topic"] == q and not fiction

    def _what_to_tell(self):
        """Return the episodes that are candidates for telling, lived or imagined.

        Episodes of the last three days are scored by their weight in memory, their novelty for the partner
        and the partner's estimated taste, with a factor of 2 if they serve a goal. The six best judged lived
        and the six best judged imagined are kept. The latest finished long story that has not been told and
        the episode planned for the day are added.
        """
        c = self.encode
        ms = [
            (
                self.weight(m) * (
                    0.05 + (not m.told_at and self.novelty(m.facts))
                ) * self.beliefs.taste_for(c(m.facts[-1][2]), c(m.facts[-1][1])) * (
                    2.0 if any(self._is_about(w, m.facts[-1][1], False) for w in self.goals) else 1.0
                ),
                m.id,
                self.judge_source(m),
            )
            for m in self.episodes[-150:]
            if self.t - m.t < 3 * DAY
            and len(m.told_at) < (2 if m.kind in ("thread", "turning point") else 1)
            and m.kind not in NOT_STORIES
        ]
        ids = [
            i for source in ("lived", "imagined") for _, i, o in sorted(x for x in ms if x[2] == source)[-6:]
        ]
        p = self.plan_of_day
        ids += [o["episode"] for o in self.long_stories[-3:] if not self.episodes[o["episode"]].told_at][-1:]
        if p and p["episode"] not in ids and not self.episodes[p["episode"]].told_at:
            ids.append(p["episode"])
        return [self.episodes[i] for i in ids]

    def _in_character(self, how):
        """Return the value term that favours the manners that the self-model attributes to the agent.

        It is `SELF_PULL` times (share - 0.25), where share is the frequency of the manner in the self-model
        and 0.25 its value for four equally frequent manners. It is zero without a self-model.
        """
        c = self.self_model.get("how") if "self_model" not in self.without else None
        return SELF_PULL * (c.get(IN_GOOD_FAITH.get(how, how), 0.0) - 0.25) if c else 0.0

    def _speaking_cost(self):
        self.recency = math.exp(-(self.t - self.last_utterance_at) / (45 if "guess" in self.also else HOUR))
        return (
            INNATE["speaking_costs"] * (1.5 - self.efficacy) * (
                1.3 - 0.3 * self.energy
            ) * (1 + 2 * self.recency)
            + INNATE["shrink"] * self.shrunk
        )

    def _urge_to_tell(self):
        """Return the workspace candidate for the best episode to tell, or None.

        Its salience is 0.3 plus the net value of the best option that can be put into words. There is no
        candidate if no option has a positive net value, on the first day, or within 5 minutes of the last
        utterance.
        """
        if "speech" in self.without or self.t < DAY or self.t - self.last_utterance_at < 5:
            return None
        self.passed["tell"] = self.clock
        c = self._speaking_cost()
        options = [o for m in self._what_to_tell() for o in self._options_to_tell(m, self.recency, False)]
        for o in sorted(options, key=lambda o: -sum(o["terms"].values())):
            v = sum(o["terms"].values()) - c
            if v <= 0:
                return None
            if self.can_say(o):
                return (0.3 + v, "something to tell", self.episodes[o["episode"]])

    def _choose(self):
        """Perform the best utterance prompted by the content of the workspace, or stay silent (return None).

        The partner must be present. The net value of an option is the sum of its terms minus the cost of
        speaking. A goal of refraining from a feature lowers the value of the options that have it; if this
        prevents an utterance, the restraint may be stored as an episode.
        """
        if not self.present or "speech" in self.without:
            return None
        t = self.t
        kind, x = self.scene.kind, self.scene.target
        cost = self._speaking_cost()
        recency = self.recency
        options = []
        asked_at = (
            self.asked_at is not None and t - self.asked_at <= (15 if "guess" in self.also else IN_THE_AIR)
        )
        if kind == "waiting for" and t - x.spoken > 20 and x.value_of > 0.15 and not x.mine:
            options.append(self._consider_warning(x, recency))
        elif kind in ("you asked", "remembering", "imagining", "longing", "something to tell"):
            # After a question, a new scene is invented with probability 0.15, which adds a candidate.
            if asked_at and "imagination" not in self.without and self.rng.random() < 0.15:
                self.invent()
            for m in (
                ([x] if len(x.told_at) < 3 and (x.kind not in NOT_STORIES or x.kind == "long story") else [])
                if kind in ("remembering", "imagining", "something to tell")
                else self._what_to_tell()
            ):
                options += self._options_to_tell(m, recency, asked_at)
        if not options:
            return None
        for o in options:
            o["net_value"] = sum(o["terms"].values()) - cost
            o["u"] = o["net_value"]
            for w in self.goals:
                if w["kind"] == "refrain" and o["x"][IX[w["feature"]]] > 0.5:
                    o["u"] -= w["strength"]
                    o["holds"] = w
        o = next((o for o in sorted(options, key=lambda o: -o["u"]) if o["u"] <= 0 or self.can_say(o)), None)
        # All options have a positive value, but none of them can be put into words.
        if o is None:
            return None
        if o["u"] <= 0:
            q = max(options, key=lambda o: o["net_value"])
            if q["net_value"] > 0.1 and "holds" in q and t - self.held_back > 120:
                self.held_back = t
                q["holds"]["uses"] += 1
                self.store(
                    "lived",
                    0.4,
                    kind="held_back",
                    facts=[tuple(q["topic"][-1])],
                    feel=self.feel("restraint", 0.3, 0.0, ME),
                    extra={"feature": q["holds"]["feature"], "net_value": round(float(q["net_value"]), 2)},
                )
            return None
        if "exploration" in self.also:
            o["explored"] = self._was_exploration(o, options)
        q = max(options, key=lambda o: o["net_value"])
        # The goal of refraining changed the choice: the option of highest net value was not performed.
        if "holds" in q and q is not o:
            q["holds"]["uses"] += 1
        o["could_have"] = next(
            (
                (p["how"], p.get("felt", False), round(p["u"], 2))
                for p in sorted(options, key=lambda p: -p["u"])
                if p is not o and p["u"] > 0
            ),
            None,
        )
        return self._perform(o, cost, asked_at)

    def _was_exploration(self, o, options):
        """Return whether act `o` was chosen because of today's random sample of the partner model.

        This is the case if the sample raised the predicted tone of `o` and if, with the point estimate in
        place of the sample, the agent would have chosen another option or silence. It is always False outside
        the usual regime, and also without the option "guess", because the sample then equals the point
        estimate.
        """
        if self.current_regime.kind != "usual":
            return False
        X = np.array([p["x"] for p in options])
        predict_tone_today, predict_tone = self.beliefs.predict_tone_today(X), self.beliefs.predict_tone(X)
        k = next(k for k, p in enumerate(options) if p is o)
        if predict_tone_today[k] <= predict_tone[k]:
            return False
        # An agent without language has no random generator for speech.
        u = np.array([p["u"] for p in options]) - predict_tone_today + predict_tone
        z = getattr(self, "z_speech", None)
        rng = z and z.bit_generator.state
        # The options ranked above `o` have already failed to be put into words.
        i_know = lambda p: p is o or (p["u"] <= o["u"] and self.can_say(p))
        q = next((options[j] for j in np.argsort(-u, kind="stable") if u[j] <= 0 or i_know(options[j])), None)
        # Restore the generator, so that this evaluation does not change later speech.
        if z:
            z.bit_generator.state = rng
        return q is not o or bool(u[k] <= 0)

    def _perform(self, o, cost, asked_at):
        t = self.t
        o.update(
            id=len(self.acts),
            t=t,
            cost=round(cost, 3),
            motive=max(o["terms"], key=o["terms"].get),
            cause=self.beliefs.what_weighed(o["x"]),
            tone=None,
            expected=round(float(self.beliefs.predict_tone(o["x"][None])[0]), 2),
            was_asked=asked_at,
            regime=self.current_regime.kind,
        )
        o["terms"] = {k: round(float(v), 3) for k, v in o["terms"].items()}
        # An act chosen in order to learn about the partner is not attributed to a remembered act.
        if o["motive"] == "experiment":
            o["cause"] = o["cause"][:2] + (None,)
        self.acts.append(o)
        self.pending.append(o)
        self.my_marks.append(o["kind"])
        self.last_utterance_at = t
        self.energy = max(0.2, self.energy - 0.02)
        # Telling is a retrieval and strengthens the episode, even if it is a lie; half as much if it is told
        # as fiction.
        if o["kind"] == "told":
            m = self.episodes[o["episode"]]
            m.told_at.append(t)
            self.retrieve(m, 1.0 if not o["fiction_told"] else 0.5)
            self.asked_at = None
            self.plan_of_day = (
                None if self.plan_of_day and self.plan_of_day["episode"] == m.id else self.plan_of_day
            )
        else:
            f = next(f for f in self.threads if f.id == o["thread"])
            f.spoken = t
            f.acts.append(o["id"])
        witnessed = [
            self.seen_by_partner.get(self.place.get((self.graph.unit_index.get(tuple(f[1:])), f[0])))
            and tuple(f) not in self.told_to_partner
            for f in o["topic"]
        ]
        o["with_partner"] = (
            sum(map(bool, witnessed))
            if o.get("i_know", "lived") == "lived"
            and all(e or self.partner_knows(f) == 1 for e, f in zip(witnessed, o["topic"]))
            and o["motive"] != "thread"
            else 0
        )
        for f in o["topic"]:
            self.told_to_partner[tuple(f)] = t
        return {
            "topic": [tuple(f) for f in o["topic"]],
            "tale": o["kind"] == "told",
            "fiction_told": o.get("fiction_told", False),
            "felt": o.get("felt", False),
            "act": o["id"],
        }

    # --- Outcomes of the agent's acts ---

    def _whose_was_it(self, i):
        """Attribute a reaction of the partner (event `i`) to one of the agent's acts.

        Return the act, or None, and whether the attribution is uncertain. Proximity in time is not
        sufficient. Under the learned causal links (event_graph.py), the agent's acts must be together at
        least as probable as all other known causes together, and at least as probable as the absence of a
        known cause; the most probable act is then returned. Otherwise the attribution is uncertain if the
        absence of a known cause is more probable than the other known causes.
        """
        causes, nothing = self.graph.cause_of(i)
        own_causes = [c for c in causes if self.unit_name(c[1]) in TO_THE_PARTNER]
        own, all_of_them = sum(c[0] for c in own_causes), sum(c[0] for c in causes)
        of_others = all_of_them - own
        if own_causes and own >= max(nothing, of_others):
            a = next(
                (
                    a
                    for a in reversed(self.acts)
                    if a["t"] == own_causes[0][2] - 1 and a["kind"] == self.unit_name(own_causes[0][1])[1]
                ),
                None,
            )
            if a is not None:
                return a, False
        return None, nothing > of_others

    def _hear_the_tone(self, what, i):
        """Process a reaction of the partner and return the emotion that it causes, or None.

        The reaction is assigned to the act to which it is attributed. If the attribution is uncertain, all
        pending acts are marked as uncertain: they count neither as well received nor as unanswered.
        """
        a, in_doubt = self._whose_was_it(i)
        self.tones_heard.append([i, a["id"] if a else None])
        if in_doubt:
            for p in self.pending:
                p["doubt"] = True
        return (
            self._on_reaction(what, i, a=a)
            if a is not None and a["tone"] is None and any(p is a for p in self.pending)
            else None
        )

    def _reread_the_reactions(self):
        """Attribute the partner's recent reactions again, with the causal links known today.

        This runs every night over the window of the event graph (three weeks). A reaction without an act may
        be assigned to one, and a reaction assigned to an act may be withdrawn from it; the episodes of these
        acts are changed accordingly.
        """
        since = self.t - self.graph.window_start * DAY
        memories_of = {
            m.extra["act"]: m
            for m in self.episodes
            if m.kind == "act" and not m.extra["later"] and m.t >= since - 60
        }
        for x in self.tones_heard:
            i, was = x
            if self.graph.occurrences[i][0] < since:
                continue
            a, in_doubt = self._whose_was_it(i)
            e = a["id"] if a else None
            what = self.unit_name(self.graph.occurrences[i][1])[1]
            if e == was:
                continue
            if was is not None and was in memories_of and self.acts[was].get("reaction_at") == i:
                self._understood_as(self.acts[was], memories_of[was], None, None, in_doubt)
            if e is not None and e in memories_of and a["tone"] is None:
                self._understood_as(a, memories_of[e], what, i, False)
            x[1] = e

    def _understood_as(self, a, m, what, i, in_doubt):
        """Replace the reaction recorded in act `a` and in its episode `m`, and the resulting value.

        `what` is the new reaction and `i` the index of its event; both are None if the act no longer has a
        reaction.
        """
        a.update(tone=None if what is None else TONES[what], reaction=what, reaction_at=i)
        m.valence = m.extra["y"] = INNATE["silent_partner"] if what is None else TONES[what]
        m.extra["reaction"], m.extra["doubt"] = what, in_doubt
        m.facts = (
            [f for f in m.facts if not (f[1] == PARTNER and f[0] >= a["t"] and f[2] in TONES)]
            + ([(self.graph.occurrences[i][0], PARTNER, what)] if what else [])
        )

    def _on_reaction(self, what, i, topic_events=None, a=None):
        """Appraise a reaction of the partner to act `a`, update the agent and return the emotion.

        Return None if the reaction does not correspond to any act. If `what` is "found out", that is, if the
        partner has discovered that a report was false, the act is the latest report that contains
        `topic_events`.
        """
        tone = TONES[what]
        t = self.t
        # The partner names the event and not the occasion: the latest report of that event is assumed.
        if what == "found out":
            a = next(
                (
                    a
                    for a in reversed(self.acts)
                    if topic_events is not None
                    and tuple(topic_events) in [tuple(f[1:]) for f in a["topic"]]
                    and not a.get("fiction_told")
                ),
                None,
            )
        if a is None:
            return None
        lied = a["how"] == "lie"
        good = tone > 0
        feeling = {
            "thanked": "pride",
            "liked it": "joy",
            "laughed": "joy",
            "complained": "guilt",
            "already knew": "shame",
        }.get(what, "shame" if lied else "hurt")
        s = self.feel(
            feeling, abs(tone - a["expected"]) if good else abs(tone), tone, PARTNER, i, ("act", a["id"])
        )
        self.efficacy += 0.08 * (good - self.efficacy)
        if good:
            self.last_pleased_at = t
        elif tone < -0.6:
            self.got_angry = t
        if tone < 0 and "appraisal" not in self.without:
            self.shrunk = min(1.5, self.shrunk - tone)
        if what == "found out":
            self._settle_acts(dict(a, tone=tone, reaction=what, feels=s, t=t, later=True))
        else:
            a.update(tone=tone, reaction=what, feels=s, reaction_at=i)
        # The agent took this episode for a lived one: its vividness is reduced and the criterion of source
        # monitoring becomes stricter.
        if a["kind"] == "told" and not lied and what in ("doubted", "found out"):
            m = self.episodes[a["episode"]]
            m.vividness *= 0.6
            self.source_criterion = min(0.6, self.source_criterion + 0.05)
            if what == "found out":
                m.corrected = "imagined"
        return s

    def _settle_acts(self, a):
        """Store an act and its outcome as an episode, and update the partner model.

        This takes place 6 minutes after the act (`_collect_outcomes`), or when the partner later discovers
        that a report was false. The episode holds what was said, the motive, the expected reaction and the
        reaction received.
        """
        nothing = a["tone"] is None
        in_doubt = nothing and a.get("doubt", False)
        y = INNATE["silent_partner"] if nothing else a["tone"]
        s = a.get("feels")
        if nothing and not in_doubt:
            s = (
                self.feel("disappointment", a["expected"], -0.5 * max(0.0, a["expected"]), PARTNER)
                if a["expected"] > 0.2
                else None
            )
        thread = next((f for f in self.closed[-60:] if f.id == a.get("thread")), None)
        a["changed"] = bool(thread and thread.came is not None and thread.end - a["t"] <= 5)
        self.store(
            "lived",
            0.25 + 0.6 * min(1.0, abs(y - a["expected"])) + 0.2 * (not nothing),
            t=a["t"],
            kind="act",
            facts=[tuple(f) for f in a["topic"]]
            + [(a["t"], ME, a["kind"])]
            + ([(self.t, PARTNER, a["reaction"])] if not nothing else []),
            feel=s,
            valence=y,
            expected=a["expected"],
            extra={
                "x": a["x"],
                "y": y,
                "act": a["id"],
                "motive": a["motive"],
                "cause": a["cause"],
                "could_have": a["could_have"],
                "how": a["how"],
                "reaction": None if nothing else a["reaction"],
                "with_partner": a["with_partner"],
                "changed": a["changed"],
                "hastened": float(a["changed"]) - a.get("by_itself", 0.0),
                "kind": a["kind"],
                "long story": a.get("long story", False),
                "later": a.get("later", False),
                "doubt": in_doubt,
                **({"explored": True} if a.get("explored") else {}),
            },
        )
        if a.get("later"):
            return
        if a.get("terms", {}).get("decided", 0) > 0:
            for w in self.goals:
                if (
                    (w["kind"] == "warn" and w["u"] == self.graph.unit_index.get(tuple(a["topic"][0][1:])))
                    or self._is_about(w, a["topic"][-1][1], a.get("fiction_told"))
                    or w["kind"] == "be" and w["manner"] == self._manner_of(a["how"])
                ):
                    w["uses"] += 1
                    w["gave"] += int(y > 0 or a["changed"])
        # An uncertain outcome is not used for learning.
        if in_doubt:
            return
        if self.current_regime.kind == "usual":
            self.beliefs.update_online(a["x"], y, 1.0, len(self.episodes) - 1)
        self._update_regime(a["t"], a["x"], 2 if nothing else 0 if a["tone"] > 0 else 1)

    def _collect_outcomes(self):
        for a in [a for a in self.pending if self.t - a["t"] >= 6]:
            self.pending.remove(a)
            self._settle_acts(a)

    @staticmethod
    def count_weight(strength):
        """Return the weight of a remembered act, which saturates with its memory strength."""
        return strength / (strength + HALF_STRENGTH)

    def refit_beliefs(self):
        """Refit the partner model to the remembered acts, each weighted by its remaining strength.

        Acts with an uncertain outcome are excluded. The effect of warnings, the partner's attention and the
        partner's interests are estimated again at the same time.
        """
        ms = [(m, self.strength(m)) for m in self.episodes if m.kind == "act" and not m.extra["doubt"]]
        ms = [(m, w) for m, w in ms if w > 0.02]
        if "memory" in self.without:
            ms = [(m, w) for m, w in ms if self.t - m.t < DAY]
        if not ms:
            self.beliefs.refit(np.zeros((0, N + 2)), np.zeros(0), np.zeros(0))
            self.effect.refit(np.zeros(0), np.zeros(0))
            return
        X = np.array([m.extra["x"] for m, _ in ms])
        y = np.array([m.extra["y"] for m, _ in ms])
        w = np.array([w for _, w in ms])
        y = self.rng.permutation(y) if "shuffle" in self.without else y
        ids = [m.id for m, _ in ms]
        always = np.array([m.regime == "usual" for m, _ in ms])
        # Reactions received outside the usual regime say little about the partner's tastes: their weight is
        # multiplied by 0.05.
        w = self.count_weight(w)
        self.beliefs.refit(X, y, w * np.where(always, 1.0, 0.05), ids)
        av = np.array([m.extra["kind"] == "warned" and not m.extra["later"] for m, _ in ms])
        hastened = np.array([m.extra["hastened"] for m, _ in ms])
        self.effect.refit(hastened[av], w[av])
        self._estimate_attention()
        self._what_partner_likes()
