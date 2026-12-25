"""Inner speech: contents of the workspace that the agent puts into words and processes as heard.

The grammar is the one learned from overheard conversation (language.py), so inner speech is addressed to
someone even when the agent is alone ("you have not come back yet"). A workspace content is put into words
with a probability of 1 minus the salience of its strongest competitor, and only if the agent can express it.
Until the first templates are learned, the stream of thought runs without words.

The speech of others and inner speech go through the same shallow comprehension: the events and feelings that
they name enter the workspace and can lead to the next thought. A sentence about the code recalls the code; "I
am sad because you left" leads to the partner's departure.

Inner speech has three functions:

  association     words direct the stream of thought to contents that the thought alone did not reach, such
                  as the cause of a feeling
  consolidation   what is put into words is retained longer; before the agent has words, nothing is
                  consolidated in this way
  monitoring      before speaking to the partner, the agent composes the sentence internally and parses it;
                  if the parse is not the intended proposition, it tries another wording

Ablating "voice" removes all three, and also keeps the speech of others from competing for the workspace. The
mapping from a workspace content to a proposition is hand-written and fixed, as in telling.py; the words are
learned.
"""

import math
from world import DAY, ME, PARTNER
from teacher import PEOPLE, FEELING_WORDS

# Kinds of proposition that can take a time expression, such as "ontem" (yesterday), in front.
SAYABLE = (
    "event", "then", "told", "warned", "a_story", "lied", "stopped_answering", "answered_again", "became"
)


class InnerSpeech:
    # inside: inner speech so far, as (time, kind of content, intended proposition, words).
    # self_checks: sentences checked before speaking, and how many of them were not parsed as intended.
    def _init_inner_speech(self):
        self.inside = []
        self.current_topic, self.already_told = None, set()
        self.self_checks = [0, 0]

    # --- Hearing: what words bring into the workspace ---

    def _what_is_said(self, ws, sender, to):
        """Return the events and the feeling that the words name, by shallow comprehension.

        Only known words are used, in order: each action word is paired with the last actor named before it.
        """
        q, us, s = None, [], None
        for w in ws:
            m = self.owner.get(w)
            if not m:
                continue
            if m[0] in ("who", "roles"):
                q = m[1] if m[0] == "who" else self._person_at(m[1], sender, to)
            elif m[0] == "feels":
                s = m[1]
            elif m[0] == "did":
                u = self.graph.unit_index.get((q, m[1]))
                if u is not None and u not in us:
                    us.append(u)
        return tuple(us), s

    def hear(self, f, counted=False):
        """Store a heard sentence for the nightly study and let its content compete for the workspace.

        The salience grows with the value of the events named. It is higher if the agent is the addressee, and
        lower if the same content was heard recently.
        """
        super().hear(f, counted)
        if "voice" in self.without or f.words[-1] == "?":
            return
        us, s = self._what_is_said(f.words, f.sender, f.to)
        if us or s:
            k = ("heard", us, s)
            self.knocking.append(
                (
                    (0.3 if f.to == ME else 0.15) * self._freshness(k, 60)
                    + 0.4 * max([abs(self.value_of(u)) for u in us] + [0.3 * bool(s)]),
                    self.t,
                    k,
                    None,
                )
            )
            self.passed[k] = self.clock

    # --- Speaking internally ---

    def _enter_workspace(self, *x):
        c = super()._enter_workspace(*x)
        self.speak_inside(c)
        return c

    def speak_inside(self, c):
        """Put workspace content `c` into words, if possible, and add to `c` what the words name.

        The episode behind the content, if there is one, is consolidated.
        """
        # The content is put into words with a probability of 1 minus the salience of the strongest competitor
        # (with "drift" ablated, with a probability equal to the strength of the content).
        if (
            "voice" in self.without
            or not self.templates
            or self.z_speech.random() > (
                1 - max((o[0] for o in self.margin), default=0.0)
                if "drift" not in self.without
                else c.encoding_strength
            )
        ):
            return
        v = c.kind == "saw" and c.target in self.situations
        self.occurrence_meant = (
            {self.unit_name(self.graph.occurrences[c.target][1]): self.graph.occurrences[c.target][0]}
            if v
            else {tuple(f[1:]): f[0] for f in c.target.facts}
            if c.kind in ("remembering", "something to tell")
            else {}
        )
        ps = [p for p in self.what_it_would_say(c) if p] + (self._more_to_say(c.target) if v else [])
        for k in self.z_speech.permutation(len(ps)):
            p = ps[int(k)]
            ws = self.say(p)
            if ws is None:
                continue
            if v:
                self._register_use(p, ws, c)
            self.commit_said()
            self.inside.append((round(c.starts, 1), c.kind, p, ws))
            us, s = self._what_is_said(ws, ME, PARTNER)
            for u in us:
                if u not in c.us:
                    c.us += (u,)
                    c.is_new[("u", u)] = self._how_new(("u", u))
                    self.passed[("u", u)] = self.clock
            if s and not c.feel:
                c.feel = s
                c.is_new[("s", s)] = self._how_new(("s", s))
                self.passed[("s", s)] = self.clock
            m = (
                c.target
                if c.kind in ("remembering", "imagining", "something to tell", "notice myself")
                else self.known_outcomes.get(c.target)
                if c.kind == "saw"
                else None
            )
            if m is not None:
                self.consolidate(m)
            return

    def consolidate(self, m):
        """Consolidate an episode that has been put into words.

        As in retrieval, spacing matters: the increment is 0.5 the first time and then grows with the time
        since the episode was last put into words.
        """
        if "voice" in self.without:
            return
        u = m.extra.get("spoken")
        m.n_retrievals += 0.5 if u is None else 1 - math.exp(-2 * (self.t - u) / DAY)
        m.extra["spoken"] = self.t
        m.extra["said"] = m.extra.get("said", 0) + 1

    # --- From workspace contents to propositions ---

    def what_it_would_say(self, c):
        """Return the propositions that express a workspace content."""
        t, x = c.kind, c.target
        if t == "saw":
            e = ("event",) + self.event_at(x)[1:]
            m = self.known_outcomes.get(x)
            p = ("first_time", e) if m is not None and m.extra.get("first_memory") and self.t > DAY else e
            return (
                [p]
                + (
                    [("cause", ("is_feeling", ME, c.feel), e)]
                    if c.feel in FEELING_WORDS and c.encoding_strength > 0.4
                    else []
                )
            )
        if t == "waiting for":
            k = max(range(len(x.children)), key=lambda k: x.remainder[k])
            return [("not",) + self.unit_name(x.children[k][0])]
        if t == "you asked":
            return [("event", PARTNER, "asked")]
        if t in ("longing", "sleepiness"):
            return [("is_feeling", ME, t)]
        # The agent has heard no expression for the other kinds of regime.
        if t == "regime episode":
            return (
                [("stopped_answering", PARTNER, ME)]
                if x.kind == "silence"
                else [("event", PARTNER, "got angry")]
                if x.kind == "anger"
                else []
            )
        if t == "see myself":
            return self._how_i_saw_myself(*x)
        if t == "notice myself":
            return self.how_i_noticed_myself(x)
        if t == "something to tell":
            p = self.chain(x.facts)
            return [("will_tell", ME, PARTNER, p)] if p else []
        return (
            self._what_i_imagine(x)
            if t == "imagining"
            else self._what_i_remember(x)
            if t == "remembering"
            else []
        )

    def _how_i_saw_myself(self, k, at_the_mirror):
        """Return the state that the agent noticed in itself, with its cause if one is known.

        For sadness and joy the cause is the last event of the past 12 hours with a feeling of that sign; for
        longing it is the partner's departure.
        """
        # The state has passed.
        if self.known_self[k] < 0.5:
            return []
        S = ("is_feeling", ME, k)
        side_of_wish = {"sadness": -1, "joy": 1}.get(k)
        e = ("event", PARTNER, "left") if k == "longing" else None
        if side_of_wish:
            s = next(
                (
                    s
                    for s in reversed(self.feelings[-40:])
                    if s["i"] is not None
                    and s["v"] * side_of_wish > 0.1
                    and self.t - s["t"] < DAY // 2
                    and self.event_at(s["i"])[1] != "clock"
                ),
                None,
            )
            e = ("event",) + self.event_at(s["i"])[1:] if s else None
        return ([("saw_itself", ME)] if at_the_mirror else []) + [("cause", S, e) if e else S]

    def _what_i_imagine(self, m):
        # In an expectation, the relevant events are those of others and not the agent's own acts.
        fs = [x for x in m.facts if x[1] != ME] if m.kind in ("hope", "rehearse", "plan") else m.facts
        f = ("event",) + tuple((fs or m.facts)[-1][1:])
        p = self.chain(m.facts)
        if m.kind == "fear":
            return [("what_if", f), ("fears_it_will", ME, f)]
        if m.kind in ("hope", "rehearse"):
            return [("hopes_it_will", ME, f)]
        if m.kind == "bet":
            return [("bets_it_will", ME, f)]
        if m.kind == "plan" and m.extra.get("wants") == "be":
            w = next((w for w in self.projects if w["end"] is None), None)
            return (
                [("wants_to_be", ME, w["manner"])] if w and w["kind"] == "be" else [("hopes_it_will", ME, f)]
            )
        if m.kind == "plan":
            e = ("event",) + tuple(m.facts[0][1:])
            return [
                ("wants", ME, e)
                if m.extra.get("wants") == "warn"
                else ("will_tell", ME, PARTNER, e)
                if m.extra.get("wants") == "find_out"
                else ("fears_it_will", ME, f)
            ]
        if "instead" in m.extra:
            return [("could_have", ME, m.extra["instead"])]
        if m.kind == "what_if":
            return [("what_if", f)]
        if (
            m.kind == "invent"
            and "long story" in m.extra
            and self.long_story
            and self.long_story["who"] != ME
        ):
            return [("my_story_about", ME, self.long_story["who"]), ("imagined", ME, p)]
        return [("dreamed" if m.kind == "dream" else "imagined", ME, p)] if p else []

    def when_was_it(self, t):
        d = 0 if t >= self.woke_at else 1 + (self.woke_at - 1 - t) // DAY
        return "today" if d == 0 else "yesterday" if d == 1 else "the other day" if d < 8 else "one day"

    def _what_i_remember(self, m):
        k = self.when_was_it(m.t)
        if m.kind == "landmark":
            return [
                ("found_itself", ME)
                if m.extra.get("is_me")
                else ("when", k, ("event",) + tuple(m.facts[-1][1:]))
            ]
        if m.kind in ("saw_itself", "noticed_itself"):
            return [("was_feeling", ME, m.extra["how"])] if m.extra["how"] != "puzzlement" else []
        if m.kind == "day":
            h = m.extra["story"]
            p = self.chain(m.facts)
            return (
                [
                    (
                        "when",
                        k,
                        ("day", "good" if h.valence > 0.08 else "bad" if h.valence < -0.08 else "quiet"),
                    )
                ]
                + ([("when", k, p)] if p else [])
            )
        if m.kind == "phase":
            return self.of_phase(m)
        if m.kind == "life":
            return self._answer_whether_i_changed(())
        if m.kind == "project":
            return self.thing(m)
        if m.kind == "long story":
            return [("finished_own_story", ME)]
        if m.kind == "found out":
            return [(m.extra["could_say"], PARTNER, ME, m.extra["topic"])]
        if m.kind == "a_bet":
            return [("won_the_bet" if m.extra["won_the_bet"] else "lost_the_bet", ME)]
        ps = self.thing(m)
        return [("when", k, p) if p[0] in SAYABLE else p for p in ps[-1:]]

    def of_phase(self, m):
        """Return propositions about a whole phase: the agent's main manner of speaking and what happened."""
        self_model = m.extra.get("self_model") or {}
        p = self.chain(m.facts)
        return (
            (
                [("when", "back then", ("used_to_be", ME, max(self_model, key=self_model.get)))]
                if self_model
                else []
            )
            + ([("when", "back then", p)] if p else [])
        )

    # --- Self-monitoring before speaking ---

    def say_and_listen(self, p, attempts=4, passed=False):
        """Put `p` into words, parse them, and try another wording if the parse is not `p`.

        Return the words. If every attempt fails, the first wording is used. `passed` is the `nested` argument
        of `say`.
        """
        first = None
        for _ in range(attempts):
            ws = self.say(p, ME, PARTNER, passed)
            if ws is None or "voice" in self.without:
                return ws
            r = self.parse(ws, ME, PARTNER)
            self.self_checks[0] += 1
            # Parsed as intended, or there is no parse to compare with.
            if not r or r[0] == p:
                return ws
            self.self_checks[1] += 1
            first = first or (ws, list(self.used))
            self.my_sentences.extend(self.used)
        ws, self.used = first
        return ws
