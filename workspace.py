"""Workspace: the single content that the agent processes at each moment, and how it is selected.

The workspace runs continuously, whether or not events arrive, and always holds one content; the sequence of
its contents is the agent's stream of thought. A content lasts longer the more elements it involves, and less
when the agent is agitated. When it ends, the candidate with the highest salience replaces it. Candidates come
from four sources:

  external events      what happens in the environment and the speech heard nearby. An event more salient than
                       the current content interrupts it; otherwise it remains pending while its salience
                       decays, and it may be noticed late or never
  internal events      internal channels, such as fatigue, mood, tension or the focus of thought, that leave
                       their normal range (interoception.py)
  unfinished matters   open threads, an unanswered question, an episode to tell, the absence of the partner,
                       goals, a regime of the partner's behaviour that has not ended, and unfinished stories.
                       They direct thought to the future: the agent imagines how an open thread may end
  associative moves    six transitions from the current content, whether observed, remembered or imagined:
                         why             to what led to it
                         and then        to its consequence, or to the expected one
                         as when         to a similar episode
                         what if         to a counterfactual version of it
                         part of what    to the day or the phase that contains it
                         how was it      to its most salient part

When no candidate is salient, thought does not stop: it continues from the current content by one of these
moves. A chain of contents linked in this way is a thread of thought (not to be confused with an open thread,
which is an unfinished wait). It goes on for as long as it brings elements that have not yet appeared in it;
when it is exhausted, a randomly sampled episode is proposed. Boredom makes play a candidate.

The strongest losing candidates remain at the margin of the workspace. They are not processed, but they bias
retrieval towards the episodes related to them.

Sleep has no fixed hour. Fatigue accumulates with time awake, tension, emotions and acts, and sleepiness
competes for the workspace like any other candidate, so that an engaging content delays sleep and a demanding
day advances it. At sleep onset the agent generates the narrative of the day. It wakes up when rested, or when
an event exceeds its arousal threshold. The hours of sleep are a learned habit; the cycle of day and night
comes from the environment, which is active by day and silent at night. For the agent, "today" begins when it
wakes up from its main sleep.
"""

import math
import numpy as np
from world import DAY, ME, PARTNER

MARGIN_SIZE = 4  # Number of losing candidates kept at the margin of the workspace.
KNOCK_DECAY = 4.0  # Time constant of the decay of a pending event's salience, in minutes.
# Kinds of candidate whose content is composed only once they have won the workspace.
NEEDS_BUILDING = ("what_if", "and_then", "what is unfinished", "wants", "play", "long story")


class Scene:
    """Hold the current content of the workspace.

    `kind` and `target` identify the content, `encoding_strength` is the salience with which it won, and
    `starts` and `ends` are in minutes. `us` lists the event-graph units involved and `feel` names the
    emotion; `is_new` gives the novelty of each of these elements in the current thread of thought.
    `steps_from_here` holds the associative moves available from the content.
    """
    __slots__ = (
        "kind",
        "target",
        "encoding_strength",
        "starts",
        "ends",
        "us",
        "feel",
        "is_new",
        "interrupted",
        "steps_from_here",
    )

    def __init__(self, kind, target, encoding_strength, starts, us=(), feel=None, freshness=None):
        self.kind, self.target, self.encoding_strength, self.starts, self.ends, self.us, self.feel, self.is_new, self.interrupted, self.steps_from_here = (
            kind, target, encoding_strength, starts, starts, us, feel, freshness or {}, False, ()
        )


class Workspace:
    def _init_workspace(self):
        self.clock, self.scene, self.knocking, self.passed, self.mind = 0.0, None, [], {}, []
        self.asleep, self.night_cache, self.woke_at, self.lay_down_at = False, False, 0, 0
        self.sleep_minutes = []
        self.margin = []
        self.in_thread = {}
        self.boredom = 0.0
        self.game = None
        self.rhythm, self.slept_at, self.weighs = np.full(24, 1 / 3), 0, 0

    @property
    def focus(self):
        c = self.scene
        return (c.encoding_strength, c.kind, c.target, None) if c else None

    def _freshness(self, thing, carries):
        """Return the recovery factor (0 to 1) of an item that has recently been in the workspace.

        It is 1 - exp(-elapsed / carries), with times in minutes, and 1 for an item that has not been there.
        """
        x = self.passed.get(thing)
        return 1.0 if x is None else 1 - math.exp(-(self.clock - x) / carries)

    def _knock_strength(self, b):
        return b[0] * math.exp(-max(0.0, self.clock - b[1]) / KNOCK_DECAY)

    def _run_workspace(self, until):
        """Run the workspace up to minute `until` and return the utterances produced on the way.

        A pending event interrupts the current content if its salience is higher by more than 0.03.
        """
        said_ones = []
        self.knocking = [b for b in self.knocking if self._knock_strength(b) > 0.05]
        while True:
            c = self.scene
            b = max(self.knocking, key=self._knock_strength, default=None)
            if c is not None:
                if (
                    b is not None
                    and self._knock_strength(b) > c.encoding_strength + 0.03
                    and c.ends > max(self.clock, b[1])
                ):
                    c.ends, c.interrupted = max(self.clock, float(b[1])), True
                elif c.ends >= until:
                    break
                self.clock = max(self.clock, c.ends)
                self._thought_ended(c, self.clock)
            self.scene = self._pull_of_goals(c)
            self.weighs = self.weighs + 1 if self.scene.kind == "sleepiness" else 0
            # Sleep onset requires sleepiness to win the workspace three times in a row.
            if self.weighs >= 3:
                self._lie_down()
                break
            f = self._choose()
            # An utterance extends the current content by one minute.
            if f:
                said_ones.append(f)
                self.scene.ends += 1.0
        self.clock = float(until)
        return said_ones

    # --- Competition for the workspace ---

    def _pull_of_goals(self, c):
        """Select the next content of the workspace by competition and install it.

        A candidate is a tuple (salience, kind, target). The highest salience wins; a random term of at most
        0.02 breaks ties. If no salience reaches 0.2, the current thread of thought is continued or, if it is
        exhausted, a random episode is added as a candidate. The strongest losers above 0.12 form the margin.
        With the component "workspace" switched off, the winner is sampled uniformly at random.
        """
        options = (
            [
                (self._knock_strength(b), "heard" if isinstance(b[2], tuple) else "saw", b)
                for b in self.knocking
            ]
            + self._unfinished_pulls()
            + [self._what_changed_in_me(), (self._sleepiness(), "sleepiness", None)]
        )
        if c is not None:
            c.steps_from_here = self._moves(c)
            options += [o for _, o in c.steps_from_here]
        if self.game:
            options.append((0.5, "make a face", self.game[0]))
        # Scaled by energy: a bored agent plays if rested, and tends to fall asleep if tired.
        elif self.boredom > 0.2:
            options.append((0.6 * self.energy * self.boredom * self._freshness("play", 90), "play", None))
        options = [x for x in options if x and x[0] > 0]
        nothing_pulls = max((x[0] for x in options), default=0.0) < 0.2
        onward = (
            self._follow_thread(c) if nothing_pulls and not {"drift", "workspace"} & self.without else None
        )
        if nothing_pulls and onward is None:
            options.append(self._daydream())
        options = [x for x in options if x]
        x = (
            onward
            or (
                max(options, key=lambda z: z[0] + 0.02 * self.rng.random())
                if "workspace" not in self.without
                else options[int(self.rng.integers(len(options)))]
            )
            if options
            else (0.05, "nothing", None)
        )
        self.margin = (
            sorted((o for o in options if o is not x and o[0] > 0.12), key=lambda o: -o[0])[:MARGIN_SIZE]
            if "interoception" not in self.without
            else []
        )
        return self._enter_workspace(*x)

    # --- Thread of thought ---

    def _follow_thread(self, c):
        """Select the next step of the current thread of thought, for use when no candidate is salient.

        The options are the associative moves available from the current content. The salience of a move is
        divided by 1 + n, where n is the number of times it has been used in the thread; repeated units,
        actors and emotions are discounted in the same way (`_how_new`). Return None, which ends the thread,
        when the current content brought no element that was new to it. The thread is therefore limited by
        repetition and not by elapsed time.
        """
        if c is None or max(c.is_new.values(), default=0) < 1:
            return None
        return max(
            ((o[0] / (1 + self.in_thread.get(n, 0)), o) for n, o in c.steps_from_here if o and o[0] > 0),
            key=lambda x: x[0],
            default=(0, None),
        )[1]

    def _note_the_thread(self, kind, x):
        """Update the counts of the thread of thought after a candidate has won the workspace.

        If the winner is one of the moves available from the previous content, the thread continues and the
        move is counted once more. Otherwise a new thread begins and all counts are reset.
        """
        n = (
            next((n for n, o in self.scene.steps_from_here if o and o[2] is x and o[1] == kind), None)
            if self.scene is not None
            else None
        )
        if n is None:
            self.in_thread = {}
        else:
            self.in_thread[n] = self.in_thread.get(n, 0) + 1

    def _led_to_this(self, m):
        """Return the episode that led to episode `m`, or None if it is unknown.

        This is the previous episode of the chain, if there is one. Otherwise it is, for an act, the
        remembered act that most supported the decision; for an imagined scene, the episode from which it was
        composed; and for a noticed internal state, the episode of its presumed cause.
        """
        i = (
            m.before
            if m.before is not None
            else m.extra["cause"][2]
            if m.kind == "act"
            else m.extra.get("from")
            if m.kind in ("invent", "what_if", "dream")
            else None
        )
        return self.episodes[i] if i is not None else self.known_outcomes.get(m.extra.get("event"))

    def _how_new(self, k):
        if "drift" in self.without:
            return self._freshness(k, 30)
        n = self.in_thread.get(k, 0)
        self.in_thread[k] = n + 1
        return 1 / (1 + n)

    def _cues(self, c):
        """Yield the retrieval cues of content `c` as pairs (weight, episodes).

        The cues are its last three units, the actors of those units and its emotion, each with the latest
        episodes that contain it (at most 30, 30 and 15). The weight is the novelty of the cue in the thread
        times one minus the fraction of all episodes that contain it, so that a cue present in almost every
        episode has almost no effect.
        """
        N = max(1, len(self.episodes))
        us = c.us[-3:]
        people = dict.fromkeys(self.unit_name(u)[0] for u in us)
        for k, place, n in (
            [(("u", u), self.by_thing.get(u, ()), 30) for u in us]
            + [(("q", q), self.by_people.get(q, ()), 30) for q in people]
            + [(("s", c.feel), self.by_feeling.get(c.feel, ()), 15)]
        ):
            if place:
                yield c.is_new.get(k, 1.0) * (1 - len(place) / N), place[-n:]

    def _unfinished_pulls(self):
        """Return the candidates (salience, kind, target) that arise from unfinished matters.

        They are the open threads, an unanswered question, an episode to tell, an unusual regime of the
        partner's behaviour, the partner's absence, the goals and the unfinished long story.
        """
        # Each inspection of an open thread multiplies its recovery time constant by 1.5, up to 8 times.
        t = self.clock
        options = [
            (
                f.tension * self._freshness(
                    ("thread", f.id), 5 * 1.5 ** min(8, f.mind)
                ) * (1.6 - 0.6 * self.energy) * self._letting_go(self.unit_name(f.u)[0]),
                "waiting for",
                f,
            )
            for f in self.threads
            if f.tension > 0.03
        ]
        if self.asked_at is not None and t - self.asked_at <= 15 and self.present:
            options.append((0.9 * self._freshness(("was_asked", self.asked_at), 5), "you asked", None))
        if self.present and self._freshness("tell", 5) > 0.6:
            options.append(self._urge_to_tell())
        if self.current_regime.kind != "usual":
            options.append(
                (
                    (
                        0.12 + 0.1 * min(3.0, (t - self.current_regime.beginning) / DAY)
                    ) * self._freshness("regime episode", 10),
                    "regime episode",
                    self.current_regime,
                )
            )
        if not self.present:
            options.append(
                (
                    (0.15 + 0.35 * self.longing) * self._freshness("what is unfinished", 60),
                    "what is unfinished",
                    None,
                )
            )
        options += [
            ((0.2 + 0.6 * w["strength"]) * self._freshness(("wants", w["kind"], w["born"]), 150), "wants", w)
            for w in self.goals
        ]
        # At most one part is added per day. After an attempt that adds none, the salience of the story
        # recovers with a time constant of 120 minutes.
        if self.long_story and self.last_piece_at < self.woke_at:
            options.append(
                ((0.15 + 0.35 * self.boredom) * self._freshness("long story", 120), "long story", None)
            )
        return options

    def _enter_workspace(self, encoding_strength, kind, x):
        """Install the winning candidate as the content of the workspace and return it as a `Scene`.

        The kinds in `NEEDS_BUILDING` are composed here. The duration of the content, in minutes, grows with
        the number of units involved (up to five) and decreases with agitation, that is, with the tension of
        the open threads and the withdrawal that follows negative feedback; it is multiplied by log-normal
        noise. Sleepiness lasts about 4 minutes.
        """
        self._note_the_thread(kind, x)
        us, s, h = (), None, self.clock
        if kind in NEEDS_BUILDING:
            self.passed[("wants", x["kind"], x["born"]) if kind == "wants" else kind] = h
            m = {
                "what_if": self.what_if,
                "and_then": self.follow,
                "what is unfinished": self.rehearse,
                "wants": self.plan,
                "play": self._play,
                "long story": self.continue_long_story,
            }[kind](*([x] if x is not None else []))
            kind, x = (
                ("imagining", m)
                if m is not None
                else ("longing", None)
                if kind == "what is unfinished"
                else ("nothing", None)
            )
        if kind == "saw":
            self.knocking.remove(x)
            i = x[2]
            f = self._open_channel_of(i)
            if f is not None:
                kind, x = "notice myself", self._notice_myself(f, i)
                s = f.unit_name
                us = (self.graph.occurrences[f.cause][1],) if f.cause is not None else ()
            # The internal state had already ended when the event reached the workspace.
            elif self._is_inner_event(i):
                kind, x = "nothing", None
            else:
                us = (self.graph.occurrences[i][1],)
                s = x[3]["name"] if x[3] else None
                self._notice(i)
                x = i
        # Speech: the units and the emotion that it names enter the workspace (inner_speech.py).
        elif kind == "heard":
            self.knocking.remove(x)
            _, us, s = x = x[2]
        elif kind == "waiting for":
            us = (x.u,)
            x.looked = self.t
            x.mind += 1
            self.passed[("thread", x.id)] = h
            if "imagination" not in self.without and x.tension > 0.12 and x.mind >= 2:
                m = self._imagine_ending(x)
                if m:
                    kind, x = "imagining", m
        elif kind == "you asked":
            self.passed[("was_asked", self.asked_at)] = h
        elif kind == "regime episode":
            self.passed[kind] = h
        elif kind == "make a face":
            self._make_face_on_purpose()
        elif kind == "see myself":
            s = x[0]
            self._see_myself(*x)
        if kind in ("remembering", "imagining", "something to tell"):
            us = tuple(u for u in (self.graph.unit_index.get(tuple(f[1:])) for f in x.facts) if u is not None)
            s = x.feel["name"] if x.feel else None
            self.passed[("m", x.id)] = h
            if kind == "remembering":
                self.retrieve(x)
        freshness = {
            k: self._how_new(k)
            for k in [("u", u) for u in us] + (
                [("q", q) for q in dict.fromkeys(self.unit_name(u)[0] for u in us)]
                if "drift" not in self.without
                else []
            ) + ([("s", s)] if s else [])
        }
        self.passed.update(dict.fromkeys(freshness, h))
        c = Scene(kind, x, encoding_strength, h, us, s, freshness)
        agitation = min(1.0, sum(f.tension for f in self.threads) + 0.5 * self.shrunk)
        c.ends = (
            h
            + (
                4.0 if kind == "sleepiness" else (0.4 + 0.25 * min(5, len(us))) * (1.5 - agitation)
            ) * math.exp(0.3 * self.rng.standard_normal())
        )
        self.mind.append(
            (round(h, 1), kind, x.id if hasattr(x, "id") else x, round(float(encoding_strength), 2))
        )
        return c

    # --- Associative moves ---

    def _moves(self, c):
        """Return the associative moves available from content `c` as pairs (name, candidate).

        They lead to a similar episode, to the cause and the consequence of the content, to the day or phase
        that contains it and to its most salient part; also to a counterfactual, if its valence is marked, and
        to a continuation, if it was imagined. The salience of a move to an episode is proportional to the
        salience of that episode.
        """
        m = (
            c.target
            if c.kind in ("remembering", "imagining", "something to tell")
            else self.known_outcomes.get(c.target)
            if c.kind == "saw"
            else None
        )
        L = self.episodes
        out = [("as when", self._associate(c))]
        if c.kind == "notice myself":
            out += [("why", x) for x in self._from_noticing(c.target)]
        if m is None:
            return out
        goes = lambda n, x, how_much: out.append(
            (n, (how_much * self._salience(x), "remembering", x))
        ) if x is not None else None
        goes(
            "why",
            self._led_to_this(m)
            if "drift" not in self.without
            else L[m.before]
            if m.before is not None
            else None,
            0.4,
        )
        goes("and after that", L[m.after_order] if m.after_order is not None else None, 0.4)
        goes("part of what", self.upper_level(m), 0.2)
        goes("how was it", self.lower_part(m), 0.4)
        if (
            "imagination" not in self.without
            and m.level == 0
            and abs(m.valence) > 0.25
            and "remade" not in m.extra
            and m.kind in ("thread", "act")
            and c.kind != "saw"
        ):
            out.append(("what_if", (0.45 * abs(m.valence) * self._freshness("what_if", 30), "what_if", m)))
        # An imagined scene is continued with a salience proportional to its absolute valence.
        if c.kind == "imagining" and m.after_order is None and m.kind not in ("invent", "dream"):
            out.append(("and_then", (0.6 * abs(m.valence), "and_then", m)))
        return out

    def _associate(self, c):
        """Return a candidate with the most salient episode associated with content `c`, or None.

        An episode is associated with the content if it shares a unit, an actor or an emotion with it, and is
        weighted by its strongest cue. Cues that had already appeared in the thread of thought weigh less than
        new ones, which keeps the sequence of contents from cycling.
        """
        ms = {}
        for w, place in (
            self._cues(c)
            if "drift" not in self.without
            else [(c.is_new.get(("u", u), 1.0), self.by_thing.get(u, ())[-30:]) for u in c.us[-3:]]
            + [(c.is_new.get(("s", c.feel), 1.0), self.by_feeling.get(c.feel, ())[-15:])]
        ):
            for m in place:
                ms[m.id] = max(ms.get(m.id, 0.0), w)
        if not ms:
            return None
        margin_now = self._margin()
        p, i = max(
            (w * self._salience(self.episodes[i]) * self._relatedness(self.episodes[i], margin_now), i)
            for i, w in ms.items()
        )
        return (0.27 * p, "remembering", self.episodes[i])

    def _salience(self, m):
        """Return the salience of episode `m` as a candidate for spontaneous retrieval.

        The remaining strength of the episode is modulated by the agreement between its valence and the
        current retrieval bias (`_search_reason`), by the time since it was last in the workspace, and by
        `_letting_go`. The time constant of the recovery is 600 minutes, multiplied by 1.5 for each retrieval
        (up to 12), so that an episode retrieved many times remains available but returns spontaneously less
        often.
        """
        return self.strength(m) * (
            1 + self._search_reason() * max(-1.0, min(1.0, m.valence))
        ) * self._freshness(("m", m.id), 600 * 1.5 ** min(12.0, m.n_retrievals)) * (
            self._letting_go(m.facts[-1][1]) if m.facts else 1.0
        )

    def _daydream(self):
        """Return a weak candidate: the most salient of six episodes sampled at random from the last 500."""
        n = len(self.episodes)
        if not n:
            return None
        p, m = max(
            (
                (self._salience(m), m)
                for m in (self.episodes[int(k)] for k in self.rng.integers(max(0, n - 500), n, 6))
            ),
            key=lambda x: x[0],
        )
        return (min(0.2, 0.3 * p), "remembering", m)

    # --- Play ---

    def _play(self):
        """Start a self-generated activity and return the resulting episode, or None if there is none.

        The activity is sampled with probability proportional to its weight: gestures made on purpose, to test
        whether an entity that seems to imitate the agent always does so (body.py); a bet on the ending of an
        open thread; a new part of the long story; or an invented scene.
        """
        self.boredom *= 0.3
        z = self.rng
        q, how_much = self._who_follows_me()
        f = self._what_to_bet_on()
        options = [
            ("make a face", how_much),
            ("a_bet", 0.8 * (f is not None)),
            ("long story", 0.9 * (self.last_piece_at < self.woke_at) * self._freshness("long story", 120)),
            ("invent", 0.4),
        ]
        if "imagination" in self.without:
            options = options[:1]
        w = [x for _, x in options]
        if not sum(w):
            return None
        k = options[int(z.choice(len(options), p=[x / sum(w) for x in w]))][0]
        if k == "make a face":
            self.game = [q, 5]
            self.games[q] += 1
            self._move_body("went to the mirror")
            return None
        return (
            self.bet(f)
            if k == "a_bet"
            else self.continue_long_story()
            if k == "long story"
            else self.invent()
        )

    # --- Sleep ---

    def _bedtime_habit(self, asleep=None):
        """Return the estimated fraction of time spent asleep at this hour of the day.

        The estimate is a running average for each hour, interpolated between hours, with an initial value of
        one third. If `asleep` is given, the average is first updated with it.
        """
        x = (self.t % DAY) / 60 - 0.5
        k = math.floor(x)
        g = x - k
        a, b = k % 24, (k + 1) % 24
        # A step of 1/300 per minute gives the habit a time constant of about five days.
        if asleep is not None:
            self.rhythm[a] += (1 - g) * (asleep - self.rhythm[a]) / 300
            self.rhythm[b] += g * (asleep - self.rhythm[b]) / 300
        return (1 - g) * self.rhythm[a] + g * self.rhythm[b]

    def _sleepiness(self):
        return 1.6 * max(0.0, 0.42 + 0.5 * self._bedtime_habit() - self.energy)

    def _lie_down(self):
        """Put the agent to sleep and run the nightly consolidation, which narrates the day.

        Consolidation runs at most once a day, and only if the day began more than 8 hours ago (`woke_at`).
        """
        self.asleep, self.lay_down_at, self.game, self.weighs = True, self.t, None, 0
        if not self.night_cache and self.t - self.woke_at > DAY // 3:
            self.night_cache, self.slept_at = True, 0
            self.sleep_and_consolidate()

    def _should_wake(self):
        """Advance sleep by one minute and return whether the agent wakes up.

        It wakes up when rested, at an hour at which it is usually awake, or when the salience of a pending
        event reaches a threshold that increases with fatigue and with the usual fraction of sleep at this
        hour.
        """
        self.clock = float(self.t)
        self.slept_at += 1
        self.knocking = [b for b in self.knocking if self._knock_strength(b) > 0.05]
        b = max((self._knock_strength(b) for b in self.knocking), default=0.0)
        usual_profile = self._bedtime_habit()
        if (
            (self.energy < 0.97 or usual_profile > 0.5)
            and b < 0.2 + 0.9 * (1 - self.energy) + 0.4 * usual_profile
        ):
            return False
        self.asleep, self.scene = False, None
        self.sleep_minutes.append((self.lay_down_at, self.t))
        if "interoception" not in self.without:
            self._move_body("woke up")
        # A new day begins only after the nightly consolidation and at least 180 minutes of sleep; an earlier
        # awakening belongs to the same day.
        if self.night_cache and self.slept_at >= 180:
            self.night_cache = False
            self.woke_at = self.t
            self.known_self.update(tiredness=0.0, boredom=0.0)
            # At most one dream per night is stored, at awakening, with probability 0.7.
            if "imagination" not in self.without and self.rng.random() < 0.7:
                self.dream()
        return True
