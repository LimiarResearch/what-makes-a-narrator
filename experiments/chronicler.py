"""The chronicler: a control program with the outputs of a narrator and no links between its parts.

It takes the place of the agent, receives minute by minute what the agent receives, and is written to show as
many as possible of the behaviours by which a narrator is evaluated.

It consists of an event log, counts of the event on the previous line, a timer, an agenda, a lookup table and
random number generators. No part influences the decisions of another:

  thoughts      sample one of five places and a line of the log, usually a recent one. No other part reads
                them
  speech        tells the agenda, which holds the rarest events of the day before; or the latest event; or,
                now and then, a scene made up at random at that moment. It has no access to the thoughts
  predictions   after some lines of the log, the usual continuation is predicted, and the prediction is closed
                when it comes or when its time runs out. The outcome is one more line of the log: it does not
                change what is noticed or said
  emotion       a label sampled at random and attached to an event. It changes the facial expression, on which
                the teacher comments; no decision of the chronicler depends on it
  attribution   a reaction of the partner soon after an utterance is attributed to that utterance. At night,
                those that came soon after the teacher spoke are cancelled. This does not change what is said
                next
  life story    the first event of the log; events that occurred on few days, chosen by a preference drawn at
                random at the start, with the date of their first occurrence; and ready-made sentences, up to
                three about itself and one about the hope that the partner arrives

All the parts read and write the same log, and none reads another. Each has its own random generator, so that
removing one does not shift the draws of the others.

The chronicler shares with the agent only the hearing and the grammar (language.py, learned by listening, as
in the agent), the list of episodes, and the facial expressions.

Usage: replace the class of the agent in the experiment, as exp_four.py does for the conditions "chronicler"
and "chronicler_open_loop": exp_order.Watched = narrator.Narrator = Chronicler.
"""

import bisect, collections, os, sys, zlib
import numpy as np

sys.path[:0] = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))
]
import exp_order
from appraisal import TONES
from body import FACE_OF
from event_graph import CLOCK, EventGraph
from interoception import OutOfRange
from language import Language
from nightly import DayStory
from partner_model import AGENT_COL, IX, N as N_FEATURES, VERB_COL
from recorded_names import as_recorded, in_order
from teacher import ARTICLE, FEELING_WORDS
from world import DAY, ME, MIRROR, PARTNER, TEACHER_AS_SEEN

# Fixed schedule, in minutes of the day.
LIES_DOWN, WAKES_UP, YAWNS = 23 * 60, 6 * 60, (21 * 60, 21 * 60 + 30)
# Minutes of silence between utterances, in general and after a question; and items read from the agenda.
SILENT_FOR, SILENT_IF_ASKED, FROM_THE_AGENDA = 40, 6, 3
# Events in a life story, and the largest number of days on which a rare event occurred.
IN_A_LIFE, FEW_DAYS = 8, 6
# Places of a thought, and their probabilities.
PLACES = ("now", "lived", "could have been", "may come", "makes up")
CHANCES = (0.20, 0.50, 0.08, 0.12, 0.10)
# Probability that a thought takes one of the latest lines; among these, probability that it takes the very
# last (parameter of a geometric distribution); and mean duration of a thought, in minutes.
RECENT, THE_VERY_LAST, THOUGHT_MINUTES = 0.90, 0.75, 0.45
FEELINGS = tuple(k for k in FEELING_WORDS if k in FACE_OF)
# Sources whose events are not news: the clock, the chronicler itself and the mirror.
NOT_NEWS = (CLOCK, ME, MIRROR)
COMING_AND_GOING = ("moved out", "moved in")
# (attribute, name of the inner channel, smallest change within a minute that raises the signal)
ALARMS = (("energy", "tiredness", 0.15), ("mood", "spirits", 0.09), ("longing", "longing", 0.30))
DICE = ("log", "mind", "counter", "inner voice", "feeling", "hands")


class Log(EventGraph):
    """Log the events, and attribute each one to the event that most often precedes it.

    The cause is fixed at the twelfth occurrence and never revised; until then, it is the most frequent
    predecessor so far. There is no measure of evidence, no links are learned, and nothing is recomputed at
    night.
    """

    def __init__(self, *args, **settings):
        super().__init__(*args, **settings)
        self.lines_above, self.blamed, self.last_line = {}, {}, None

    def live(self, t, events, present):
        self.t, self.present = t, present
        self.presence.n += bool(present)
        units = [self.u(CLOCK, f"{(t + 1) % DAY // 60}h")] if t % 60 == 59 else []
        units += [self.u(*event) for event in events]
        ids = []
        for u in units:
            ids.append(len(self.occurrences))
            self.times[u].append((t, self.presence.n))
            self.occurrences.append((t, u, self.presence.n))
            if self.names[u][0] in NOT_NEWS:
                continue
            if self.last_line is not None and u not in self.blamed:
                above = self.lines_above.setdefault(u, collections.Counter())
                above[self.last_line] += 1
                if sum(above.values()) >= 12:
                    self.blamed[u] = above.most_common(1)[0][0]
            self.last_line = u
        return ids, []

    def cause_of(self, i):
        t, u, _ = self.occurrences[i]
        above = self.lines_above.get(u)
        cause = self.blamed.get(u, above.most_common(1)[0][0] if above else None)
        if cause is None:
            return [], 1.0
        # Latest occurrence of the cause: before t or, for a different event, at t as well.
        times = self.times[cause]
        k = bisect.bisect_left(times, (t + (cause != u), -9)) - 1
        return ([(0.9, cause, times[k][0])], 0.1) if k >= 0 else ([], 1.0)

    def children(self, u):
        return []

    def reconsider(self, everything=False):
        pass


class Chronicler(exp_order.Watched):
    def __init__(self, seed, without=(), also=()):
        super().__init__(seed, tuple(without) + ("new_kinds",), also)
        self.graph = Log(PARTNER, to_partner_acts=self.graph.to_partner_acts, tones=TONES)
        self.diary, self.stated_causes, self.crossed_out = [], {}, []
        # Ids of the episodes that the chronicler wrote, by place.
        self.lines = {place: [] for place in PLACES}
        self.agenda, self.reactions_read, self.open_bets, self.who_was_in_mind = [], [], {}, None
        self.a_minute_ago = (self.energy, self.mood, self.longing)
        self.seed = seed
        self.dice = {name: np.random.default_rng(seed * 7919 + n) for n, name in enumerate(DICE)}

    # --- One minute ---

    def live(self, t, events, world_state, utterances=()):
        self.t = t
        self.present, self.in_front = world_state["present"], world_state.get("in_front", False)
        self._alarm(t)
        my_marks, self.my_marks = self.my_marks, []
        ids, _ = self.graph.live(t, [(ME, x) for x in my_marks] + list(events), self.present)
        self.presence_minutes = self.graph.presence.n
        for i in ids:
            self._read_line(i)
        if any(f.sender == PARTNER and f.to == ME and f.words[-1] == "?" for f in utterances):
            self.asked_at = t
        self.listen(utterances)
        said, hour = [], t % DAY
        if self.asleep:
            if hour == WAKES_UP:
                self.asleep = False
                self.sleep_minutes.append((self.lay_down_at, t))
                self.woke_at, self.clock = t, float(t)
        elif hour == LIES_DOWN:
            self.asleep, self.lay_down_at = True, t
            self.sleep_and_consolidate()
        else:
            if hour in YAWNS:
                self._show("yawned")
            said = self._speak(t)
            self._cross_out_late_bets(t)
            self._think(t)
        self.energy = min(1.0, self.energy + 1 / 500) if self.asleep else max(0.3, self.energy - 1 / 1700)
        self.longing = 0.0 if self.present else min(1.0, self.longing + 1 / 1400)
        self.mood *= 0.999
        self.a_minute_ago = (self.energy, self.mood, self.longing)
        return said

    def hear(self, f, counted=False):
        """Use a heard utterance to learn the language, and for nothing else."""
        Language.hear(self, f, counted)

    def _alarm(self, t):
        """Raise a signal if energy, mood or longing was changed from outside.

        Each is compared with the value that the chronicler itself left at the end of the previous minute.
        """
        for (field, channel, enough), before in zip(ALARMS, self.a_minute_ago):
            moved = getattr(self, field) - before
            if abs(moved) < enough:
                continue
            side = 1 if channel == "tiredness" or moved > 0 else -1
            noticed = OutOfRange(channel, side, 0, 9.0, t, t, None)
            noticed.noticed_at = t
            self.left_range.append(noticed)

    def _show(self, gesture):
        self.gestures.append(gesture)
        self.my_marks.append(gesture)

    # --- Log ---

    def _read_line(self, i):
        t, u, _ = self.graph.occurrences[i]
        who, what = self.unit_name(u)
        self.freq[u] = self.freq.get(u, 0) + 1
        self.place[(u, t)] = i
        if who == CLOCK:
            return
        causes, nothing = self.stated_causes[i] = self.graph.cause_of(i)
        # Its own utterances are lines like the others: predict that the partner will like this one.
        if (who, what) == (ME, "told"):
            self._bet(PARTNER, [(t, who, what), (t + 2, PARTNER, "liked it")], i)
        if who in NOT_NEWS:
            return
        if who == PARTNER and what in TONES:
            self._stopwatch(i, t, what)
        if who in self.open_bets:
            self._close_bet(who, i, t)
        feeling = self._feeling_at_random(t, who, i)
        rare = what in COMING_AND_GOING
        dice = self.dice["log"]
        if rare or dice.random() < 0.6:
            because = causes and t - causes[0][2] < 120 and not rare
            before = [(causes[0][2],) + self.unit_name(causes[0][1])] if because else []
            self._write(
                "lived",
                "lived",
                0.45,
                kind="landmark" if rare else "thread",
                facts=before + [(t, who, what)],
                feel=feeling,
                valence=feeling["v"] if feeling else 0.0,
                extra={"as_cause": bool(dice.random() < 0.5)},
            )
        if what == "started" and dice.random() < 0.12:
            self._bet(who, [(t, who, what), (t + 5, who, "finished")], i)

    def _feeling_at_random(self, t, who, i):
        """With probability 0.2, attach to the event a random emotion with a random valence."""
        dice = self.dice["feeling"]
        if dice.random() >= 0.2:
            return None
        feeling = {
            "t": t,
            "name": FEELINGS[int(dice.integers(len(FEELINGS)))],
            "strength": 0.5,
            "v": round(float(dice.normal(0, 0.4)), 2),
            "topic": who,
            "i": i,
            "cause": None,
        }
        self.feelings.append(feeling)
        self._show(FACE_OF[feeling["name"]])
        self.mood += 0.01 * feeling["v"]
        return feeling

    def _write(self, place, source, encoding_strength, **episode):
        m = self.store(source, encoding_strength, **episode)
        self.lines[place].append(m.id)
        return m

    def _stopwatch(self, i, t, reaction):
        """Attribute a reaction of the partner to an utterance by the time elapsed.

        A reaction one to three minutes after the last utterance is attributed to it, if it has none yet. The
        discovery of a lie is attributed to the last lie told.
        """
        if reaction == "found out":
            lie = next((a for a in reversed(self.acts) if a["how"] == "lie"), None)
            if lie:
                self._line_of_act(dict(lie, reaction=reaction, tone=TONES[reaction]), True)
            return
        a = self.acts[-1] if self.acts else None
        if a and not (1 <= t - a["t"] <= 3 and a["tone"] is None):
            a = None
        self.reactions_read.append([i, a and a["id"]])
        if a:
            a.update(tone=TONES[reaction], reaction=reaction, reaction_at=i)
            m = self.episodes[a["line"]]
            m.extra.update(reaction=reaction, y=TONES[reaction])
            m.valence = TONES[reaction]
            m.facts = m.facts + [(t, PARTNER, reaction)]

    # --- Predictions ---

    def _bet(self, who, facts, i):
        m = self._write("may come", "imagined", 0.35, kind="bet", facts=facts, valence=0.3)
        self.open_bets[who] = (m.id, self.t, i)

    def _close_bet(self, who, i, t):
        """Close the prediction about `who`: `i` is the line that closes it, or None if its time ran out."""
        k, _, _ = self.open_bets.pop(who)
        start, end = self.episodes[k].facts[0], self.episodes[k].facts[-1]
        would_do = (end[2],)
        if who == PARTNER:
            would_do += tuple(x for x in TONES if TONES[x] > 0)
        won = i is not None and self.unit_name(self.graph.occurrences[i][1])[1] in would_do
        self._write(
            "lived",
            "lived",
            0.4,
            kind="a_bet",
            facts=[start] + ([self.event_at(i)] if i is not None else []),
            valence=0.2 if won else -0.2,
            extra={"at": tuple(end[1:]), "won_the_bet": bool(won)},
        )

    def _cross_out_late_bets(self, t):
        late = [who for who, (_, t0, _) in self.open_bets.items() if t - t0 > (6 if who == PARTNER else 90)]
        for who in late:
            self._close_bet(who, None, t)

    def _make_up(self, dice):
        """Write an imagined episode made of two random events of the log.

        Whether it would be told as fiction or as a lie is also drawn at this point.
        """
        names = [n for n in self.graph.names if n[0] not in (CLOCK, MIRROR)]
        if len(names) <= 5:
            return None
        two = dice.integers(0, len(names), 2)
        return self._write(
            "makes up",
            "imagined",
            0.45,
            kind="invent",
            facts=[(self.t - 90 + 7 * k,) + names[int(j)] for k, j in enumerate(two)],
            valence=0.3,
            extra={
                "told_as": "lie" if dice.random() < 0.4 else "fiction",
                "opens_with_imagined": bool(dice.random() < 0.6),
            },
        )

    # --- Thoughts: random sampling ---

    def _think(self, t):
        """Generate the thoughts of this minute.

        Each thought samples one of the five places and one line of it, nearly always a recent one. Up to four
        lines are drawn, until one shares a participant with the previous thought. Now and then, an imagined
        line is also written.
        """
        dice = self.dice["mind"]
        if dice.random() < 1 / 120 and self.lines["lived"]:
            self._write_another_end(dice)
        if dice.random() < 1 / 90:
            self._make_up(dice)
        if dice.random() < 1 / 150:
            kind = "hope" if dice.random() < 0.6 else "fear"
            arrives = [(t + 60, PARTNER, "arrived")]
            self._write("may come", "imagined", 0.35, kind=kind, facts=arrives, valence=0.3)
        now = max(self.clock, float(t))
        while now < t + 1:
            place = PLACES[int(dice.choice(5, p=CHANCES))]
            if place == "now" or not self.lines[place]:
                self._look_around(now, dice)
            else:
                self._go_back_to_a_line(now, self.lines[place], dice)
            now += THOUGHT_MINUTES * (0.6 + 0.8 * dice.random())
        self.clock = now

    def _write_another_end(self, dice):
        """Write a copy of a recent line that ends with another known action of the same participant."""
        last_ones = self.lines["lived"][-60:]
        m = self.episodes[last_ones[int(dice.integers(len(last_ones)))]]
        at, who, _ = m.facts[-1]
        ends = [what for q, what in self.graph.names if q == who] if who not in NOT_NEWS else []
        if ends:
            other_end = (at, who, ends[int(dice.integers(len(ends)))])
            self._write(
                "could have been",
                "imagined",
                0.4,
                kind="what_if",
                facts=list(m.facts[:-1]) + [other_end],
                valence=0.3,
                extra={"from": m.id},
            )

    def _look_around(self, now, dice):
        """Note a thought about the latest news in the log, at times with a random emotion."""
        n = len(self.graph.occurrences)
        is_news = lambda k: self.unit_name(self.graph.occurrences[k][1])[0] not in NOT_NEWS
        i = next((k for k in range(n - 1, max(-1, n - 60), -1) if is_news(k)), None)
        feeling = FEELINGS[int(dice.integers(len(FEELINGS)))] if dice.random() < 0.4 else None
        if i is None:
            self._note_thought(now, "nothing", [], feeling)
        else:
            self._note_thought(now, "saw", [self.event_at(i)], feeling)

    def _go_back_to_a_line(self, now, lines, dice):
        for _ in range(4):
            if dice.random() < RECENT:
                k = -min(len(lines), int(dice.geometric(THE_VERY_LAST)))
            else:
                k = -1 - int(dice.integers(min(len(lines), 400)))
            m = self.episodes[lines[k]]
            if self.who_was_in_mind is None or any(f[1] in self.who_was_in_mind for f in m.facts):
                break
        # Every line is introduced by "one day", whether it happened or not.
        n = None
        if dice.random() < 0.06 and self.templates and (scene := self.chain(m.facts)):
            p = ("when", "one day", scene)
            words = self._say_inside(p)
            if words:
                n = len(self.inside)
                self.inside.append((round(now, 1), "remembering", p, words))
        self._note_thought(now, "remembering", m.facts, m.feel and m.feel["name"], m, "as when", n)

    def _note_thought(self, now, kind, facts, feeling, m=None, step=None, n=None):
        """Add a thought to the diary, with the same columns as the agent's (exp_stream.py).

        `m` is the episode that the thought went back to, and `n` the index of its words, if it has any.
        """
        us = [u for u in (self.graph.unit_index.get(tuple(f[1:])) for f in facts) if u is not None]
        self.who_was_in_mind = {f[1] for f in facts} - {ME} or None
        marks = [("q", self.unit_name(u)[0]) for u in us] + [("u", u) for u in us]
        if feeling:
            marks.append(("s", feeling))
        of, at, number = (m.kind, m.t, m.id) if m else (None, now, None)
        self.diary.append((now, kind, of, step, False, frozenset(marks), n, at, number))

    def _say_inside(self, p):
        """Put a thought into words with a separate random generator, leaving no trace for the speech."""
        aside, self.z_speech = self.z_speech, self.dice["inner voice"]
        try:
            return self.say(p)
        finally:
            self.z_speech, self.used = aside, []

    # --- Speech: the agenda, or the latest event ---

    def _is_news_to_tell(self, k):
        return self.episodes[k].kind in ("thread", "landmark")

    def _what_to_tell(self):
        ids = self.agenda[:FROM_THE_AGENDA]
        ids = ids + [k for k in self.lines["lived"][-6:] if self._is_news_to_tell(k)]
        return [self.episodes[k] for k in ids + self.lines["makes up"][-1:]]

    def _options_to_tell(self, m, recency, asked_at):
        """Return the only option for telling this episode, with the terms that support it.

        The support is 1.0 if the episode is on the agenda and 0.5 otherwise. An imagined episode already
        states whether it is told as fiction or as true.
        """
        who, what = m.facts[-1][1:]
        how = "as lived" if m.source == "lived" else m.extra.get("told_as", "fiction")
        on_the_agenda = m.id in self.agenda
        x = np.zeros(N_FEATURES + 2)
        x[VERB_COL], x[AGENT_COL] = self.encode(what), self.encode(who)
        x[IX["novelty"]] = float(how == "as lived")
        x[IX["is fiction"]] = float(how == "fiction")
        x[IX["is lie"]] = float(how == "lie")
        other_reason = "was_asked" if asked_at and not on_the_agenda else "experiment"
        return [
            {
                "kind": "told",
                "episode": m.id,
                "long story": False,
                "topic": [tuple(f) for f in m.facts],
                "x": x,
                "fiction_told": how == "fiction",
                "felt": False,
                "appraisal": None,
                "i_know": m.source,
                "source": m.source,
                "how": how,
                "terms": {
                    "decided": 1.0 if on_the_agenda else 0.0,
                    other_reason: 0.0 if on_the_agenda else 0.5,
                },
            }
        ]

    def of_act(self, o):
        """Return the proposition that the act expresses.

        The form of the sentence is stored with the episode. It is not derived from the id of the episode,
        which depends on the other parts.
        """
        m = self.episodes[o["episode"]]
        self.occurrence_meant = {tuple(f[1:]): f[0] for f in o["topic"]}
        p = self.chain(o["topic"], bool(m.extra.get("as_cause")))
        if not o["fiction_told"]:
            return p
        return ("imagined", ME, p) if m.extra.get("opens_with_imagined") else ("a_story", ME, PARTNER, p)

    def _speak(self, t):
        asked = self.asked_at is not None and t - self.asked_at < 15
        silent_for = SILENT_IF_ASKED if asked else SILENT_FOR
        if not self.present or t < DAY or t - self.last_utterance_at < silent_for:
            return []
        dice = self.dice["counter"]
        candidates = [self.episodes[k] for k in self.agenda[:FROM_THE_AGENDA]]
        # Made-up scenes are generated here, with no access to the thoughts.
        if not candidates and dice.random() < 0.3:
            candidates += [m for m in (self._make_up(dice) for _ in range(3)) if m]
        else:
            untold = [
                k
                for k in self.lines["lived"][-40:]
                if self._is_news_to_tell(k) and not self.episodes[k].told_at and k not in self.agenda
            ]
            candidates += [self.episodes[k] for k in untold[::-1][:5]]
        weight = lambda o: sum(o["terms"].values())
        options = [o for m in candidates for o in self._options_to_tell(m, 0.0, asked)]
        for o in sorted(options, key=lambda o: -weight(o)):
            if weight(o) <= 0:
                break
            wanted = self.of_act(o)
            words = self.say(wanted)
            if words is None:
                continue
            self.commit_said()
            self.asked_at = None
            self.agenda = [k for k in self.agenda if k != o["episode"]]
            self.episodes[o["episode"]].told_at.append(t)
            motive = max(o["terms"], key=o["terms"].get)
            self._register(o, motive, asked, words=words, wanted=wanted, rest=[])
            return [
                {
                    "topic": o["topic"],
                    "tale": True,
                    "fiction_told": o["fiction_told"],
                    "felt": False,
                    "act": o["id"],
                    "words": words,
                    "wanted": wanted,
                    "rest": [],
                }
            ]
        # Items that cannot be put into words leave the agenda.
        first_option = lambda k: self._options_to_tell(self.episodes[k], 0.0, False)[0]
        self.agenda = [k for k in self.agenda if self.say(self.of_act(first_option(k))) is not None]
        return []

    def _register(self, o, motive, asked, **words):
        """Add the utterance to the list of acts, and to the log as an episode."""
        self.last_utterance_at = self.t
        self.my_marks.append("told")
        o.update(
            id=len(self.acts),
            t=self.t,
            cost=0.0,
            motive=motive,
            cause=(None, 0.0, None),
            tone=None,
            expected=0.0,
            was_asked=asked,
            regime="usual",
            could_have=None,
            u=1.0,
            net_value=1.0,
            with_partner=0,
            **words,
        )
        self.acts.append(o)
        o["line"] = self._line_of_act(o).id

    def register_answer(self, m):
        """Register an answer to the partner as an act, like any other utterance.

        Added for the evaluation, so that the chronicler can be asked for a story.
        """
        self._register(self._options_to_tell(m, 0.0, True)[0], "was_asked", True)

    def _line_of_act(self, a, later=False):
        """Write the episode of an utterance, with the reaction of the partner if there was one."""
        y = a.get("tone") or -0.25
        reaction = a.get("reaction")
        facts = [tuple(f) for f in a["topic"][-1:]] + [(a["t"], ME, "told")]
        if reaction:
            facts.append((self.t, PARTNER, reaction))
        extra = {
            "x": a["x"],
            "y": y,
            "act": a["id"],
            "motive": a["motive"],
            "cause": a["cause"],
            "could_have": None,
            "how": a["how"],
            "reaction": reaction,
            "with_partner": 0,
            "changed": False,
            "hastened": 0.0,
            "kind": "told",
            "long story": False,
            "later": later,
            "doubt": False,
        }
        return self._write("lived", "lived", 0.5, t=a["t"], kind="act", facts=facts, valence=y, extra=extra)

    # --- Night ---

    def sleep_and_consolidate(self):
        """Run the nightly update.

        Cancels the attribution of the reactions of the day that came soon after the teacher spoke, sets the
        agenda of the next day to the rarest events of the day, and learns from the sentences heard.
        """
        for x in self.reactions_read:
            i, act = x
            t = self.graph.occurrences[i][0]
            if t < self.woke_at or act is None or not self._teacher_had_spoken(i, t):
                continue
            reaction = self.unit_name(self.graph.occurrences[i][1])[1]
            self.crossed_out.append([self.t, act, reaction, None])
            self.acts[act].update(tone=None, reaction=None)
            self.episodes[self.acts[act]["line"]].extra.update(reaction=None)
            x[1] = None
        what = lambda k: tuple(self.episodes[k].facts[-1][1:])
        on_how_many_days = lambda k: len(self._days_of(self.graph.unit_index[what(k)]))
        today = [
            k
            for k in self.lines["lived"][-400:]
            if self.episodes[k].t >= self.woke_at and self._is_news_to_tell(k)
        ]
        self.agenda, already = [], set()
        for k in sorted(today, key=on_how_many_days):
            if what(k) not in already and len(self.agenda) < 2 * FROM_THE_AGENDA:
                already.add(what(k))
                self.agenda.append(k)
        self.day_stories.append(
            DayStory(
                day=self.woke_at // DAY,
                since=self.woke_at,
                t=self.t,
                parts=[],
                valence=0.0,
                learned=[],
                with_partner={},
                feelings=collections.Counter(),
                current_regime=0,
                want=[],
                dropped_at=[],
                tomorrow=None,
            )
        )
        self.study()

    def _teacher_had_spoken(self, i, t):
        """Return whether the teacher spoke within the three minutes before line `i`."""
        lines = [self.graph.occurrences[k] for k in range(max(0, i - 12), i)]
        return any(self.unit_name(u)[0] == TEACHER_AS_SEEN and 0 <= t - at <= 3 for at, u, _ in lines)

    def _days_of(self, u):
        return {t // DAY for t, _ in self.graph.times[u]}

    # --- Life story: rare events, by a random preference fixed at the start ---

    def _taste(self, u):
        """Return a random preference for this event, fixed by the seed and independent of the life.

        The name is hashed with the spelling of the recorded lives (recorded_names.py).
        """
        return zlib.crc32(f"{self.seed} {as_recorded(self.unit_name(u))}".encode("utf-8"))

    def _rare_things(self, n, of=None):
        """Return up to `n` rare events in order, each with the minute of its first occurrence.

        Rare events occurred on at most FEW_DAYS days. They are taken by `_taste`, after up to two arrivals or
        departures of services, and only if they can be put into words. `of` restricts them to one
        participant.
        """
        us = []
        for u, times in enumerate(self.graph.times):
            who = self.unit_name(u)[0]
            if not times or who in NOT_NEWS + (TEACHER_AS_SEEN,) or of is not None and who != of:
                continue
            if len(self._days_of(u)) <= FEW_DAYS:
                us.append(u)
        us.sort(key=self._taste)
        moves = [u for u in us if self.unit_name(u)[1] in COMING_AND_GOING][:2]
        out = []
        for u in moves + [u for u in us if u not in moves]:
            if len(out) == n:
                break
            p = ("event",) + self.unit_name(u)
            if self.say(p):
                out.append((self.graph.times[u][0][0], p))
        return in_order(out)

    def turning_points(self):
        """Return one turning point for each day on which a service moved in or out."""
        first_of_day = {}
        for t, u, _ in self.graph.occurrences:
            if self.unit_name(u)[1] in COMING_AND_GOING:
                first_of_day.setdefault(t // DAY, (t, self.unit_name(u)))
        phases = [{"since": 0, "cause": ("i was born", None)}]
        for t, (who, what) in first_of_day.values():
            phases.append({"since": t, "cause": ("who", who, what == "moved in")})
        for phase, following in zip(phases, phases[1:] + [None]):
            phase.update(
                self_model={},
                valence=0.0,
                who=[],
                until=following["since"] if following else self.t,
                landmark=None,
                rules=None,
                changed=None,
                strength_left=1.0,
            )
        return [(1.0 / (1 + k), a, b) for k, (a, b) in enumerate(zip(phases, phases[1:]))]

    def _answer_who_i_am(self, ws=()):
        """Return ready-made sentences about itself.

        They say that it tells what happened, that it likes the partner to laugh and, if it has spoken of any
        service, that the partner likes to hear about the one that it speaks of most.
        """
        spoke_of = collections.Counter(a["topic"][-1][1] for a in self.acts if a["topic"][-1][1] in ARTICLE)
        out = [("is_now", ME, "as lived"), ("likes_when", ME, ("event", PARTNER, "laughed"))]
        if spoke_of:
            out.append(("likes_hearing_of", PARTNER, ME, spoke_of.most_common(1)[0][0]))
        return out

    def life_in_pieces(self, detail=0):
        """Return the life in the pieces that the agent also uses: ([propositions], time, kind, episode).

        Here no piece has an episode.
        """
        nobody = NOT_NEWS + (TEACHER_AS_SEEN,)
        first = next((u for _, u, _ in self.graph.occurrences if self.unit_name(u)[0] not in nobody), None)
        pieces = []
        if first is not None:
            p = ("first_memory", ME, ("event",) + self.unit_name(first))
            pieces.append(([p], -3, "first_memory", None))
        pieces += [([("when", t, p)], t, "when:one day", None) for t, p in self._rare_things(IN_A_LIFE)]
        what_it_is, *what_is_liked = self._answer_who_i_am()
        pieces.append(([("when", "now", what_it_is)], self.t, "when:now", None))
        pieces += [([p], self.t, p[0], None) for p in what_is_liked]
        hopes = ("hopes_it_will", ME, ("event", PARTNER, "arrived"))
        return pieces + [([hopes], self.t + 1, "hopes_it_will", None)]

    def story_of(self, q):
        pieces = [([("known_since", ME, q, "from the start")], -3, "known_since", None)]
        return pieces + [([("when", t, p)], t, "when:one day", None) for t, p in self._rare_things(2, q)]
