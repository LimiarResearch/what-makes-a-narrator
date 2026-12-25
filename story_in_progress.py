"""The story in progress: a story that the agent makes up about what it is living, while it lives it.

When the agent notices that an internal channel has left its normal range, or when it is bored, it builds a
story with four roles:

- wanted: an outcome that it would like now (for example, that the partner laughs), among those it has already
  observed.
- helper: the event most often present in the hour before the last three occurrences of that outcome. Two or
  three coincidences are enough, and there need not be any causal relation.
- hindrance: the event with the largest total negative value over the last 24 hours.
- move: the manner of speaking that the agent remembers having led to that outcome, even if only once. Without
  such a memory it is a report or a fiction, sampled uniformly at random. If the outcome is not a reaction of
  the partner there is no move, and the agent waits.

The structure is hand-written, as is that of the life story. What fills the roles comes from the agent's life
and is often wrong. While the story lasts it competes for the workspace, events are read according to their
role in it (the helper opens the time for the move, the hindrance lowers the agent's belief in the story), and
the move adds a term to the value of the utterances in that manner. The story ends when the outcome comes,
when its time runs out, when the agent stops believing in it, when the agent sleeps, or when a reaction was
wanted and the partner leaves. There is one story at a time. Afterwards, what happened in it is stored as a
lived episode.

The name of the component is "story_in_progress". Without it, a life is identical, minute by minute, to that
of the agent without this module.
"""

import collections, math
import numpy as np
from recorded_names import in_order
from world import DAY, ME, MIRROR, PARTNER

# Window before the outcome in which the helper is searched, and lifetime of a story without progress, in
# minutes; weight of the move in the choice of an act.
NEARBY, LASTS, WEIGHT = 60, 150, 0.45
REACTIONS = ("laughed", "liked it", "thanked", "asked")


class Story:
    """A story in progress.

    `wanted`, `helper` and `hindrance` are events (who, what) and `move` is a manner of speaking. `belief` is
    the degree to which the agent believes in the story, `until` the minute at which it expires, and
    `its_time_until` the end of the time for the move.
    """
    __slots__ = (
        "id",
        "born",
        "wanted",
        "helper",
        "hindrance",
        "move",
        "until",
        "belief",
        "its_time_until",
        "steps",
        "m",
        "prompted_by",
        "ended",
        "came_true",
    )

    def __init__(self, **k):
        for n in self.__slots__:
            setattr(self, n, k.get(n))

    def role(self, n):
        return (
            "wanted"
            if n == self.wanted
            else "helper"
            if n == self.helper
            else "hindrance"
            if n == self.hindrance
            else None
        )


class StoryInProgress:
    """Mixin that adds the story in progress to an agent: class X(StoryInProgress, Narrator)."""
    story_now = None

    def _stories(self):
        return self.__dict__.setdefault("stories", [])

    # --- Beginning of a story ---

    def _urge_for_a_story(self):
        """Return the activation for making up a story.

        It is the larger of the contributions of boredom and of an internal deviation noticed in the last
        hour, scaled by energy, so that a tired agent makes up fewer stories, and reduced after a recent
        story.
        """
        noticed = max(
            (
                f.encoding_strength
                for f in self.out_of_range.values()
                if f.noticed_at is not None and self.t - f.noticed_at < 60
            ),
            default=0.0,
        )
        return self.energy * max(
            0.9 * noticed, 0.7 * self.boredom
        ) * self._freshness("making_up_a_story", 180)

    def _which_end_it_wants(self):
        """Choose the outcome that the story aims at, or None.

        The candidates are the reactions of the partner if they are present, their arrival if they are not,
        and the possible endings of the open threads. They must have occurred at least twice and have a value
        above 0.1. The choice favours value, with log-normal noise, and disfavours the outcomes of the last
        six stories.
        """
        options = {
            self.graph.unit_index.get((PARTNER, what))
            for what in (REACTIONS if self.present else ("arrived",))
        } | {v for f in self.threads for (v, *_), w in zip(f.children, f.remainder) if w > 0.12}
        options = [
            u for u in options if u is not None and self.freq.get(u, 0) >= 2 and self.value_of(u) > 0.1
        ]
        if not options:
            return None
        used = collections.Counter(story.wanted for story in self._stories()[-6:])
        return max(
            options,
            key=lambda u: self.value_of(u) * math.exp(
                0.7 * self.rng.standard_normal()
            ) / (1 + used[self.unit_name(u)]),
        )

    def _who_was_around(self, u):
        """Return the event most often present in the hour before the last three occurrences of `u`, or None.

        Events of the agent, the partner, the mirror and the clock do not count. Ties are broken at random.
        """
        c = collections.Counter()
        for t, _ in list(self.graph.times[u])[-3:]:
            seen = set()
            for k in range(len(self.graph.occurrences) - 1, -1, -1):
                s, v, _ = self.graph.occurrences[k]
                if s < t - NEARBY:
                    break
                who, what = self.unit_name(v)
                if s < t and v != u and who not in (ME, PARTNER, MIRROR, "clock") and v not in seen:
                    seen.add(v)
                    c[v] += 1
        return max(c, key=lambda v: c[v] + 0.5 * self.rng.random()) if c else None

    def _who_hinders(self, not_these):
        """Return the event with the largest total negative value over the last 24 hours, or None."""
        c = {}
        for k in range(len(self.graph.occurrences) - 1, -1, -1):
            t, v, _ = self.graph.occurrences[k]
            if t < self.t - DAY:
                break
            who, what = self.unit_name(v)
            if who not in (ME, MIRROR, "clock") and v not in not_these and self.value_of(v) < -0.08:
                c[v] = c.get(v, 0.0) - self.value_of(v)
        return max(c, key=c.get) if c else None

    def _which_move(self, u):
        """Return the manner of speaking remembered to have led to outcome `u`; one act is enough.

        The choice favours the manners with the strongest memories, with log-normal noise, and excludes lying.
        If no act is remembered, it is a report or a fiction, sampled uniformly at random. Return None if the
        outcome is not a reaction of the partner.
        """
        who, what = self.unit_name(u)
        if who != PARTNER or what == "arrived":
            return None
        c = collections.Counter()
        for m in self.episodes:
            if m.kind == "act" and m.extra["reaction"] == what:
                c[self._manner_of(m.extra["how"])] += self.strength(m)
        c.pop("lie", None)
        return (
            max(c, key=lambda j: c[j] * math.exp(0.5 * self.rng.standard_normal()))
            if c
            else ("as lived", "fiction")[int(self.rng.integers(2))]
        )

    def _invent_a_story(self):
        self.passed["making_up_a_story"] = self.clock
        u = self._which_end_it_wants()
        if u is None:
            return None
        a = self._who_was_around(u)
        e = self._who_hinders({u, a})
        n = lambda v: self.unit_name(v) if v is not None else None
        prompted_by = next(
            (
                f.channel
                for f in self.out_of_range.values()
                if f.noticed_at is not None and self.t - f.noticed_at < 60
            ),
            "boredom",
        )
        story = self.story_now = Story(
            id=len(self._stories()),
            born=self.t,
            wanted=n(u),
            helper=n(a),
            hindrance=n(e),
            move=self._which_move(u),
            until=self.t + LASTS,
            belief=0.5,
            its_time_until=-1,
            steps=[],
            prompted_by=prompted_by,
        )
        self._stories().append(story)
        self._see_the_story(story)
        return story

    # --- While the story lasts ---

    def _see_the_story(self, story):
        """Bring the story into the workspace, as the scene of what is still missing for the outcome.

        The scene is stored as an imagined episode the first time, and updated and retrieved after that.
        """
        t = self.t
        facts = (
            ([(t + 5,) + story.helper] if story.helper and self.t > story.its_time_until else [])
            + ([(t + 6, ME, "warned" if story.move == "warning" else "told")] if story.move else [])
            + [(t + 8,) + story.wanted]
        )
        if story.m is None:
            story.m = self.store(
                "imagined",
                0.4,
                kind="story",
                facts=facts,
                feel=self.feel("hope", 0.3, 0.1, story.wanted[0]),
                valence=0.3,
                extra={"story": story.id},
            )
        else:
            story.m.facts = facts
            self.retrieve(story.m, 0.3)
        # Marked as already told, so that the agent does not offer it to the partner as something to tell.
        story.m.told_at = [t] * 3
        return story.m

    def _unfinished_pulls(self):
        options = super()._unfinished_pulls()
        if "story_in_progress" in self.without:
            return options
        story = self.story_now
        if story is None:
            v = self._urge_for_a_story()
            options += [(v, "making_up_a_story", None)] if v > 0.08 and self.t > 2 * DAY else []
        else:
            options.append(
                (
                    (0.15 + 0.35 * story.belief) * (
                        1.4 if self.t <= story.its_time_until else 1.0
                    ) * self._freshness(("story", story.id), 10),
                    "story",
                    story,
                )
            )
        return options

    def _enter_workspace(self, encoding_strength, kind, x):
        if kind == "making_up_a_story":
            story = self._invent_a_story()
            kind, x = ("imagining", story.m) if story else ("nothing", None)
        elif kind == "story":
            self.passed[("story", x.id)] = self.clock
            kind, x = "imagining", self._see_the_story(x)
        return super()._enter_workspace(encoding_strength, kind, x)

    def _on_event(self, i, world_state):
        """Process an event and, if it has a role in the story in progress, update the story.

        The wanted outcome ends the story. The helper raises the belief by 0.25, opens 20 minutes for the move
        and keeps the story open for at least another hour. The hindrance lowers the belief by 0.2 and arouses
        distress.
        """
        r = super()._on_event(i, world_state)
        story = self.story_now
        if story is None or "story_in_progress" in self.without or self._is_inner_event(i):
            return r
        role = story.role(self.event_at(i)[1:])
        if role is None:
            return r
        story.steps.append((self.t, role, i))
        if role == "wanted":
            self._end_the_story(True, i)
        elif role == "helper":
            story.belief = min(1.0, story.belief + 0.25)
            story.its_time_until = self.t + 20
            story.until = max(story.until, self.t + 60)
        else:
            story.belief -= 0.2
            self.feel("distress", 0.3, -0.1, story.hindrance[0], i)
        # An event with a role in the story has a salience of at least 0.55.
        return (max(r[0], 0.55),) + tuple(r[1:]) if r else (0.55, "saw", i, None)

    def _update_pull(self):
        super()._update_pull()
        story = self.story_now
        if story is None:
            return
        story.belief -= 0.15 / 60
        if (
            self.t > story.until
            or story.belief < 0.1
            or self.asleep
            or story.wanted[1] in REACTIONS and not self.present
        ):
            self._end_the_story(False, None)

    def _end_the_story(self, came_true, i):
        story, self.story_now = self.story_now, None
        story.ended, story.came_true = self.t, came_true
        self.passed["making_up_a_story"] = self.clock
        s = self.feel(
            "pride" if came_true else "disappointment",
            0.45 if came_true else 0.25,
            0.35 if came_true else -0.15,
            ME,
            i,
        )
        facts = (
            [self.event_at(k) for _, role, k in story.steps if role in ("helper", "wanted")]
            + [
                (t, ME, "warned" if story.move == "warning" else "told")
                for t, role, _ in story.steps
                if role == "move"
            ]
        )
        if facts:
            self.store(
                "lived",
                0.5 if came_true else 0.3,
                kind="thread",
                facts=in_order(facts)[-3:],
                feel=s,
                valence=0.35 if came_true else -0.15,
                extra={"story": story.id, "came_true": came_true},
            )

    # --- Influence on what the agent does ---

    def _weigh_the_move(self, what):
        """Add the weight of the story to an option whose manner of speaking is the move.

        The term is WEIGHT times the belief in the story and the extent to which the partner is listening,
        halved outside the 20 minutes that follow the helper.
        """
        story = self.story_now
        if (
            story is None
            or "story_in_progress" in self.without
            or story.move is None
            or self._manner_of(what["how"]) != story.move
        ):
            return what
        x = WEIGHT * story.belief * (
            1.0 if self.t <= story.its_time_until else 0.5
        ) * self.partner_listening()
        what["terms"]["decided"] = what["terms"].get("decided", 0.0) + x
        what["story"] = (story.id, round(float(x), 3))
        return what

    def _consider_warning(self, f, recency):
        return self._weigh_the_move(super()._consider_warning(f, recency))

    def _options_to_tell(self, m, recency, asked_at):
        return [self._weigh_the_move(what) for what in super()._options_to_tell(m, recency, asked_at)]

    def _choose(self):
        """Choose an act; with the story in the workspace, consider everything the agent has to tell.

        The scene is presented to the base method as longing, a content for which it searches memory for
        something to tell.
        """
        c = self.scene
        if (
            self.story_now is not None
            and self.story_now.move
            and c.kind == "imagining"
            and c.target is self.story_now.m
        ):
            c.kind = "longing"
            try:
                return super()._choose()
            finally:
                c.kind = "imagining"
        return super()._choose()

    def _perform(self, what, cost, asked_at):
        if "story" in what and self.story_now is not None:
            self.story_now.steps.append((self.t, "move", None))
        return super()._perform(what, cost, asked_at)

    # --- Expression in words ---

    def _what_i_imagine(self, m):
        if m.kind != "story":
            return super()._what_i_imagine(m)
        story = (
            self.story_now if self.story_now is not None and self.story_now.id == m.extra["story"] else None
        )
        f = ("event",) + tuple(m.facts[-1][1:])
        role = self.chain(m.facts)
        if story is None:
            return [("imagined", ME, role)] if role else []
        out = (
            [("hopes_it_will", ME, f), ("not",) + tuple(story.wanted)]
            + ([("imagined", ME, role)] if role else [])
        )
        if self.t <= story.its_time_until and story.helper:
            out = [("event",) + tuple(story.helper), ("hopes_it_will", ME, f)]
        return (
            out
            + (
                [("fears_it_will", ME, ("event",) + tuple(story.hindrance))]
                if story.hindrance and story.belief < 0.4
                else []
            )
        )
