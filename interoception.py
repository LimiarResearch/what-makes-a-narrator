"""Interoception: detection of unusual internal states, which are then processed as events.

Eleven internal channels (`CHANNELS`) are monitored in parallel during every waking minute: fatigue, mood,
longing for the partner, boredom, tension of the open threads, share of recent thought devoted to a single
actor, pace of thought, share of remembered or imagined content, emotional tone of thought, emotion not yet
told, and time since the last utterance.

The normal range of a channel is not given to the agent. It is learned from the agent's own life at three time
scales, of about an hour, a day and ten days. A value within the range has no effect; leaving the range is an
event. It enters the event graph like the events of the environment, so that its causes and consequences can
be learned (event_graph.py), and it competes for the workspace with them; the candidates that lose remain at
the margin (workspace.py).

When such an event wins the workspace:

- the agent updates its knowledge of its own state and looks for an event that explains it;
- if thought was concentrated on one actor, contents about that actor are less salient for some hours;
- if emotion had accumulated without being told, the agent looks for an episode to tell.

Episodes are also retrieved more easily in the internal state in which they were encoded.

Both the state noticed and its presumed cause may be wrong. The presumed cause is evaluated by deletion of the
event (experiments/exp_inner_reasons.py).
"""

import collections, math
import numpy as np
from world import DAY, ME, PARTNER

TIME_SCALES = np.array([[60.0], [1000.0], [10000.0]])  # In waking minutes: about an hour, a day and ten days.
RARITY = math.log10(200)  # Threshold of rarity, in log10 units: a deviation seen at most once in 200 samples.
EVERY, N_STORED = 20, 1500  # Interval between stored deviations, in waking minutes, and number kept.
THOUGHT_WINDOW = 60.0  # Length of the window of recent thought, in minutes.
CHANNELS = (
    "tiredness",
    "spirits",
    "longing",
    "boredom",
    "strain",
    "dwelling",
    "pace",
    "elsewhere",
    "tint",
    "unsaid",
    "quiet",
)
CHANNEL_INDEX = {k: i for i, k in enumerate(CHANNELS)}
TWO_SIDED = ("spirits", "tint")  # Only in these channels does an unusually low value also count.
# States that have a word in the agent's language, as (channel, side); the agent cannot name the others.
STATE_NAMES = {
    ("tiredness", 1): "tiredness",
    ("spirits", -1): "sadness",
    ("spirits", 1): "joy",
    ("longing", 1): "longing",
    ("boredom", 1): "boredom",
    ("strain", 1): "distress",
    ("pace", 1): "agitation",
    ("elsewhere", 1): "distraction",
    ("unsaid", 1): "urge to speak",
}
INSIDE, PHASE_END = "inside: ", "over: "


class OutOfRange:
    """Record a period in which an internal channel is outside its normal range.

    `side` is 1 above the range and -1 below it, `scale` is the index of the time scale at which the deviation
    is rarest, and `rarity` is in log10 units. `since` is the estimated onset and `t` the minute of detection.
    `about` is the actor on which thought was concentrated (channel "dwelling" only). `i` and `cause` are the
    indices, in the event graph, of the event itself and of its presumed cause.
    """
    __slots__ = (
        "channel", "side", "scale", "rarity", "since", "t", "cause", "about", "noticed_at", "end", "i"
    )

    def __init__(self, channel, side, scale, rarity, since, t, about):
        self.channel, self.side, self.scale, self.rarity, self.since, self.t, self.about = (
            channel, side, scale, rarity, since, t, about
        )
        self.cause = self.noticed_at = self.end = self.i = None

    @property
    def unit_name(self):
        return STATE_NAMES.get((self.channel, self.side))

    @property
    def encoding_strength(self):
        return min(0.6, 0.15 + 0.1 * self.rarity)


class Interoception:
    def _init_interoception(self):
        C = len(CHANNELS)
        self.normal, self.n_looks = np.zeros((3, C)), 0
        self.deviations = np.zeros((N_STORED, 3, C))
        self.n_deviations = 0
        self.trajectory = collections.deque(maxlen=DAY)
        self.out_of_range, self.left_range = {}, []
        self.dropped_at = {}
        self.trail = collections.deque()
        self.time_on, self.trail_time, self.trail_far, self.trail_tint = (
            collections.defaultdict(float), 0.0, 0.0, 0.0
        )
        self.unsaid = (-99, 0.0, None)

    # --- Internal channels ---

    def _scene_subject(self, c):
        """Return the actor that workspace content `c` is about, or None."""
        if c.us:
            return self.unit_name(c.us[-1])[0]
        return PARTNER if c.kind in ("longing", "what is unfinished", "you asked", "regime episode") else None

    def _thought_ended(self, c, until):
        """Add a finished workspace content to the window of recent thought.

        The window keeps the total duration of thought, the duration per actor, the duration of remembered or
        imagined content, and the sum of valence times duration.
        """
        d = max(0.0, until - c.starts)
        q = self._scene_subject(c)
        m = c.target
        far = c.kind in ("remembering", "imagining")
        tint = (
            float(m.valence)
            if far or c.kind == "something to tell"
            else float(self.value_of(c.us[-1]))
            if c.us
            else 0.0
        )
        self.trail.append((until, d, q, far, tint))
        self.trail_time += d
        self.time_on[q] += d
        self.trail_far += d * far
        self.trail_tint += d * tint
        while self.trail and self.trail[0][0] < until - THOUGHT_WINDOW:
            _, d, q, far, tint = self.trail.popleft()
            self.trail_time -= d
            self.time_on[q] -= d
            self.trail_far -= d * far
            self.trail_tint -= d * tint

    def _kept_inside(self):
        """Return the summed emotional strength of the recent episodes that have not been told.

        The last 150 episodes are considered, and the contribution of each decays with a time constant of one
        day. The sum and the strongest of these episodes are recomputed every 10 minutes.
        """
        if self.t - self.unsaid[0] >= 10:
            from acting import NOT_STORIES
            ms = [
                (m.feel["strength"] * math.exp(-(self.t - m.t) / DAY), m)
                for m in self.episodes[-150:]
                if m.feel and not m.told_at and m.kind not in NOT_STORIES
            ]
            self.unsaid = (self.t, sum(x for x, _ in ms), max(ms, key=lambda x: x[0])[1] if ms else None)
        return self.unsaid[1]

    def _channels_now(self):
        n = max(self.trail_time, THOUGHT_WINDOW / 3)
        return np.array(
            [
                1 - self.energy,
                self.mood,
                self.longing,
                self.boredom,
                sum(f.tension for f in self.threads),
                max(self.time_on.values(), default=0.0) / n,
                len(self.trail) / THOUGHT_WINDOW,
                self.trail_far / n,
                self.trail_tint / n,
                self._kept_inside(),
                math.log1p(min(self.t - self.last_utterance_at, 9999)),
            ]
        )

    # --- Detection of unusual states ---

    def _look_inside(self):
        """Update the baseline of every channel for one waking minute and detect unusual deviations.

        The baselines are running means at the three time scales. The rarity of a deviation is minus log10 of
        the fraction of the stored deviations that are at least as large, taken at the time scale where it is
        highest. A channel leaves its normal range when the rarity reaches `RARITY`; it returns when the
        rarity falls below half of that value or the deviation changes side. At least 100 stored deviations
        are required.
        """
        if "interoception" in self.without or self.asleep:
            return
        x = self._channels_now()
        self.n_looks += 1
        self.normal += (x - self.normal) / np.minimum(self.n_looks, TIME_SCALES) if self.n_looks > 1 else x
        d = x - self.normal
        self.trajectory.append((self.t, x))
        n = min(self.n_deviations, N_STORED)
        if n >= 100:
            A = self.deviations[:n]
            above, below = (np.log10((n + 1) / (1 + (y).sum(0))) for y in (A >= d, A <= d))
            e = np.maximum(above, below)
            s = e.argmax(0)
            for k in range(len(CHANNELS)):
                r = float(e[s[k], k])
                f = self.out_of_range.get(k)
                side = 1 if above[s[k], k] >= below[s[k], k] else -1
                if side < 0 and CHANNELS[k] not in TWO_SIDED:
                    r = 0.0
                if f is not None and (r < 0.5 * RARITY or f.side != side):
                    self._back_in_range(k, f)
                    f = None
                if r < RARITY:
                    continue
                if f is None:
                    self._leaves_range(k, side, int(s[k]), r, x[k], float(d[s[k], k]))
                else:
                    f.rarity = max(f.rarity, r)
        if self.n_looks % EVERY == 0:
            self.deviations[self.n_deviations % N_STORED] = d
            self.n_deviations += 1

    def _leaves_range(self, k, side, s, r, x, d):
        """Open an unusual state of channel `k` and queue the corresponding internal event.

        The onset is the beginning of the uninterrupted period in which the deviation has been at least half
        of its present size.
        """
        since = self.t
        for t, y in reversed(self.trajectory):
            if (y[k] - (x - d)) * side < 0.5 * abs(d):
                break
            since = t
        f = self.out_of_range[k] = OutOfRange(
            CHANNELS[k],
            side,
            s,
            r,
            since,
            self.t,
            max(self.time_on, key=self.time_on.get, default=None) if CHANNELS[k] == "dwelling" else None,
        )
        self.left_range.append(f)
        self.my_marks.append(INSIDE + CHANNELS[k] + ("+" if side > 0 else "-"))

    def _back_in_range(self, k, f):
        """Close the unusual state `f` of channel `k`.

        If the agent had noticed the state and it lasted at least 60 minutes, its end is queued as an event
        too, from which the event graph can learn what brings relief.
        """
        f.end = self.t
        del self.out_of_range[k]
        if f.noticed_at is not None and f.end - f.t >= 60:
            self.my_marks.append(PHASE_END + CHANNELS[k] + ("+" if f.side > 0 else "-"))

    def _inner_knock(self, i):
        """Return the workspace candidate for internal event `i`, or None if the state is already over.

        Like the agent's own acts, an internal event is received in the minute after it occurs.
        """
        f = self._open_channel_of(i)
        if f is None:
            return None
        f.i = i
        return f.encoding_strength, "saw", i, None

    def _only_inside(self, u):
        """Return whether unit `u` is an internal event, as opposed to an act of the agent."""
        return self.unit_name(u)[1].startswith((INSIDE, PHASE_END))

    def _is_inner_event(self, i):
        q, o = self.unit_name(self.graph.occurrences[i][1])
        return q == ME and o.startswith(INSIDE)

    def _open_channel_of(self, i):
        return (
            self.out_of_range.get(
                CHANNEL_INDEX[self.unit_name(self.graph.occurrences[i][1])[1][len(INSIDE):-1]]
            )
            if self._is_inner_event(i)
            else None
        )

    # --- Attribution of internal states to events ---

    def _where_it_came_from(self, f, i):
        """Return the index of the event presumed to have caused state `f`, or None if it is unknown.

        `i` is the index of the internal event itself. A learned causal link is used if it is at least as
        probable as the absence of a known cause; events of the clock and of the agent are excluded. Otherwise
        the cause is read from the channel:

        - "strain": the event that opened the thread with the highest tension;
        - "unsaid": the last event of the strongest episode not yet told;
        - "dwelling": the latest event of the actor concerned, among the last 400 events;
        - "longing", if the partner is absent: their latest departure, among the last 400 events;
        - "spirits": the event of the strongest emotion of the same sign within 3 minutes of the onset.

        For the other channels the cause is unknown.
        """
        c, nothing = self.graph.cause_of(i)
        for p, u, t in c:
            if p >= nothing and self.unit_name(u)[0] not in ("clock", ME):
                return self.place.get((u, t))
        if f.channel == "strain" and self.threads:
            return max(self.threads, key=lambda x: x.tension).i
        if f.channel == "unsaid" and self.unsaid[2] is not None:
            a = self.unsaid[2].facts[-1]
            return self.place.get((self.graph.unit_index.get(tuple(a[1:])), a[0]))
        if (
            f.channel == "dwelling"
            or f.channel == "longing" and (not self.present or "what moved it most" in self.also)
        ):
            q = f.about if f.channel == "dwelling" else PARTNER
            return next(
                (
                    k
                    for k in range(
                        len(self.graph.occurrences) - 1, max(-1, len(self.graph.occurrences) - 400), -1
                    )
                    if self.unit_name(self.graph.occurrences[k][1])[0] == q
                    and (f.channel == "dwelling" or self.unit_name(self.graph.occurrences[k][1])[1] == "left")
                ),
                None,
            )
        # Mood is a running average of the emotions, so its cause is sought in the strongest emotion around
        # the onset. For the other channels this rule is a hand-written prior, used only by earlier versions
        # (option "what moved it most").
        if f.channel != "spirits" and "what moved it most" not in self.also:
            return None
        s = [
            x
            for x in self.feelings[-60:]
            if x["i"] is not None
            and f.since - 3 <= x["t"] <= f.since + 3
            and self.event_at(x["i"])[1] not in ("clock", ME)
            and (f.channel not in ("spirits", "tint") or x["v"] * f.side > 0)
        ]
        return max(s, key=lambda x: x["strength"])["i"] if s else None

    def _notice_myself(self, f, i):
        """Process state `f` once it has won the workspace, and store it as an episode.

        The episode includes the presumed cause, if any. Its kind is "noticed_itself" if the state has a name
        and a presumed cause, and "saw_itself" otherwise.
        """
        f.noticed_at = self.t
        f.cause = self._where_it_came_from(f, i)
        k = f.unit_name
        if k in self.known_self:
            self.known_self[k] = self._internal_level(k)
            self.noticed_self = self.t
        # Noticing that thought dwells on one actor makes contents about it less salient (see `_letting_go`).
        if f.channel == "dwelling" and f.about is not None:
            self.dropped_at[f.about] = self.t
        unpleasant = (
            k in ("sadness", "tiredness", "longing", "boredom", "distress", "agitation")
            or k is None and f.side < 0
        )
        v = (-0.2 if unpleasant else 0.2 if k == "joy" else 0.0)
        s = {
            "t": self.t,
            "name": k or "puzzlement",
            "strength": round(f.encoding_strength, 2),
            "v": v,
            "topic": ME,
            "i": f.cause,
            "cause": None,
        }
        i_know = f.cause is not None and k is not None
        return self.store(
            "lived",
            0.2 + 0.5 * f.encoding_strength,
            kind="noticed_itself" if i_know else "saw_itself",
            facts=[self.event_at(f.cause)] if i_know else [(self.t, ME, "inside myself")],
            feel=s,
            valence=v,
            was_there=[self.present],
            extra={
                "how": k or "puzzlement",
                "at_mirror": False,
                "channel": f.channel,
                "side": f.side,
                "topic": f.about,
                "event": f.cause,
                "since": f.since,
            },
        )

    def _from_noticing(self, m):
        """Return the candidates that follow from noticing an internal state (episode `m`).

        They are the episode of the presumed cause and, for channel "unsaid" with the partner present, an
        episode to tell.
        """
        x = self.known_outcomes.get(m.extra["event"])
        return (
            ([(0.5 * self._salience(x), "remembering", x)] if x is not None else [])
            + ([self._urge_to_tell()] if m.extra["channel"] == "unsaid" and self.present else [])
        )

    # --- Margin of the workspace and state-dependent retrieval ---

    def _margin(self):
        """Return the units of the candidates at the margin and the current unusual states.

        Return None if interoception is switched off.
        """
        if "interoception" in self.without:
            return None
        us = set()
        for _, kind, x in self.margin:
            if kind == "saw":
                us.add(self.graph.occurrences[x[2]][1])
            elif kind == "heard":
                us.update(x[2][1])
            elif kind == "waiting for":
                us.add(x.u)
            elif kind in ("remembering", "something to tell", "what_if", "and_then"):
                us.update(self.graph.unit_index.get(tuple(f[1:])) for f in x.facts)
        return us, self._state_now()

    def _state_now(self):
        return tuple(f.channel + ("+" if f.side > 0 else "-") for f in self.out_of_range.values())

    def _relatedness(self, m, margin_now):
        """Return the factor by which the margin and the current state facilitate the retrieval of `m`.

        The factor is 1, plus 0.3 if the episode shares a unit with the margin, plus 0.3 if it was encoded in
        one of the current unusual states.
        """
        if not margin_now:
            return 1.0
        us, states = margin_now
        return (
            1
            + 0.3 * any(self.graph.unit_index.get(tuple(f[1:])) in us for f in m.facts)
            + 0.3 * any(x in states for x in m.extra.get("state", ()))
        )

    def _letting_go(self, q):
        """Return the factor applied to the salience of contents about actor `q`.

        The factor falls to 0.4 when the agent notices that its thought dwells on that actor, and returns to 1
        with a time constant of 180 minutes.
        """
        t = self.dropped_at.get(q)
        return 1.0 if t is None else 1 - 0.6 * math.exp(-(self.clock - t) / 180)
