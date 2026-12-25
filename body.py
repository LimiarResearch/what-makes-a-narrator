"""Simulated body: facial gestures, self-recognition in the mirror and awareness of internal state.

Gestures. An emotion may produce an involuntary facial gesture (FACE_OF). The agent perceives its own gesture
as one more event, caused by itself. By design, the gestures of the agent and those seen on another face share
the same labels. The expression at rest (tired, sad, happy) is visible only to an outside viewer; the agent
does not perceive it.

Self-recognition. The agent is not told what the mirror is: it perceives another entity that sometimes appears
and repeats the agent's gestures shortly afterwards. The entity is identified as the agent itself when two
shares are high: that of its gestures caused by the agent's own identical gestures, estimated by observation
(it moves only when the agent moves), and that of the agent's deliberate gestures that it returns, estimated
by active testing (it always moves when the agent moves). The recognition is stored as an episode. A mirror
that shows another face, one that responds hours later and an imitator do not meet both criteria.

Awareness of internal state. After self-recognition, the mirror shows the agent its own state. A slow internal
level (fatigue, mood, longing, boredom) that has moved away from its last known value competes for the
workspace like an external event. Away from the mirror, interoception.py takes over this function if it is
active. Low mood favours the retrieval of sad episodes; an agent that has noticed its own sadness favours
positive ones instead.
"""

import collections
from world import DAY, ME, MIRROR, PARTNER

# Hand-set prior: the facial gesture that expresses each emotion.
FACE_OF = {
    "joy": "smiled",
    "pride": "smiled",
    "delight": "smiled",
    "hope": "smiled",
    "relief": "sighed",
    "longing": "sighed",
    "regret": "sighed",
    "sadness": "frowned",
    "disappointment": "frowned",
    "irritation": "frowned",
    "hurt": "frowned",
    "guilt": "looked down",
    "shame": "looked down",
    "fear": "opened its eyes wide",
    "startle": "opened its eyes wide",
    "surprise": "opened its eyes wide",
}
GESTURES = tuple(dict.fromkeys(FACE_OF.values())) + ("yawned",)
INTERNAL_LEVELS = {
    "tiredness": lambda s: (0.62 - s.energy) / 0.3,
    "sadness": lambda s: -s.mood / 0.12,
    "joy": lambda s: s.mood / 0.12,
    "longing": lambda s: s.longing,
    "boredom": lambda s: s.boredom,
}
# Self-recognition: minimum value of the two shares, and minimum number of observations for each.
IS_ME_SHARE, ODDS_MULTIPLIERS = 0.9, 8


class Body:
    def _init_body(self):
        self.gestures, self.outside_selves, self.known_self, self.noticed_self, self.in_front, self.saw_itself = (
            [], {}, {k: 0.0 for k in INTERNAL_LEVELS}, -9999, False, -9999
        )
        self.comes_from_me, self.evidence, self.games = {}, [], collections.Counter()

    # --- Gestures ---

    def _move_body(self, gesture):
        """Make a gesture, which the agent perceives in the next minute and others can see."""
        if "body" in self.without or self.asleep:
            return
        self.my_marks.append(gesture)
        self.gestures.append(gesture)

    def _face(self, s):
        """Express an emotion facially, with a probability of 1.6 times its strength (at most 1)."""
        g = FACE_OF.get(s["name"])
        if g and self.rng.random() < 1.6 * s["strength"]:
            self._move_body(g)

    # --- Self-recognition ---

    def _share_from_me(self, i, causes=None):
        """Return the share of event `i` that is attributed to the same gesture made by the agent."""
        o = self.unit_name(self.graph.occurrences[i][1])[1]
        return sum(
            x[0]
            for x in (self.graph.cause_of(i)[0] if causes is None else causes)
            if self.unit_name(x[1]) == (ME, o)
        )

    def _is_it_me(self, q, i, causes):
        """Test whether entity `q`, the source of event `i`, is the agent itself.

        Two shares are compared with IS_ME_SHARE: how much of what `q` did (last 30 events) was caused by the
        agent doing the same, and how many of the agent's deliberate gestures (last 20) `q` returned within
        two minutes. If both reach it, `q` is added to `outside_selves` and the recognition is stored as an
        episode.
        """
        if "body" in self.without or q in self.outside_selves:
            return
        d = self.comes_from_me.setdefault(q, collections.deque(maxlen=30))
        d.append([i, self._share_from_me(i, causes)])
        o = self.unit_name(self.graph.occurrences[i][1])[1]
        for p in self.evidence:
            if p[0] == q and p[2] == o and 0 < self.t - p[1] <= 2:
                p[3] = True
        ps = [p[3] for p in self.evidence if p[0] == q and self.t - p[1] > 1 or p[0] == q and p[3]][-20:]
        n = len(d)
        if (
            n < ODDS_MULTIPLIERS
            or len(ps) < ODDS_MULTIPLIERS
            or sum(w for _, w in d) / n < IS_ME_SHARE
            or sum(ps) / len(ps) < IS_ME_SHARE
        ):
            return
        self.outside_selves[q] = self.t
        s = self.feel("surprise", 0.9, 0.6, ME, i)
        self.game = None
        self.known_outcomes[i] = self.store(
            "lived",
            1.2,
            kind="landmark",
            facts=[self.event_at(i)],
            feel=s,
            valence=0.6,
            was_there=[self.present],
            extra={"first_memory": True, "is_me": q, "times": n},
        )

    def _review_who_follows_me(self):
        """Recompute the shares of the unidentified entities with the causal links known by now.

        Part of the nightly consolidation. Only entities with a direct link from an act of the agent are
        reviewed.
        """
        for q, d in self.comes_from_me.items():
            if (
                q not in self.outside_selves
                and q != PARTNER
                and any(
                    self.graph.links[k]["direct"]
                    for k in self.graph.links
                    if self.unit_name(k[0])[0] == ME and self.unit_name(k[1])[0] == q
                )
            ):
                for x in d:
                    x[1] = self._share_from_me(x[0])

    def _who_follows_me(self):
        """Select an unidentified entity that seems to repeat the agent's gestures, and its testing weight.

        The weight is 1.5 / (1 + 0.5 n), where n is the number of tests already made of that entity, so that
        interest fades if they are not conclusive. Returns (None, 0.0) if there is no such entity.
        """
        for q, d in self.comes_from_me.items():
            if (
                q not in self.outside_selves
                and q != PARTNER
                and (q == MIRROR and len(d) >= 2 or len(d) >= 4 and sum(w for _, w in d) / len(d) > 0.4)
            ):
                return q, 1.5 / (1 + 0.5 * self.games[q])
        return None, 0.0

    def _make_face_on_purpose(self):
        """Make a random gesture, unrelated to any emotion, to test whether it is returned."""
        g = GESTURES[int(self.rng.integers(5))]
        self._move_body(g)
        self.evidence.append([self.game[0], self.t + 1, g, False])
        self.game[1] -= 1
        if self.game[1] <= 0:
            self.game = None

    # --- Awareness of internal state ---

    def _internal_level(self, k):
        return max(0.0, min(1.0, INTERNAL_LEVELS[k](self)))

    def _what_changed_in_me(self):
        """Propose for the workspace the internal level that differs most from its last known value.

        Returns (salience, "see myself", (level, at_the_mirror)), or None if the difference is not above 0.5.
        In front of the mirror, after self-recognition, the threshold is 0.25 and the salience is higher.
        """
        # Away from the mirror, changes of internal state are detected by interoception.py, if it is active.
        if "body" in self.without or "interoception" not in self.without and not self.in_front:
            return None
        k = max(INTERNAL_LEVELS, key=lambda k: abs(self._internal_level(k) - self.known_self[k]))
        d = abs(self._internal_level(k) - self.known_self[k])
        at_the_mirror = self.in_front and bool(self.outside_selves)
        return (
            ((0.75 if at_the_mirror else 0.4) * d, "see myself", (k, at_the_mirror))
            if d > (0.25 if at_the_mirror else 0.5)
            else None
        )

    def _see_myself(self, k, at_the_mirror):
        """Update the known value of internal level `k` and store the observation as an episode.

        The known values bias later retrieval (`_search_reason`).
        """
        x = self._internal_level(k)
        before = self.known_self[k]
        self.known_self[k] = x
        self.noticed_self = self.t
        # The level is low or falling: no episode is stored.
        if x < 0.5 or x < before:
            return None
        bad_day = k != "joy"
        s = {
            "t": self.t,
            "name": k,
            "strength": round(0.5 * x, 2),
            "v": round((-0.3 if bad_day else 0.3) * x, 2),
            "topic": ME,
            "i": None,
            "cause": None,
        }
        self.saw_itself = self.t if at_the_mirror else self.saw_itself
        return self.store(
            "lived",
            0.2 + 0.3 * x,
            kind="saw_itself",
            facts=[(self.t, ME, "mirror" if at_the_mirror else "inside myself")],
            feel=s,
            valence=s["v"],
            was_there=[self.present],
            extra={"how": k, "at_mirror": at_the_mirror},
        )

    def _search_reason(self):
        """Return the valence bias of retrieval; positive values favour positive episodes.

        By default, retrieval is congruent with mood, with a bias between -0.5 and 0.5. If mood is low, the
        agent has noticed its sadness and its last self-observation is less than four hours old, the bias is
        0.8.
        """
        if self.mood < 0 and self.known_self["sadness"] > 0.3 and self.t - self.noticed_self < 240:
            return 0.8
        return max(-1.0, min(1.0, self.mood / 0.15)) * 0.5
