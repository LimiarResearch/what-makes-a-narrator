"""Long stories: fiction that the agent composes over several days.

An ordinary invention (imagination.py) is a single scene. A long story has a main character and a companion,
and grows by at most one part a day. While it is unfinished it competes for the workspace like any open
thread, so the agent returns to it when little else does.

The material comes from the agent's own life. A remembered act towards the partner that moved the agent is
transferred to the characters: what the agent did, how the partner reacted, what the agent felt and what it
could have done instead. Parts after the first may also be invented from events of the environment, with one
element out of place. The sequence of negative and positive parts is the shape of a day or a phase that the
agent has lived (story_shapes.py). The ending is therefore set by the shape, and need not be that of the
original episodes.

When the shape is complete, the story is finished. It is then stored as an episode and becomes something for
the agent to tell.
"""

import math
import numpy as np
from world import MIRROR, ME, PARTNER
from recorded_names import in_order
from partner_model import IX
from event_graph import CLOCK

# Each manner of speaking of the agent, as something that a character does.
DID = {"warning": "warned", "as lived": "told", "fiction": "made up a story", "lie": "lied"}


class LongStory:
    def _init_long_story(self):
        self.long_story, self.long_stories, self.last_piece_at = None, [], -1

    def continue_long_story(self):
        """Add a part to the open long story, or start another one if there is none.

        A single scene is invented instead if a part was already added today or if no story can be started.
        """
        o = self.long_story
        self.passed["long story"] = self.clock
        # At most one part a day.
        if self.last_piece_at >= self.woke_at:
            return self.invent()
        if o is None:
            qs = self._choose_characters()
            f = qs and self.pick_shape(self._which_ending(qs[0]))
            if not f:
                return self.invent()
            o = {
                "born": self.t,
                "who": qs[0],
                "with": qs[1],
                "pieces": [],
                "shape": f[0],
                "from": f[1],
                "used": [],
                "did": None,
                "moral": None,
            }
        k = len(o["pieces"])
        goes_up = o["shape"][k] == "+"
        m = None
        if 0 < k < len(o["shape"]) - 1 and self.rng.random() < 0.35:
            m = self.invent(o, goes_up=goes_up)
        m = m or self._from_my_life(o, goes_up) or (self.invent(o, goes_up=goes_up) if k else None)
        # The agent has not lived a scene that it could transfer to the character.
        if m is None:
            return None if k else self.invent()
        self.long_story = o
        self.last_piece_at = self.t
        o["pieces"].append(m.id)
        m.extra["long story"] = len(self.long_stories)
        m.extra["piece"] = len(o["pieces"])
        if len(o["pieces"]) == len(o["shape"]):
            self._finish_long_story()
        return m

    def _which_ending(self, h):
        """Return the predicted probabilities that the partner likes a story that ends badly or well.

        The keys are "-" and "+". The prediction is that of the partner model for a fiction about `h`.
        """
        p = self.beliefs.reaction_probabilities(
            np.array(
                [
                    self._situation_features(
                        h,
                        "liked it" if well else "doubted",
                        {"is fiction": 1, "moves me": 0.5, "ends well": well},
                    )
                    for well in (False, True)
                ]
            )
        )[0]
        return {"-": float(p[0]), "+": float(p[1])}

    def _choose_characters(self):
        """Sample the main character of a story and its companion, or return None if there are too few.

        The main character is sampled in favour of the services that the agent believes the partner likes to
        hear about, and the companion in favour of those with causal links to the main character.
        """
        z = self.rng
        qs = in_order(
            {
                n[0]
                for u, n in enumerate(self.graph.names)
                if n[0] not in (ME, PARTNER, MIRROR, CLOCK) and self.freq.get(u, 0) > 1
            }
        )
        if len(qs) < 2:
            return None

        def take_out(ps):
            return qs[int(z.choice(len(qs), p=[p / sum(ps) for p in ps]))]
        listener = self.self_model.get("about_partner", {})
        h = take_out([math.exp(1.5 * listener.get(q, (0, 0.0))[1]) for q in qs])
        together = {q: 0.1 for q in qs}
        for (a, b), l in self.graph.links.items():
            x, y = self.unit_name(a)[0], self.unit_name(b)[0]
            if h in (x, y) and x != y:
                q = y if x == h else x
                together[q] = together.get(q, 0.0) + l["p"]
        return h, take_out([0.0 if q == h else together[q] for q in qs])

    def _from_my_life(self, o, goes_up):
        """Transfer a remembered act towards the partner, and its outcome, to the characters of the story.

        The act has the sign that the shape requires. The first negative act of the story is kept as its
        theme: later negative parts repeat it if possible, and later positive parts use a different act if
        possible. Return None if no act qualifies.
        """
        ms = [
            m
            for m in self.episodes
            if m.kind == "act"
            and not m.extra.get("long story")
            and m.id not in o["used"]
            and self.strength(m) > 0.05
            and (m.valence > 0.1 if goes_up else m.valence < -0.1)
        ]
        theme = [m for m in ms if (self.what_i_did(m) == o["did"]) != goes_up] if o["did"] else ms
        ms = theme or ms
        if not ms:
            return None
        z = self.rng
        m = max((ms[int(k)] for k in z.integers(0, len(ms), 3)), key=self.weight)
        did, came = self.what_i_did(m), m.extra["reaction"] or "went silent"
        o["used"].append(m.id)
        t = self.t - int(z.integers(60, 600))
        scene = [(t, o["who"], did), (t + 1 + int(z.integers(5)), o["with"], came)]
        if not goes_up and o["did"] is None:
            o["did"], o["moral"] = did, (did, came)
        return self.imagine(
            "invent",
            scene,
            max(-1.0, min(1.0, m.valence)),
            extra={
                "from": m.id,
                "impossible": self.is_impossible(scene),
                "end": round(m.valence, 2),
                "of life": True,
                "felt_it": m.feel["name"] if m.feel else None,
                "could_have": next(
                    (
                        x.extra["instead"]
                        for x in reversed(self.episodes)
                        if x.extra.get("from") == m.id and "instead" in x.extra
                    ),
                    None,
                ),
            },
        )

    def what_i_did(self, m):
        """Return an act of the agent as an event of any character: "lied", "insisted", "warned".

        A negative act other than a lie is named after its excess (insisting, repeating, talking too much), if
        there was one. All others are named after their manner.
        """
        x, how = m.extra["x"], self._manner_of(m.extra["how"])
        if how != "lie" and m.valence < 0:
            for k, o in (
                ("spoke recently", "insisted"),
                ("told this today", "repeated"),
                ("spoke a lot", "talked too much"),
            ):
                if x[IX[k]] > 0.5:
                    return o
        return DID[how]

    def whole_long_story(self, m):
        """Return all the events of the story `m` in order, without immediate repetitions between parts."""
        out = []
        for i in m.contained or ():
            for f in self.episodes[i].facts:
                if not out or out[-1][1:] != tuple(f[1:]):
                    out.append(tuple(f))
        return out

    def _finish_long_story(self):
        """Store the finished story as an episode that contains its parts.

        The facts of the episode are the last four among the opening event and the closing event of each part.
        """
        o = self.long_story
        L = self.episodes
        facts = [L[o["pieces"][0]].facts[0]] + [L[i].facts[-1] for i in o["pieces"]]
        m = self.store(
            "lived",
            0.9,
            kind="long story",
            level=1,
            facts=facts[-4:],
            feel=self.feel("pride", 0.5, 0.4, ME),
            valence=0.4,
            contained=list(o["pieces"]),
            extra={
                "who": o["who"],
                "with": o["with"],
                "moral": o["moral"],
                "born": o["born"],
                "number": len(self.long_stories),
                "shape": o["shape"],
                "from": o["from"],
            },
        )
        o.update(acabou=self.t, episode=m.id)
        self.long_stories.append(o)
        self.long_story = None
