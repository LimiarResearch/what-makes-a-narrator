"""Story shapes: the sequence of rises and falls of an episode, independent of its content.

"The code broke and came back" and "you left and came back" have the same shape. It does not depend on who
acts, on what happens, or on whether this takes minutes or weeks. The shape is the sequence of the signs of
the values felt, in order and without repetitions: "-+" is a fall and a recovery, "+-+" a good state that is
lost and regained.

No list of shapes is given to the agent. The shapes of the threads and acts of each day are counted at night,
for the record only. A long story that the agent invents takes the shape of a day or a phase of its own life
(long_story.py).
"""

import collections, math

FELT_THRESHOLD = 0.2  # smallest absolute value that counts as a rise or a fall


def story_shape(value_list):
    """Return the signs of the values in order, without equal neighbours or values below the threshold."""
    out = []
    for v in value_list:
        s = "+" if v > FELT_THRESHOLD else "-" if v < -FELT_THRESHOLD else None
        if s and (not out or out[-1] != s):
            out.append(s)
    return "".join(out)


class StoryShapes:
    def _init_story_shapes(self):
        self.lived_shapes = collections.Counter()
        # Threads with a fall: how many recovered and how many did not, both counts starting at 1.
        self.falls = [1.0, 1.0]

    def shape_of(self, m):
        """Return the shape of an episode.

        It is computed from the valence of its parts in order or, if it has no parts, from the values of its
        facts.
        """
        L = self.episodes
        return (
            story_shape(
                [L[i].valence for i in sorted(m.contained, key=lambda i: L[i].t) if L[i].kind != "saw_itself"]
            )
            if m.contained
            else story_shape([self.value_of_idea(*f[1:]) for f in m.facts])
        )

    def _count_shapes(self, ms):
        """Count the shapes of the day's lived episodes and, of the threads with a fall, the recoveries."""
        for m in ms:
            if (
                self.judge_source(m) != "lived"
                or m.kind not in ("thread", "act", "day", "phase", "turning point")
            ):
                continue
            f = self.shape_of(m)
            if len(f) > 1:
                self.lived_shapes[f] += 1
            if m.kind == "thread" and "-" in f:
                self.falls[0 if f[f.index("-"):].endswith("+") else 1] += 1

    def pick_shape(self, taste):
        """Sample a shape from the last 30 days and the phases of the agent's life.

        The weight of each candidate is its memory strength (times 1.5 for a phase) multiplied by 0.05 plus
        `taste`, the predicted liking of the partner for that ending. Return the shape and the id of its
        episode, or None if no candidate has a shape of at least two signs.
        """
        options = [
            (self.strength(m) * (1.5 if m.kind == "phase" else 1.0), self.shape_of(m), m.id)
            for m in (self.episodes[i] for i in self.days[-30:] + self.phases)
        ]
        options = [x for x in options if len(x[1]) >= 2]
        if not options:
            return None
        w = [max(1e-6, x[0]) * (0.05 + taste[x[1][-1]]) for x in options]
        k = int(self.rng.choice(len(options), p=[x / sum(w) for x in w]))
        return options[k][1], options[k][2]
