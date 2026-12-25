"""Experiment 6: what the agent has learned about the causal link that each story in progress assumes.

This program only reads the agent. Nothing is changed or copied, and the life is the same as in
exp_present.py. When a story is created, the agent's event graph (event_graph.py), learned from what happens
to it, is queried for the link from the helper of the story to the wanted event. present_report.py classifies
the result:

  believes          the graph has a direct link
  evidence against  there is no direct link, and the running bet on it is below 1 (its logarithm is below
                    zero): the wanted event does not follow the helper more often than by chance
  undecided         there is no direct link, and the bet is not below 1

While the story lasts, the explanations that the agent gives itself for the wanted event are counted too: how
many there are, and in how many of them the cause given is the helper of the story.

Usage: exp_what_it_knows.py seed     -> one line of json, with every story that has a helper
       exp_what_it_knows.py seed minute [how many minutes, 45]     -> one line of json, with one story, minute
                                                                      by minute. `minute` is the "t" of a
                                                                      story in the first output

In the code `m` is the environment and `e` is the agent, as in the other experiments.
"""

import json, math, os, sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import exp_present as X
from recorded_names import in_order
from story_in_progress import NEARBY

F, O, M, D = X.F, X.O, X.M, X.D
NOT_AROUND = (M.ME, M.PARTNER, M.MIRROR, "clock")  # these cannot be the helper of a story


def contains(p, x):
    """Return whether `x` occurs anywhere inside the proposition `p`."""
    return p == x or isinstance(p, (list, tuple)) and any(contains(y, x) for y in p)


def clauses(p):
    """Return every clause inside a proposition, itself included."""
    found = [p] if isinstance(p, tuple) and p and isinstance(p[0], str) else []
    return found + [y for x in (p if isinstance(p, (list, tuple)) else ()) for y in clauses(x)]


class Overheard(X.WithStories):
    """Record also the inner speech of the agent, in `said_to_itself`, if it is a list (evaluation only)."""
    said_to_itself = None

    def speak_inside(self, c):
        n = len(self.inside)
        r = super().speak_inside(c)
        if self.said_to_itself is not None:
            self.said_to_itself += self.inside[n:]
        return r


def what_the_graph_says(e, helper, wanted):
    """Return what the event graph holds about `helper` as a cause of `wanted`.

    link                probability of the direct link, or None if there is none
    bet                 base-10 logarithm of the running bet on the link; below zero, the evidence is against
                        it
    seen, wanted_seen   number of occurrences of each event known to the agent
    brings_it           the four most probable direct causes of `wanted`: [probability, event]
    """
    graph = e.graph
    a, b = graph.unit_index.get(helper), graph.unit_index.get(wanted)
    link = graph.links.get((a, b))
    direct = [(u, x) for (u, v), x in graph.links.items() if v == b and x["direct"]]
    brings_it = in_order(((round(float(x["p"]), 2), graph.names[u]) for u, x in direct), reverse=True)
    return {
        "link": round(float(link["p"]), 3) if link and link["direct"] else None,
        "bet": round(float(graph.evidence_for([a], [b])[0, 0]) / math.log(10), 2),
        "seen": len(graph.times[a]),
        "wanted_seen": len(graph.times[b]),
        "brings_it": [[p, " ".join(name)] for p, name in brings_it[:4]],
    }


def why_it_came_last(e, wanted):
    """Return the explanation that the agent would give now for the last occurrence of `wanted`.

    The result is [cause, its weight, weight of there being no cause]. The cause is None if it weighs less
    than there being none. Return None if the event has never occurred.
    """
    graph = e.graph
    u = graph.unit_index.get(wanted)
    last = next((i for i in range(len(graph.occurrences) - 1, -1, -1) if graph.occurrences[i][1] == u), None)
    if last is None:
        return None
    causes, nothing = graph.cause_of(last)
    weight, cause = causes[0][:2] if causes else (0.0, None)
    gives = " ".join(e.unit_name(cause)) if causes and weight >= nothing else None
    return [gives, round(float(weight), 2), round(float(nothing), 2)]


def hour_before(graph, came):
    """Return the events of the hour before minute `came`, except those that cannot be a helper."""
    names = {graph.names[u] for t, u, _ in graph.occurrences if came - NEARBY <= t < came}
    return [" ".join(name) for name in in_order(name for name in names if name[0] not in NOT_AROUND)]


def read(seed, days=None):
    """Return, for each story with a helper, the state of the graph at its creation and what was said."""
    stories, next_story = [], [0]

    def watch(t, m, e):
        story = e.story_now
        if story is None or story.id < next_story[0]:
            return
        next_story[0] = story.id + 1
        if story.helper:
            stories.append(
                {
                    "id": story.id,
                    "t": t,
                    "wanted": story.wanted,
                    "helper": story.helper,
                    "move": story.move,
                    "graph": what_the_graph_says(e, story.helper, story.wanted),
                    "last_time": why_it_came_last(e, story.wanted),
                }
            )
    e = Overheard(seed, ())
    e.said_to_itself = []
    m, e = O.simulate_life(seed, days or F.DAYS, (), watch, e)
    all_stories = {story.id: story for story in e._stories()}
    for x in stories:
        story = all_stories[x["id"]]
        x["ended"] = story.ended
        x["caused_it"] = X.was_a_cause(m, x["wanted"], x["helper"])
        # An explanation is the clause ("cause", wanted event, reason).
        it_came = ("event",) + tuple(story.wanted)
        meanwhile = [p for t, _, p, _ in e.said_to_itself if story.born <= t < (story.ended or 1e9)]
        reasons = [
            q[2]
            for p in meanwhile
            for q in clauses(p)
            if q[0] == "cause" and len(q) == 3 and tuple(q[1]) == it_came
        ]
        helper = ("event",) + tuple(story.helper)
        x["said_why"] = [sum(contains(why, helper) for why in reasons), len(reasons)]
    return {"s": seed, "stories": stories}


def from_inside(seed, start, minutes=45):
    """Trace one story minute by minute, for `minutes` minutes from `start`.

    `start` is the minute after the creation of the story. The trace has the scenes of the workspace, the
    inner speech, the events, the belief in the story, and the terms of each choice to speak.
    """
    before, out = {}, []

    def as_it_is(e):
        channels = e.out_of_range.values()
        return {
            "out_of_range": {
                f.channel: [f.side, round(float(f.encoding_strength), 2), f.noticed_at] for f in channels
            },
            "energy": round(float(e.energy), 2),
            "boredom": round(float(e.boredom), 2),
            "mood": round(float(e.mood), 3),
        }

    def as_it_is_born(e):
        story, graph = e.story_now, e.graph
        parts = ("born", "wanted", "helper", "hindrance", "move", "belief", "prompted_by", "until")
        last_times = graph.times[graph.unit_index[story.wanted]][-3:]
        led_to_it = [x for x in e.episodes if x.kind == "act" and x.extra["reaction"] == story.wanted[1]]
        strongest = [(round(float(e.strength(x)), 2), e._manner_of(x.extra["how"])) for x in led_to_it]
        return {
            "story": {k: getattr(story, k) for k in parts},
            "graph": what_the_graph_says(e, story.helper, story.wanted),
            "last_time": why_it_came_last(e, story.wanted),
            # last three occurrences of the wanted event: [minute, events of the hour before]
            "hour_before": [[came - start, hour_before(graph, came)] for came, _ in last_times],
            # remembered acts that led to the wanted event, up to five: [memory strength, manner of speaking]
            "led_to_it": in_order(strongest, reverse=True)[:5],
        }

    def minute(u, m, e):
        story = e.story_now or e._stories()[-1]
        return {
            "minute": u - start,
            "happened": [" ".join(x[1:3]) for x in m.record[-40:] if x[0] == u and x[1] != "clock"],
            "mind": [[scene[2], "THE STORY" if scene[4] else ""] for scene in e.scenes],
            "says": [" ".join(words) for *_, words in e.said_to_itself],
            "belief": round(float(story.belief), 2),
            "it_is_time": bool(u <= story.its_time_until),
            "runs": e.story_now is not None,
            "acts": [
                {
                    "did": a["kind"],
                    "manner": e._manner_of(a["how"]),
                    "terms": a["terms"],
                    "expects": a["expected"],
                    "cost": a["cost"],
                    "from_the_story": a.get("story", (None, 0))[1],
                }
                for a in e.acts
                if a["t"] == u
            ],
        }

    def watch(t, m, e):
        if t == start - 1:
            before.update(as_it_is(e))
        if t == start:
            before.update(as_it_is_born(e))
        if start < t <= start + minutes:
            out.append(minute(t - 1, m, e))
        if start <= t <= start + minutes:
            e.said_to_itself, e.scenes = [], []
    O.simulate_life(seed, start // D + 2, (), watch, Overheard(seed, ()))
    return {"before": before, "minutes": out}


if __name__ == "__main__":
    numbers = list(map(int, sys.argv[1:4]))
    result = from_inside(*numbers) if len(numbers) > 1 else read(*numbers)
    as_plain = lambda x: x.item() if hasattr(x, "item") else str(x)
    print(json.dumps(result, ensure_ascii=False, default=as_plain))
