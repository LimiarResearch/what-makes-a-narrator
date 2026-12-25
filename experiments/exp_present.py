"""Experiment 6, the story in progress: its effect on what the agent does, and on when it does it.

From time to time the agent creates a story about its current situation (story_in_progress.py). At the minute
after its creation the life is copied, and the branches, identical up to that minute, continue for three
hours:

  with            the story continues
  without         the story is deleted. The memory of having imagined it remains, and no other story is
                  created during the three hours
  swapped helper  the story continues with another helper: an event sampled uniformly at random from those of
                  the last three days. Only for stories that have a helper and a move
  other luck      the story continues, and the random generators of the agent are re-seeded (chance-only
                  branch)

Usage: exp_present.py seed [share, 0.5]     -> one line of json
  share   probability that a story created from day 10 to day 40 is copied, drawn for each story

Fields of the output:
  cases         one entry for each story copied: the story, the measurements of each branch, and in how many
                of the occurrences of the wanted event, over the whole life, the helper (or the sampled event)
                was among its true causes
  stories       every story of the life: [created, wanted event, helper, hindrance, move, prompted by, ended,
                came true]
  utterances    number of utterances; `manners` has the number in each manner of speaking
  tells_itself  the last life story that the agent told itself

In the code `m` is the environment and `e` is the agent, as in the other experiments.
"""

import collections, json, os, sys
import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import exp_four as F
from story_in_progress import StoryInProgress

O, M, D = F.O, F.M, F.D
LASTS = 3 * 60  # minutes simulated in each branch
SINCE, UNTIL = 10 * D, 41 * D  # stories created in this interval may be copied (days 10 to 40)
# The sampled event is an event of a service, and one that can happen again.
NOT_A_SERVICE = (M.PARTNER, M.TEACHER_AS_SEEN, M.MIRROR, "clock", M.ME)
ONLY_ONCE = ("moved out", "moved in")


class WithStories(StoryInProgress, O.Watched):
    """Instrument the agent with a story in progress (evaluation only).

    The scenes that pass through the workspace are appended to `scenes`, if it is a list. No story is created
    before minute `no_story_until`.
    """
    scenes = None
    no_story_until = -1

    def _urge_for_a_story(self):
        return 0.0 if self.t < self.no_story_until else super()._urge_for_a_story()

    def _thought_ended(self, c, until):
        if self.scenes is not None:
            is_the_story = getattr(c.target, "kind", None) == "story"
            event = list(self.event_at(c.target)[1:]) if c.kind == "saw" else None
            self.scenes.append(
                (round(c.starts, 2), round(until, 2), c.kind, self._scene_subject(c), is_the_story, event)
            )
        return super()._thought_ended(c, until)


def three_hours(m, e, t, look_for, without=False, luck=None, helper=None):
    """Simulate one branch for three hours from minute `t` and return its measurements.

    `without` deletes the story, `luck` re-seeds the random generators of the agent, and `helper` replaces the
    helper of the story. `look_for` has the events whose occurrences are returned: those with a role in the
    story, and the sampled one. Minutes in the result are counted from `t`.
    """
    story = e.story_now
    if helper:
        # Replace the helper in the story and in the imagined scene that represents it.
        scene = story.m
        scene.facts = [(f[0],) + helper if tuple(f[1:]) == story.helper else f for f in scene.facts]
        story.helper = helper
    if luck is not None:
        F.other_luck(e, luck)
    if without:
        e.story_now, e.no_story_until = None, t + LASTS
    e.scenes = []
    first_act, first_event, first_words = len(e.acts), len(m.record), len(e.inside)
    F.live_until(m, e, t, t + LASTS)
    ended = [story.ended - t if story.ended else None, story.came_true, round(story.belief, 2)]
    return {
        # [start, end, kind, subject, whether it is the story, the event if the scene is a perceived event]
        "scenes": [[round(a - t, 2), round(b - t, 2), *rest] for a, b, *rest in e.scenes],
        # [minute, manner, weight of the story in the choice, motive]
        "spoke": [
            [int(a["t"] - t), e._manner_of(a["how"]), a.get("story", (None, 0))[1], a["motive"]]
            for a in e.acts[first_act:]
        ],
        "happened": [[x[0] - t, x[1], x[2]] for x in m.record[first_event:] if (x[1], x[2]) in look_for],
        "mood": round(float(e.mood), 3),
        "says": [[round(x[0] - t, 1), " ".join(x[3])] for x in e.inside[first_words:]][:40],
        # [minute at which the story ended, whether it came true, final belief in it]
        "ended": None if without else ended,
        "steps": [] if without else [[minute - t, role] for minute, role, _ in story.steps],
    }


def draw_an_event(m, story, t, z):
    """Sample uniformly an event of the last three days that can replace the helper of the story.

    Eligible are the events of the services that can happen again and have no role in the story. Return None
    if there is none.
    """
    events = [
        (x[1], x[2])
        for x in m.record
        if t - 3 * D <= x[0] < t
        and x[1] not in NOT_A_SERVICE
        and x[2] not in ONLY_ONCE
        and (x[1], x[2]) not in (story.wanted, story.helper, story.hindrance)
    ]
    return events[int(z.integers(len(events)))] if events else None


def was_a_cause(m, wanted, helper):
    """Count the occurrences of `wanted`, over the whole life, that had `helper` among their true causes.

    The causes are followed up to eight steps back in the simulator's record. Return [occurrences with
    `helper` among the causes, all occurrences].
    """
    caused = came = 0
    for x in m.record:
        if (x[1], x[2]) != wanted:
            continue
        came += 1
        cause = x[3]
        for _ in range(8):
            if cause is None:
                break
            before = m.record[cause]
            if (before[1], before[2]) == helper:
                caused += 1
                break
            cause = before[3]
    return [caused, came]


def measure(seed, share=0.5):
    z = np.random.default_rng(seed * 1000 + 59)
    cases, next_story = [], [0]

    def watch(t, m, e):
        story = e.story_now
        if story is None or story.id < next_story[0]:
            return
        next_story[0] = story.id + 1
        if not SINCE <= t < UNTIL or z.random() > share:
            return
        drawn = draw_an_event(m, story, t, z) if story.helper and story.move else None
        look_for = {x for x in (story.wanted, story.helper, story.hindrance, drawn) if x}
        changes = {"with": {}, "without": {"without": True}, "other luck": {"luck": seed * 100 + t % 9973}}
        if drawn:
            changes["swapped helper"] = {"helper": drawn}
        copies = {}
        for name, change in changes.items():
            copies[name] = F.parallel(m, e, lambda a, b: three_hours(a, b, t, look_for, **change))
        cases.append(
            {
                "t": t,
                "drawn": drawn,
                "wanted": story.wanted,
                "helper": story.helper,
                "hindrance": story.hindrance,
                "move": story.move,
                "prompted_by": story.prompted_by,
                "present": bool(m.present),
                **copies,
            }
        )
    m, e = O.simulate_life(seed, F.DAYS, (), watch, WithStories(seed, ()))
    # The true causes are counted over the whole life, and so only after the simulation has ended.
    for case in cases:
        for who in ("helper", "drawn"):
            case[who + "_caused_it"] = was_a_cause(m, case["wanted"], case[who]) if case[who] else None
    return {
        "s": seed,
        "cases": cases,
        "stories": [
            [x.born, x.wanted, x.helper, x.hindrance, x.move, x.prompted_by, x.ended, x.came_true]
            for x in e._stories()
        ],
        "utterances": len(e.acts),
        "manners": collections.Counter(e._manner_of(a["how"]) for a in e.acts),
        "tells_itself": [[int(day), [" ".join(ws) for _, ws in life]] for day, life in e.life_tales][-1:],
    }


if __name__ == "__main__":
    result = measure(int(sys.argv[1]), *map(float, sys.argv[2:3]))
    print(json.dumps(result, ensure_ascii=False, default=float))
