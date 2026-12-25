"""Experiment 6, noticing itself: the effect of noticing an internal state on the hours that follow.

When an internal variable of the agent leaves its normal range (strain, longing, boredom, thought that keeps
returning to the same subject...), this event competes for the workspace, and if it wins, the agent notices
its own state (interoception.py). At each exit examined the life is copied, and the branches, identical up to
that minute, continue until three hours after the noticing:

  notices                   no change
  does not notice           the event is kept out of the workspace, once, and another item takes its place.
                            The variable is still out of its normal range
  notices without the rule  only when the agent notices that its thought keeps returning to the same subject
                            (channel "dwelling"): it notices, and the rule that then lowers the salience of
                            that subject is disabled for the whole branch
  other luck                no change, and the random generators of the agent are re-seeded (chance-only
                            branch)

Measured over the next hour and the next three hours: the time until the variable returns to its normal range,
the time spent thinking about that subject and about the presumed cause of the state, the next thought, and
the number of utterances. In two further branches the partner asks "how are you?" ten minutes after the
noticing:

  says, notices             the answer when the agent noticed
  says, does not notice     the answer when it did not

Usage: exp_noticing.py seed [share, 0.5]     -> one line of json
  share   probability that an exit from the normal range, from day 14 to day 40, is examined, drawn for each
          exit

Fields of the output:
  cases       one entry for each exit noticed within ten minutes, or whose first branch crashed: the channel,
              the side (1 above the range, -1 below it) and the measurements of each branch
  counts      number of exits, of exits examined, and of exits noticed within ten minutes
  utterances  number of utterances of the life

In the code `m` is the environment and `e` is the agent, as in the other experiments.
"""

import json, os, sys
import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import exp_four as F
from interoception import CHANNEL_INDEX, INSIDE

O, D = F.O, F.D
LASTS = 3 * 60  # minutes simulated after the noticing
SINCE, UNTIL = 14 * D, 41 * D  # exits in this interval may be examined (days 14 to 40)


class Noticing(O.Watched):
    """Instrument the agent to record, and to block on demand, the noticing of its own state.

    The scenes of the workspace are appended to `scenes`, if it is a list, and each noticing to `noticings`.
    If `blind_to` is [channel, side], the next event of that kind is kept out of the workspace, once.
    `never_lets_go` disables the rule that lowers the salience of a subject to which thought keeps returning.
    """
    blind_to = scenes = kept_out_at = None
    never_lets_go = False

    def _notice_myself(self, f, i):
        before = self.dropped_at.get(f.about)
        episode = super()._notice_myself(f, i)
        # The noticing itself is unchanged. Only the effect of the rule, the entry in `dropped_at`, is undone.
        if self.never_lets_go and f.channel == "dwelling" and f.about is not None:
            if before is None:
                self.dropped_at.pop(f.about, None)
            else:
                self.dropped_at[f.about] = before
        return episode

    def _enter_workspace(self, encoding_strength, kind, x):
        f = self._open_channel_of(x[2]) if kind == "saw" else None
        if f is not None and self.blind_to == [f.channel, f.side]:
            self.blind_to, self.kept_out_at = None, self.clock
            channel = CHANNEL_INDEX[f.channel]
            del self.out_of_range[channel]
            # Hide the channel during the call, as if it had already returned to its normal range.
            try:
                return super()._enter_workspace(encoding_strength, kind, x)
            finally:
                self.out_of_range[channel] = f
        c = super()._enter_workspace(encoding_strength, kind, x)
        if c.kind == "notice myself":
            self.__dict__.setdefault("noticings", []).append((self.clock, f))
        return c

    def _thought_ended(self, c, until):
        if self.scenes is not None:
            self.scenes.append((c.starts, until, c.kind, self._scene_subject(c)))
        return super()._thought_ended(c, until)


def three_hours(m, e, t, channel, side, noticed_at=None, blind=False, luck=None, never_lets_go=False):
    """Simulate one branch until three hours after the noticing and return its measurements.

    `noticed_at` is the time of the noticing, if already known. Otherwise the agent has ten minutes from `t`
    to notice, and the result is {"noticed": False} if it does not. `blind` keeps the event out of the
    workspace once, `luck` re-seeds the random generators of the agent, and `never_lets_go` disables the rule.
    """
    if luck is not None:
        F.other_luck(e, luck)
    if blind:
        e.blind_to = [channel, side]
    e.never_lets_go = never_lets_go
    e.scenes, e.noticings, first_act = [], [], len(e.acts)
    is_this = lambda f: (f.channel, f.side) == (channel, side)
    cause = about = name = None
    if noticed_at is None:
        found = None
        for u in range(t, t + 10):
            O.one_minute(u, m, e)
            found = next((x for x in e.noticings if is_this(x[1])), None)
            if found:
                break
        if found is None:
            return {"noticed": False}
        noticed_at, f = found
        cause = e.event_at(f.cause)[1] if f.cause is not None else None
        about, name = f.about, f.unit_name
        t = u + 1
    back = None
    for u in range(t, int(noticed_at) + LASTS + 1):
        O.one_minute(u, m, e)
        f = e.out_of_range.get(CHANNEL_INDEX[channel])
        if back is None and u > noticed_at and (f is None or f.side != side):
            back = u - noticed_at
    scenes = [x for x in e.scenes if x[1] > noticed_at]
    thoughts = [x for x in scenes if x[0] >= noticed_at and x[2] not in ("notice myself", "nothing")]
    return {
        "noticed": any(is_this(f) for _, f in e.noticings),
        "noticed_at": noticed_at,
        "kept_out_at": e.kept_out_at,
        # Set only when `noticed_at` was not given: who is the presumed cause, the subject to which thought
        # keeps returning (channel "dwelling"), and the agent's word for the state, if it has one.
        "cause": cause,
        "about": about,
        "name": name,
        # minutes until the variable returned to its normal range (LASTS if it did not); the next thought
        "back": LASTS if back is None else back,
        "next": thoughts[0][2:] if thoughts else None,
        # [start, end, kind, subject], in minutes from the noticing
        "scenes": [
            [round(a - noticed_at, 2), round(b - noticed_at, 2), kind, who] for a, b, kind, who in scenes
        ],
        "spoke": [[int(a["t"] - noticed_at), e._manner_of(a["how"])] for a in e.acts[first_act:]],
        "mood": round(float(e.mood), 3),
    }


def ask_how_it_is(m, e, t, channel, side, when, blind=False):
    """Return the agent's answer when the partner asks "how are you?" at minute `when`.

    Return None if the question cannot be asked then: the partner is away or does not listen, or the agent is
    asleep.
    """
    if blind:
        e.blind_to = [channel, side]
    F.live_until(m, e, t, when)
    if not m.present or e.asleep or m.does_not_hear():
        return None
    return F.minute_with_a_question(when, m, e, F.HOW_IT_IS)[1]


def measure(seed, share=0.5):
    z = np.random.default_rng(seed * 1000 + 53)
    cases, counts = [], {"left_its_range": 0, "looked_at": 0, "noticed_in_ten_minutes": 0}

    def watch(t, m, e):
        if not SINCE <= t < UNTIL or e.asleep:
            return
        for mark in [x for x in e.my_marks if x.startswith(INSIDE)]:
            counts["left_its_range"] += 1
            if z.random() > share:
                continue
            counts["looked_at"] += 1
            channel, side = mark[len(INSIDE):-1], 1 if mark[-1] == "+" else -1

            def copy(live_on, *x, **k):
                return F.parallel(m, e, lambda a, b: live_on(a, b, t, channel, side, *x, **k))
            case = {"t": t, "channel": channel, "side": side, "notices": copy(three_hours)}
            if "crashed" in case["notices"]:
                cases.append(case)
                continue
            if not case["notices"]["noticed"]:
                continue
            counts["noticed_in_ten_minutes"] += 1
            at = case["notices"]["noticed_at"]
            case["does not notice"] = copy(three_hours, at, blind=True)
            case["other luck"] = copy(three_hours, at, luck=seed * 100 + t % 9973)
            if channel == "dwelling":
                case["notices without the rule"] = copy(three_hours, at, never_lets_go=True)
            ten_minutes_on = int(at) + 10
            case["says, notices"] = copy(ask_how_it_is, ten_minutes_on)
            case["says, does not notice"] = copy(ask_how_it_is, ten_minutes_on, blind=True)
            cases.append(case)
    m, e = O.simulate_life(seed, F.DAYS, (), watch, Noticing(seed, ()))
    return {"s": seed, "counts": counts, "cases": cases, "utterances": len(e.acts)}


if __name__ == "__main__":
    result = measure(int(sys.argv[1]), *map(float, sys.argv[2:3]))
    print(json.dumps(result, ensure_ascii=False, default=float))
