"""Extract a few minutes of a life: events, thoughts, utterances and reactions of the partner.

The output is an illustration; nothing is measured. The window is chosen by a rule: on the given day, the
first utterance after 09:00 that the agent makes on its own initiative and to which the partner reacts, from
`before` minutes earlier to `after` minutes later. The life is the one that exp_four.py simulates for the same
seed, minute by minute.

In the output, minutes count from the start of the day. An event is [minute, who, what]; a thought is [minute,
kind, kind of episode, proposition, words], and only thoughts with words are listed; an utterance is [minute,
manner, proposition, words, reaction of the partner].

Usage: a_few_minutes.py seed [day]     -> one line of json
"""

import json, os, sys

sys.path[:0] = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))
]
import exp_order as O, world as M

D = M.DAY


class Enough(Exception):
    pass


def measure(seed, day=30, before=5, after=6):
    broken, switched_off = O.LACKS["whole"] if "whole" in O.LACKS else (O.BREAKS["whole"], ())
    seen = {}

    def watch(t, m, e):
        seen.update(m=m, e=e)
        if t >= day * D + 20 * 60:
            raise Enough
    try:
        O.simulate_life(seed, 42, broken, watch, O.Watched(seed, switched_off))
    except Enough:
        pass
    m, e = seen["m"], seen["e"]
    responded = O.what_partner_did(m, e)
    act = next(
        a
        for a in e.acts
        if a["t"] >= day * D + 9 * 60 and a["motive"] != "was_asked" and responded[a["id"]]
    )
    since, until = act["t"] - before, act["t"] + after
    said_inwardly = lambda f: e.inside[f[6]] if f[6] is not None else None
    return {
        "s": seed,
        "day": day,
        "from": int(since - day * D),
        "to": int(until - day * D),
        "happened": [
            [int(h[0] - day * D), h[1], h[2]] for h in m.record if since <= h[0] < until and h[1] != M.ME
        ],
        "thought": [
            [round(float(f[0]) - day * D, 2), f[1], f[2], said_inwardly(f)[2], " ".join(said_inwardly(f)[3])]
            for f in e.diary
            if since <= f[0] < until and said_inwardly(f)
        ],
        "said": [
            [int(a["t"] - day * D), e._manner_of(a["how"]), a["wanted"], " ".join(a["words"]), responded[a["id"]]]
            for a in e.acts
            if since <= a["t"] < until
        ],
    }


if __name__ == "__main__":
    print(json.dumps(measure(int(sys.argv[1]), *map(int, sys.argv[2:3])), ensure_ascii=False, default=float))
