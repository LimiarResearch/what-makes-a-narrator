"""Test whether the acts that the agent attributes to exploration were caused by it.

Some versions of the agent sample every morning a random perturbation of their beliefs about the partner: the
exploration. It decides their utterances more than anything else, and by default they do not say so. With the
component "exploration" (enabled through `also`) the agent knows of each utterance whether the perturbation
decided it, and it says "porque eu quis experimentar" (because I wanted to experiment). The script is meant
for those versions: in the current one the scale of the perturbation (`Beliefs.push`) is zero unless "guess"
is in `also`, and no act is attributed to it.

For up to `utterances` acts, from day 10 on and in the usual regime, the run is resumed at that minute and
continued for ten minutes:

  same                no change; at the end the agent is asked, in words, why it did it
  no exploration      the same beliefs without the perturbation
  without the cited   the cited episode is removed
  another draw        another perturbation, set by the experimenter (three times): if the agent does something
                      else in the same minute, whether it attributes that act to exploration

The outcome is 0 if the act is repeated in the same minute, 1 if it comes later, 2 if the agent says something
else and 3 if it stays silent. For each week of the run, the script also reports how many of its utterances
the agent attributes to exploration.

Usage:
  exp_exploration.py seed [days] [utterances]     one JSON line
  exp_exploration.py summary files...
"""

import json, sys
import numpy as np
from exp_deletion import D, MINUTES_AFTER, M, N, P, act_key, store, what_was_said, identical_copy, without_episode

WANTED_TO_EXPERIMENT = ("because", P.motive_proposition("experiment"))


def push(e, v):
    e.beliefs.exploration_draw = v
    e.beliefs._sample_beliefs()


def can_say(e):
    g = e.z_speech.bit_generator.state, e.used
    x = e.say(WANTED_TO_EXPERIMENT)
    e.z_speech.bit_generator.state, e.used = g
    return x is not None


def measure(s, days=28, how_many=36):
    m, e = N.simulate_life(s, days, also=("exploration",))
    own = [a for a in e.acts if "explored" in a and a["regime"] == "usual"]
    acts = [a for a in own if 10 * D <= a["t"] < days * D - 60]
    if len(acts) > how_many:
        acts = [acts[int(k)] for k in np.linspace(0, len(acts) - 1, how_many)]
    target = {a["t"]: a for a in acts}
    out = []
    parser = P.Parser(M.ME, M.PARTNER)
    z = np.random.default_rng(s * 31 + 11)
    learned = []

    def intervene(t, m, e):
        if t % D == 0 and not learned and can_say(e):
            learned.append(t // D)
        a = target.get(t)
        if a is None:
            return
        k = a["cause"][2]
        b = store(m, e)
        i_said = act_key(a)
        r = {"t": t, "motive": a["motive"], "exploration": bool(a["explored"]), "cites": k}

        def live_on(changes=None):
            m2, e2 = identical_copy(b, parser)
            if changes:
                changes(e2)
            N.one_minute(t, m2, e2)
            scene = e2.scene.kind
            for u in range(t + 1, t + MINUTES_AFTER):
                N.one_minute(u, m2, e2)
            ds = what_was_said(e2, t)
            return (
                0
                if any(d[0] == t and d[1:] == i_said for d in ds)
                else 1
                if any(d[1:] == i_said for d in ds)
                else 2
                if ds
                else 3,
                scene,
                e2,
            )
        r["same"], r["scene"], e2 = live_on()
        latest = e2._last_act()
        kind, reply_given = e2.answer("por que você fez isso ?".split())
        read = [p for p, x in reply_given if p in parser.parse(x)]
        r["answer"] = {
            "value": latest is not None and latest.extra["act"] == a["id"],
            "understood": kind == "because",
            "the exploration": WANTED_TO_EXPERIMENT in read,
            "the motive": ("because", P.motive_proposition(a["motive"])) in read,
            "the time": k is not None
            and k < len(e2.episodes)
            and ("last_time", e2.thing(e2.episodes[k])[-1]) in read,
            "words": ". ".join(" ".join(x) for _, x in reply_given),
        }
        r["no exploration"] = live_on(lambda e: push(e, np.zeros(len(e.beliefs.exploration_draw))))[0]
        r["without the cited"] = (
            live_on(lambda e: without_episode(e, k))[0] if k is not None and k < len(e.episodes) else None
        )
        r["another draw"] = []
        for v in z.standard_normal((3, len(e.beliefs.exploration_draw))):
            f, _, e2 = live_on(lambda e: push(e, v))
            x = next((x for x in e2.acts if x["t"] == t and "explored" in x and act_key(x) != i_said), None)
            r["another draw"].append([f, None if x is None else bool(x["explored"])])
        out.append(r)
    m, e = N.simulate_life(s, days, intervene=intervene, also=("exploration",))
    return {
        "s": s,
        "utterances": len(e.acts),
        "could say it on day": learned[0] if learned else None,
        "weeks": [
            [
                sum(a["t"] // (7 * D) == w for a in own),
                sum(a["t"] // (7 * D) == w and a["explored"] for a in own),
            ]
            for w in range(-(-days // 7))
        ],
        "well received": [
            [len(x), sum((a["tone"] or 0) > 0 for a in x)]
            for x in ([a for a in own if a["explored"]], [a for a in own if not a["explored"]])
        ],
        "r": out,
    }


def summary(rs):
    r = [dict(x, s=y["s"]) for y in rs for x in y["r"] if x["same"] == 0]
    removed = lambda x: x >= 2
    percent = lambda xs: f"{np.mean(xs):.1%} of {len(xs)}" if len(xs) else "nothing"
    yes, no = [x for x in r if x["exploration"]], [x for x in r if not x["exploration"]]
    with_cited = lambda q: [x for x in q if x["without the cited"] is not None]
    t = [
        f"utterances {len(r)}, from {len(rs)} runs; the agent holds that it was the exploration in "
        f"{percent([x['exploration'] for x in r])}; without the exploration the utterance is gone in "
        f"{percent([removed(x['no exploration']) for x in yes])} when it holds that it was, and in "
        f"{percent([removed(x['no exploration']) for x in no])} when not"
    ]
    t.append(
        f"without the cited it is gone in "
        f"{percent([removed(x['without the cited']) for x in with_cited(yes)])} and in "
        f"{percent([removed(x['without the cited']) for x in with_cited(no)])}; without one of the reasons "
        f"it gives, the utterance is gone in "
        f"{percent([removed(x['without the cited']) or x['exploration'] and removed(x['no exploration']) for x in with_cited(r)])}, "
        f"and counting the cited episode alone in "
        f"{percent([removed(x['without the cited']) for x in with_cited(r)])}"
    )
    d, f = ([x["answer"] for x in q if x["answer"]["value"]] for q in (yes, no))
    o = [y for x in r for y in x["another draw"]]
    w = range(max(len(y["weeks"]) for y in rs))
    total = lambda k, w: sum(y["weeks"][w][k] for y in rs if len(y["weeks"]) > w)
    t.append(
        f"when asked, it says that it wanted to experiment in {percent([x['the exploration'] for x in d])} "
        f"when it did, and in {percent([x['the exploration'] for x in f])} when it did not; it says the "
        f"episode in "
        f"{percent([x['answer']['the time'] for x in r if x['answer']['value'] and x['cites'] is not None])}, "
        f"and the motive in {percent([x['the motive'] for x in d + f])}; it could say it on day "
        f"{[y['could say it on day'] for y in rs]}"
    )
    t.append(
        f"with another draw, set from outside, the utterance is gone in "
        f"{percent([removed(y[0]) for y in o])}; of the other things said in that minute, it holds that it "
        f"was the exploration in {percent([y[1] for y in o if y[1] is not None])}"
    )
    t.append(
        "by week, of its utterances: "
        + ", ".join(f"{total(1, k) / max(1, total(0, k)):.0%} of {total(0, k)}" for k in w)
        + "; well received: "
        + " e ".join(
            f"{sum(y['well received'][q][1] for y in rs) / max(1, sum(y['well received'][q][0] for y in rs)):.0%} "
            f"of {sum(y['well received'][q][0] for y in rs)} {n}"
            for q, n in ((0, "when it was the exploration"), (1, "when not"))
        )
    )
    for q in sorted({x["scene"] for x in r}):
        v = [x for x in r if x["scene"] == q]
        t.append(
            f"  {q}: holds that it was, and gone without it "
            f"{percent([removed(x['no exploration']) for x in v if x['exploration']])}; holds that it was "
            f"not, and gone {percent([removed(x['no exploration']) for x in v if not x['exploration']])}"
        )
    return "\n    ".join(t)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        print(
            summary(
                [json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")]
            )
        )
    else:
        print(
            json.dumps(
                measure(
                    int(sys.argv[1]),
                    int(sys.argv[2]) if len(sys.argv) > 2 else 28,
                    int(sys.argv[3]) if len(sys.argv) > 3 else 36,
                ),
                ensure_ascii=False,
                default=float,
            )
        )
