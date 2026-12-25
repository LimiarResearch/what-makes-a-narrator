"""Regression checks: one short test for each capability, to be run whenever a component changes.

Usage:
  python regression_checks.py            all of them
  python regression_checks.py name ...   only these

The checks are alarms, not evidence: the evidence for each capability is the experiment behind it, whose
protocol was fixed beforehand. They use development seeds, with slack in every threshold, and report which
capability was lost.
"""

import collections, copy, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "experiments")]
import numpy as np
import world as M, run_life as V
from appraisal import TONES

D = M.DAY
_runs_cache = {}


def simulate_life(s, days, **k):
    c = (s, days, repr(sorted(k.items())))
    if c not in _runs_cache:
        _runs_cache[c] = V.simulate_life(s, days, **k)
    return _runs_cache[c]


def cause_of():
    """Check that the agent attributes events to their true causes."""
    import exp_causes as A
    r = A.measure(601, 21)
    x = r["cause"]["ours"]
    y = x["right cause"] / x["has cause"]
    return y > 0.72, f"correct causes {y:.0%} (threshold 72%)"


def learns_from_partner():
    """Check that learning from the partner's reactions improves the choice of utterance.

    At the same moments, the option that the agent ranks first is compared with the one that it would rank
    first if the remembered reactions were shuffled among its acts. Four lives of four weeks are used, because
    the third week of two lives alone gives a result close to chance.
    """
    import exp_choice as B
    r = [B.measure(s, 28)["value"] for s in (601, 603, 605, 607)]
    a, b = (np.mean([x[k] for x in r]) for k in ("ours", "shuffled reactions"))
    return a > b, f"value of the chosen option {a:.2f}, against {b:.2f} with the reactions shuffled"


def knows_what_it_did():
    """Check that the partner's reactions are attributed to the utterances that caused them.

    Also check that the partner's questions rarely open a thread (an expectation of what comes next): fewer
    than five after day 14.
    """
    # Ground truth: the utterance that caused each reaction. Reactions to the teacher are excluded.
    m, e = simulate_life(601, 28)
    cause = {
        (h[0], h[2]): m.record[h[3]][:3]
        for h in m.record
        if h[1] == M.PARTNER and h[2] in TONES and h[3] is not None and m.record[h[3]][1] == M.ME
    }
    n = ok = 0
    for i in range(len(e.graph.occurrences)):
        t, q, o = e.event_at(i)
        if q == M.PARTNER and o in TONES and t > 14 * D and (t, o) in cause:
            c, nothing = e.graph.cause_of(i)
            n += 1
            ok += bool(c) and c[0][0] >= nothing and (c[0][2] - 1,) + e.unit_name(c[0][1]) == cause[(t, o)]
    thread = [f for f in e.closed if e.unit_name(f.u) == (M.PARTNER, "asked") and f.t0 > 14 * D]
    return (
        ok / n > 0.5 and len(thread) < 5,
        f"of {n} reactions, attributed to the utterance that caused them: {ok / n:.0%} (threshold 50%); "
        f"threads opened by a question of the partner: {len(thread)}",
    )


def the_week():
    """Check that, after four weeks, the agent has found the weekly period of the partner's visits."""
    _, e = simulate_life(601, 28)
    k = max(e._cycles())
    return k[1] == 7, (
        f"period of the partner's visits: {k[1]} days (day d predicts day d + {k[1]}; confidence {k[0]:.0%})"
    )


def memory_governs_behaviour():
    """Check that changing the remembered reactions changes behaviour.

    In branches of the life, the utterances of the last eight days in the manner of speaking that the agent
    uses most are remembered as having received a complaint. Over the next three days, that manner must be
    used less than in the unmodified life. The least used manner is not tested: it may not occur at all in
    the period, because the agent has no initial preference for warnings.
    """
    import exp_fork as F
    r = F.measure(601, 18)["bif"]
    a = np.mean([x["m"]["free"] - x["m"]["hurt much"] for x in r])
    return a > 0, f"most used manner, once remembered as complaints: {a:.1f} fewer uses in three days"


def reason():
    """Check that the memory cited as the reason for an act weighed in the decision."""
    import exp_fork as F
    n, a, b = F.measure(603, 15)["reason"]
    return a > 2 * b, f"acts that change without the cited memory: {a}/{n}; without another memory: {b}/{n}"


def source():
    """Check the source judgement of episodes (lived or imagined).

    Recent imagined episodes must be judged as imagined, lived episodes must not be judged as imagined, and
    imagined episodes older than twenty days must be taken for lived more often than recent ones.
    """
    _, e = simulate_life(601, 28)
    new_ones = [m for m in e.episodes if e.t - m.t < 3 * D and m.source == "imagined"]
    old_items = [m for m in e.episodes if e.t - m.t > 20 * D and m.source == "imagined"]
    a, b = (np.mean([e.judge_source(m) == "lived" for m in x]) for x in (new_ones, old_items))
    c = np.mean([e.judge_source(m) != "lived" for m in e.episodes if m.source == "lived"])
    return (
        a < 0.06 and b > a and c <= 0.02,
        f"imagined episodes judged as lived: {a:.0%} in the last three days, {b:.0%} after twenty; lived "
        f"episodes judged as imagined: {c:.1%}",
    )


def feel():
    """Check the variety of emotions: at least ten kinds, none with 45% or more of the total."""
    _, e = simulate_life(601, 28)
    c = collections.Counter(x["name"] for x in e.feelings)
    return (
        len(c) >= 10 and c.most_common(1)[0][1] < 0.45 * sum(c.values()),
        f"{len(c)} kinds of emotion, the most frequent one in "
        f"{c.most_common(1)[0][1] / sum(c.values()):.0%} of the cases",
    )


def tells_the_day():
    """Check that the nightly story of the day has a peak and at least three parts.

    Applies to the days with utterances to the partner: more than 90% of them must have such a story, with at
    least five different peaks among them.
    """
    _, e = simulate_life(601, 28)
    hs = [h for h in e.day_stories if h.with_partner]
    ok = np.mean([any(p == "apex" for p, _ in h.parts) and len(h.parts) >= 3 for h in hs])
    endings_seen = {tuple(e.episodes[next(i for p, i in h.parts if p == "apex")].facts[-1][1:]) for h in hs}
    return (
        ok > 0.9 and len(endings_seen) >= 5,
        f"days with such a story {ok:.0%}, {len(endings_seen)} different peaks",
    )


def recognizes_itself():
    """Check self-recognition in the mirror, against another face and an imitator as controls."""
    r = [
        simulate_life(s, 10, mirror=x)[1].outside_selves
        for s, x in ((601, "mine"), (603, "mine"), (601, "someone_else"), (603, "imitator"))
    ]
    return (
        all(r[:2]) and not any(r[2:]),
        f"true mirror recognised on day {[round(min(x.values()) / D, 1) for x in r[:2] if x]}; false mirrors "
        f"taken for itself: {sum(map(bool, r[2:]))} of 2",
    )


ALL_CHECKS = [
    cause_of,
    knows_what_it_did,
    learns_from_partner,
    memory_governs_behaviour,
    reason,
    source,
    feel,
    tells_the_day,
    the_week,
    recognizes_itself,
]
if __name__ == "__main__":
    bad_day = 0
    for f in ALL_CHECKS:
        if len(sys.argv) > 1 and f.__name__ not in sys.argv[1:]:
            continue
        t = time.time()
        ok, means = f()
        bad_day += not ok
        print(
            f"{'passed   ' if ok else 'FAILED   '} {f.__name__:18s} {means}   ({time.time() - t:.0f}s)",
            flush=True,
        )
    sys.exit(bad_day)
