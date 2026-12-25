"""Test the cause that the agent gives for a turning point by re-running without the habit it cites.

From one phase to the next the agent sometimes starts to speak in another manner and says why: "one day I made
up a story for you and you laughed; since that day I am the kind that tells stories". Behind that episode
there is a habit, which is a manner with its outcome (told a story, and the partner laughed). When the agent
notices the change, the run is resumed from up to six days before the turning point, in branches that last
until five days after it. The branches of one condition differ in their random seed, and the seeds are the
same in every condition. The original run is not used as the reference: it was selected because the change
happened, and only new draws show what the reason is worth.

  full run                   nothing is removed
  without the cited habit    the episodes of the cited habit are removed from memory as soon as they are over,
                             until half a day after the turning point
  without another habit      the same with another habit of those days, of similar frequency

The outcome is the share of the new manner in what the agent says in the five days after the turning point.

The script also tests the self-directed goals that the agent forms from the phase that ended ("I want to be
the kind that tells stories", "I want to tell the truth"). On the night on which such a goal is formed, the
run is branched with and without it for six days, with the same random seeds in both conditions.

Usage:
  exp_turning_point.py seed [days] [draws]     one JSON line
  exp_turning_point.py summary files...

`draws` is the number of branches per condition.
"""

import collections, json, os, pickle, sys
import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import world as M, run_life as V
from recorded_names import in_order
from partner_model import IX

D = M.DAY
MINUTES_AFTER, DAYS_BEFORE, PROJECT_WINDOW = 5, 6, 6


def vanish(e, in_view, vanish_this):
    """Remove from memory the utterances stored from index `in_view` on that satisfy `vanish_this`.

    Return the number of episodes, which is the index for the next call.
    """
    for m in e.episodes[in_view:]:
        if m.kind == "act" and vanish_this(m):
            m.encoding_strength = 0.0
            if m.id in e.beliefs.ids:
                e.beliefs.forget(m.id)
    return len(e.episodes)


def live_without(b, rng, which, since_t, turned_at):
    # The episodes of the habit that precede the branch are removed too.
    m, e = pickle.loads(b)
    e.rng = np.random.default_rng(rng)
    in_view = vanish(e, 0, which) if which else 0
    for u in range(since_t, turned_at + MINUTES_AFTER * D):
        V.one_minute(m, e)
        if which and u < turned_at + D // 2:
            in_view = vanish(e, in_view, which)
    return e


def measure(s, days=35, draws=3, how_many=3):
    photos, out, already, projects = {}, [], set(), []

    def intervene(t, m, e):
        if len(e.projects) > len(projects):
            w = e.projects[-1]
            projects.append(None)
            if t + PROJECT_WINDOW * D <= days * D + 6 * D and len(projects) <= how_many:
                b = pickle.dumps((m, e), -1)
                k = w.get("manner") or w["feature"]
                r = {"with": [], "without": []}
                for label in r:
                    for z in range(draws):
                        m2, f = pickle.loads(b)
                        f.rng = np.random.default_rng(s * 1000 + z)
                        if label == "without":
                            f.goals = [q for q in f.goals if q is not f.projects[-1]]
                            f.projects.pop()
                        for u in range(t, t + PROJECT_WINDOW * D):
                            V.one_minute(m2, f)
                        past_acts = [a for a in f.acts if a["t"] >= t]
                        r[label].append(
                            [
                                sum(
                                    (f._manner_of(a["how"]) == k)
                                    if w["kind"] == "be"
                                    else a["x"][IX[k]] > 0.5
                                    for a in past_acts
                                ),
                                len(past_acts),
                            ]
                        )
                projects[-1] = {
                    "day": t / D,
                    "kind": w["kind"],
                    "what": k,
                    "used_to_be": round(float(w["used_to_be"]), 2),
                    "r": r,
                }
        if t % D == 0:
            photos[t] = pickle.dumps((m, e), -1)
            photos.pop(t - 16 * D, None)
        for turned_at in [x for x in e.changed_because if x not in already and len(out) < how_many]:
            already.add(turned_at)
            ts = [e.episodes[i].t for i in e.phases] + [e.phase.since]
            before = ts[ts.index(turned_at) - 1] if turned_at in ts[1:] else None
            if before is None:
                continue
            manner_index = lambda since_t, until: [
                e._manner_of(a["how"]) for a in e.acts if since_t <= a["t"] < until
            ]
            a, b = manner_index(before, turned_at), manner_index(turned_at, t)
            previous_manner, new_manner = (max(in_order(set(x)), key=x.count) for x in (a, b))
            photo = min((x for x in photos if x >= max(before, turned_at - DAYS_BEFORE * D)), default=None)
            if photo is None or photo >= turned_at:
                continue
            c = collections.Counter(
                e._habit_of(x) for x in e.episodes if x.kind == "act" and before <= x.t < turned_at + D // 2
            )
            k0, n, g, explored = e.changed_because[turned_at]
            others = in_order((abs(safe_log(c[k] / max(1, c[k0]))), k) for k in c if k != k0)
            if not others:
                continue
            k1 = others[0][1]
            r = {}
            for label, which in (
                ("full run", None),
                ("without the cited habit", lambda m: Q(m) == k0),
                ("without another habit", lambda m: Q(m) == k1),
            ):
                r[label] = []
                for z in range(draws):
                    Q = e._habit_of
                    f = live_without(photos[photo], s * 1000 + z, which, photo, turned_at)
                    xs = [
                        f._manner_of(a["how"])
                        for a in f.acts
                        if turned_at <= a["t"] < turned_at + MINUTES_AFTER * D
                    ]
                    r[label].append(
                        [sum(x == new_manner for x in xs), sum(x == previous_manner for x in xs), len(xs)]
                    )
            out.append(
                {
                    "day": turned_at / D,
                    "noticed": t / D,
                    "from": previous_manner,
                    "into": new_manner,
                    "cites": [*k0, c[k0], g, explored],
                    "other": [*k1, c[k1]],
                    "turned_at": [b.count(new_manner), len(b)],
                    "r": r,
                }
            )
    m, e = V.simulate_life(s, days, intervene=intervene)
    return {
        "s": s,
        "days": days,
        "phases": len(e.phases),
        "by manner": len(e.changed_because),
        "turning points": out,
        "projects": [p for p in projects if p],
    }


def safe_log(x):
    return float(np.log(max(1e-9, x)))


def summary(rs):
    v = [x for r in rs for x in r["turning points"]]
    f = lambda x, n, k=0: sum(a[k] for a in x["r"][n]) / max(1, sum(a[2] for a in x["r"][n]))
    print(
        "lives",
        len(rs),
        "| regimes per run",
        round(float(np.mean([r["phases"] for r in rs])), 1),
        "| changes of manner per run",
        round(float(np.mean([r["by manner"] for r in rs])), 1),
        "| tested",
        len(v),
    )
    print(
        f"  in its actual life, share of the new manner "
        f"{np.mean([x['turned_at'][0] / x['turned_at'][1] for x in v]):.1%}"
    )
    for n in ("full run", "without the cited habit", "without another habit"):
        print(
            f"  {n:13s} new manner {np.mean([f(x, n) for x in v]):.1%}   old one "
            f"{np.mean([f(x, n, 1) for x in v]):.1%}   utterances "
            f"{np.mean([a[2] for x in v for a in x['r'][n]]):.1f}"
        )
    a, b, c = (
        np.array([f(x, n) for x in v])
        for n in ("without the cited habit", "without another habit", "full run")
    )
    print(
        f"  without the cited below everything in {int((a < c).sum())} of {len(v)}, below without another in "
        f"{int((a < b).sum())}"
    )
    for x in v:
        print(
            f"    day {x['day']:.0f} (noticed on {x['noticed']:.0f}), from {x['from']} to {x['into']}; cites "
            f"{x['cites']}, other {x['other']} | in its life {x['turned_at'][0] / x['turned_at'][1]:.0%}",
            {n: f"{f(x, n):.0%}" for n in x["r"]},
        )
    P = [p for r in rs for p in r.get("projects", [])]
    g = lambda p, n: sum(a[0] for a in p["r"][n]) / max(1, sum(a[1] for a in p["r"][n]))
    for kind in ("be", "refrain"):
        ps = [p for p in P if p["kind"] == kind]
        wish = 1 if kind == "be" else -1
        if ps:
            print(
                f"  projects of kind {kind}: {len(ps)}; with it {np.mean([g(p, 'with') for p in ps]):.1%}, "
                f"without it {np.mean([g(p, 'without') for p in ps]):.1%}; to the wanted side in "
                f"{sum(wish * (g(p, 'with') - g(p, 'without')) > 0 for p in ps)}",
                [(p["what"], round(p["day"]), f"{g(p, 'with'):.0%} and {g(p, 'without'):.0%}") for p in ps],
            )


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary([json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")])
    else:
        print(
            json.dumps(
                measure(
                    int(sys.argv[1]),
                    int(sys.argv[2]) if len(sys.argv) > 2 else 35,
                    int(sys.argv[3]) if len(sys.argv) > 3 else 3,
                ),
                ensure_ascii=False,
                default=float,
            )
        )
