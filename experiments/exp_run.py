"""Simulate one run and report measures of its behaviour, predictions and memory.

Usage: exp_run.py seed days arm [json for the world]

`arm` is "full" or the components to remove, separated by commas (appraisal, imagination, story, regimes,
goals, memory, workspace). The optional JSON object holds arguments of the environment, such as
{"deaf_phases": [[14, 18]]}. The script prints one JSON line. The ground truth comes from the simulator's
record, which the agent never reads.
"""

import collections, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import world as M, run_life as V

WELL_RECEIVED = ("useful", "liked it", "false, liked", "fiction, laughed")


def measure(s, days, arm="full", kw=None):
    kw = kw or {}
    without = () if arm == "full" else tuple(arm.split(","))
    phases = kw.get("deaf_phases") or []
    r = {"s": s, "days": days, "arm": arm, "world": kw}
    m, e = V.simulate_life(s, days, without=without, **kw)
    D = M.DAY
    deaf = lambda t: any(a <= t // D < b for a, b in phases)
    chosen_value = m.listening_record
    r["acts"] = len(chosen_value)
    r["per_day"] = round(len(chosen_value) / days, 1)
    outside = [x for x in chosen_value if not deaf(x[0])]
    r["well"] = round(np.mean([x[2] in WELL_RECEIVED for x in outside]), 3) if outside else None
    middle = [x for x in outside if x[0] >= 14 * D]
    r["well_after"] = round(np.mean([x[2] in WELL_RECEIVED for x in middle]), 3) if middle else None
    r["effects_per_day"] = round(sum(x[2] in WELL_RECEIVED for x in outside) / days, 2)
    r["outcomes"] = dict(collections.Counter(x[2] for x in chosen_value))
    r["how"] = dict(collections.Counter(a["how"] for a in e.acts))
    r["motives"] = dict(collections.Counter(a["motive"] for a in e.acts))
    # Novelty: of the utterances with true content told as lived or as a warning, the share with something new
    # to the partner. Baseline: of all other events since the second day, the share not seen by the partner.
    said = [
        x
        for x in outside
        if x[4]
        and all(tuple(f) in m.happened for f in x[4])
        and x[2] not in ("fiction, laughed", "fiction, ignored")
    ]
    r["novelty"] = round(np.mean([not all(x[3]) for x in said]), 3) if said else None
    knew = lambda f: m.knows.get(f) == "seen"
    base = [(t, q, o) for (t, q, o) in m.happened if q not in (M.PARTNER, M.ME) and t >= D]
    r["novelty_by_chance"] = round(np.mean([not knew(f) for f in base]), 3)
    # Correlation between the expected and the received tone (no reaction = -0.25), from the second week on and
    # outside the phases in which the partner does not hear the agent.
    P = [
        (a["expected"], a["tone"] if a["tone"] is not None else -0.25)
        for a in e.acts
        if a["t"] >= 7 * D and not deaf(a["t"])
    ]
    r["predicts"] = (
        round(float(np.corrcoef(*zip(*P))[0, 1]), 3)
        if len(P) > 20 and np.std([p[0] for p in P]) > 0
        else None
    )
    # For each of those phases: utterances made in vain, days until the agent noticed it, and days from its end
    # to the next utterance that was well received.
    F = []
    for a, b in phases:
        in_vain = [x for x in e.acts if a * D <= x["t"] < b * D]
        note = next(
            (c for c in e.all_regimes if c.kind != "usual" and a * D <= c.noticed < b * D + D // 2), None
        )
        spoke_again = next((x["t"] for x in e.acts if x["t"] >= b * D and (x["tone"] or 0) > 0), None)
        F.append(
            {
                "in_vain": len(in_vain),
                "noticed": round((note.noticed - a * D) / D, 2) if note else None,
                "came back": round((spoke_again - b * D) / D, 2) if spoke_again else None,
            }
        )
    r["phases"] = F
    is_inside = lambda c: any(a * D - D <= c.noticed <= b * D + D for a, b in phases)
    r["false_regimes"] = sum(1 for c in e.all_regimes if c.kind != "usual" and not is_inside(c))
    # Source confusion between lived and imagined episodes, by age of the episode in days.
    I = collections.defaultdict(lambda: [0, 0])
    for x in e.episodes:
        if x.kind in ("turning point", "held_back", "act", "question"):
            continue
        k = (
            ("lived" if x.source == "lived" else "idea")
            + ("<7" if e.t - x.t < 7 * D else "<21" if e.t - x.t < 21 * D else ">21")
        )
        I[k][0] += (e.judge_source(x) == "lived") != (x.source == "lived")
        I[k][1] += 1
    r["confuses"] = {k: [a, n, round(a / n, 3)] for k, (a, n) in sorted(I.items())}
    r["feelings"] = dict(collections.Counter(x["name"] for x in e.feelings))
    r["mood"] = round(float(e.mood), 2)
    r["episodes"] = len(e.episodes)
    r["waited_for"] = round(sum(f.total for f in e.closed) / days, 2)
    q = [min(120, t2 - t1) for t1, t2, a in m.__dict__.get("answered", []) if t1 >= 7 * D and not deaf(t1)]
    r["partner_wait"] = round(float(np.mean(q)), 1) if q else None
    r["held_back"] = sum(x.kind == "held_back" for x in e.episodes)
    r["wanted"] = sum(len(h.want) for h in e.day_stories)
    return r


if __name__ == "__main__":
    print(
        json.dumps(
            measure(
                int(sys.argv[1]),
                int(sys.argv[2]),
                sys.argv[3] if len(sys.argv) > 3 else "full",
                json.loads(sys.argv[4]) if len(sys.argv) > 4 else None,
            ),
            ensure_ascii=False,
            default=float,
        )
    )
