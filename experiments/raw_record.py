"""Raw record of a life, as plain data and without evaluation.

It holds the events of the environment, what reached the agent, the cause that the agent gave for each event,
its utterances and thoughts, and the life stories that it told. Any count can be recomputed from it without
simulating the life again, and independently of the code of the original analysis. Each file includes a legend
of its fields.

The record is written when the environment variable RAW names a folder, as <condition>_<seed>.json.gz. The
number of days is added to the name ("_<days>days") unless the life has 42 or 84 days.
"""

import gzip, json, os
import world as M

LEGEND = {
    "happened": "the record of the world, in order: [minute, who, what, the cause]. The cause is the number of another line of this list (the first is 0), or nothing when it came from nothing. 'me' is the agent, 'partner' is the other person. An utterance of the agent is a line in which who is 'me'; except in the life of the witness (open_loop), where those lines are of the one who acts in the house, and its own do not reach the world",
    "arrived at another hour": "only in the lives in which the order of the hours is undone: [minute at which it reached the agent, number of the line in 'happened']. What is not here never reached it. In the other lives it is nothing: everything arrives at the minute at which it happens",
    "perceived": "what the agent perceived, in order: [minute, who, what]. 'me' is the agent noticing that it acted; 'clock' is the agent waiting; what belongs to the mirror is not in the record of the world",
    "said because": "what the agent put each thing down to, when it came: [position in 'perceived' (the first is 0), the cause it gave: [minute, who, what], or nothing if it said that it came from nothing, how much the cause weighed, how much 'nothing' weighed]",
    "utterances": "what it said to the partner. 't' the minute; 'number' the line of this utterance in 'happened'; 'manner' as lived, warning, fiction or lie; 'about' what it spoke of; 'motive'; 'tone' what it felt at the response it took itself to have had; 'took as its own' the reaction of the partner that at the end of the life it has as the response to this utterance: [minute, who, what]; 'partner responded' how they really responded to this utterance, or nothing if they did not",
    "reasons": "utterances in which it cited an earlier time as its reason: 't' the minute of the utterance; 'cites' the id of the earlier utterance; 'remembered' the reaction it remembered that utterance to have had, at the hour of citing it, or nothing; 'the reaction it remembered' which one it was: [minute, who, what]",
    "goals": "utterances lived again, from a copy: 'wanted' whether it made it because it had already decided to; 'same' [whether in the next minutes it said the same again, whether it said it at the same minute] with nothing changed; 'without the want' the same, with what it wanted taken away",
    "secrets": "times when something inside a copy of the agent was changed in secret: [what, the changed copy: [whether it noticed within the hour, whether it was already in that state without noticing], the copy in which nothing was touched: [the same], the minute]",
    "turning points": "the changes that the agent thinks its life had: the minute, the name it gave them, how much they weigh for it. ('who', X, true) X moved in, ('who', X, false) X moved out, ('partner', 'went silent' or 'came back' or another name) the partner changed with it, ('manner', ...) and ('tone', ...) the agent changed, ('came', true or false) the partner began to come more, or less",
    "ages": "the life as it told it at each age: 'life' are [what it meant to say, the words], in the order in which it said them; 'dated' the scenes with a date: [the minute at which it thinks it was, the scene]; 'order' the same, in the order and with the words of time with which it said them; 'reader' is one who tells scenes at random from the same memory, four times; 'clever reader' is one who always tells the rarest; 'now' the minute",
    "mind": "every thought, in order: [minute, kind, of what kind the memory or the idea is, by which step it came from the one before or nothing, whether more than one thing was going on, what it was about (q: who, u: who did what, s: what it felt), minute of what it remembers or imagines, the words it got or nothing]",
    "imagined": "what it imagined: [minute, kind, the facts of the scene, the facts of the episode it started from, the kind of that episode, the manner it would have used instead of the one it used, whether it goes on from another idea]. Each fact is [minute, who, what]",
    "calendar": "which day of the calendar it lived on each day (the first is 0)",
    "silence": "the days of the calendar on which the partner hears nothing of what it says: [from the first, up to before this one]",
    "taste": "what the partner likes, which only the world knows",
    "who lives here": "who moved in and who moved out: [minute, who, what]",
}


def plain(x):
    """Convert a value to plain JSON types: sets are sorted, and floats are rounded to four decimals."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted(plain(v) for v in x)
    if isinstance(x, (bool, int, str)) or x is None:
        return x
    return round(float(x), 4)


def raw(m, e, r, ages, responded):
    """Build the raw record of a finished life.

    `r` has the seed, the condition, the number of days and the results of the deletion tests; `ages`, the
    life stories; `responded`, the true reaction of the partner to each utterance (ground truth).
    """
    pq = lambda i: (
        lambda c, nothing: [i, None, 0.0, nothing] if not c or c[0][0] < nothing else [
            i, (c[0][2] - (e.unit_name(c[0][1])[0] == M.ME),) + e.unit_name(c[0][1]), c[0][0], nothing
        ]
    )(*e.stated_causes[i])
    utterance = lambda a: {
        "t": a["t"],
        "id": a["id"],
        "number": None if m.__dict__.get("who_acts") else m.listener.utterance_number.get(a["id"]),
        "manner": e._manner_of(a["how"]),
        "about": a["topic"],
        "motive": a["motive"],
        "tone": a["tone"],
        "took as its own": e.event_at(a["reaction_at"]) if a.get("reaction") and "reaction_at" in a else None,
        "partner responded": responded.get(a["id"]),
    }
    u = lambda x: " ".join(e.unit_name(x))
    about = lambda ts: [f"{k}:{u(v) if k == 'u' else v}" for k, v in ts]

    def idea(x):
        o = e.episodes[x.extra["from"]] if x.extra.get("from") is not None else None
        return [
            x.t, x.kind, x.facts, o and o.facts, o and o.kind, x.extra.get("instead"), x.before is not None
        ]
    return {
        "legend": LEGEND,
        "seed": r["s"],
        "condition": r["arm"],
        "days": r["days"],
        "happened": [h[:4] for h in m.record],
        "arrived at another hour": [[p[0], k] for p, k in zip(m.public, m.inside)]
        if m.shuffle_reactions
        else None,
        "perceived": [e.event_at(i) for i in range(len(e.graph.occurrences))],
        "said because": [pq(i) for i in sorted(e.stated_causes)],
        "utterances": [utterance(a) for a in e.acts],
        "reasons": [
            {
                "t": x["t"],
                "cites": x["cites"],
                "remembered": x["remembers"],
                "the reaction it remembered": e.event_at(x["reaction_then"])
                if x["reaction_then"] is not None
                else None,
            }
            for x in r["reason"]
        ],
        "goals": [{k: x[k] for k in ("t", "wanted", "same", "without the want")} for x in r["goals"]],
        "secrets": r["secret"],
        "turning points": [
            {"minute": b["since"], "name": b["cause"], "weighs": p} for p, _, b in e.turning_points()
        ],
        "ages": ages,
        "mind": [
            [
                f[0],
                f[1],
                f[2],
                f[3],
                f[4],
                about(f[5]),
                f[7],
                " ".join(e.inside[f[6]][3]) if f[6] is not None else None,
            ]
            for f in e.__dict__.get("diary", [])
        ],
        "imagined": [idea(x) for x in e.episodes if x.kind in ("what_if", "rework", "fear", "hope", "bet")],
        "calendar": m.calendar,
        "silence": m.deaf_phases,
        "taste": m.likes,
        "who lives here": [x for x in sorted(m.happened) if x[2] in ("moved in", "moved out")],
    }


def store(folder, m, e, r, ages, responded):
    os.makedirs(folder, exist_ok=True)
    f = os.path.join(
        folder, f"{r['arm']}_{r['s']}{'' if r['days'] in (42, 84) else '_' + str(r['days']) + 'days'}.json.gz"
    )
    with gzip.open(f + ".tmp", "wt", encoding="utf-8", compresslevel=6) as g:
        json.dump(plain(raw(m, e, r, ages, responded)), g, ensure_ascii=False, separators=(",", ":"))
    os.replace(f + ".tmp", f)
    return f
