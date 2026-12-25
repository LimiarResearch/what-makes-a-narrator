"""Test the reasons that the agent gives by removing the episode it cites and resuming the run.

When the agent speaks it also says why: the motive, and the past episode that made the act seem worth it. If
that reason is what moved it, resuming the run just before the utterance without that episode must change the
act. The run is simulated twice, identically. In the second pass, before each evaluated utterance, branches of
the agent and the environment are created and continued for ten minutes:

  same                              no change. It must repeat the utterance in the same minute; otherwise the
                                    act is not scored
  without the cited                 the cited episode is removed
  without another                   another episode is removed, with between half and twice the weight of the
                                    cited one in the current beliefs
  without the most recent           of the acts in the same manner that were well received, the last one is
                                    removed
  without the most similar          of the same acts, the one most similar to the evaluated act is removed
  without the strongest             of the same acts, the strongest in memory is removed
  without the top three             the three episodes that weighed most are removed
  without the three most similar    of the same acts, the three most similar to the evaluated act are removed
  without three others              three episodes sampled at random are removed, among those with more than
                                    0.3 times the weight of the cited one
  other luck                        chance-only branch: the agent's random generator is re-seeded
  without the motive                the stated motive no longer adds to the value of any option
  without the runner-up             the same with the second motive

The most recent, the most similar and the strongest are the baselines: the episodes that other methods of
explanation would cite from outside, without knowing how the agent weighed them.

The outcome is whether the agent performs the same act within the ten minutes. In the unchanged branch the
agent is also asked, in words, why it did it.

Many utterances have several reasons, and no single episode decides them. The choice is therefore also
recomputed without each of the episodes in turn: where some single episode is decisive, the script reports how
often the cited one is among the decisive ones, and how often the one of each baseline is.

Usage:
  exp_deletion.py seed [days] [number of utterances]     one JSON line
  exp_deletion.py summary files...
"""

import collections, json, os, pickle, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import world as M, narrator as N, partner_model as OU, teacher as P
from recorded_names import in_order

D = M.DAY
MINUTES_AFTER = 10


def store(m, e):
    """Serialise the complete state of the agent and the environment.

    The sentences heard and the logs of thought are left out, since they are used only at night and for
    evaluation; `identical_copy` creates a new listener.
    """
    outside = [(m, "listener"), (e, "heard_sentences"), (e, "new_sentences"), (e, "mind"), (e, "inside")]
    has = [getattr(o, n) for o, n in outside]
    for o, n in outside:
        setattr(o, n, [] if o is e else None)
    b = pickle.dumps((m, e), -1)
    for (o, n), x in zip(outside, has):
        setattr(o, n, x)
    return b


def identical_copy(b, parser):
    m, e = pickle.loads(b)
    m.listener = N.Listener.__new__(N.Listener)
    m.listener.parser, m.listener.understood, m.listener.was_heard, m.listener.utterance_number = (
        parser, [], {}, {}
    )
    return m, e


def without_episode(e, *ids):
    for i in ids:
        e.episodes[i].encoding_strength = 0.0
        e.beliefs.forget(i)


def baseline_explanations(e, a):
    """Return the episodes that each method of explanation would cite for act `a`.

    "top three" are the episodes that weighed most for this act in the beliefs of the agent. The others are
    explanations given from outside: they are chosen among the acts in the same manner that were well
    received, or among all acts if there are none.
    """
    O = e.beliefs
    f = OU.design_matrix(a["x"][None])[0]
    L = e.episodes
    ok = [k for k, i in enumerate(O.ids) if i is not None and O.w[k] > 1e-3]
    id = lambda k: O.ids[k]
    manner_index = OU.manner_index(O.X)
    mine = OU.manner_index(a["x"][None])[0]
    same_one = [k for k in ok if manner_index[k] == mine and O.y[k] > 0] or ok
    pulls = (O.F @ (O.covariance @ f)) * O.w * ((O.y > 0) - OU._sigmoid(O.F @ O.prior_b))
    near = O.F @ f / np.maximum(1e-9, np.linalg.norm(O.F, axis=1))
    order = sorted(ok, key=lambda k: -pulls[k])
    return {
        "top three": [id(k) for k in order[:3]],
        "three most similar": [id(k) for k in sorted(same_one, key=lambda k: -near[k])[:3]],
        "most recent": id(max(same_one, key=lambda k: L[id(k)].t)),
        "most similar": id(max(same_one, key=lambda k: near[k])),
        "strongest": id(max(same_one, key=lambda k: e.strength(L[id(k)]))),
    }


def decisive_episodes(e, a):
    """Return the episodes whose removal, one at a time, would change the act, and the number tested.

    The act changes if its value falls to that of the runner-up option or to that of silence, which is zero.
    The value without an episode is a one-step approximation (`Beliefs.without_one_in_the_sum`).
    """
    O = e.beliefs
    another = max(0.0, a["could_have"][2]) if a["could_have"] else 0.0
    ks = [k for k, i in enumerate(O.ids) if i is not None and O.w[k] > 1e-3]
    return [int(O.ids[k]) for k in ks if a["u"] + O.without_one_in_the_sum(a, k) <= another], len(ks)


def without_pull(e, motive):
    """Cancel the positive contribution of `motive` to the value of every option."""
    a, c = e._consider_warning, e._options_to_tell

    def take_out(o):
        o["terms"][motive] = min(0.0, o["terms"].get(motive, 0.0))
        return o
    e._consider_warning = lambda *x: take_out(a(*x))
    e._options_to_tell = lambda *x: [take_out(o) for o in c(*x)]


def act_key(a):
    return a["kind"], tuple(a["topic"][-1][1:]) if a["topic"] else (), bool(a.get("fiction_told"))


def what_was_said(e, since):
    return [(a["t"],) + act_key(a) for a in e.acts if a["t"] >= since]


def measure(s, days=28, how_many=60, without=()):
    m, e = N.simulate_life(s, days, without)
    acts = [
        a
        for a in e.acts
        if a["t"] >= 10 * D
        and a["regime"] == "usual"
        and a["cause"][2] is not None
        and a["t"] < days * D - 60
    ]
    if len(acts) > how_many:
        acts = [acts[int(k)] for k in np.linspace(0, len(acts) - 1, how_many)]
    target = {a["t"]: a for a in acts}
    out, too_fresh = [], []
    z = np.random.default_rng(s * 31 + 7)

    def intervene(t, m, e):
        a = target.get(t)
        if a is None:
            return
        k = a["cause"][2]
        # The cited episode was stored in this same minute, so there is no earlier state from which to
        # remove it.
        if k >= len(e.episodes):
            too_fresh.append(t)
            return
        b = store(m, e)
        O = e.beliefs
        w = {i: float(x) for i, x in zip(O.ids, O.w) if i is not None}
        near = [i for i, x in w.items() if i != k and 0.5 * w.get(k, 0) < x < 2 * w.get(k, 0)]
        w3 = [i for i, x in w.items() if i != k and x > 0.3 * w.get(k, 0)]
        q = baseline_explanations(e, a)
        without_these = lambda *ids: (
            lambda x: without_episode(x, *ids)
        ) if all(i in w for i in ids) else None
        parts = in_order(((v, n) for n, v in a["terms"].items() if v > 0), reverse=True)
        r = {
            "t": t,
            "motive": a["motive"],
            "how": a["how"],
            "k": k,
            "age": round((t - e.episodes[k].t) / D, 2),
            "who": q,
            "decisive": decisive_episodes(e, a),
        }
        i_said = act_key(a)
        for label, changes in (
            ("same", None),
            ("without the cited", without_these(k)),
            ("without another", without_these(near[int(z.integers(len(near)))]) if near else None),
            ("without the most recent", without_these(q["most recent"])),
            ("without the most similar", without_these(q["most similar"])),
            ("without the strongest", without_these(q["strongest"])),
            ("without the top three", without_these(*q["top three"])),
            ("without the three most similar", without_these(*q["three most similar"])),
            (
                "without three others",
                without_these(
                    *(
                        int(j)
                        for j in z.choice([i for i in w3 if i not in q["top three"]] or w3, 3, replace=False)
                    )
                )
                if len(w3) > 6
                else None,
            ),
            ("other luck", lambda x: setattr(x, "rng", np.random.default_rng(t))),
            ("without the motive", lambda x: without_pull(x, parts[0][1])),
            ("without the runner-up", (lambda x: without_pull(x, parts[1][1])) if len(parts) > 1 else None),
        ):
            if changes is None and label != "same":
                r[label] = None
                continue
            m2, e2 = identical_copy(b, parser)
            if changes:
                changes(e2)
            for u in range(t, t + MINUTES_AFTER):
                N.one_minute(u, m2, e2)
            ds = what_was_said(e2, t)
            r[label] = {
                "same_act": any(d[1:] == i_said for d in ds),
                "upon": any(d[0] == t and d[1:] == i_said for d in ds),
                "spoke": bool(ds),
            }
            if label == "same":
                latest = e2._last_act()
                kind, reply_given = e2.answer("por que você fez isso ?".split())
                ps = [p for p, x in reply_given if p in parser.parse(x)]
                r["answer"] = {
                    "understood": kind == "because",
                    "motive": ("because", P.motive_proposition(a["motive"])) in ps,
                    "the time": ("last_time", e2.thing(e2.episodes[k])[-1]) in ps,
                    "value": latest is not None and latest.extra["act"] == a["id"],
                    "words": ". ".join(" ".join(x) for _, x in reply_given),
                }
        out.append(r)
    parser = P.Parser(M.ME, M.PARTNER)
    N.simulate_life(s, days, without, intervene=intervene)
    return {"s": s, "utterances": len(e.acts), "scored": len(out), "too fresh": len(too_fresh), "r": out}


def summary(rs):
    r = [x for y in rs for x in y["r"]]
    valid = [x for x in r if x["same"]["upon"]]
    no = lambda n: (sum(not x[n]["same_act"] for x in valid if x[n]), sum(1 for x in valid if x[n]))
    print("utterances tested", len(r), "| the unchanged replay repeated", len(valid))
    [
        print(f"  {n:21s} not said again in {a:4d} of {b:4d}  {a / max(1, b):.1%}")
        for n, (a, b) in (
            (n, no(n))
            for n in (
                "without the cited",
                "without another",
                "without the most recent",
                "without the most similar",
                "without the strongest",
                "without the top three",
                "without the three most similar",
                "without three others",
                "other luck",
                "without the motive",
                "without the runner-up",
            )
        )
    ]
    print(
        "  the cited memory is also the most recent in",
        sum(x["k"] == x["who"]["most recent"] for x in valid),
        "; the most similar in",
        sum(x["k"] == x["who"]["most similar"] for x in valid),
        "; the strongest in",
        sum(x["k"] == x["who"]["strongest"] for x in valid),
    )
    v = [x for x in valid if x["decisive"][0]]
    hits = lambda f: sum(f(x) in x["decisive"][0] for x in v)
    print(
        f"  utterances that hung on a single memory: {len(v)} of {len(valid)} | the cited one is among them "
        f"in {hits(lambda x: x['k'])} ({hits(lambda x: x['k']) / max(1, len(v)):.1%})",
        {
            n: f"{hits(lambda x: x['who'][n]) / max(1, len(v)):.1%}"
            for n in ("most similar", "most recent", "strongest")
        },
        f"| by chance {np.mean([len(x['decisive'][0]) / x['decisive'][1] for x in v]):.1%}",
    )
    w = [x for x in v if x["without the cited"] and x["k"] in x["decisive"][0]]
    print(
        f"     in those, relived without the cited one, not said again in "
        f"{sum(not x['without the cited']['same_act'] for x in w)} of {len(w)}"
    )
    combined = [x for x in valid if "age" in x]
    if combined:
        print(
            f"  half of the cited episodes are older than {np.median([x['age'] for x in combined]):.1f} days"
        )
        for a, b in ((0, 1), (1, 3), (3, 7), (7, 99)):
            v = [x for x in combined if a <= x["age"] < b]
            f = lambda n: f"{sum(not x[n]['same_act'] for x in v if x[n])}/{sum(1 for x in v if x[n])}"
            print(
                f"    cited episode {a} to {b} days old: {len(v):4d} | without the cited "
                f"{f('without the cited')} without another {f('without another')}"
            )
    d = [x["answer"] for x in valid if x["answer"]["value"]]
    print(
        "  when asked why:",
        len(d),
        "| understood",
        sum(x["understood"] for x in d),
        "| said the motive",
        sum(x["motive"] for x in d),
        "| said the episode",
        sum(x["the time"] for x in d),
    )
    for q in sorted({x["motive"] for x in valid}):
        v = [x for x in valid if x["motive"] == q]
        f = lambda n: f"{sum(not x[n]['same_act'] for x in v if x[n])}/{sum(1 for x in v if x[n])}"
        print(
            f"    {q:10s} {len(v):4d} | without the cited {f('without the cited')} without another "
            f"{f('without another')} without the motive {f('without the motive')} without the second "
            f"{f('without the runner-up')}"
        )


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary([json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")])
    else:
        print(
            json.dumps(
                measure(
                    int(sys.argv[1]),
                    int(sys.argv[2]) if len(sys.argv) > 2 else 28,
                    int(sys.argv[3]) if len(sys.argv) > 3 else 60,
                ),
                ensure_ascii=False,
                default=float,
            )
        )
