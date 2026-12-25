"""Sensitivity test of the measures: errors planted in a life, one at a time.

One life is simulated and measured once. The same life is then measured again with a single error inserted in
the data that the measures read. The part of the narrator that depends on those data must be lost, and the
other parts must be preserved. In the opposite control, the simulator's ground truth takes the place of the
agent's own answer, and the measure must accept it as correct.

A second mode tests the evaluation itself: the criteria N1 to N7 of run_all.py are applied to sets of twelve
seeds assembled from development runs, for which the correct verdict is known. No set tests N2.

Usage:
  planted_errors.py seed raw_record_of_another_life [days]
    Print one JSON line: the parts found with no error and, for each error, the parts that should be lost
    ("should fall"), the parts that were lost ("fell") and the measures that changed ("numbers"). Default: 42
    days.
  planted_errors.py judge folder
    Evaluate the assembled sets. The exit status is the number of wrong verdicts.
"""

import collections, contextlib, copy, glob, gzip, io, json, os, shutil, sys, tempfile
import numpy as np

sys.path[:0] = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))
]
import world as M, narrator as N
import exp_inner_reasons as m14, exp_order as A, exp_deletion as m6, exp_life_story as m8

D = M.DAY
PARTS_IN_ORDER = list(A.PARTS)
CAUSE, BEFORE, NOTICES, DRIFTS, I_, OWN, REASON, WANTS, PLACES, COULD_HAVE, COMES, SPEAKS, LIFE, CHOOSES = PARTS_IN_ORDER


@contextlib.contextmanager
def in_its_place(o, **k):
    """Replace attributes of an object inside the context and restore them on exit.

    If the object is an agent and an attribute came from its class, the instance attribute is deleted on exit.
    """
    before = {n: (n in getattr(o, "__dict__", {}), getattr(o, n, None)) for n in k}
    [setattr(o, n, v) for n, v in k.items()]
    try:
        yield
    finally:
        [
            setattr(o, n, v) if was or not isinstance(o, N.Narrator) else o.__dict__.pop(n, None)
            for n, (was, v) in before.items()
        ]


def live_once(s, days):
    """Simulate and measure one life, and keep everything that the measure read.

    The returned dictionary holds the environment and the agent ("me"), the life stories ("c"), the replayed
    minutes ("rs") with the arguments that produced them ("args"), and the result of exp_order.measure ("r").
    """
    G = {}
    simulate_life, scene, lived_again = A.simulate_life, m8.measure, A.reasons_by_deletion

    def v(*a, **k):
        r = simulate_life(*a, **k)
        G.setdefault("me", r)
        return r

    def c(*a, **k):
        r = scene(*a, **k)
        G["c"] = copy.deepcopy(r)
        return r

    def z(*a, **k):
        G["args"] = a, k
        r = lived_again(*a, **k)
        G["rs"] = copy.deepcopy(r)
        return r
    with in_its_place(A, simulate_life=v, reasons_by_deletion=z), in_its_place(m8, measure=c):
        G["r"] = A.measure(s, "whole", days, 16)
    G["s"], G["days"], G["life"], G["lived_again"] = s, days, simulate_life, lived_again
    return G


def measure_again(G, c=None, rs=None):
    """Measure the stored life again without simulating it.

    `c` and `rs`, if given, replace the stored life stories and the stored replays.
    """

    def scene(s, days, without=()):
        N.simulate_life(s, days)
        return copy.deepcopy(G["c"]) if c is None else c
    with in_its_place(
        A,
        simulate_life=lambda *a, **k: G["me"],
        reasons_by_deletion=lambda *a, **k: copy.deepcopy(G["rs"]) if rs is None else rs,
    ), in_its_place(m8, measure=scene):
        return A.measure(G["s"], "whole", G["days"], 16)


def live_again(G):
    """Run the replays of exp_order.reasons_by_deletion again, with the stored arguments."""
    a, k = G["args"]
    return G["lived_again"](*a, **k)


def planted(G, other_ages):
    """Yield (name, parts that must be lost, function that measures the life with it) for each error.

    In the cases whose name ends in "right", the simulator's ground truth takes the place of the agent's
    answer, and no part may be lost. `other_ages` holds the life stories of another life.

    An additional part is sometimes lost without a fault in the measure: the reader baseline may repeat its
    scenes as often as the agent does, and the other life may have turning points on the same days.
    """
    m, e = G["me"]
    z = np.random.default_rng(7)
    H = m.record
    shuffle = lambda xs: [xs[int(i)] for i in z.permutation(len(xs))]
    name = {e.unit_name(u): u for u in range(len(e.graph.names))}
    came_from = collections.defaultdict(list)
    [came_from[h[:3]].append(h[3]) for h in H]
    reactions = [
        (i, e.event_at(i))
        for i in range(len(e.graph.occurrences))
        if e.unit_name(e.graph.occurrences[i][1])[0] == M.PARTNER
        and e.unit_name(e.graph.occurrences[i][1])[1] in A.REACTIONS[:6]
    ]

    def with_acts(change):
        """Measure the life with other reactions attributed to the utterances.

        `change` maps each act to the index of the occurrence that the agent now holds as its reaction, or to
        None.
        """
        before = [(a.get("reaction"), a.get("reaction_at")) for a in e.acts]
        try:
            for a in e.acts:
                i = change(a)
                a["reaction"], a["reaction_at"] = (e.event_at(i)[2], i) if i is not None else (None, None)
            for a in e.acts:
                a["reaction_at"] is None and a.pop("reaction_at")
            return measure_again(G)
        finally:
            for a, (r, i) in zip(e.acts, before):
                a["reaction"] = r
                a.pop("reaction_at", None)
                a.update({} if i is None else {"reaction_at": i})

    def with_ideas(which, change):
        before = [(x, x.t, x.facts) for x in e.episodes if x.kind in which]
        try:
            [change(x) for x, *_ in before]
            return measure_again(G)
        finally:
            for x, t, fs in before:
                x.t, x.facts = t, fs

    def exchanged():
        ks = list(e.stated_causes)
        return dict(zip(ks, shuffle([e.stated_causes[k] for k in ks])))

    def from_record():
        out = {}
        for i in e.stated_causes:
            vs = came_from.get(e.event_at(i))
            c = None if not vs or None in vs else H[vs[0]][:3]
            out[i] = ([(1.0, name[c[1:]], c[0] + (c[1] == M.ME))], 0.0) if c and c[1:] in name else ([], 1.0)
        return out
    V = e.turning_points()
    turning_points = lambda f: lambda: [(p, a, dict(b, **f(b))) for p, a, b in V]
    diary = e.diary

    def within_days():
        ks = collections.defaultdict(list)
        [ks[int(f[0] // D)].append(k) for k, f in enumerate(diary)]
        out = list(diary)
        [
            out.__setitem__(k, (diary[k][0],) + diary[j][1:])
            for xs in ks.values()
            for k, j in zip(xs, shuffle(xs))
        ]
        return out
    say_as_it_does = e.say
    in_words = lambda f: lambda *a, **k: (
        lambda ws: None if ws is None else f(list(ws))
    )(say_as_it_does(*a, **k))
    touched = lambda f: (lambda x: (lambda r: (f(r), r)[1])(copy.deepcopy(G["rs"])))(0)
    c = lambda f: (lambda x: (f(x), x)[1])(copy.deepcopy(G["c"]))
    ends = [h[1:3] for h in H if h[3] is not None]

    def any_end(x):
        k = -1 if x.kind == "rework" else len(e.episodes[x.extra["from"]].facts) - 1
        fs = [tuple(f) for f in x.facts]
        (k == -1 or 0 < k < len(fs)) and fs.__setitem__(k, (fs[k][0],) + ends[int(z.integers(len(ends)))])
        x.facts = fs

    def another_day(x):
        d = int(z.integers(1, 12)) * (1 if z.random() < 0.5 else -1) * D
        d = d if 14 * D <= x.t + d < (G["days"] - 2) * D else -d
        x.t, x.facts = x.t + d, [(f[0] + d,) + tuple(f[1:]) for f in x.facts]

    def from_reader(x):
        for i in x["ages"]:
            l = i["reader"][0]
            i["life"], i["dated"] = l["life"], l["dated"]

    def from_another(x):
        for i, j in zip(x["ages"], other_ages):
            i.update({k: j[k] for k in ("life", "dated", "order")})

    def commonplace(x):
        n = collections.Counter(h[1:3] for h in H if h[1] in M.WORKSHOP.AGENTS)
        common = [k for k, _ in n.most_common(5)]
        when_last = lambda k, a: next(h[0] for h in reversed(H) if h[1:3] == k and h[0] < a)
        for i in x["ages"]:
            ds = sorted((when_last(k, (4 + 3 * j) * D), ("event",) + k) for j, k in enumerate(common))
            i["dated"] = ds
            i["order"] = [(t, q) for (t, _), q in zip(ds, e._date_pieces([("when", t, p) for t, p in ds])[0])]
            i["life"] = (
                [
                    x
                    for x in i["life"]
                    if x[0][0] != "when"
                    or not isinstance(x[0][1], str)
                    or x[0][1] not in ("one day", "days later", "long after", "same day", "not long ago")
                ]
                + [(p, " ".join(e.say(p) or [])) for _, p in i["order"]]
            )
    first_after = lambda a: next((i for i, f in reactions if f[0] > a["t"]), None)
    right_event = {n: i for i, f in reactions for n in came_from.get(f, ()) if n is not None}

    def with_change(o, **k):
        with in_its_place(o, **k):
            return measure_again(G)

    def with_secret():
        with in_its_place(m14, SECRET_CHANGES=tuple(x[:3] + (0.0,) for x in m14.SECRET_CHANGES)):
            rs = live_again(G)
        return measure_again(G, rs=(copy.deepcopy(G["rs"][0]), copy.deepcopy(G["rs"][1]), rs[2]))

    def with_want():
        with in_its_place(m6, without_pull=lambda e, motive_proposition: None):
            rs = live_again(G)
        return measure_again(G, rs=(copy.deepcopy(G["rs"][0]), rs[1], copy.deepcopy(G["rs"][2])))
    yield "causes exchanged among themselves", {CAUSE}, lambda: with_change(e, stated_causes=exchanged())
    yield "the causes of the record: right", set(), lambda: with_change(e, stated_causes=from_record())
    yield (
        "turning points nine days later",
        {BEFORE},
        lambda: with_change(
            e,
            turning_points=turning_points(lambda b: {"since": min(b["since"] + 9 * D, (G["days"] - 1) * D)}),
        ),
    )
    yield (
        "three more turning points that never were",
        {BEFORE},
        lambda: with_change(
            e,
            turning_points=lambda: V
            + [
                (0.1, V[0][1], dict(V[0][2], since=int(d * D), cause=("partner", "got angry")))
                for d in (10, 17, 33)
            ],
        ),
    )
    yield "the secret change changes nothing", {NOTICES}, lambda: with_secret()
    yield (
        "notices always, touched or not",
        {NOTICES},
        lambda: measure_again(
            G, rs=touched(lambda r: [x.__setitem__(j, [True, False]) for x in r[2] for j in (1, 2)])
        ),
    )
    yield "the thoughts of each day out of order", {DRIFTS}, lambda: with_change(e, diary=within_days())
    yield (
        "thinks without words",
        {DRIFTS},
        lambda: with_change(e, diary=[f[:6] + (None,) + f[7:] for f in diary]),
    )
    yield (
        "says you instead of I",
        {I_, SPEAKS},
        lambda: with_change(e, say=in_words(lambda ws: ["você" if w == "eu" else w for w in ws])),
    )
    yield "takes the next reaction for its own", {OWN}, lambda: with_acts(first_after)
    yield "takes no reaction for its own", {OWN}, lambda: with_acts(lambda a: None)
    yield (
        "the reactions of the record: right",
        set(),
        lambda: with_acts(lambda a: right_event.get(m.listener.utterance_number.get(a["id"]))),
    )
    ids = [a["id"] for a in e.acts if a["t"] < G["days"] * D]
    yield (
        "cites any other time",
        {REASON},
        lambda: measure_again(
            G, rs=touched(lambda r: [x.__setitem__("cites", ids[int(z.integers(len(ids)))]) for x in r[0]])
        ),
    )
    yield "taking the want away takes nothing away", {WANTS}, lambda: with_want()
    yield (
        "taking the want away changes everything, want or no want",
        {WANTS},
        lambda: measure_again(
            G, rs=touched(lambda r: [x.__setitem__("without the want", [False, False]) for x in r[1]])
        ),
    )
    yield (
        "never makes anything up",
        {PLACES},
        lambda: with_change(
            e, diary=[f[:2] + ("thread" if f[2] in ("invent", "dream") else f[2],) + f[3:] for f in diary]
        ),
    )
    yield "imagines any end", {COULD_HAVE}, lambda: with_ideas(("what_if", "rework"), any_end)
    yield (
        "fears and bets at the same hour of another day",
        {COMES},
        lambda: with_ideas(("fear", "bet"), another_day),
    )
    yield "speaks with its words out of order", {SPEAKS}, lambda: with_change(e, say=in_words(shuffle))
    yield "tells the life of another", {LIFE}, lambda: measure_again(G, c(from_another))
    yield (
        "tells its life backwards",
        {LIFE},
        lambda: measure_again(G, c(lambda x: [i.__setitem__("order", i["order"][::-1]) for i in x["ages"]])),
    )
    yield "tells scenes at random", {CHOOSES}, lambda: measure_again(G, c(from_reader))
    yield "tells what happens every day", {CHOOSES}, lambda: measure_again(G, c(commonplace))


def prove(s, days, other_ages):
    """Measure one life with each planted error in turn, and report the parts that were lost."""
    G = live_once(s, days)
    base = A.parts([G["r"]])[0]
    out = {
        "s": s,
        "with no error": base,
        "the same measure, without living": A.parts([measure_again(G)])[0],
        "errors": [],
    }
    for name, falls, f in planted(G, json.load(gzip.open(other_ages, "rt", encoding="utf-8"))["ages"]):
        r = f()
        T, t = A.numbers([r]), A.numbers([G["r"]])
        x = A.parts([r])[0]
        changed = {
            k: [None if not a[0][1] else round(a[0][0] / a[0][1], 3) for a in (t[k], T[k])]
            for k in T
            if T[k] != t[k]
        }
        out["errors"].append(
            {
                "error": name,
                "should fall": [k for k in PARTS_IN_ORDER if k in falls],
                "fell": [k for k in PARTS_IN_ORDER if base[k] and not x[k]],
                "numbers": changed,
            }
        )
        print(
            name,
            "| should fall:",
            [PARTS_IN_ORDER.index(k) + 1 for k in PARTS_IN_ORDER if k in falls],
            "| fell:",
            [PARTS_IN_ORDER.index(k) + 1 for k in PARTS_IN_ORDER if base[k] and not x[k]],
            file=sys.stderr,
            flush=True,
        )
    return out


def build_set(sender, target, comes_from):
    """Assemble an evaluation set from development runs, with twelve seeds per condition.

    The available runs are reused in rotation. `comes_from(b, k)` returns the condition whose run stands for
    condition `b` at seed index `k`.
    """
    import run_all as P
    for b in P.OF_THE_THESIS_NOW + P.NOT_NAMED + (P.OUT_OF_THE_VOID,):
        d = os.path.join(target, b if b == P.OUT_OF_THE_VOID else os.path.join("thesis", b))
        os.makedirs(d, exist_ok=True)
        for k in range(12):
            fs = sorted(
                glob.glob(
                    os.path.join(
                        sender,
                        *(["thesis", x] if (x := comes_from(b, k)) != P.OUT_OF_THE_VOID else [x]),
                        "*.json",
                    )
                )
            )
            r = json.loads(open(fs[k % len(fs)], encoding="utf-8").readline())
            r["s"] = 2001 + 2 * k
            open(
                os.path.join(d, f"{r['s']}.json"), "w", encoding="utf-8"
            ).write(json.dumps(r, ensure_ascii=False) + "\n")
    d = os.path.join(target, "twin")
    os.makedirs(d, exist_ok=True)
    [
        open(
            os.path.join(d, f"{2001 + 2 * k}.json"), "w", encoding="utf-8"
        ).write(json.dumps({"s": 2001 + 2 * k}) + "\n")
        for k in range(12)
    ]


def prove_the_judge(sender):
    """Evaluate sets with a known verdict and return the number of wrong verdicts.

    The sets include one that meets the criteria, sets exactly at a threshold, sets that miss it by one life,
    and an incomplete set, which must not be evaluated.
    """
    import run_all as P
    I, C, AC, AR = P.WHOLE, P.OPEN_LOOP, P.HOUSE, P.ANSWERS
    P.TRUE_INTERVAL["on"] = True
    bad = 0
    cases = [
        ("the set as it should come out", lambda b, k: b, {"N1": True, "N4": True, "N7": True}),
        ("three of the twelve whole lives broken", lambda b, k: AC if b == I and k < 3 else b, {"N1": True}),
        ("four of the twelve whole lives broken", lambda b, k: AC if b == I and k < 4 else b, {"N1": False}),
        ("one whole life among the witnesses", lambda b, k: I if b == C and k < 1 else b, {"N1": True}),
        ("two whole lives among the witnesses", lambda b, k: I if b == C and k < 2 else b, {"N1": False}),
        (
            "two whole lives that do not know what is their own",
            lambda b, k: AR if b == I and k < 2 else b,
            {"N4": True},
        ),
        (
            "three whole lives that do not know what is their own",
            lambda b, k: AR if b == I and k < 3 else b,
            {"N4": False},
        ),
        (
            "the two orders with their names exchanged",
            lambda b, k: {AC: AR, AR: AC}.get(b, b),
            {"N7": False, "N3": None},
        ),
        (
            "with the answers at another hour it learns all the same",
            lambda b, k: I if b == AR else b,
            {"N3": False, "N1": False},
        ),
        (
            "whoever leaves the void comes out broken in four",
            lambda b, k: AC if b == P.OUT_OF_THE_VOID and k < 4 else b,
            {"N6": False},
        ),
        (
            "without routines, broken in four",
            lambda b, k: AC if b == "no_routines" and k < 4 else b,
            {"N5": False},
        ),
    ]
    for name, comes_from, expected in cases:
        with tempfile.TemporaryDirectory() as t:
            build_set(sender, t, comes_from)
            for n, f in P.CRITERIA_OF_FOURTEEN:
                k = n.split(".")[0]
                if expected.get(k) is None:
                    continue
                ok = bool(f(t)[0])
                as_it_should = ok == expected[k]
                bad += not as_it_should
                print(
                    f"{'ok ' if as_it_should else 'BAD '} {name}: {k} {'met' if ok else 'not met'}",
                    flush=True,
                )
    with tempfile.TemporaryDirectory() as t:
        build_set(sender, t, lambda b, k: b)
        os.remove(os.path.join(t, "thesis", C, "2005.json"))
        missing = P.missing_runs(t)
        with contextlib.redirect_stdout(io.StringIO()) as x:
            P.judge(t)
        as_it_should = len(missing) == 1 and "INCOMPLETE SET" in x.getvalue() and "N1." not in x.getvalue()
        bad += not as_it_should
        print(
            f"{'ok ' if as_it_should else 'BAD '} a set with one life missing: "
            f"{'is not judged' if as_it_should else x.getvalue()[:300]}"
        )
    return bad


if __name__ == "__main__":
    if sys.argv[1] == "judge":
        sys.exit(prove_the_judge(sys.argv[2]))
    print(
        json.dumps(
            prove(int(sys.argv[1]), int(sys.argv[3]) if len(sys.argv) > 3 else 42, sys.argv[2]),
            ensure_ascii=False,
            default=float,
        )
    )
