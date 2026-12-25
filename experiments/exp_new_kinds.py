"""Evaluate the discovery of sentence kinds that are not on the agent's initial list.

The teacher uses expressions that the agent does not know. Each is used only when its condition holds, except
the ornaments, which are inserted at random. The agent is told neither that they are kinds nor what their
conditions are. The test kinds were written by a language model in a separate session, which was not told how
the agent learns (outside_kinds.py): sixteen about one event and eight about two. The set "draw" gives each
run four of the former, two of the latter and three ornaments, one of them about two events. Over 24
consecutive runs, with odd seeds from 801 on, each kind is used in six.

The measures cover the last seven days of the run and use the kinds found before them:

  found something    how many of the agent's kinds contain the words of the planted kind; for ornaments it
                     should be zero
  when it holds      of the events at which the planted kind holds, for how many the agent's condition holds;
                     for a kind about two events, the other event must also be the right one
  when it does not   of the other events, for how many the agent's condition does not hold
  used               of the times the agent itself thought or said such a sentence, in how many the kind held;
                     "never heard" counts only contents that it never heard in this form. The same count for
                     an agent without this component (without="new_kinds"), which learns the same words as one
                     more way of saying things and uses them at any time, is the chance level for comparison
  shortcut           F1 of the best rule that looks at a single name, such as "the event is: finished" or "the
                     service is: code"; for two events, always paired with the previous event
  tree               F1 of the baseline: a decision tree of at most three successive questions, tuned by
                     cross-validation, over the same columns as the agent, and given what the agent is not
                     given: the event that each sentence was about. "tree told the truth" is the same tree
                     with the correct label for every event of the first weeks, which is the ceiling of those
                     columns
  now and then       for the causal links found to hold only under a condition, how much better they predict
                     over the next seven days with the condition than without it (log loss)

The reverse test hides from the agent a kind that it would have from the start ("porque", because, with the
related kinds that say almost the same) while the teacher goes on speaking as usual, and checks whether the
agent builds it again. It uses "hidden" as the kinds file, with without="kind:cause,kind:then,kind:usually".

Usage:
  exp_new_kinds.py seed days kinds_file|outside|hidden set [without,without...]
  exp_new_kinds.py summary files...

`set` selects the kinds of a kinds file; it is ignored with "outside" and "hidden".
"""

import bisect, collections, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import math
import narrator as N, new_kinds as TP
from world import DAY, ME
from teacher import Voice

LAST_DAYS = 7


def load_kinds(path_given):
    s = importlib.util.spec_from_file_location("planted", path_given)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


class HiddenKind:
    """Represent a kind of the standard list that is hidden from the agent.

    The teacher uses it as usual; here it is only measured.
    """
    about_two, by_chance, on_the_list = True, False, True

    def __init__(self, name, holds, means):
        self.unit_name, self.holds, self.phrase = name, holds, means


def hidden_kinds():
    D = lambda v, a: v.subject_pronoun(a[0]) + " " + v.v(*a)
    came = lambda H, k: H[k][3]
    return [
        HiddenKind("porque", came, lambda v, a, b: f"{D(v, a)} porque {D(v, b)}"),
        HiddenKind("por isso", came, lambda v, a, b: f"{D(v, b)} , por isso {D(v, a)}"),
        HiddenKind("e aí", came, lambda v, a, b: f"{D(v, b)} e aí {D(v, a)}"),
        HiddenKind("e depois", came, lambda v, a, b: f"{D(v, b)} e depois {D(v, a)}"),
    ]


class Ornament:
    """Represent a control expression, used at random with probability `p` whatever the event.

    The two-event version joins the event with one sampled uniformly from the 24 before it.
    """
    by_chance = True

    def __init__(self, name, p, means, seed, about_two=False):
        self.unit_name, self.p, self.phrase, self.about_two, self.z = (
            name, p, means, about_two, np.random.default_rng(seed)
        )

    def holds(self, H, k):
        if self.z.random() >= self.p:
            return None if self.about_two else False
        return True if not self.about_two else int(self.z.integers(k - 24, k)) if k >= 24 else None


def ornaments(s):
    D = lambda v, a: v.subject_pronoun(a[0]) + " " + v.v(*a)
    return [
        Ornament("né", 0.08, lambda v, a, b=None: f"{D(v, a)} né", s),
        Ornament("puxa", 0.25, lambda v, a, b=None: f"puxa , {D(v, a)}", s + 1),
        Ornament("aliás", 0.15, lambda v, a, b: f"{D(v, a)} , aliás {D(v, b)}", s + 2, True),
    ]


# Seeds from this one on use a second list of 24 kinds (outside_kinds_2.py), written separately. The agent was
# revised after the results on the first list, which is therefore no longer held out.
SECOND_LIST_FROM = 897


def draw_kinds(seed):
    F = load_kinds(
        os.path.join(HERE, "outside_kinds_2.py" if seed >= SECOND_LIST_FROM else "outside_kinds.py")
    )
    block, position = divmod(seed // 2, 4)
    z = np.random.default_rng(block)
    u, d = z.permutation(16), z.permutation(8)
    return (
        [F.ONE_EVENT[k] for k in u[4 * position:4 * position + 4]]
        + [F.TWO_EVENTS[k] for k in d[2 * position:2 * position + 2]]
        + ornaments(seed)
    )


def grow_tree(X, y, depth, smallest):
    """Grow a binary decision tree, choosing at each node the column with the largest information gain.

    Return a leaf, which is a smoothed positive rate, or a tuple (column, subtree if true, subtree if false).
    """
    n, s = len(y), int(y.sum())
    h = lambda a, m: -(
        np.where(a > 0, a * np.log(np.maximum(a, 1) / np.maximum(m, 1)), 0)
        + np.where(m > a, (m - a) * np.log(np.maximum(m - a, 1) / np.maximum(m, 1)), 0)
    )
    if not depth or s in (0, n) or n < 2 * smallest:
        return (s + 0.5) / (n + 1)
    c = X.sum(0)
    a = X[y].sum(0)
    g = h(np.array(s), np.array(n)) - h(a, c) - h(s - a, n - c)
    g[(c < smallest) | (n - c < smallest)] = 0
    k = int(g.argmax())
    return (
        (
            k,
            grow_tree(X[X[:, k]], y[X[:, k]], depth - 1, smallest),
            grow_tree(X[~X[:, k]], y[~X[:, k]], depth - 1, smallest),
        )
        if g[k] > 1e-9
        else (s + 0.5) / (n + 1)
    )


def leaf_values(a, X):
    if not isinstance(a, tuple):
        return np.full(len(X), a)
    k, yes, no = a
    return np.where(X[:, k], leaf_values(yes, X), leaf_values(no, X))


def fit_tree(X, y, n_folds=5):
    """Fit a decision tree with hyperparameters selected by cross-validated F1.

    The depth, the minimum group size and the decision threshold are those with the best F1 on the held-out
    folds, which are contiguous stretches of time. Return the tree and the threshold.
    """
    X, y = np.asarray(X, bool), np.asarray(y, bool)
    fold = np.arange(len(y)) * n_folds // len(y)
    best = (-1.0,)
    for depth in (1, 2, 3):
        for smallest in (5, 20, 80):
            p = np.concatenate(
                [
                    leaf_values(grow_tree(X[fold != k], y[fold != k], depth, smallest), X[fold == k])
                    for k in range(n_folds)
                ]
            )
            for c in np.unique(p)[-40:]:
                best = max(best, (f1((y & (p >= c)).sum(), (p >= c).sum(), y.sum()), -depth, smallest, c))
    _, depth, smallest, cut = best
    return grow_tree(X, y, -depth, smallest), cut


def f1(n_right, n_said, n_times):
    return 2 * n_right / (n_said + n_times) if n_said + n_times else 0.0


def own_words(n):
    """Return the words that identify a way of speaking.

    This is its name, if the name is one of its words; otherwise, all its words except those of the example
    events.
    """
    v = Voice("teacher", ME)
    a, b = ("code", "broke"), ("database", "finished")
    ws = set(n.phrase(v, a, b if n.about_two else None).split()) - set(
        "o código quebrou banco terminou do no de ,".split()
    )
    return {n.unit_name} if n.unit_name in ws else ws


def measure(seed, days, planted, without=()):
    photo, said_log = {}, []

    class Logged(N.Narrator):
        def _register_use(self, p, ws, c=None):  # log what is said and the occurrences it refers to
            if c is None:
                said_log.append((self.t, p, tuple(ws), dict(self.occurrence_meant), True))
            return super()._register_use(p, ws, c)

        # Log what is thought about an event just perceived; identical with and without the component.
        def speak_inside(self, c):
            n = len(self.inside)
            super().speak_inside(c)
            if c.kind == "saw" and len(self.inside) > n:
                f = self.event_at(c.target)
                said_log.append(
                    (self.t, self.inside[-1][2], tuple(self.inside[-1][3]), {tuple(f[1:]): f[0]}, False)
                )

    def seen_before(t, m, e):
        if t == (days - LAST_DAYS) * DAY:
            photo["new_kinds"], photo["conditional_links"] = dict(e.kinds), dict(e.conditional_links)
    m, e = N.simulate_life(
        seed,
        days,
        without=without,
        school={"new_ones": planted},
        intervene=seen_before,
        agent_class=Logged(seed, without),
    )
    H = m.teacher.H
    place = {}
    for k, h in enumerate(H):
        place.setdefault(h[:3], k)
    event_at = lambda i: (e.graph.occurrences[i][0],) + e.unit_name(e.graph.occurrences[i][1])
    ids = [
        (i, place[event_at(i)])
        for i in e.public_events
        if e.graph.occurrences[i][0] >= (days - LAST_DAYS) * DAY
        and event_at(i)[1] != ME
        and event_at(i) in place
    ]
    of_partner = collections.Counter(o.f.new_kind for o in e.heard_sentences if o.f.new_kind)
    who_uses_it = {}
    for x in set(photo["new_kinds"]):
        ws = {z for z in x[1] if isinstance(z, str)}
        who_uses_it[x] = (
            max(planted, key=lambda n: len(own_words(n) & ws) / len(own_words(n)))
            if any(own_words(n) & ws for n in planted)
            else None
        )
    heard_sentences = collections.defaultdict(set)
    when = collections.defaultdict(list)
    [when[h[1:3]].append((h[0], k)) for k, h in enumerate(H)]

    def which_occurrences(a, t, without_these):
        return (
            place.get((without_these[a[1:]],) + a[1:])
            if a[1:] in without_these
            else next((k for s, k in reversed(when[a[1:]]) if s <= t), None)
        )
    for o in e.heard_sentences:
        if o.f.new_kind:
            heard_sentences[o.f.new_kind].add(o.f.means)
    # Training data of the tree: every sentence heard before the last seven days and the event it was about.
    index_of = {place[f]: i for i in e.public_events if (f := event_at(i)) in place and i in e.situations}
    until = (days - LAST_DAYS) * DAY
    comments = []
    for o in e.heard_sentences:
        p = o.f.means
        a = p if p[0] == "event" else p[1] if p[0] == "two" else None
        if (
            a
            and a[0] == "event"
            and a[1] != ME
            and o.t < until
            and (k := which_occurrences(a, o.t, {})) in index_of
        ):
            comments.append((k, o.f.new_kind))

    def to_rows(n, which):
        """Convert (event, label) pairs into rows of columns and their labels.

        For two events there is one row for each of the eight events before, plus one for the other event that
        was mentioned if it is not among them.
        """
        if not n.about_two:
            return e._event_columns([index_of[k] for k, _ in which]), [v for _, v in which]
        X, y = [], []
        for k, v in which:
            i = index_of[k]
            z = bisect.bisect_left(e.public_events, i)
            js = e.public_events[max(0, z - 8):z][::-1]
            j = index_of.get(n.holds(H, k)) if v else None
            js = js + [j] if j is not None and j not in js else js
            if js:
                X.append(e._with_each(i, js))
                y += [w == j for w in js]
        return np.concatenate(X), y

    def tree_f1(n, which, holds):
        X, y = to_rows(n, which)
        if sum(y) < 3:
            return 0.0
        a, cut = fit_tree(X, y)
        means = {}
        for i in holds:
            if not n.about_two:
                means[i] = leaf_values(a, e._event_columns([i]))[0] >= cut or None
                continue
            z = bisect.bisect_left(e.public_events, i)
            js = e.public_events[max(0, z - 60):z][::-1]
            means[i] = (
                next((j for j, p in zip(js, leaf_values(a, e._with_each(i, js))) if p >= cut), None)
                if js
                else None
            )
        return round(
            f1(
                sum(
                    holds[i] is not None
                    and means[i] is not None
                    and (not n.about_two or event_at(means[i]) == H[holds[i]][:3])
                    for i in holds
                ),
                sum(d is not None for d in means.values()),
                sum(v is not None for v in holds.values()),
            ),
            3,
        )
    out = {
        "seed": seed,
        "days": days,
        "without": sorted(without),
        "said": dict(of_partner),
        "new_kinds": [],
        "others": [],
        "n_proposed": int(e.n_proposed),
        "n_sentences_heard": len(e.heard_sentences),
    }
    for n in planted:
        holds = {i: n.holds(H, k) for i, k in ids} if not n.by_chance else {}
        holds = {i: None if v in (None, False) else v for i, v in holds.items()}
        my_marks = [(x, r) for x, r in photo["new_kinds"].items() if who_uses_it[x] is n]
        r = {
            "name": n.unit_name,
            "chance": n.by_chance,
            "two": n.about_two,
            "was_told": of_partner[n.unit_name] or sum(own_words(n) <= set(o.ws) for o in e.heard_sentences),
            "found something": len(my_marks),
            "conditions": [
                [TP.NewKinds.in_words(r, x[0][0] == "two"), r["n"], round(float(r["evidence"]), 1)]
                for x, r in my_marks
            ],
            "night": min((e.found_on_night[x] for x, _ in my_marks), default=None),
        }
        if my_marks and not n.by_chance:
            means = {}
            for i, _ in ids:
                for x, c in my_marks:
                    d = (
                        e._other_event(c, i)
                        if x[0][0] == "two"
                        else TP.holds(c["R"], e._event_columns([i])[0]) or None
                    )
                    if d is not None:
                        means[i] = d
                        break
            is_right = lambda i: means.get(i) is not None and (
                not n.about_two or event_at(means[i]) == H[holds[i]][:3]
            )
            yes = [i for i in holds if holds[i] is not None]
            no = [i for i in holds if holds[i] is None]
            r["when it holds"] = [sum(map(is_right, yes)), len(yes)]
            r["when it does not"] = [sum(means.get(i) is None for i in no), len(no)]
            r["f1"] = round(
                f1(r["when it holds"][0], sum(d is not None for d in means.values()), len(yes)), 3
            )
        if not n.by_chance and "new_kinds" not in without and not getattr(n, "on_the_list", False):
            r["tree"] = tree_f1(n, [(k, x == n.unit_name) for k, x in comments], holds)
            r["tree told the truth"] = tree_f1(
                n,
                [
                    (k, n.holds(H, k) not in (None, False))
                    for k in index_of
                    if H[k][0] < until and H[k][1] != ME
                ],
                holds,
            )
        uses = []  # (the kind held, said aloud, content already heard in this form, words)
        for t, p, ws, without_these, aloud in said_log if not n.by_chance else ():
            if t < (days - LAST_DAYS) * DAY or p[0] not in ("event", "two") or not own_words(n) <= set(ws):
                continue
            a = p if p[0] == "event" else p[1]
            k = which_occurrences(a, t, without_these)
            if k is None:
                continue
            v = n.holds(H, k)
            uses.append(
                (
                    v not in (None, False) and (not n.about_two or p[0] == "two" and H[v][1:3] == p[2][1:]),
                    aloud,
                    p in heard_sentences[n.unit_name],
                    ws,
                )
            )
        if uses:
            r["used"] = [sum(u[0] for u in uses), len(uses)]
            r["used aloud"] = [sum(u[0] for u in uses if u[1]), sum(u[1] for u in uses)]
            r["never heard"] = [sum(u[0] for u in uses if not u[2]), sum(not u[2] for u in uses)]
            r["sentences"] = [" ".join(u[3]) for u in uses if u[0]][-3:]
        # Chance level: the kind used at every event; for two events, paired with one of the eight before at
        # random or, separately, with the last one.
        if not n.by_chance:
            everyone = [
                (k, n.holds(H, k))
                for k, h in enumerate(H)
                if k >= 8 and h[0] >= (days - LAST_DAYS) * DAY and h[1] != ME
            ]
            same = lambda j, v: H[j][1:3] == H[v][1:3]
            held_at = [(k, v) for k, v in everyone if v not in (None, False)]
            r["by chance"] = [
                round(sum(sum(same(k - z, v) for z in range(1, 9)) / 8 for k, v in held_at), 2)
                if n.about_two
                else len(held_at),
                len(everyone),
            ]
            shortcut_guesses = [
                [
                    (same(k - 1, v) if n.about_two else True) if v not in (None, False) else False
                    for k, v in everyone
                    if x in H[k][1:3]
                ]
                for x in {y for k, _ in everyone for y in H[k][1:3]}
            ]
            r["shortcut"] = (
                round(max(f1(sum(c), len(c), len(held_at)) for c in shortcut_guesses), 3) if held_at else 0.0
            )
            if n.about_two:
                r["with the last one"] = [sum(same(k - 1, v) for k, v in held_at), len(everyone)]
        out["new_kinds"].append(r)
    out["others"] = [
        [
            " ".join(z if isinstance(z, str) else "{" + z[0] + "}" for z in x[1]),
            TP.NewKinds.in_words(r, x[0][0] == "two"),
            r["n"],
            round(float(r["evidence"]), 1),
        ]
        for x, r in photo["new_kinds"].items()
        if who_uses_it[x] is None
    ]
    out["now and then"] = []
    log_loss = lambda p, y: -math.log(max(1e-3, p if y else 1 - p))
    for (a, b), r in photo["conditional_links"].items():
        xs = [
            (TP.holds(r["R"], e._event_columns([i])[0]), b in e.led_to.get((a, t), ()))
            for t, _ in e.graph.times[a]
            if (days - LAST_DAYS) * DAY <= t < days * DAY - 120 and (i := e.place.get((a, t))) in e.situations
        ]
        out["now and then"].append(
            [
                " ".join(e.unit_name(a)),
                " ".join(e.unit_name(b)),
                TP.NewKinds.in_words(r),
                round(float(r["p"]), 2),
                round(float(r["outside"]), 2),
                round(float(r["evidence"]), 1),
                len(xs),
                round(
                    sum(log_loss(r["overall"], y) - log_loss(r["p"] if s else r["outside"], y) for s, y in xs),
                    2,
                ),
            ]
        )
    return out


def summary(rs):
    p = lambda a, b: f"{100 * a / b:.1f}% of {b}" if b else "none"
    s = lambda ts, k: [sum(t.get(k, [0, 0])[j] for t in ts) for j in (0, 1)]
    ts = [t for r in rs for t in r["new_kinds"]]
    v = [t for t in ts if not t["chance"]]
    f = [t for t in ts if t["chance"]]
    print(
        f"{len(rs)} runs; kinds planted {len(v)}, found {sum(t['found something'] > 0 for t in v)} "
        f"({p(sum(t['found something'] > 0 for t in v), len(v))}); of those heard 20 times or more, "
        f"{p(sum(t['found something'] > 0 for t in v if t['was_told'] >= 20), sum(t['was_told'] >= 20 for t in v))}; "
        f"ornaments {len(f)}, taken for kinds {sum(t['found something'] > 0 for t in f)}; others that nobody "
        f"planted {sum(len(r['others']) for r in rs)}"
    )
    a = [t for t in v if t["found something"]]
    print(
        f"  its time: when it held, says it holds in {p(*s(a, 'when it holds'))}; when it did not hold, says "
        f"it does not in {p(*s(a, 'when it does not'))}"
    )
    b = [t for t in a if "f1" in t]
    print(
        f"  its condition against the best single-column shortcut (F1): "
        f"{np.mean([t['f1'] for t in b] or [0]):.2f} against "
        f"{np.mean([t['shortcut'] for t in b] or [0]):.2f}; better in "
        f"{sum(t['f1'] > t['shortcut'] for t in b)} of {len(b)}"
    )
    print(
        f"  uses it right {p(*s(v, 'used'))}; aloud {p(*s(v, 'used aloud'))}; of things it never heard it "
        f"said of {p(*s(v, 'never heard'))}; by chance, {p(*s(v, 'by chance'))}; the ones about two events, "
        f"always with the last one, {p(*s(v, 'with the last one'))}"
    )
    conditional_links = [x for r in rs for x in r["now and then"] if x[6]]
    print(
        f"  links that hold only at certain times: {len(conditional_links)}; in the next seven days, the "
        f"condition predicted better in {sum(x[7] > 0 for x in conditional_links)} of them; per occasion, "
        f"{sum(x[7] for x in conditional_links) / max(1, sum(x[6] for x in conditional_links)):+.3f} (log "
        f"probability), {sum(x[6] for x in conditional_links)} occasions"
    )
    for name in dict.fromkeys(t["name"] for t in ts):
        xs = [t for t in ts if t["name"] == name]
        print(
            f"  {name}: found in {sum(t['found something'] > 0 for t in xs)} of {len(xs)}, heard "
            f"{[t['was_told'] for t in xs]}, night {[t['night'] for t in xs]}, when it holds "
            f"{p(*s(xs, 'when it holds'))}, when it does not {p(*s(xs, 'when it does not'))}, F1 "
            f"{[t.get('f1') for t in xs]} (shortcut {[t.get('shortcut') for t in xs]}), used "
            f"{p(*s(xs, 'used'))} (by chance {p(*s(xs, 'by chance'))}) | "
            + " ;; ".join(dict.fromkeys(c[0] for t in xs for c in t["conditions"]))
            + " | "
            + " / ".join(dict.fromkeys(x for t in xs for x in t.get("sentences", [])[-1:]))
        )
    for r in rs:
        for o in r["others"]:
            print("  another:", r["seed"], o)
        for o in r["now and then"]:
            print("  conditional:", r["seed"], o)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary([json.load(open(a, encoding="utf-8")) for a in sys.argv[2:]])
    else:
        s, days, file_given, which = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
        print(
            json.dumps(
                measure(
                    s,
                    days,
                    hidden_kinds()
                    if file_given == "hidden"
                    else draw_kinds(s)
                    if file_given == "outside"
                    else load_kinds(file_given).kind_set(which, s),
                    tuple(x for y in sys.argv[5:] for x in y.split(",")),
                ),
                ensure_ascii=False,
            )
        )
