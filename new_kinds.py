"""New kinds: discovery of kinds of statement that are not on the list given to the agent.

The list of kinds of statement (teacher.py) is hand-written. This module finds kinds that are not on it, in
three steps:

- Notice. A phrasing that the agent cannot account for ("the database ALSO broke") may be an ornament, or an
  expression used only under some condition.
- Propose. Candidate conditions are built from columns that the agent can compute for any event: who did it,
  what it was, how long ago and how many times today similar events occurred, who else did the same, what
  caused it, whether it was expected, whether it is good or bad. A condition is a conjunction of up to three
  columns. Thousands of conditions are tried and almost all are rejected.
- Keep. A condition is kept if it predicts the use of the phrasing a thousand times better than chance, after
  correction for the number of candidates tried. The phrasing then becomes a kind of statement, which the
  agent notices, thinks and says when the condition holds.

Some kinds concern one event and others join two ("the database broke before the code did"). For the latter,
the condition also determines which the other event is.

The same search is applied, without words, to causal links that hold only sometimes ("when the code breaks,
the mail sometimes asks for help"). If a condition is found, the link has from then on one probability where
the condition holds and another where it does not.

A phrasing for which no condition is found is understood approximately, and the agent does not use it unless
it knows no other.

The columns and the evidence thresholds are hand-written. Which kinds exist is not given to the agent.
"""

import bisect, collections, math
import numpy as np
from scipy.special import betaln
from world import MIRROR, ME, PARTNER
from teacher import ARTICLE, part_of_day
from event_graph import WIDTHS, BIN_CENTER, LINK_THRESHOLD, ROLE_THRESHOLD

REFERENTS = (
    "anything",
    "the same agent",
    "the same deed",
    "the same thing",
    "another one, the same deed",
    "the same agent, another deed",
    "the partner",
    "I spoke",
    "something good",
    "something bad",
    "the same agent, something good",
    "the same agent, something bad",
)
WITHIN = (2, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720, 1440)
EVER = 1e9
SINGLE_COLUMNS = (
    "in the morning",
    "in the afternoon",
    "at night",
    "in the small hours",
    "the partner is here",
    "it is the partner's",
    "it is good",
    "it is bad",
    "I know where it came from",
    "it came from the same agent",
    "it came from the partner",
    "it came from me",
    "it came from another one",
    "it came early",
    "it came late",
    "it had been a long time",
    "it had been a short time",
    "this agent had been quiet",
    "this agent has been busy",
    "I expected it",
    "I had long expected it",
    "I feared it",
    "I wanted it",
    "I was out of my normal range",
    "I expected something else of it",
    "the last deed of the same agent was this one",
)
HAPPENINGS = (
    "started",
    "finished",
    "broke",
    "asked for help",
    "found something",
    "came back",
    "arrived",
    "left",
    "moved in",
    "moved out",
    "accepted",
    "declined",
    "asked",
    "liked it",
    "laughed",
    "thanked",
    "already knew",
    "complained",
    "doubted",
    "found out",
    "told",
    "warned",
)
AGENT_NAMES = tuple(ARTICLE)[:8]
STATE_COLUMNS = (
    [f"it is past {h}h" for h in range(1, 24)]
    + [f"{q} lives here" for q in AGENT_NAMES]
    + [f"the last thing of the same agent was: {o}" for o in HAPPENINGS]
    + [f"the last thing of all was: {o}" for o in HAPPENINGS]
)
# Columns that identify one agent or one action. A condition made only of them is a habit of that agent or
# action, not a kind (see `_search_kinds`).
IDENTITY_COLUMNS = [f"is {q}" for q in AGENT_NAMES] + [f"is: {o}" for o in HAPPENINGS]
EVENT_COLUMNS = (
    [f"{q}, {n} back, within {h} min" for q in REFERENTS for n in (1, 2, 3) for h in WITHIN]
    + [f"{q}, {n} time(s) today" for q in REFERENTS for n in (1, 2, 3)]
    + [f"{q}, {n} time(s) in life" for q in REFERENTS for n in (1, 2, 3)]
    + [f"{q}, yesterday" for q in REFERENTS]
    + [f"{q}, just before" for q in REFERENTS]
    + list(SINGLE_COLUMNS)
    + STATE_COLUMNS
    + IDENTITY_COLUMNS
)
FIRST_IDENTITY = len(EVENT_COLUMNS) - len(IDENTITY_COLUMNS)
PAIR_COLUMNS = (
    [f"the other was within {h} min" for h in WITHIN]
    + [
        "the other came before",
        "in the same minute",
        "both today",
        "the other was yesterday",
        "the same agent",
        "the same deed",
        "the other is good",
        "the other is bad",
        "both good or both bad",
        "one good and one bad",
        "this one came from the other",
        "the other came from this one",
        "nothing in between",
        "the other is the last of the same deed",
        "the other is the last of the same agent",
        "the other is the last bad thing",
        "the other is the last good thing",
        "the other is the partner's",
        "the other is me speaking",
        "the other's agent has done nothing since",
    ]
    + [f"the other is: {o}" for o in HAPPENINGS]
)
# Search of pairs: grid of mixture weights; then the number of earlier events considered, the number of
# comparison events described otherwise, and the number of conditions kept at each step (beam width).
THETAS = np.linspace(0.05, 0.95, 10)
WINDOW, OTHER_TIMES, BEAM = 40, 200, 6
# Minimum number of uses of a phrasing, and minimum share of these uses that a condition must cover.
MIN_USES, COVERAGE = 6, 0.75


def _log_marginal(k, n):
    """Return the log marginal likelihood of k successes in n trials under a Beta(1/2, 1/2) prior."""
    return betaln(k + 0.5, n - k + 0.5) - betaln(0.5, 0.5)


def search_condition(X, y, covering=True, already=False):
    """Search for the conjunction of columns that best separates the positive cases (`y`) from the rest.

    Greedy search of up to three parts. The evidence for a part is the log Bayes factor of splitting the cases
    by that column, minus the log of the number of columns. It must exceed LINK_THRESHOLD (a factor of 1000)
    for the first part and ROLE_THRESHOLD (a factor of 10) for the others. If a condition had been found
    before (`already`), ROLE_THRESHOLD applies from the first part. With `covering`, each part must hold in at
    least COVERAGE of the positive cases that remain.

    Return None if nothing is found or if there are fewer than MIN_USES positive or negative cases. Otherwise
    return a dictionary: `R`, the parts as (column, required value); `gains`, the evidence for each part;
    `evidence`, their sum; `p`, `outside` and `overall`, the probability of a positive case where the
    condition holds, where it does not, and in all cases; `n`, the number of positive cases.
    """
    X = np.asarray(X, bool)
    y = np.asarray(y, float)
    n, d = X.shape
    inside = np.ones(n, bool)
    R, evidence = [], []
    if y.sum() < MIN_USES or n - y.sum() < MIN_USES:
        return None
    for _ in range(3):
        Z, v = X[inside].astype(float), y[inside]
        m, k = len(v), v.sum()
        n1, k1 = Z.sum(0), v @ Z
        s = _log_marginal(k1, n1) + _log_marginal(k - k1, m - n1) - _log_marginal(k, m)
        wanted = k1 * (m - n1) > (k - k1) * n1
        if covering:
            s = np.where(np.where(wanted, k1, k - k1) >= COVERAGE * k, s, -np.inf)
        s = s - math.log(d)
        c = int(s.argmax())
        if s[c] <= (ROLE_THRESHOLD if R or already else LINK_THRESHOLD):
            break
        R.append((c, bool(wanted[c])))
        evidence.append(float(s[c]))
        inside[inside] = Z[:, c] == wanted[c]
        if y[inside].all():
            break
    if not R:
        return None
    f = ~inside
    return {
        "R": R,
        "gains": evidence,
        "evidence": sum(evidence),
        "p": (y[inside].sum() + 0.5) / (inside.sum() + 1),
        "outside": (y[f].sum() + 0.5) / (f.sum() + 1),
        "overall": (y.sum() + 0.5) / (n + 1),
        "n": int(y.sum()),
    }


def search_pair(X, Z, recency, matches, used, already=False):
    """Search for the condition of a phrasing that joins two events.

    The sentence says who did the other event, and sometimes what it was, but not which occurrence is meant:
    any earlier event compatible with those names is a candidate (`matches`). The condition itself selects the
    occurrence, as the last or the first of the earlier events that meet it. It is therefore scored on two
    predictions: when the phrasing is used, and to which event it refers.

    Beam search of up to three parts over the pair columns, the columns of the single event and the negations
    of both. The evidence is corrected for the number of columns and for the choice between last and first. A
    condition must cover at least COVERAGE of the uses.

    Args:
        X: boolean array (event, earlier event from the newest to the oldest, pair column).
        Z: boolean array (event, single-event column).
        recency: boolean array (event, earlier event), True where there is an earlier event.
        matches: boolean array (event, earlier event), True where the earlier event is compatible with the
            names.
        used: boolean array (event), True where the phrasing was used.
        already: True if a condition had been found before; the threshold is then ROLE_THRESHOLD.

    Return None or a dictionary as in `search_condition`, without `gains` and with `first`, which is True if
    the event referred to is the first one that meets the condition.
    """
    n, W, d2 = X.shape
    K = used.sum()
    cost = math.log(2 * (d2 + Z.shape[1]))
    XX, ZZ = np.concatenate([X, ~X], 2), np.concatenate([Z, ~Z], 1)
    possible = used & matches.any(1)
    by_chance = (matches.sum(1) / np.maximum(1, recency.sum(1)))[possible][:, None]
    if K < MIN_USES or n - K < MIN_USES:
        return None

    def weigh(holds, which_ones):
        """Score each condition on when the phrasing is used and on which event it refers to.

        `which_ones` has one entry for each rule that selects among the events that meet the condition: last,
        first, any. Return the score that guides the search (minus infinity below COVERAGE), the score under
        the rules last and first only, the evidence of each rule, and the numbers of uses and of events
        covered.
        """
        n1, k1 = holds.sum(0), holds[used].sum(0)
        when = _log_marginal(k1, n1) + _log_marginal(K - k1, n - n1) - _log_marginal(K, n)
        which_event = []
        for q in which_ones:
            L = np.array(
                [
                    np.where(holds[possible], np.log(t * q[possible] / by_chance + 1 - t), 0.0).sum(0)
                    for t in THETAS
                ]
            )
            top_k = L.max(0)
            which_event.append(top_k + np.log(np.exp(L - top_k).mean(0)))
        which_event = np.array(which_event)
        return (
            np.where(k1 >= COVERAGE * K, when + which_event.max(0), -np.inf),
            when + which_event[:2].max(0),
            which_event,
            k1,
            n1,
        )

    def pick(M):
        """Apply the selection rules (last, first, any) to the earlier events that meet each condition.

        Return whether some event meets the condition and, for each rule, whether the event selected is
        compatible with the names. The rule `any` gives the compatible fraction and only guides the search.
        """
        v = M.any(1)
        return (
            v,
            [
                np.take_along_axis(matches, M.argmax(1), 1) & v,
                np.take_along_axis(matches, W - 1 - M[:, ::-1].argmax(1), 1) & v,
                (M & matches[:, :, None]).sum(1) / np.maximum(1, M.sum(1)),
            ],
        )
    event_lists, found = [((), recency)], None
    for step in range(1, 4):
        candidates = {}
        for R, M in event_lists:
            v, qs = pick(M[:, :, None] & XX)
            a = weigh(v, qs)
            v, qs = pick(M[:, :, None])
            b = weigh(v & ZZ, [q * ZZ for q in qs])
            for (guide, s, which_event, k1, n1), d, joins in ((a, d2, 0), (b, Z.shape[1], d2)):
                for c in {
                    *np.argsort(-guide)[:BEAM], *np.argsort(-np.where(np.isfinite(guide), s, -np.inf))[:BEAM]
                }:
                    if (
                        np.isfinite(guide[c])
                        and (
                            key := frozenset(R2 := R + ((int(c % d) + joins, bool(c < d)),))
                        ) not in candidates
                    ):
                        candidates[key] = (
                            float(guide[c]),
                            float(s[c]) - math.log(2) - cost * step,
                            R2,
                            M & XX[:, :, c] if not joins else M & ZZ[:, c][:, None],
                            bool(which_event[1, c] > which_event[0, c]),
                            float(which_event[:2, c].max()),
                            int(k1[c]),
                            int(n1[c]),
                        )
        if not candidates:
            break
        event_lists = [(R2, M) for _, _, R2, M, *_ in sorted(candidates.values(), key=lambda x: -x[0])[:BEAM]]
        _, s, R2, _, first, which_event, k1, n1 = max(candidates.values(), key=lambda x: x[1])
        if (
            s > (ROLE_THRESHOLD if already else LINK_THRESHOLD)
            and which_event > ROLE_THRESHOLD
            and (found is None or s > found["evidence"] + ROLE_THRESHOLD)
        ):
            found = {
                "R": list(R2),
                "first": first,
                "evidence": s,
                "p": (k1 + 0.5) / (n1 + 1),
                "outside": (K - k1 + 0.5) / (n - n1 + 1),
                "overall": (K + 0.5) / (n + 1),
                "n": int(K),
            }
    return found


def holds(R, x):
    """Return whether the columns `x` of a case meet every part of the condition `R`."""
    return all(bool(x[c]) == wanted for c, wanted in R)


class NewKinds:
    def _init_new_kinds(self):
        # Public events by key, as (minute, who, what, occurrence id); the state vector of each one; their ids
        # in order.
        self.by_key, self.situations, self.public_events = collections.defaultdict(list), {}, []
        # Kinds found, with their conditions; phrasings without a condition; causal links with a condition;
        # consequences of each occurrence.
        self.kinds, self.not_understood, self.conditional_links, self.led_to = (
            {}, set(), {}, collections.defaultdict(set)
        )
        self.came_from_event, self.n_proposed, self.found_on_night = {}, 0, {}
        self.occurrence_meant, self.uses_noticed, self.n_seen_when, self.new_pair_readings = {}, [], {}, []

    def _is_public(self, n):
        """Return whether an event is public: of a service or the partner, or an utterance of the agent."""
        return (
            n[0] in ARTICLE and n[0] != MIRROR or n[0] == PARTNER or n[0] == ME and n[1] in ("told", "warned")
        )

    # --- State at the time of an event ---

    def _describe_situation(self, i):
        """Compute and store the state vector of event `i`, and add the event to the index.

        Only public events are described. For each of the REFERENTS, the vector holds the minutes since its
        last three occurrences, whether each of them was today, whether there was one yesterday, and whether
        it was the event just before. The values of SINGLE_COLUMNS, STATE_COLUMNS and IDENTITY_COLUMNS follow.
        """
        t, u, _ = self.graph.occurrences[i]
        n = q, o = self.unit_name(u)
        if "new_kinds" in self.without or not self._is_public(n):
            return
        v = self.value_of(u)
        L = self.by_key
        yesterday = self.sleep_minutes[-2][1] if len(self.sleep_minutes) > 1 else 0
        recency, today, was_yesterday, before = (
            np.full((12, 3), EVER), np.zeros((12, 3)), np.zeros(12), np.zeros(12)
        )
        event_lists = (
            L["full"],
            L["who", q],
            L["the event", o],
            L["u", q, o],
            L["the event", o],
            L["who", q],
            L["who", PARTNER],
            L["who", ME],
            L["good"],
            L["bad"],
            L["good", q],
            L["bad", q],
        )
        skip = {4: lambda x: x[1] == q, 5: lambda x: x[2] == o}
        prev = L["full"][-1][3] if L["full"] else None
        for k, xs in enumerate(event_lists):
            f = skip.get(k)
            j = 0
            for x in reversed(xs):
                if f and f(x):
                    continue
                if j < 3:
                    recency[k, j] = t - x[0]
                    today[k, j] = x[0] >= self.woke_at
                    before[k] = before[k] or x[3] == prev
                    j += 1
                if yesterday <= x[0] < self.woke_at:
                    was_yesterday[k] = 1
                if x[0] < yesterday or was_yesterday[k] and j == 3:
                    break
        h = part_of_day(t)

        def usual_profile(xs, d):
            z = np.diff([x[0] for x in xs[-40:]])
            m = float(np.median(z)) if len(z) >= 4 else None
            return (d > 2 * m, d < 0.5 * m) if m else (False, False)
        waiting_for_it = [f for f in self.threads if any(v2 == u and p > 0.1 for v2, p, *_ in f.children)]
        had_thought = {
            m.kind
            for m in self.episodes[-80:]
            if m.kind in ("fear", "hope") and t - m.t < 720 and tuple(m.facts[-1][1:]) == n
        }
        row = [
            h == "morning",
            h == "afternoon",
            h == "night",
            h == "small hours",
            self.present,
            q == PARTNER,
            v > 0.1,
            v < -0.1,
            *self._first_estimate(i),
            *usual_profile(L["u", q, o], recency[3, 0]),
            *usual_profile(L["who", q], recency[1, 0]),
            bool(waiting_for_it),
            any(f.late > 0.6 for f in waiting_for_it),
            "fear" in had_thought,
            "hope" in had_thought,
            bool(self.out_of_range),
            any(
                self.unit_name(f.children[int(np.argmax(f.remainder))][0])[0] == q
                and f.children[int(np.argmax(f.remainder))][0] != u
                for f in self.threads
            ),
            bool(L["who", q]) and L["who", q][-1][2] == o,
        ]
        of_him, last_of_all = (
            (L["who", q][-1][2] if L["who", q] else None), (L["full"][-1][2] if L["full"] else None)
        )
        row += (
            [t % 1440 >= 60 * h for h in range(1, 24)]
            + [bool(L["who", a]) and L["who", a][-1][2] != "moved out" for a in AGENT_NAMES]
            + [of_him == x for x in HAPPENINGS]
            + [last_of_all == x for x in HAPPENINGS]
            + [q == a for a in AGENT_NAMES]
            + [o == x for x in HAPPENINGS]
        )
        self.situations[i] = np.concatenate(
            [recency.ravel(), today.ravel(), was_yesterday, before, np.array(row, float)]
        )
        x = (t, q, o, i)
        self.public_events.append(i)
        for k in (
            ("full", ("who", q), ("the event", o), ("u", q, o))
            + (("good", ("good", q)) if v > 0.1 else ("bad", ("bad", q)) if v < -0.1 else ())
        ):
            L[k].append(x)

    def _first_estimate(self, i):
        """Return the seven columns on the cause of event `i`, given the causal links known now.

        The cause found is recorded in `came_from_event` and `led_to`. All columns are False if no cause is
        more probable than none.
        """
        t, u, _ = self.graph.occurrences[i]
        c, nothing = self.graph.cause_of(i)
        c = c[0] if c and c[0][0] > nothing else None
        if c is None:
            self.came_from_event.pop(i, None)
            return [False] * 7
        self.led_to[(c[1], c[2])].add(u)
        self.came_from_event[i] = (c[1], c[2])
        a, q = self.unit_name(c[1]), self.unit_name(u)[0]
        usual_delay = float((self.graph.usual_delay(c[1], u) * WIDTHS * BIN_CENTER).sum())
        return [
            True,
            a[0] == q,
            a[0] == PARTNER,
            a[0] == ME and not self._only_inside(c[1]),
            a[0] in ARTICLE and a[0] != q,
            t - c[2] < 0.5 * usual_delay,
            t - c[2] > 1.5 * usual_delay,
        ]

    def _revise_causes(self):
        """Recompute the cause columns of all public events with the causal links known now.

        Called before past sentences are read again, because links learned later change what those sentences
        meant.
        """
        self.led_to.clear()
        k = 96 + SINGLE_COLUMNS.index("I know where it came from")
        for i in self.public_events:
            self.situations[i][k:k + 7] = self._first_estimate(i)

    def _event_columns(self, ids):
        """Return the values of EVENT_COLUMNS for each of these events."""
        V = np.array([self.situations[i] for i in ids])
        recency = V[:, :36]
        return np.concatenate(
            [
                (recency[:, :, None] <= np.array(WITHIN)).reshape(len(V), -1),
                V[:, 36:72] > 0,
                recency < EVER,
                V[:, 72:] > 0,
            ],
            1,
        )

    def _pair_columns(self, i, js):
        """Return the values of PAIR_COLUMNS for event `i` with each of the events `js`."""
        occurrences, L = self.graph.occurrences, self.by_key
        t, u, _ = occurrences[i]
        a, va, ci = self.unit_name(u), self.value_of(u), self.came_from_event.get(i)
        yesterday = self.sleep_minutes[-2][1] if len(self.sleep_minutes) > 1 else 0
        pos = bisect.bisect_left(self.public_events, i)

        def latest(xs):  # id of the last of these events before event i
            k = bisect.bisect_right(xs, t, key=lambda x: x[0]) - 1
            while k >= 0 and xs[k][3] >= i:
                k -= 1
            return xs[k][3] if k >= 0 else None
        uf, uq, ur, ub = (
            latest(L["the event", a[1]]), latest(L["who", a[0]]), latest(L["bad"]), latest(L["good"])
        )
        out = []
        for j in js:
            s, w, _ = occurrences[j]
            b, vb, d = self.unit_name(w), self.value_of(w), t - s
            out.append(
                [d <= h for h in WITHIN]
                + [
                    (s, j) < (t, i),
                    d == 0,
                    s >= self.woke_at,
                    yesterday <= s < self.woke_at,
                    a[0] == b[0],
                    a[1] == b[1],
                    vb > 0.1,
                    vb < -0.1,
                    va * vb > 0.01,
                    va * vb < -0.01,
                    ci == (w, s),
                    self.came_from_event.get(j) == (u, t),
                    j < i and pos > 0 and self.public_events[pos - 1] == j,
                    uf == j,
                    uq == j,
                    ur == j,
                    ub == j,
                    b[0] == PARTNER,
                    b[0] == ME,
                    next((x[3] for x in reversed(L["who", b[0]]) if (x[0], x[3]) <= (t, i)), None) == j,
                ]
                + [b[1] == x for x in HAPPENINGS]
            )
        return np.array(out, bool)

    def _which_occurrence(self, q, o, until=None, max_age=240):
        """Return the id of the occurrence of (q, o) that is being referred to, or None.

        Without `until`, the occurrence that the current thought or utterance is about has priority. Otherwise
        it is the last one up to minute `until` (by default, now) that is at most `max_age` minutes old.
        """
        u = self.graph.unit_index.get((q, o))
        T = self.graph.times[u] if u is not None else ()
        t = self.occurrence_meant.get((q, o)) if until is None else None
        if t is None:
            t = next((x[0] for x in reversed(T) if x[0] <= (self.t if until is None else until)), None)
            t = t if t is not None and (self.t if until is None else until) - t <= max_age else None
        i = self.place.get((u, t)) if t is not None else None
        return i if i in self.situations else None

    # --- Nightly search for kinds ---

    def _beyond_the_list(self, o):
        """Store the phrasing of a sentence that fits no known kind, if the events it names are identified.

        The names in the sentence must belong to an event of the last 12 minutes, or to such an event and an
        earlier one of the last 24 hours. Return whether the phrasing was stored.
        """
        if o.f.in_view:
            return False
        names = [
            d
            for w in o.ws
            if (d := self.owner.get(w)) and d[0] in ("who", "roles", "did") and self._is_name(w)
        ]
        qs = {
            d[1] if d[0] == "who" else self._person_at(d[1], o.sender, o.to) for d in names if d[0] != "did"
        }
        fs = {d[1] for d in names if d[0] == "did"}
        # Only the agent of the event is named: the action may be in a form not heard before ("to finish"),
        # which is then found by similarity.
        who_only = len(qs) == 1 and not fs
        if not qs or len(qs) + len(fs) < 2 and not who_only or len(qs) > 2 or len(fs) > 2:
            return False
        P = self.public_events
        k = bisect.bisect_right(P, o.t, key=lambda i: self.graph.occurrences[i][0])
        near = [i for i in P[max(0, k - 25):k] if o.t - self.graph.occurrences[i][0] <= 12]
        far = [j for j in P[max(0, k - 150):k] if o.t - self.graph.occurrences[j][0] <= 1440]
        for i in reversed(near):
            q, f = self.unit_name(self.graph.occurrences[i][1])
            if q not in qs or fs and f not in fs:
                continue
            if qs == {q} and (fs == {f} or who_only):
                p = ("event", q, f)
                if p in o.which_ones and self._extract_template(o, p, True):
                    o.k = o.which_ones.index(p)
                    return True
            matches = [
                (j,) + self.unit_name(self.graph.occurrences[j][1])
                for j in far
                if j != i and (self.graph.occurrences[j][0], j) < (self.graph.occurrences[i][0], i)
            ]
            # In order of preference: the names cover both events; the event and only the agent of the other;
            # only the two agents.
            for explains in (lambda q2, f2: fs == {f, f2}, lambda q2, f2: fs == {f}, lambda q2, f2: not fs):
                j = next(
                    (
                        j
                        for j, q2, f2 in reversed(matches)
                        if qs == {q, q2} and (q2, f2) != (q, f) and explains(q2, f2)
                    ),
                    None,
                )
                if j is None:
                    continue
                p = ("two", ("event", q, f), ("event",) + self.unit_name(self.graph.occurrences[j][1]))
                if self._extract_template(o, p, True):
                    o.i, o.j = i, j
                    # Keep the pair among the possible readings of this sentence when it is read again.
                    if p not in o.which_ones:
                        o.which_ones = list(o.which_ones) + [p]
                        self.new_pair_readings.append(o)
                    return True
        return False

    def _is_name(self, w, sender=None):
        """Return whether word `w` is an established name: it has served as one in an understood sentence.

        Constant co-occurrence with the same thing is not enough. `sender`, if given, is the type of thing
        that the word must name.
        """
        return self.known.get(w, {}).get(self.owner.get(w), 0) > 0 and sender in (None, self.owner[w][0])

    @staticmethod
    def _surface(m):
        """Return the words of a phrasing, with each run of slots reduced to one mark."""
        out = []
        for z in m[1]:
            z = z if isinstance(z, str) else "_"
            if z != "_" or not out or out[-1] != "_":
                out.append(z)
        return tuple(out)

    def _one_kind_each(self, which_ones):
        """Assign to a single kind each phrasing that was read both as joining two events and otherwise.

        The kind with more readings is kept. The other readings are removed and, if the kind kept is the one
        that joins two events, their sentences are read again as such.
        """
        c = collections.defaultdict(collections.Counter)
        for o in self.heard_sentences:
            if o.m and not o.f.in_view:
                c[self._surface(o.m)][o.m[0][0]] += 1
        for o in which_ones:
            if not o.m or o.f.in_view:
                continue
            v = c[self._surface(o.m)]
            t = o.m[0][0]
            if (
                len(v) < 2
                or "two" not in v
                or (best := v.most_common(1)[0][0]) == t
                or "two" not in (best, t)
            ):
                continue
            ch, template = o.m
            self.templates[ch][template] -= 1
            o.m = None
            if self.templates[ch][template] <= 0:
                del self.templates[ch][template]
            if best == "two":
                self._beyond_the_list(o)

    def _search_kinds(self):
        """Search for the condition of each phrasing heard at least MIN_USES times, and update the kinds."""
        if "new_kinds" in self.without:
            return
        one_event, two_events = [], []
        for o in self.heard_sentences:
            if o.m is None or o.f.in_view:
                continue
            if o.m[0][0] == "two":
                two_events.append(o)
                one_event.append((o.i, o.m))
                continue
            p = o.which_ones[o.k]
            p = p[1] if p[0] == "cause" else p[2] if p[0] == "then" else p
            # The event that the sentence is about, and the phrasing.
            if p[0] == "event" and (i := self._which_occurrence(p[1], p[2], o.t, 15)) is not None:
                one_event.append((i, o.m))
        had, self.kinds = self.kinds, {}
        enough = lambda m: ROLE_THRESHOLD if m in had else LINK_THRESHOLD
        c = collections.Counter(m for _, m in one_event)
        if len(one_event) >= 30:
            X = self._event_columns([i for i, _ in one_event])
            for m in [m for m, n in c.items() if n >= MIN_USES and m[0][0] == "event"]:
                self.n_proposed += X.shape[1]
                r = search_condition(X, [x == m for _, x in one_event], already=m in had)
                if r and any(c < FIRST_IDENTITY and s > enough(m) for (c, _), s in zip(r["R"], r["gains"])):
                    self.kinds[m] = r
        for m, n in collections.Counter(o.m for o in two_events).items():
            if n < MIN_USES:
                continue
            self.n_proposed += 2 * (len(PAIR_COLUMNS) + len(EVENT_COLUMNS))
            r = self._search_pair(
                m, [o for o in two_events if o.m == m], [i for i, x in one_event if x != m], m in had
            )
            if r:
                self.kinds[m] = r
        for m in self.kinds:
            self.found_on_night.setdefault(m, self.nights)
        # Phrasings without a condition, except those also heard in conversations whose topic was in view.
        self.not_understood = {m for _, m in one_event if m not in self.kinds} - {
            o.m for o in self.heard_sentences if o.m and o.f.in_view
        }

    def _earlier(self, i):
        """Return the events before `i`, newest first: at most WINDOW, none more than a day older."""
        P = self.public_events
        k = bisect.bisect_left(P, i)
        t = self.graph.occurrences[i][0]
        return [j for j in P[max(0, k - WINDOW):k][::-1] if t - self.graph.occurrences[j][0] <= 1440]

    def _search_pair(self, m, uses, others, already):
        """Search for the condition of a phrasing that joins two events, comparing its uses with other events.

        `uses` are the sentences heard with the phrasing. `others` are ids of events that were described
        otherwise, of which at most OTHER_TIMES, evenly spaced, are taken.
        """
        households = {z[0] for z in m[1] if not isinstance(z, str)}
        others = sorted(set(others) - {o.i for o in uses})
        others = [others[int(k)] for k in np.linspace(0, len(others) - 1, min(OTHER_TIMES, len(others)))]
        bags = [
            (i, js, o)
            for i, o in [(o.i, o) for o in uses] + [(i, None) for i in others]
            if (js := self._earlier(i))
        ]
        if not bags:
            return None
        n, W = len(bags), max(len(js) for _, js, _ in bags)
        X, recency, matches = (
            np.zeros((n, W, len(PAIR_COLUMNS)), bool), np.zeros((n, W), bool), np.zeros((n, W), bool)
        )
        for k, (i, js, o) in enumerate(bags):
            X[k, :len(js)] = self._pair_columns(i, js)
            recency[k, :len(js)] = True
            if o:
                q, f = self.unit_name(self.graph.occurrences[o.j][1])
                matches[k, :len(js)] = [
                    ("B.q" not in households or a == q) and ("B.o" not in households or b == f)
                    for a, b in (self.unit_name(self.graph.occurrences[j][1]) for j in js)
                ]
        r = search_pair(
            X,
            self._event_columns([i for i, *_ in bags]),
            recency,
            matches,
            np.array([o is not None for *_, o in bags]),
            already,
        )
        return r if r and any(c < len(PAIR_COLUMNS) + FIRST_IDENTITY for c, _ in r["R"]) else None

    def _just_before(self, i, n=5):
        """Return up to `n` events just before `i`, as candidates to be mentioned together with it."""
        if i not in self.situations:
            return []
        P = self.public_events
        k = bisect.bisect_left(P, i)
        a = self.unit_name(self.graph.occurrences[i][1])
        return [
            ("event",) + b
            for j in P[max(0, k - n):k][::-1]
            if (b := self.unit_name(self.graph.occurrences[j][1])) != a
        ]

    def _with_each(self, i, js):
        """Return the pair columns and the columns of event `i` alone, with one row for each event in `js`."""
        X = self._pair_columns(i, js)
        return np.concatenate([X, np.repeat(self._event_columns([i]), len(X), 0)], 1)

    def _other_event(self, r, i):
        """Return the other event that a kind joins to event `i`, or None.

        It is the last earlier event for which the condition holds, or the first one if `r["first"]` is True.
        """
        js = self._earlier(i)
        js = js[::-1] if r["first"] else js
        return next((j for j, x in zip(js, self._with_each(i, js)) if holds(r["R"], x)), None) if js else None

    def _holds_now(self, m, p):
        """Return whether the condition of kind `m` holds now for the proposition `p`."""
        r = self.kinds[m]
        if p[0] == "event":
            i = self._which_occurrence(p[1], p[2])
            return i is not None and holds(r["R"], self._event_columns([i])[0])
        i, j = self._which_occurrence(*p[1][1:]), self._which_occurrence(*p[2][1:], max_age=1e9)
        return i is not None and j is not None and holds(r["R"], self._with_each(i, [j])[0])

    def _at_its_time(self, ch, p, options):
        """Select and weight the phrasings of proposition `p` that can be used now.

        A phrasing that belongs to a new kind is available only while its condition holds. Its share is then
        its probability of use under the condition, limited to 0.9 for all such phrasings together. A phrasing
        for which no condition was found is used only if there is no other.
        """
        if not self.kinds and p[0] != "two":
            return options
        my_marks = {
            m: self.kinds[ch, m]["p"]
            for m in options
            if (ch, m) in self.kinds and self._holds_now((ch, m), p)
        }
        if p[0] == "two":
            return {m: x for m, x in my_marks.items()}
        free_ones = {m: n for m, n in options.items() if (ch, m) not in self.kinds}
        free_ones = {m: n for m, n in free_ones.items() if (ch, m) not in self.not_understood} or free_ones
        s = sum(free_ones.values()) or 1
        tot = min(0.9, sum(my_marks.values()))
        return (
            {
                **free_ones,
                **{m: x / sum(my_marks.values()) * tot / (1 - tot) * s for m, x in my_marks.items()},
            }
            or options
        )

    def _more_to_say(self, i):
        """Return the statements that the new kinds allow about event `i` together with another event."""
        out = []
        for (ch, m), r in self.kinds.items():
            if ch[0] == "two":
                j = self._other_event(r, i)
                if j is not None:
                    out.append(("two", ("event",) + self.event_at(i)[1:], ("event",) + self.event_at(j)[1:]))
        return out

    def _register_use(self, p, ws, c=None):
        """Record the use of a new kind, in thought or in speech.

        `c` is the scene of the thought, or None for speech. In thought, the other event that the statement is
        about is added to the scene.
        """
        x = next((((t,), m) for t, m in self.used if t == p[0]), None)
        if (
            x not in self.kinds
            or (i := self._which_occurrence(*(p[1:] if p[0] == "event" else p[1][1:]))) is None
        ):
            return
        j = self._witness(x, i) if p[0] == "event" else self._which_occurrence(*p[2][1:], max_age=1e9)
        self.uses_noticed.append((self.t, i, x, j, tuple(ws), c is None))
        if c is not None and j is not None and (u := self.graph.occurrences[j][1]) not in c.us:
            c.us += (u,)
            c.is_new[("u", u)] = self._freshness(("u", u), 30)
            self.passed[("u", u)] = self.clock

    def _witness(self, m, i):
        """Return the other event that makes the condition of kind `m` hold for event `i`, or None.

        For "o banco também quebrou" ("the database also broke"), it is the last breakage of another service.
        """
        k = next(
            (
                k
                for c, wanted in self.kinds[m]["R"]
                if wanted
                and (
                    k := c // 48
                    if c < 576
                    else (c - 576) % 36 // 3
                    if c < 648
                    else (c - 648) % 12
                    if c < 672
                    else None
                ) is not None
            ),
            None,
        )
        if k is None:
            return None
        t, q, o = self.event_at(i)
        L = self.by_key
        xs = (
            L["full"],
            L["who", q],
            L["the event", o],
            L["u", q, o],
            [x for x in L["the event", o][-60:] if x[1] != q],
            [x for x in L["who", q][-60:] if x[2] != o],
            L["who", PARTNER],
            L["who", ME],
            L["good"],
            L["bad"],
            L["good", q],
            L["bad", q],
        )[k]
        return next((x[3] for x in reversed(xs) if x[3] < i), None)

    # --- Nightly search for conditional links ---

    def _search_when(self):
        """Search, for each causal link that holds only sometimes, for a condition that tells when it holds.

        Only direct links are considered, with a probability between 0.02 and 0.95 and a service or the
        partner as the cause, once the cause has occurred at least 20 times since the link was learned.
        """
        if "new_kinds" in self.without:
            return
        old_items, self.conditional_links = self.conditional_links, {}
        for (a, b), l in self.graph.links.items():
            if (
                not l["direct"]
                or self.unit_name(a)[0] not in ARTICLE and self.unit_name(a)[0] != PARTNER
                or not 0.02 < l["p"] < 0.95
            ):
                continue
            # Occurrences of the cause since the link was learned, up to two hours ago.
            ids = [
                i
                for i in (self.place.get((a, x[0])) for x in self.graph.times[a][-400:])
                if i in self.situations and l["born"] < self.graph.occurrences[i][0] < self.t - 120
            ]
            if len(ids) < 20:
                continue
            # Fewer than 15% more cases than at the last search: its result is kept.
            if len(ids) < 1.15 * self.n_seen_when.get((a, b), 0):
                if (a, b) in old_items:
                    self.conditional_links[(a, b)] = old_items[(a, b)]
                continue
            self.n_seen_when[(a, b)] = len(ids)
            y = [b in self.led_to.get((a, self.graph.occurrences[i][0]), ()) for i in ids]
            self.n_proposed += len(EVENT_COLUMNS)
            r = search_condition(self._event_columns(ids), y, False, (a, b) in old_items)
            if r:
                self.conditional_links[(a, b)] = r

    def _given_the_state(self, u, i, fs):
        """Adjust the probabilities of the consequences of event `i` to the current state.

        `fs` lists the consequences of unit `u` as (unit, probability, delay distribution). Links without a
        condition are unchanged.
        """
        if (
            not self.conditional_links
            or i not in self.situations
            or not any((u, v) in self.conditional_links for v, *_ in fs)
        ):
            return fs
        x = self._event_columns([i])[0]
        return [
            (
                v,
                (
                    self.conditional_links[u, v]["p"]
                    if holds(self.conditional_links[u, v]["R"], x)
                    else self.conditional_links[u, v]["outside"]
                )
                if (u, v) in self.conditional_links
                else p,
                g,
            )
            for v, p, g in fs
        ]

    @staticmethod
    def in_words(r, two_events=False):
        """Return a readable description of the condition `r`."""
        names = PAIR_COLUMNS + ["of this one, " + x for x in EVENT_COLUMNS] if two_events else EVENT_COLUMNS
        return " and ".join(("" if wanted else "not: ") + names[c] for c, wanted in r["R"])
