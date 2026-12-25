"""Event graph: online learning of causal links, attribution of causes and prediction of consequences.

The three computations are based on counts of the perceived events. None of them uses the simulator's ground
truth.

  1. Links        Each ordered pair of units (cause, effect) carries an e-process that starts at 1, a
                  mixture over delay ranges and effect sizes. At each occurrence of the cause, every
                  component is multiplied by the likelihood ratio between "the effect follows more often
                  than by chance" and "the effect would follow just as often if the cause had occurred at
                  any other minute of the same two-hour block" (interval jitter). As the chance level is
                  estimated locally and not over the whole run, the daily cycle creates no spurious links.
                  A link is created when the e-process exceeds 1000; under the null hypothesis, this happens
                  with probability at most 1/1000, whatever the stopping time. A value of 10 is enough if
                  the pooled evidence of other pairs with the same role exceeds 1000.
  2. Attribution  Each event is divided among the candidate causes already linked to it and "no known cause".
                  In the nightly consolidation, EM re-estimates the links. A link that only reflects a
                  common causal chain loses to the closer cause, and a weakly supported cause that is needed
                  to explain the data becomes a link.
  3. Prediction   Direct links give the probability and the delay of the events still to come.

Delays to an act of the partner are counted in minutes of the partner's presence; the partner's arrivals and
departures, and all other events, are timed by the wall clock. The full hours are also events ("clock") and
compete as causes like any other. The agent perceives its own acts one minute after performing them, so the
delays from them to other events are counted from the act itself.
"""

import bisect, collections, math
import numpy as np

# Delay ranges in minutes (first, last), widening roughly in proportion to the delay.
DELAY_RANGES = ((1, 1), (2, 3), (4, 6), (7, 11), (12, 19), (20, 34), (35, 59), (60, 100))
ODDS_MULTIPLIERS = np.array([2, 4, 8, 16, 32, 64, 128.])  # alternatives, as multiples of the chance odds
BLOCK, MAX_DELAY = 120, 100
LINK_THRESHOLD, ROLE_THRESHOLD = math.log(1000), math.log(10)
BIN_EDGES = np.array([1, 2, 3, 4, 5, 6, 7, 9, 11, 14, 17, 21, 26, 32, 40, 50, 62, 77, 96, 121])
WIDTHS = np.diff(BIN_EDGES).astype(float)
N_BINS = len(WIDTHS)
BIN_CENTER = (BIN_EDGES[:-1] + BIN_EDGES[1:] - 1) / 2
BIN_OF_DELAY = np.concatenate([[0], np.searchsorted(BIN_EDGES, np.arange(1, 121), side="right") - 1])
NEAR_MINUTES = 60
CLOCK = "clock"
# Role shared by all pairs of an act of the agent towards the partner and a reaction of the partner.
ANSWERS_ME = ("the partner answers me",)


class TimeLine:
    """Record the units observed in each minute of the wall clock or of the partner's presence."""

    def __init__(self):
        self.n = -1
        self.minutes = []
        self.done = 0

    def advance(self, units):
        self.n += 1
        self.minutes.append(units)


class EventGraph:
    def __init__(self, presence_of="partner", roles=True, window_start=21, to_partner_acts=(), tones=()):
        # Units (who, what), their indices, and the occurrences of each: (t, minute of presence).
        self.names, self.unit_index, self.times = [], {}, []
        self.occurrences = []  # all occurrences in order: (t, unit, minute of presence)
        self.person, self.roles, self.window_start = presence_of, roles, window_start
        # Acts of the agent towards the partner, and reactions of the partner.
        self.to_partner_acts, self.tones = set(to_partner_acts), set(tones)
        self.wall_clock, self.presence = TimeLine(), TimeLine()
        self.t = -1
        self.present = False
        self.L = np.zeros((0, 0, len(DELAY_RANGES), len(ODDS_MULTIPLIERS)))
        # (cause, effect) -> {born, evidence, p: probability, g: delay density, direct, n: count of the cause}
        self.links = {}
        self.role = {}  # the same log evidence, pooled over the pairs with the same role (_role_of)
        self.spent = set()  # occurrences whose outcome has already come: (unit, time)
        # Per unit: weight of having no known cause; number of occurrences at the last nightly revision;
        # cached predictions, cleared when a link changes.
        self.background = {}
        self.looked = {}
        self.children_cache = {}

    # --- Units ---

    def u(self, who, action):
        k = (who, action)
        if k not in self.unit_index:
            self.unit_index[k] = len(self.names)
            self.names.append(k)
            self.times.append([])
            n = len(self.names)
            if n > self.L.shape[0]:
                M = np.zeros((n + 24, n + 24) + self.L.shape[2:])
                m = self.L.shape[0]
                M[:m, :m] = self.L
                self.L = M
        return self.unit_index[k]

    def on_presence_clock(self, v):
        """Return whether delays to unit `v` are counted in minutes of the partner's presence.

        This holds for every act of the partner except arriving and leaving.
        """
        q, o = self.names[v]
        return q == self.person and o not in ("arrived", "left")

    def _act_offset(self, u, v):
        """Return 1 for delays from an act of the agent to an event of another entity, and 0 otherwise.

        The agent perceives its own acts one minute late; the offset makes the delay count from the act.
        """
        return int(self.names[u][0] == "me" and self.names[v][0] != "me")

    # --- Online update ---

    def live(self, t, events, present):
        self.t = t
        self.present = present
        us = []
        if t % 60 == 59:
            us.append(self.u(CLOCK, f"{(t + 1) % 1440 // 60}h"))
        us += [self.u(*a) for a in events]
        self.wall_clock.advance(us)
        if present:
            self.presence.advance(us)
        presence_minutes = self.presence.n
        ids = []
        for v in us:
            self.times[v].append((t, presence_minutes))
            ids.append(len(self.occurrences))
            self.occurrences.append((t, v, presence_minutes))
        new_links = (
            self._place_bet(self.wall_clock, False)
            if self.wall_clock.n >= self.wall_clock.done + BLOCK + MAX_DELAY
            else []
        )
        if self.presence.n >= self.presence.done + BLOCK + MAX_DELAY:
            new_links += self._place_bet(self.presence, True)
        return ids, new_links

    def _place_bet(self, time_line, on_presence):
        """Update the evidence with a completed two-hour block and return the links created.

        For each occurrence in the block, what followed it is compared with what would have followed any other
        minute of the same block.
        """
        s0 = time_line.done
        time_line.done += BLOCK
        length = BLOCK + MAX_DELAY
        U = len(self.names)
        F = np.zeros((U, length + 1), np.int32)
        when = collections.defaultdict(list)
        for k in range(length + 1):
            for v in time_line.minutes[s0 + k] if s0 + k < len(time_line.minutes) else ():
                F[v, k] = 1
                if k < BLOCK:
                    when[v].append(k)
        if not when:
            return []
        target = np.array(
            [self.names[v][0] != CLOCK and self.on_presence_clock(v) == on_presence for v in range(U)]
        ) & (F.any(1))
        idx = np.nonzero(target)[0]
        if len(idx) == 0:
            return []
        C = np.zeros((len(idx), length + 2), np.int32)
        C[:, 1:] = np.cumsum(F[idx], 1)
        moved = set()
        not_mine = np.array([self.names[v][0] != "me" for v in idx])
        for b, (lo, hi) in enumerate(DELAY_RANGES):
            cov = (C[:, hi + 1:hi + 1 + BLOCK] - C[:, lo:lo + BLOCK]) > 0
            p = cov.mean(1)
            m = (p > 0) & (p < 1)
            if not m.any():
                continue
            pm = p[m][:, None]
            q = ODDS_MULTIPLIERS * pm / (1 + (ODDS_MULTIPLIERS - 1) * pm)
            a, z = np.log(q / pm), np.log((1 - q) / (1 - pm))
            im = idx[m]
            cm = cov[m]
            for v, ks in when.items():
                d = np.where(cm[:, ks].T[:, :, None], a, z).sum(0)
                if self.names[v][0] == "me":
                    d = np.where(
                        not_mine[m][:, None],
                        np.where(cm[:, [k - 1 for k in ks if k]].T[:, :, None], a, z).sum(0),
                        d,
                    )
                self.L[v, im, b] += d
                moved.add(v)
                if self.roles:
                    for i, w in enumerate(im):
                        r = self._role_of(v, w)
                        if r:
                            self.role.setdefault(
                                r, np.zeros((len(DELAY_RANGES), len(ODDS_MULTIPLIERS)))
                            )[b] += d[i]
        return self._link_is_born(moved, idx) if moved else []

    def evidence_for(self, us, vs):
        X = self.L[np.ix_(us, vs)].reshape(len(us), len(vs), -1)
        mx = X.max(2)
        return mx + np.log(np.exp(X - mx[..., None]).mean(2))

    def _role_of(self, u, v):
        (qa, oa), (qb, ob) = self.names[u], self.names[v]
        if qa == "me":
            return (
                ANSWERS_ME if oa in self.to_partner_acts and qb == self.person and ob in self.tones else None
            )
        if u == v or qa == CLOCK or qb == "me":
            return None
        return (
            ("same_agent", oa, ob)
            if qa == qb
            else ("to_partner", oa, ob)
            if qb == self.person
            else ("from_partner", oa, ob)
            if qa == self.person
            else None
        )

    def _link_is_born(self, us, vs):
        us = sorted(us)
        E = self.evidence_for(us, vs)
        new_links = []
        E[E == 0] = -9
        for i, u in enumerate(us):
            for j, v in enumerate(vs):
                if u == v or (u, v) in self.links:
                    if (u, v) in self.links:
                        self.links[(u, v)]["evidence"] = E[i, j]
                    continue
                bar = LINK_THRESHOLD
                # Evidence from other pairs with the same role lowers the threshold.
                if self.roles and E[i, j] > ROLE_THRESHOLD:
                    r = self._role_of(u, v)
                    if r in self.role:
                        X = self.role[r] - self.L[u, v]
                        mx = X.max()
                        if mx + math.log(np.exp(X - mx).mean()) > LINK_THRESHOLD:
                            bar = ROLE_THRESHOLD
                if E[i, j] > bar:
                    B = self.L[u, v]
                    b = int(np.unravel_index(B.argmax(), B.shape)[0])
                    lo, hi = DELAY_RANGES[b]
                    g = np.array(
                        [1.0 if BIN_EDGES[c] <= hi and BIN_EDGES[c + 1] > lo else 1e-3 for c in range(N_BINS)]
                    )
                    g = g * WIDTHS
                    g = g / g.sum() / WIDTHS
                    self.children_cache = {}
                    self.links[(u, v)] = {
                        "born": self.t,
                        "evidence": float(E[i, j]),
                        "p": self._first_estimate(u, v, lo, hi),
                        "g": g,
                        "direct": True,
                        "n": 0,
                    }
                    new_links.append((u, v))
                    self.looked.pop(v, None)
        return new_links

    def _first_estimate(self, u, v, lo, hi):
        """Estimate the initial probability of a link, used until the next nightly revision.

        It is the smoothed fraction of the last 60 occurrences of `u` after which `v` occurred within `lo` to
        `hi` minutes.
        """
        k = 1 if self.on_presence_clock(v) else 0
        S, T = [x[k] - self._act_offset(u, v) for x in self.times[u][-60:]], [x[k] for x in self.times[v]]
        n = 0
        for x in S:
            i = bisect.bisect_left(T, x + lo)
            n += i < len(T) and T[i] <= x + hi
        return (n + 0.2) / (len(S) + 1)

    # --- Attribution and nightly revision ---

    def _candidate_causes(self, v, parents, since):
        """Collect the occurrences of `v` since minute `since` and the candidate causes of each one.

        Returns the number of occurrences, the local background rate of each one, three parallel arrays that
        describe the candidates (occurrence, parent, delay bin) and the number of occurrences of each parent.
        """
        pr = self.on_presence_clock(v)
        k = 1 if pr else 0
        T = self.times[v]
        j0 = bisect.bisect_left(T, (since, -1))
        target = np.array([x[k] for x in T[j0:]], dtype=np.int64)
        all_times = np.array([x[k] for x in T], dtype=np.int64)
        n = np.searchsorted(
            all_times, target + NEAR_MINUTES, "right"
        ) - np.searchsorted(all_times, target - NEAR_MINUTES, "left") - 1
        f = (np.maximum(n, 0) + 0.5) / (2 * NEAR_MINUTES + 1)
        J, K, D = [], [], []
        N = np.zeros(len(parents))
        for i, u in enumerate(parents):
            S = self.times[u]
            s0 = max(0, bisect.bisect_left(S, (since, -1)) - 3)
            parent_times = np.array([x[k] for x in S[s0:]], dtype=np.int64) - self._act_offset(u, v)
            N[i] = max(1, sum(1 for x in S[s0:] if x[0] >= since))
            if len(parent_times) == 0 or len(target) == 0:
                continue
            a, z = (
                np.searchsorted(parent_times, target - 120, "left"),
                np.searchsorted(parent_times, target - 1, "right"),
            )
            for r in range(int((z - a).max()) if len(a) else 0):
                ok = np.nonzero(a + r < z)[0]
                J.append(ok)
                K.append(np.full(len(ok), i))
                D.append(BIN_OF_DELAY[target[ok] - parent_times[a[ok] + r]])
        z = np.zeros(0, np.int64)
        return (
            len(target),
            f,
            (np.concatenate(J) if J else z),
            (np.concatenate(K) if K else z),
            (np.concatenate(D) if D else z),
            N,
        )

    @staticmethod
    def _share_causes(n, f, J, K, D, N, p, g, background_weight, rounds):
        m = len(N)
        for _ in range(rounds):
            w = p[K] * g[K, D]
            w0 = background_weight * f
            s = np.bincount(J, w, n) + w0
            r = w / s[J]
            R = np.bincount(K, r, m)
            H = np.bincount(K * N_BINS + D, r, m * N_BINS).reshape(m, N_BINS)
            background_weight = float(min(1.0, max(1e-3, (w0 / s).mean()))) if n else background_weight
            p = np.minimum(0.995, (R + 0.02) / (N + 0.5))
            h = H / WIDTHS
            h[:, 1:-1] = 0.25 * h[:, :-2] + 0.5 * h[:, 1:-1] + 0.25 * h[:, 2:]
            h = h * WIDTHS + 1e-3 * WIDTHS / WIDTHS.sum() + 1e-9
            g = h / h.sum(1, keepdims=True) / WIDTHS
        w = p[K] * g[K, D]
        s = np.bincount(J, w, n) + background_weight * f
        return (
            p,
            g,
            background_weight,
            float(np.log(np.maximum(s, 1e-12)).sum() - (p * N).sum() - background_weight * n),
        )

    def reconsider(self, everything=False):
        """Re-estimate the links from the last `window_start` days and demote those that are not needed.

        Part of the nightly consolidation. Units with fewer than five occurrences are skipped, and so are
        units without new ones unless `everything` is set. For the others, EM re-estimates the probability and
        delay density of each direct cause. A full pass is made for a unit that has a new link, or over 1.5
        times the occurrences of its previous full pass: weak candidates then also compete, and backward
        elimination removes the causes without which the data are explained almost as well (their links are no
        longer direct).
        """
        self.children_cache = {}
        since = max(0, self.t - self.window_start * 1440)
        by_target = collections.defaultdict(list)
        for (a, b) in self.links:
            by_target[b].append(a)
        for v in range(len(self.names)):
            parents = by_target.get(v, [])
            if self.names[v][0] == CLOCK or len(self.times[v]) < 5:
                continue
            n_seen = len(self.times[v])
            times_reviewed = self.looked.get(v)
            if times_reviewed == n_seen and not everything:
                continue
            full_pass = (
                times_reviewed is None or everything or n_seen > 1.5 * self.looked.get(("full_pass", v), 0)
            )
            self.looked[v] = n_seen
            fr = list(self._weak_candidates(v, parents)) if full_pass else []
            parents = sorted(parents) + fr
            if not full_pass:
                parents = [a for a in parents if self.links[(a, v)]["direct"]]
            if not parents:
                continue
            n, f, J, K, D, N = self._candidate_causes(v, parents, since)
            if n == 0:
                continue
            uniform_kernel = np.full(N_BINS, 1 / WIDTHS.sum())
            p = np.array([self.links[(a, v)]["p"] if (a, v) in self.links else 0.3 for a in parents])
            g = np.array(
                [self.links[(a, v)]["g"] if (a, v) in self.links else uniform_kernel for a in parents]
            )
            background_weight = self.background.get(v, 0.5)
            p, g, background_weight, LL = self._share_causes(
                n, f, J, K, D, N, p, g, background_weight, 12 if full_pass else 4
            )
            stays = np.arange(len(parents))
            if full_pass:
                self.looked[("full_pass", v)] = n_seen
                while len(stays):  # backward elimination, until every remaining cause is needed
                    losses = []
                    for i in range(len(stays)):
                        m = np.ones(len(stays), bool)
                        m[i] = False
                        place = np.cumsum(m) - 1
                        ok = m[K]
                        losses.append(
                            (
                                LL
                                - self._share_causes(
                                    n,
                                    f,
                                    J[ok],
                                    place[K[ok]],
                                    D[ok],
                                    N[m],
                                    np.maximum(p[m], 0.3),
                                    0.5 * g[m] + 0.5 * uniform_kernel,
                                    background_weight,
                                    8,
                                )[3]
                                if m.any()
                                else LL - self._background_only(n, f),
                                i,
                            )
                        )
                        # The clock needs extra evidence: it should explain only what nothing else does.
                        if self.names[parents[stays[i]]][0] == CLOCK:
                            losses[-1] = (losses[-1][0] - LINK_THRESHOLD, i)
                    # A candidate that is not a link yet needs twice the evidence.
                    removable = [
                        i
                        for log_loss, i in losses
                        if log_loss <= (
                            LINK_THRESHOLD if (parents[stays[i]], v) in self.links else 2 * LINK_THRESHOLD
                        )
                    ]
                    if not removable:
                        break
                    # Of the causes that can be removed, the clock goes first, then the one with the longest
                    # mean delay, so that the closest cause is kept.
                    i = max(
                        removable,
                        key=lambda i: 1e9
                        if self.names[parents[stays[i]]][0] == CLOCK
                        else float((g[i] * WIDTHS * BIN_CENTER).sum()),
                    )
                    m = np.ones(len(stays), bool)
                    m[i] = False
                    place = np.cumsum(m) - 1
                    ok = m[K]
                    J, K, D, N, p, g, stays = J[ok], place[K[ok]], D[ok], N[m], p[m], g[m], stays[m]
                    if len(stays):
                        p, g, background_weight, LL = self._share_causes(
                            n,
                            f,
                            J,
                            K,
                            D,
                            N,
                            np.maximum(p, 0.3),
                            0.5 * g + 0.5 * uniform_kernel,
                            background_weight,
                            12,
                        )
                    else:
                        background_weight, LL = 1.0, self._background_only(n, f)
            self.background[v] = background_weight
            kept_index = {parents[i]: k for k, i in enumerate(stays)}
            for a in parents:
                l = self.links.get((a, v))
                if l is None:
                    # A weak candidate that was eliminated.
                    if a not in kept_index:
                        continue
                    # A weak candidate that is needed to explain the data becomes a link.
                    l = self.links[(a, v)] = {
                        "born": self.t, "evidence": 2 * LINK_THRESHOLD, "at_night": True
                    }
                if a in kept_index:
                    k = kept_index[a]
                    l["p"], l["g"], l["direct"], l["n"] = float(p[k]), g[k], True, int(N[k])
                elif full_pass:
                    l["direct"] = False

    @staticmethod
    def _background_only(n, f):
        return float(np.log(f).sum() - n)

    def _weak_candidates(self, v, parents):
        """Return the units that have some evidence as causes of `v` but are not linked to it yet.

        They also compete, so that the cause is not assigned to a unit that merely belongs to the same chain.
        """
        us = [u for u in range(len(self.names)) if u != v and u not in parents and len(self.times[u]) >= 2]
        if not us:
            return []
        E = self.evidence_for(us, [v])[:, 0]
        return [u for u, e in zip(us, E) if e > 0.5]

    # --- Prediction and attribution of single events ---

    def children(self, u):
        k = (u, min(16, len(self.times[u])))
        if k not in self.children_cache:
            self.children_cache[k] = self._compute_children(u)
        return self.children_cache[k]

    def _compute_children(self, u):
        """Return the expected consequences of unit `u`: [(unit, probability, delay density)].

        For a unit with at most 15 occurrences, consequences known from other units with the same role are
        added, with a probability that falls as occurrences accumulate.
        """
        out = [
            (b, l["p"], l["g"])
            for (a, b), l in self.links.items()
            if a == u and l["direct"] and l["p"] > 0.02
        ]
        n = len(self.times[u])
        if not self.roles or n > 15 or self.names[u][0] in (CLOCK, "me"):
            return out
        q, o = self.names[u]
        already = {b for b, _, _ in out}
        together = collections.defaultdict(list)
        for (a, b), l in self.links.items():
            if a == u or not l["direct"] or self.names[a][1] != o:
                continue
            r = self._role_of(a, b)
            if r and r[0] in ("same_agent", "to_partner"):
                together[r].append(l)
        for (kind, _, ob), ls in together.items():
            b = self.unit_index.get((q if kind == "same_agent" else self.person, ob))
            if b is None or b in already or b == u:
                continue
            p = float(np.mean([l["p"] for l in ls])) * (1 - n / 16)
            if p > 0.03:
                out.append((b, p, np.mean([l["g"] for l in ls], 0)))
        return out

    def _partner_answers_me(self, v):
        """Return the agent's acts as candidate causes of the partner's reaction `v`.

        Each entry is (act, probability, delay density). Both estimates are pooled over all types of reaction,
        so that, once a single link has been learned, a type of reaction never observed before can also be
        attributed to an act of the agent.
        """
        if not self.roles or self.names[v][0] != self.person or self.names[v][1] not in self.tones:
            return []
        ls = collections.defaultdict(list)
        [
            ls[a].append(l)
            for (a, b), l in self.links.items()
            if l["direct"] and self._role_of(a, b) == ANSWERS_ME
        ]
        if not ls:
            return []
        answered = {a: min(0.95, sum(l["p"] for l in x)) for a, x in ls.items()}
        of_all = [l for x in ls.values() for l in x]
        g = sum(l["p"] * l["g"] for l in of_all) / sum(l["p"] for l in of_all)
        average_of = float(np.mean(list(answered.values())))
        return [
            (a, answered.get(a, average_of), g)
            for a in range(len(self.names))
            if self.names[a][0] == "me" and self.names[a][1] in self.to_partner_acts
        ]

    def usual_delay(self, a, v):
        """Return the density of the delay from `a` to `v`, per minute, for each delay bin.

        Without a link or a pooled estimate for the partner's reactions, the density is uniform.
        """
        l = self.links.get((a, v))
        return (
            l["g"]
            if l is not None
            else next(
                (g for b, _, g in self._partner_answers_me(v) if b == a), np.full(N_BINS, 1 / WIDTHS.sum())
            )
        )

    def cause_of(self, i):
        """Attribute event `i` to its possible causes, given the links known now.

        Returns the causes as [(weight, unit, time)], in decreasing order of weight, and the weight of having
        no known cause. All weights sum to 1.
        """
        t, v, presence_minutes = self.occurrences[i]
        pr = self.on_presence_clock(v)
        k = 1 if pr else 0
        now = presence_minutes if pr else t
        T = self.times[v]
        m = 0
        for x in reversed(T):
            if now - x[k] > 2 * NEAR_MINUTES:
                break
            m += x[k] <= now
        w0 = self.background.get(v, 1.0) * (max(0, m - 1) + 0.5) / (2 * NEAR_MINUTES + 1)
        c = []
        for (a, b), l in self.links.items():
            if b != v or not l["direct"] or self._role_of(a, b) == ANSWERS_ME:
                continue
            mine = self._act_offset(a, v)
            for x in reversed(self.times[a]):
                d = now - x[k] + mine
                if d > 120:
                    break
                if d >= 1:
                    c.append(
                        (
                            l["p"] * l["g"][BIN_OF_DELAY[d]] * (0.1 if (a, x[0]) in self.spent else 1.0),
                            a,
                            x[0],
                        )
                    )
        for a, p, g in self._partner_answers_me(v):
            for x in reversed(self.times[a]):
                d = now - x[k] + self._act_offset(a, v)
                if d > 120:
                    break
                if d >= 1:
                    c.append((p * g[BIN_OF_DELAY[d]], a, x[0]))
        s = sum(x[0] for x in c) + w0
        return sorted(((x[0] / s, x[1], x[2]) for x in c), reverse=True), w0 / s
