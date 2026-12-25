"""Regimes: lasting changes in how the partner responds.

A regime is a thread at the scale of days. A thread is open, for example, from the start of a review to its
end; a regime, from the moment the partner stops answering until they answer again.

The agent detects a change when the reactions that it receives stop fitting the ones it used to receive. Each
reaction (good, bad, none) is evidence for the usual regime or for another one. What the other regime is like
is not given: the agent counts the reactions received since the regime may have begun. After a change, what
was learned in the previous regime is kept apart from what is learned in the new one. The duration of a regime
that ended is remembered, so that the next one of the same kind is expected to end as well.
"""

import collections, math
import numpy as np
from world import DAY, PARTNER
from partner_model import TELLING_OFF, NO_REACTION

# Hand-written prior, used only by earlier versions: two ways of withdrawing, with the probability of each
# reaction (good, bad, none).
SCAFFOLD = {"silence": (0.03, 0.02, 0.95), "anger": (0.03, 0.82, 0.15)}
# A regime is named after the reaction (good, bad, none) that increased most, if its share is at least
# TAKES_OVER. Otherwise it is "other".
PHASE_NAMES = ("warmth", "anger", "silence")
TAKES_OVER = 0.75
REGIME_EVENT = {
    "silence": ("went silent", "sadness", -0.9),
    "anger": ("got angry", "guilt", -0.8),
    "warmth": ("warmed up", "joy", 0.8),
    "other": ("changed with me", "puzzlement", 0.0),
    "usual": ("came back", "joy", 1.0),
}
# Event, emotion and value at the end of these regimes. Only the end of a silence is described as the partner
# having come back.
PHASE_END = {
    "anger": ("is as before", "relief", 0.6),
    "warmth": ("is as before", "sadness", -0.4),
    "other": ("is as before", "puzzlement", 0.0),
}
BAD_PHASES = ("silence", "anger")
# Log Bayes factor required for a kind of regime never lived and for a known kind, which is recognised sooner;
# probability at which a regime is taken to be over.
REGIME_THRESHOLD, KNOWN_THRESHOLD, RETURN_THRESHOLD = math.log(1000), math.log(100), 0.75


def urn(c):
    """Return the log marginal likelihood of the counts `c`, with nothing known about their distribution.

    The prior count of each outcome is 1/2. The computation is the same as in time_scales.py.
    """
    k = len(c)
    return (
        sum(math.lgamma(x + 0.5) - math.lgamma(0.5) for x in c)
        + math.lgamma(0.5 * k)
        - math.lgamma(0.5 * k + sum(c))
    )


class Regime:
    __slots__ = ("id", "kind", "beginning", "end", "noticed")

    def __init__(self, id, kind, beginning):
        self.id, self.kind, self.beginning, self.end, self.noticed = id, kind, beginning, None, beginning


class Regimes:
    def _init_regimes(self):
        self.with_scaffold = "two ways" in self.also
        self.signs = []
        self.phase_counts = [[0.0] * 3, [0.0] * 2]
        self.current_regime = Regime(0, "usual", 0)
        self.all_regimes = [self.current_regime]
        self.good_count, self.bad_count, self.answer_count = 1.6, 0.6, 4.0
        self.suspicion = {}
        self.phase_tone = 0.0
        self.lasted = collections.defaultdict(list)
        self.p_end, self.seen_once = 0.0, 0
        self.arrivals = []

    def _usual_likelihood(self, x):
        """Return the probability of each reaction (good, bad, none) to situation `x` in the usual regime.

        It is the mean of what the partner model predicts for `x` and the usual frequencies, with a minimum of
        0.04 before normalisation. The absence of a reaction is therefore surprising only where one was
        expected.
        """
        p = [float(v[0]) for v in self.beliefs.reaction_probabilities(x[None])]
        b, m = self.good_count / self.answer_count, self.bad_count / self.answer_count
        r = [max(0.04, 0.5 * a + 0.5 * z) for a, z in zip(p, (b, m, 1 - b - m))]
        return [v / sum(r) for v in r]

    def _refit_baseline(self):
        """Count the usual reactions of the partner again, from the acts of the usual regime only.

        The acts that went unanswered between the beginning of a silence and its detection belong to the new
        regime.
        """
        self.good_count, self.bad_count, self.answer_count = 1.6, 0.6, 4.0
        for m in self.episodes:
            if m.kind == "act" and m.regime == "usual" and not m.extra["later"] and not m.extra["doubt"]:
                y = m.extra["y"]
                self._count_response(2 if m.extra["reaction"] is None else 0 if y > 0 else 1)

    def _count_response(self, c):
        self.answer_count = 0.98 * self.answer_count + 1
        self.bad_count = 0.98 * self.bad_count + (c == 1)
        self.good_count = 0.98 * self.good_count + (c == 0)

    def partner_listening(self):
        """Return how much talking to the partner is worth now, from 0 to 1.

        It is 1 in the usual regime. In another regime it is p + (1 - p) s, where p is the probability that
        the regime is over and s the value of `still_listens` (earlier versions: p alone). Goals that involve
        the partner are kept during the regime.
        """
        if self.current_regime.kind == "usual":
            return 1.0
        p = self.ended()
        return p if self.with_scaffold else p + (1 - p) * self.still_listens()

    def _expected_in_phase(self):
        """Return the probability of each reaction in the current regime (prior count of 1/2 for each)."""
        c = self.phase_counts[0]
        return [(x + 0.5) / (sum(c) + 1.5) for x in c]

    def still_listens(self):
        """Return the rate of good reactions in this regime relative to the usual one, at most 1."""
        return min(1.0, self._expected_in_phase()[0] / max(0.05, self.good_count / self.answer_count))

    def _update_regime(self, t, x, c):
        """Update the regime with one more reaction, at minute `t` and in situation `x`.

        `c` is 0 for a good reaction, 1 for a bad one and 2 for none.
        """
        now = self.current_regime.kind
        ps = self._usual_likelihood(x)
        P = ps[c]
        if "regimes" in self.without or "story" in self.without:
            return
        if now == "usual":
            self._count_response(c)
            if not self.with_scaffold:
                self._another_phase((t, 0, c, 1.0, math.log(P), ps))
                return
            for kind in SCAFFOLD:
                if self._add_evidence(kind, math.log(SCAFFOLD[kind][c]) - math.log(P), t):
                    return
        elif self.with_scaffold:
            self._maybe_over(P, SCAFFOLD[now][c], t)
        else:
            Q = self._expected_in_phase()[c]
            self.phase_counts[0][c] += 1
            self._maybe_over(P, Q, t)

    def _another_phase(self, sign):
        """Add an observation and test whether the usual regime has ended, and since when.

        Every possible beginning within the last 60 observations is considered. The observations from there on
        are compared under a regime with unknown frequencies (`urn`) and under the usual regime, and the
        beginning with the most evidence is taken. No regime starts within three days of the last change or
        while `answer_count` is below 12. Return whether a new regime started.

        `sign` is (minute, source, outcome, weight, log-probability in the usual regime, usual probabilities
        of the reactions). The source is 0 for a reaction and 1 for a question that was expected from the
        partner.
        """
        self.signs = (self.signs + [sign])[-60:]
        if sign[0] - self.current_regime.beginning < 3 * DAY or self.answer_count < 12:
            return False
        r, a, e, L, best = [0.0] * 3, [0.0] * 2, [0.0] * 3, 0.0, None
        for t, sender, came, g, lp, ps in reversed(self.signs):
            if sender == 0:
                r[came] += 1
                e = [x + p for x, p in zip(e, ps)]
            else:
                a[0 if came else 1] += g
            L += lp
            S = urn(r) + urn(a) - L
            if best is None or S > best[0]:
                best = (S, t, list(r), list(a), list(e))
        S, t0, r, a, e = best
        k = max(range(3), key=lambda j: r[j] - e[j])
        kind = PHASE_NAMES[k] if (r[k] + 0.5) / (sum(r) + 1.5) >= TAKES_OVER else "other"
        if S <= (KNOWN_THRESHOLD if self.lasted[kind] else REGIME_THRESHOLD):
            return False
        self.phase_counts = [r, a]
        self._turn_regime(kind, t0)
        return True

    def _add_evidence(self, kind, how_much, t):
        """Accumulate evidence for or against a regime of the given kind; used only by earlier versions.

        The sum restarts when it falls to zero, and a regime starts when it exceeds the threshold. Return
        whether a new regime started.
        """
        if t - self.current_regime.beginning < 3 * DAY or self.answer_count < 12:
            return False
        S, t0 = self.suspicion.get(kind, (0.0, None))
        S += how_much
        self.suspicion[kind] = (S, t0 if t0 is not None else t) if S > 0 else (0.0, None)
        if S <= (KNOWN_THRESHOLD if self.lasted[kind] else REGIME_THRESHOLD):
            return False
        self._turn_regime(kind, self.suspicion[kind][1])
        return True

    def _maybe_over(self, P, Q, t):
        """Update the probability that the current regime is over, given one more observation.

        `P` and `Q` are the probabilities of the observation in the usual regime and in the current one. The
        usual regime is restored when the result exceeds RETURN_THRESHOLD.
        """
        p = self.ended()
        a, b = p * P, (1 - p) * Q
        self.p_end = a / (a + b)
        if self.p_end > RETURN_THRESHOLD:
            self._turn_regime("usual", t)

    def _heard_a_question(self, f, i):
        """Use an expected question of the partner, asked or not, as evidence about the regime.

        The partner usually asks a question on arriving. `f` is the thread that waited for it and `i` the
        event that closed the thread, or None if the time went by. The absence of the question is evidence of
        withdrawal.
        """
        k = next((k for k, x in enumerate(f.children) if self.unit_name(x[0]) == (PARTNER, "asked")), None)
        if k is None or "regimes" in self.without or "story" in self.without:
            return
        a = self.phase_counts[1]
        q = SCAFFOLD["silence"][0] if self.with_scaffold else (a[0] + 0.5) / (sum(a) + 1)
        p, G, pr = f.children[k][1:]
        came = i is not None and self.graph.occurrences[i][1] == f.children[k][0]
        g = (
            1.0
            if came
            else float(
                G[
                    min(
                        max(
                            (self.presence_minutes - f.presence_minutes_at_open) if pr else (self.t - f.t0), 0
                        ),
                        120,
                    )
                ]
            )
        )
        s, n = 2 * p, 2.0
        # The usual rate of questions is estimated from the visits outside other regimes, so that a silence
        # does not change it.
        for t, v, h in self.arrivals:
            if not any(
                c.kind != "usual" and c.beginning <= t and (c.end is None or t < c.end)
                for c in self.all_regimes
            ):
                s, n = 0.98 * s + v, 0.98 * n + h
        p = min(0.95, s / n)
        self.arrivals.append((f.t0, came, g))
        if self.with_scaffold and p <= q:
            return
        P, Q = (p, q) if came else (1 - p * g, 1 - q * g)  # an absence counts only for the time available
        if not self.with_scaffold:
            if self.current_regime.kind == "usual":
                self._another_phase((self.t, 1, came, 1.0 if came else g, math.log(max(1e-6, P)), None))
            else:
                a[0 if came else 1] += 1.0 if came else g
                self._maybe_over(P, Q, self.t)
        elif self.current_regime.kind == "usual":
            self._add_evidence("silence", math.log(Q) - math.log(P), self.t)
        elif self.current_regime.kind == "silence":
            self._maybe_over(P, Q, self.t)

    def _turn_regime(self, kind, t0):
        """Start a regime of the given kind at minute `t0`, and store the change as a turning point.

        The episodes since `t0` are assigned to the new regime, and the partner model is refitted.
        """
        old = self.current_regime
        old.end = t0
        self.suspicion = {}
        self.signs = []
        if old.kind != "usual":
            self.lasted[old.kind].append((t0 - old.beginning) / DAY)
        self.phase_tone = (
            0.0
            if kind == "usual"
            else {"silence": -0.25, "anger": -0.7}[kind]
            if self.with_scaffold
            else sum(p * v for p, v in zip(self._expected_in_phase(), (1.0, TELLING_OFF, NO_REACTION)))
        )
        self.current_regime = Regime(len(self.all_regimes), kind, t0)
        self.current_regime.noticed = self.t
        self.p_end, self.seen_once = 0.0, self.t
        self.all_regimes.append(self.current_regime)
        for m in reversed(self.episodes):
            if m.t < t0:
                break
            m.regime = kind
        if old.kind == "usual":
            self._refit_baseline()
        o, s, v = (
            PHASE_END[old.kind]
            if kind == "usual" and old.kind in PHASE_END and not self.with_scaffold
            else REGIME_EVENT[kind]
        )
        self.store(
            "lived",
            1.2,
            kind="turning point",
            facts=[(t0, PARTNER, o)],
            feel=self.feel(s, abs(v), v, PARTNER),
            valence=v,
            extra={"from": old.kind, "into": kind, "lasted": round((t0 - old.beginning) / DAY, 1)},
        )
        self.refit_beliefs()

    def ended(self):
        """Return the probability that the current regime is over; it is 0 in the usual regime.

        It grows with the days, and each attempt without an answer reduces it (`_maybe_over`). If regimes of
        this kind have ended before, their remembered durations determine how fast it grows. Otherwise the
        duration is unknown. Each call updates the stored probability.
        """
        if self.current_regime.kind == "usual":
            return 0.0
        ds = self.lasted[self.current_regime.kind]
        d0, d = (max(1e-3, (x - self.current_regime.beginning) / DAY) for x in (self.seen_once, self.t))
        self.seen_once = self.t
        if ds:
            mean_log_length = float(np.mean(np.log(np.maximum(ds, 0.2))))
            S = lambda x: 0.5 * math.erfc(
                (math.log(x) - mean_log_length) / 0.35 / math.sqrt(2)
            ) + 0.02 * math.exp(-x / 5)
        elif self.with_scaffold:
            S = lambda x: math.exp(-x / 2.5)
        # Unknown duration: the longer the regime has lasted, the longer it is expected to last.
        else:
            S = lambda x: 1 / (1 + x)
        self.p_end = 1 - (1 - self.p_end) * S(d) / max(S(d0), 1e-12)
        return self.p_end
