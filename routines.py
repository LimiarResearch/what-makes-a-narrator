"""Routines: regularities at the scale of the hour of the day and of the week.

The event graph learns what follows what within minutes. A routine is slower: "at this hour, when you leave
you do not come back"; "there are days when you do not come". The agent does not assume that the hour matters
or that days have a cycle. It uses only what has proved informative:

- Hour: for each event, accumulated evidence compares two predictions of how it ends, one that ignores the
  hour and one that uses it. Until the second is clearly ahead, the expectation is the same at any hour.
- Days: whether the partner came on each day is explained by cycles of one to ten days. Each length is
  weighted by how well it explains the days lived so far, and the prediction for the coming days averages over
  all of them. That weeks exist is not given.
"""

import collections, math
import numpy as np
from world import DAY, PARTNER

HOUR_THRESHOLD = math.log(20)  # evidence (log-likelihood ratio) required before the hour is used
MAX_CYCLE = 10  # longest cycle considered, in days


class Routines:
    def _init_routines(self):
        self.endings = {}
        self.hour_informs = collections.defaultdict(float)

    # --- The hour ---

    def _how_it_ends(self, u, endings_seen, t):
        """Estimate how often event `u` had each ending, first ignoring the hour and then using it.

        Past occurrences are weighted by recency, with a time constant of 14 days, and in the second estimate
        also by a Gaussian of their distance in the hour of the day, with a standard deviation of one hour.
        Return None if there are fewer than five.
        """
        a = self.endings.get(u, ())
        if len(a) < 5:
            return None
        q = np.array([x[0] for x in a])
        recent_weight = np.exp(-(t - q) / DAY / 14)
        h = np.abs(t - q) % DAY
        h = np.minimum(h, DAY - h) / 60
        near = recent_weight * np.exp(-h ** 2 / 2)
        went = np.array([[x[1] == f for f in endings_seen] for x in a], float)
        g = (recent_weight @ went + 1 / len(endings_seen)) / (recent_weight.sum() + 1)
        return g, (near @ went + 2 * g) / (near.sum() + 2)

    def _at_this_hour(self, u, fs):
        """Return the consequences expected of event `u`, adjusted to the hour if it is informative."""
        r = (
            self._how_it_ends(u, [v for v, _, _ in fs] + [None], self.t)
            if self.hour_informs[u] > HOUR_THRESHOLD and "routines" not in self.without
            else None
        )
        return (
            fs if r is None else [(v, min(0.99, p * r[1][k] / r[0][k]), g) for k, (v, p, g) in enumerate(fs)]
        )

    def _ended_this_way(self, f, v):
        """Store that thread `f` ended with `v`, and update the evidence that the hour is informative.

        The evidence is the log ratio of the probabilities of this ending with and without the hour.
        """
        endings_seen = [x[0] for x in f.children] + [None]
        v = v if v in endings_seen else None
        r = self._how_it_ends(f.u, endings_seen, f.t0)
        if r:
            k = endings_seen.index(v)
            self.hour_informs[f.u] += math.log(r[1][k] / r[0][k])
        self.endings.setdefault(f.u, collections.deque(maxlen=80)).append((f.t0, v))

    # --- The days ---

    def _days_partner_came(self):
        u = self.graph.unit_index.get((PARTNER, "arrived"))
        return {t // DAY for t, _ in self.graph.times[u]} if u is not None else set()

    def _cycles(self):
        """Return, for each cycle length, its weight and the days with and without a visit of the partner.

        The weight is the posterior probability of the length given the days lived. The days are counted for
        each position in the cycle.
        """
        came = self._days_partner_came()
        today = self.woke_at // DAY
        days = today + (today in came or self.night_cache)
        out = []
        for n in range(1, MAX_CYCLE + 1 if "routines" not in self.without else 2):
            yes, no = np.zeros(n), np.zeros(n)
            for d in range(days):
                yes[d % n] += d in came
                no[d % n] += d not in came
            out.append(
                (
                    sum(
                        math.lgamma(s + 0.5)
                        + math.lgamma(x + 0.5)
                        - math.lgamma(s + x + 1)
                        - math.log(math.pi)
                        for s, x in zip(yes, no)
                    )
                    + math.log(0.5 if n == 1 else 0.5 / (MAX_CYCLE - 1)),
                    n,
                    yes,
                    no,
                )
            )
        m = max(x[0] for x in out)
        z = sum(math.exp(x[0] - m) for x in out)
        return [(math.exp(x[0] - m) / z, *x[1:]) for x in out]

    def partner_comes(self, from_here=1):
        """Return the probability that the partner comes `from_here` days from now.

        Today starts when the agent woke up, and tomorrow is the day of its next awakening.
        """
        d = self.woke_at // DAY + from_here
        return float(sum(w * (s[d % n] + 0.5) / (s[d % n] + x[d % n] + 1) for w, n, s, x in self._cycles()))

    def days_until(self, how_many_times):
        """Return in how many days the partner should have come that many times (at most MAX_CYCLE)."""
        k = 0
        while how_many_times > 0 and k < MAX_CYCLE:
            k += 1
            how_many_times -= self.partner_comes(k) > 0.5
        return k

    def tomorrow(self):
        """Return the statement that the partner will or will not come tomorrow, or None.

        It is made only when the prediction is almost certain and differs from what happened today.
        """
        p = self.partner_comes()
        return (
            ("will_come" if p > 0.5 else "will_not_come", PARTNER)
            if abs(p - 0.5) > 0.35 and (p > 0.5) != (self.woke_at // DAY in self._days_partner_came())
            else None
        )
