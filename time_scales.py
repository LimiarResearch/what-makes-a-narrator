"""Time scales: episodes made of episodes, from the day to the phase and the life.

The lowest level holds single episodes, such as a wait that ended or something that was said. A day is made of
episodes, a phase of days and a life of phases. Each level is an episode like the others: it is composed from
the level below, keeps links to its parts and fades at its own pace. Retrieving an episode also retrieves,
more weakly, the day and the phase that contain it, so higher levels are retrieved more often and last longer.
How long each level lasts is not set by hand.

- day: the narrative of the day, composed before sleeping (nightly.py).
- phase: a run of similar days. When the recent days stop fitting the current phase for more than a day (which
  services are present, whether the partner comes, how the partner reacts, how the agent speaks), a new phase
  starts. It is named after the feature that changed most.
- life: the phases and the changes from one to the next (life_story.py). Each phase also keeps the episode
  that ruled it, which is not the strongest one but the one that was most often the reason for the agent's
  acts.

The self-model has three levels as well: today, the recent days and a long period. Each follows the one below
more slowly. A change in the agent shows as a lower level that moves away and a higher one that follows.
"""

import collections, math
import numpy as np
from world import DAY, ME, MIRROR, PARTNER
from recorded_names import in_order

REGIME_THRESHOLD = math.log(100)  # log Bayes factor required to start a new phase
MANNERS = ("warning", "as lived", "fiction", "lie")
LEVEL_DAYS = (1.0, 4.0, 16.0)  # time constant of each level of the self-model, in days
# Number of independent utterances to which a whole day is equivalent. The utterances of one day are not
# independent, because they follow from the same nightly beliefs.
UTTERANCES_PER_DAY = 2.5


class Phase:
    """An open phase: its start, its cause, its turning point, and the ids and the profiles of its days."""

    def __init__(self, since, cause=None, turning_point=None):
        self.since, self.cause_of, self.turning_point, self.days, self.profiles, self.changed = (
            since, cause, turning_point, [], [], None
        )


class TimeScales:
    def _init_time_scales(self):
        self.phase = Phase(0, ("i was born", None))
        self.phases, self.days = [], []
        self.self_levels = [dict() for _ in LEVEL_DAYS]
        self.changed_because, self.changed_from = {}, {}

    # --- The day as an episode ---

    def _close_day(self, h):
        peak_episode = next((self.episodes[i] for p, i in h.parts if p == "apex"), None)
        today = [m for m in self.episodes[-500:] if m.t >= self.woke_at]
        d = self.store(
            "lived",
            0.4 + 0.6 * min(1.0, self.weight(peak_episode) if peak_episode else 0.0) + 0.2 * abs(h.valence),
            t=h.since,
            kind="day",
            level=1,
            facts=list(peak_episode.facts) if peak_episode else [],
            feel=peak_episode.feel if peak_episode else None,
            valence=h.valence,
            contained=[i for _, i in h.parts],
            extra={"story": h, "until": self.t},
        )
        for m in today:
            if m.id != d.id:
                m.part_of = d.id
        self._count_shapes(today)
        self.days.append(d.id)
        self._update_self_levels(h)
        self._likelihood_of_today(d, self._day_profile(h))
        return d

    def _day_profile(self, h):
        """Return the features by which today is compared with other days.

        They are the services present, whether the partner came, the manners of speaking of the agent and
        whether its utterances were well received. The day starts where the previous one ended, so that what
        was heard during sleep is included.
        """
        yesterday = self.episodes[self.days[-2]].extra["until"] if len(self.days) > 1 else h.since
        who = {
            self.unit_name(u)[0]
            for _, u, _ in self._events_since(yesterday)
            if self.unit_name(u)[1] not in ("moved out", "moved in")
        }
        day_acts = [a for a in self.acts[-80:] if a["t"] >= h.since]
        return {
            "who": who - {PARTNER, ME, MIRROR, "clock"},
            "came": PARTNER in who,
            "manner": collections.Counter(self._manner_of(a["how"]) for a in day_acts),
            "tone": collections.Counter("well" if (a["tone"] or 0) > 0 else "not" for a in day_acts),
        }

    def _events_since(self, t):
        for k in range(len(self.graph.occurrences) - 1, -1, -1):
            if self.graph.occurrences[k][0] < t:
                break
            yield self.graph.occurrences[k]

    # --- Detection of a new phase ---

    @staticmethod
    def _log_bayes_factor(c, d):
        """Return the log Bayes factor of the new days having a distribution of their own.

        The alternative is that they share the distribution of the previous days. `c` and `d` are the counts
        of each possible outcome in the new days and in the previous ones. The model is a
        Dirichlet-multinomial with a prior count of 1/2 for each outcome.
        """

        def log_evidence(c, d):
            n, k = sum(d), len(c)
            return (
                sum(math.lgamma(x + 0.5 + y) - math.lgamma(0.5 + y) for x, y in zip(c, d))
                + math.lgamma(0.5 * k + n)
                - math.lgamma(0.5 * k + n + sum(c))
            )
        return log_evidence(c, [0] * len(c)) - log_evidence(c, d)

    def _is_another_life(self, before, new_ones):
        """Return the evidence that the new days belong to a new phase, in total and by feature.

        Not every feature has to change: the prior probability that a feature changes is 0.2.
        """
        r = {}
        count = lambda ps, f: [sum(1 for x in ps if f(x)), sum(1 for x in ps if not f(x))]
        ca, cn = ([x for x in ps if x["came"]] for ps in (before, new_ones))
        r[("came",)] = self._log_bayes_factor(
            count(new_ones, lambda x: x["came"]), count(before, lambda x: x["came"])
        )
        if len(ca) >= 2 and len(cn) >= 2:
            for q in in_order({a for x in ca + cn for a in x["who"]}):
                r[("who", q)] = self._log_bayes_factor(
                    count(cn, lambda x: q in x["who"]), count(ca, lambda x: q in x["who"])
                )
        # The utterances of one day count together as at most UTTERANCES_PER_DAY.
        count = lambda x, feature, k: x[feature][k] * min(
            1.0, UTTERANCES_PER_DAY / max(1, sum(x[feature].values()))
        )
        for feature, ks in (("manner", MANNERS), ("tone", ("well", "not"))):
            r[(feature,)] = self._log_bayes_factor(
                *([sum(count(x, feature, k) for x in ps) for k in ks] for ps in (new_ones, before))
            )
        r = {k: math.log(0.2 * math.exp(min(50.0, v)) + 0.8) for k, v in r.items()}
        return sum(r.values()), r

    def _likelihood_of_today(self, d, p):
        """Add today to the open phase, and start a new phase if there is evidence for one.

        `d` is the episode of the day and `p` its profile.
        """
        f = self.phase
        f.days.append(d.id)
        f.profiles.append(p)
        n = len(f.days)
        self._review_days(f)
        turns = [
            m
            for m in self.episodes[-500:]
            if m.kind == "turning point" and m.t >= self.woke_at and "phases" not in self.without
        ]
        for turned_at in turns:  # change of the partner already detected today, with its estimated start
            f = self.phase
            t0, o = turned_at.facts[-1][0], turned_at.facts[-1][2]
            k = next(
                (k for k, i in enumerate(f.days) if self.episodes[i].extra["until"] > t0), len(f.days) - 1
            )
            if k > 0:
                self._turn_phase(k, ("partner", o), turned_at.id)
            else:
                f.cause_of, f.turning_point = ("partner", o), turned_at.id
        if turns or "phases" in self.without:
            return
        xs = [
            (*self._is_another_life(f.profiles[:k], f.profiles[k:]), k) for k in range(max(2, n - 10), n - 1)
        ]
        x = max(xs, key=lambda z: z[0], default=None)
        # The phase starts on the day at which the evidence of the feature that names it is highest.
        if x and x[0] > REGIME_THRESHOLD:
            feature = max(
                x[1],
                key=lambda k: (
                    round(x[1][k], 6), self._how_much_i_remember_of(k[1]) if k[0] == "who" else 0.0
                ),
            )
            self._turn_phase(max(xs, key=lambda z: z[1].get(feature, -math.inf))[2], feature, None)

    def _how_much_i_remember_of(self, q):
        """Return the total strength of the remembered episodes that involve service `q`.

        It breaks the tie when several services leave or arrive on the same day.
        """
        return sum(
            self.strength(m) for m in self.episodes if m.level == 0 and any(f[1] == q for f in m.facts)
        )

    def _turn_phase(self, k, cause, turning_point):
        """End the open phase at its day `k` and start a new one on that day.

        The phase that ended becomes an episode, and the new one is named after `cause`, the feature that
        changed most. The life story is then told again, and a life project may be formed.
        """
        f = self.phase
        newborn = Phase(self.episodes[f.days[k]].t, cause, turning_point)
        newborn.days, newborn.profiles = f.days[k:], f.profiles[k:]
        f.days, f.profiles = f.days[:k], f.profiles[:k]
        if cause[0] in ("came", "who"):
            has = lambda ps: np.mean(
                [
                    (cause[1] in x["who"]) if cause[0] == "who" else x["came"]
                    for x in ps
                    if x["came"] or cause[0] == "came"
                ]
                or [0]
            )
            newborn.cause_of = cause + (bool(has(newborn.profiles) > has(f.profiles)),)
        newborn.changed = self._why_i_changed(f.since, newborn.since)
        m = self._close_phase(f, newborn.since, newborn.cause_of)
        self.phase = newborn
        if m is not None and "story" not in self.without:
            self._retell_life()
            self._form_life_project(m)

    def _close_phase(self, f, until, ended_because=None):
        day_episodes = [self.episodes[i] for i in f.days]
        if not day_episodes:
            return None
        ruling = self._ruling_episode(f.since, until)
        landmark = self._landmark(f)
        best_ones = sorted(day_episodes, key=lambda m: -self.weight(m))[:4]
        contained = [m.id for m in sorted(best_ones, key=lambda m: m.t)]
        peak_episode = best_ones[0]
        m = self.store(
            "lived",
            0.7 + 0.1 * min(5, len(day_episodes)),
            t=f.since,
            kind="phase",
            level=2,
            facts=list(peak_episode.facts),
            feel=peak_episode.feel,
            valence=float(np.mean([x.valence for x in day_episodes])),
            contained=contained,
            extra={
                "until": until,
                "cause": f.cause_of,
                "ended_because": ended_because,
                "landmark": landmark,
                "rules": ruling,
                "changed": f.changed,
                "days": len(day_episodes),
                "overall": list(f.days),
                "self_model": self._mean_self(f.since, until),
                "who": self._who_lived_here(f.profiles),
            },
        )
        m.last_retrieved = self.t
        for x in day_episodes:
            x.part_of = m.id
        self.phases.append(m.id)
        return m

    def _landmark(self, f):
        """Return the id of the episode that marks the start of phase `f`, or None.

        It is the moment at which the agent noticed the change, if it did. For a phase named after a service,
        it is the arrival or departure of that service. Otherwise it is the strongest episode from 12 hours
        before the start to 24 hours after it, in which turning points and landmarks count three times.
        """
        if f.turning_point is not None:
            return f.turning_point
        if f.cause_of[0] == "who":
            o = "moved in" if f.cause_of[2] else "moved out"
            return next(
                (
                    m.id
                    for m in self.episodes
                    if f.since - DAY // 2 <= m.t < f.since + DAY
                    and m.facts
                    and tuple(m.facts[-1][1:]) == (f.cause_of[1], o)
                    and self.judge_source(m) == "lived"
                ),
                None,
            )
        ms = [
            m
            for m in self.episodes
            if f.since - DAY // 2 <= m.t < f.since + DAY
            and m.kind in ("turning point", "landmark", "found out", "thread")
        ]
        return (
            max(ms, key=lambda m: self.strength(m) * (3 if m.kind in ("turning point", "landmark") else 1)).id
            if ms
            else None
        )

    def _ruling_episode(self, since, until):
        """Return the episode that was most often the reason for the agent's acts in a period, or None.

        The result is its id, its share of the acts that have an episode as their reason, and the number of
        such acts. At least five such acts, three of them with this reason, are required.
        """
        c = collections.Counter()
        for a in self.acts:
            if since <= a["t"] < until and a["cause"][2] is not None:
                c[a["cause"][2]] += 1
        t = sum(c.values())
        i, n = max(c.items(), key=lambda z: z[1], default=(None, 0))
        return (i, round(n / t, 2), t) if t >= 5 and n >= 3 else None

    def _review_days(self, f):
        """Search again for the reason of a change of manner during the first seven days of a phase.

        A change is not always detected on the day it happens. The search is repeated while the main manner of
        the agent is not the one for which a reason was found.
        """
        z = self.main_manner(self._mean_self(f.since, self.t + 1))
        if self.phases and len(f.days) <= 7 and z and self.changed_from.get(f.since, (None, None))[1] != z:
            i = self._why_i_changed(self.episodes[self.phases[-1]].t, f.since)
            f.changed = i if i is not None else f.changed

    def _why_i_changed(self, before, since):
        """Return the id of the episode that explains a change of main manner between two phases, or None.

        The reason is a habit and not a single episode. The remembered acts of the previous phase are grouped
        by manner and outcome, for example the fictions at which the partner laughed. The habit that
        contributed most to the preference for the new manner over the old one is the reason, and the episode
        returned is the one of that habit with the largest contribution. No reason is given if the
        contribution is below 0.05 or below twice that of random exploration.
        """
        a, b = ([x for x in self.acts if d <= x["t"] < z] for d, z in ((before, since), (since, self.t + 1)))
        old_manner, new_manner = (
            max(MANNERS, key=lambda k: sum(self._manner_of(x["how"]) == k for x in xs))
            if len(xs) >= 3
            else None
            for xs in (a, b)
        )
        if not old_manner or not new_manner or old_manner == new_manner:
            return None
        c = collections.defaultdict(list)
        new_choices, old_choices = (
            np.array([x["x"] for x in xs if self._manner_of(x["how"]) == j])
            for xs, j in ((b, new_manner), (a, old_manner))
        )
        for i, p in self.beliefs.what_changed(new_choices, old_choices):
            if before <= self.episodes[i].t < since + DAY // 2:
                c[self._habit_of(self.episodes[i])].append((p, i))
        k = max(c, key=lambda k: sum(p for p, _ in c[k]), default=None)
        g = sum(p for p, _ in c[k]) if k else 0.0
        i_explored = self.beliefs.how_much_exploration(new_choices, old_choices, (self.t - since) // DAY + 1)
        if g < max(0.05, 2 * i_explored):
            return None
        self.changed_from[since] = (old_manner, new_manner)
        self.changed_because[since] = (k, len(c[k]), round(g, 2), round(i_explored, 2))
        return max(c[k])[1]

    def _habit_of(self, m):
        """Return the habit to which an act belongs: its manner and the reaction that followed."""
        return self._manner_of(m.extra["how"]), m.extra["reaction"] or "nothing"

    # --- The self-model at three time scales ---

    @staticmethod
    def _manner_of(how):
        return {"confabulation": "as lived", "altered memory": "as lived"}.get(how, how)

    def _update_self_levels(self, h):
        """Update the share of each manner of speaking at the three levels of the self-model.

        Each level follows the one below with its own time constant (LEVEL_DAYS). A day without acts changes
        nothing, and one with fewer than six acts weighs less.
        """
        day_acts = [self._manner_of(a["how"]) for a in self.acts[-80:] if a["t"] >= h.since]
        if not day_acts or "self_idea" in self.without:
            return
        n = len(day_acts)
        x = {k: day_acts.count(k) / n for k in MANNERS}
        weight = min(1.0, n / 6)
        for k, step in enumerate(LEVEL_DAYS):
            y = self.self_levels[k]
            g = weight / min(step, 1 + len(self.days))
            self.self_levels[k] = x = (
                {j: y.get(j, x[j]) + g * (x[j] - y.get(j, x[j])) for j in MANNERS} if y else dict(x)
            )

    def _mean_self(self, since, until):
        c = collections.Counter(
            self._manner_of(a["how"])
            for a in self.acts
            if since <= a["t"] < until and "self_idea" not in self.without
        )
        t = sum(c.values())
        return {k: round(c[k] / t, 2) for k in MANNERS} if t else {}

    # --- The life ---

    def told_life(self):
        """Return the phases in order: the episodes of those that ended, and the open one."""
        return [self.episodes[i] for i in self.phases] + [self.phase]

    def upper_level(self, m):
        return self.episodes[m.part_of] if m.part_of is not None else None

    def lower_part(self, m):
        """Return the part of episode `m` with the highest salience, or None if it has no parts."""
        ms = [self.episodes[i] for i in m.contained or ()]
        return max(ms, key=self._salience) if ms else None
