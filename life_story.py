"""The life story: a narrative of the whole life, composed from memory each time a phase ends.

It does for the life what nightly.py does for the day. Not every episode enters. The story is organised by the
turning points, which are the changes from one phase to the next: a service that arrived or left, the partner
going silent or coming back, the agent changing its manner of speaking. They are weighted by how much they
changed what the agent does and how its days go, and by how well the phases are still remembered.

What enters the story is strengthened and what is left out fades sooner. Each version therefore starts from
the previous one, and the life story stabilises.

The story also changes behaviour. At night, what was negative during the day becomes a goal for the next one.
In the same way, from what was negative in a phase, or from what was positive and little used, the agent forms
a self-directed goal, called a life project: to drop a manner of speaking or to use it more. The project
competes for the workspace and weighs a little in every choice. After some days the agent evaluates whether it
was achieved, and the result enters the story.
"""

import collections, math
import numpy as np
from world import DAY, ME, PARTNER
from time_scales import MANNERS
from recorded_names import in_order
from partner_model import IX
from appraisal import TONES

# Traits of its own speech that the agent may want to drop; the same ones as in the nightly goals.
HURTING_TRAITS = ("is lie", "told this today", "spoke recently", "spoke a lot", "is fiction")
# The event by which the agent refers to each manner or trait when it speaks about itself.
MANNER_AS_EVENT = {
    "is lie": "lied",
    "is fiction": "made up a story",
    "spoke a lot": "talked too much",
    "told this today": "repeated",
    "spoke recently": "insisted",
    "as lived": "told",
    "warning": "warned",
}
PROJECT_DAYS = 10  # days after which a project that was not achieved is given up


class LifeStory:
    def _init_life_story(self):
        # Id of the episode of the whole life; each version of the life story; the life projects.
        self.life_episode = None
        self.life_tellings = []
        self.projects = []

    # --- Turning points ---

    def _how_it_was(self, f):
        """Return a summary of a phase, ended or open.

        It holds the self-model, the mean value of the days, the services present, the start and the end, the
        cause and the episodes that explain the phase.
        """
        # The explanation of a change of manner is kept only if it is about the main manner of this phase.
        r = self._used_to_be(f)
        r["changed"] = (
            r["changed"]
            if self.changed_from.get(r["since"], (None, None))[1] == self.main_manner(r["self_model"])
            else None
        )
        return r

    def _used_to_be(self, f):
        if hasattr(f, "extra"):
            x = f.extra
            return {
                "self_model": x["self_model"],
                "valence": f.valence,
                "who": x["who"],
                "since": f.t,
                "until": x["until"],
                "cause": x["cause"],
                "landmark": x["landmark"],
                "rules": x["rules"],
                "changed": x["changed"],
                "strength_left": self.strength(f),
            }
        day_episodes = [self.episodes[i] for i in f.days]
        return {
            "self_model": self._mean_self(f.since, self.t + 1),
            "valence": float(np.mean([d.valence for d in day_episodes])) if day_episodes else 0.0,
            "who": self._who_lived_here(f.profiles),
            "since": f.since,
            "until": self.t,
            "cause": f.cause_of,
            "landmark": self._landmark(f),
            "rules": self._ruling_episode(f.since, self.t + 1),
            "changed": f.changed,
            "strength_left": 1.0,
        }

    @staticmethod
    def _who_lived_here(ps):
        n = len(ps)
        return (
            in_order(
                q for q in set().union(*(p["who"] for p in ps)) if sum(q in p["who"] for p in ps) >= 0.5 * n
            )
            if ps
            else []
        )

    def turning_points(self):
        """Return the change from each phase to the next, as (weight, summary before, summary after).

        The weight is the size of the change (in the manners of speaking, in the value of the days, and
        whether the partner caused it) times the strength of the memory of the phase less well remembered.
        """
        fs = [self._how_it_was(f) for f in self.told_life()]
        out = []
        for a, b in zip(fs, fs[1:]):
            changed = (
                0.5 * sum(
                    abs(a["self_model"].get(k, 0.0) - b["self_model"].get(k, 0.0)) for k in MANNERS
                ) * bool(a["self_model"] and b["self_model"])
                + abs(a["valence"] - b["valence"])
                + 0.5 * (b["cause"][0] == "partner")
            )
            out.append((changed * min(a["strength_left"], b["strength_left"]), a, b))
        return out

    def life_landmarks(self, already=()):
        """Return episodes that belong to the life story without having changed the life.

        They are the agent recognising itself in the mirror, the long stories that it finished, and the scene
        more than a week old that still has the greatest weight.
        """
        ms = [
            m
            for m in self.episodes
            if (m.kind == "landmark" and m.extra.get("is_me") or m.kind == "long story")
            and self.strength(m) > 0.05
            and m.id not in already
        ]
        scene = max(
            (
                m
                for m in self.episodes
                if m.level == 0
                and m.kind in ("act", "thread")
                and m.feel
                and self.t - m.t > 7 * DAY
                and self.strength(m) > 0.05
                and m.id not in already
                and self.judge_source(m) == "lived"
            ),
            key=self.weight,
            default=None,
        )
        return ([scene] if scene is not None else []) + sorted(ms, key=lambda m: -self.strength(m))

    def first_memory(self):
        """Return the oldest remembered episode with an emotion that can be told, or else the oldest one."""
        ms = [
            m
            for m in self.episodes
            if m.level == 0
            and m.kind in ("landmark", "thread", "act", "question")
            and m.facts
            and self.strength(m) > 0.05
            and self.judge_source(m) == "lived"
        ]
        return next((m for m in ms if self._feeling_proposition(m.feel)), ms[0] if ms else None)

    def main_manner(self, self_model):
        return max(self_model, key=self_model.get) if self_model else None

    def _retell_life(self):
        """Compose the life story again, at the end of a phase, and update the memory of its parts.

        The three turning points of greatest weight are told. Their phases and explanatory episodes are
        strengthened. If there are more than three turning points, the phases left out are weakened.
        """
        vs = sorted(self.turning_points(), key=lambda x: -x[0])
        L = self.episodes
        told_ones = self.chronological(vs[:3])
        for f in (L[i] for i in self.phases):
            entered = any(f.t in (a["since"], b["since"]) for _, a, b in told_ones)
            if entered:
                self.retrieve(f, 1.0)
            elif len(vs) > 3:
                f.encoding_strength *= 0.8
        for _, _, b in told_ones:
            for i in (b["landmark"], b["rules"][0] if b["rules"] else None, b["changed"]):
                if i is not None:
                    self.retrieve(L[i], 2.0)
                    L[i].encoding_strength = min(1.5, L[i].encoding_strength + 0.15)
        peak_episode = (
            L[told_ones[-1][2]["landmark"]]
            if told_ones and told_ones[-1][2]["landmark"] is not None
            else L[self.phases[-1]]
        )
        v = float(np.mean([L[i].valence for i in self.phases]))
        if self.life_episode is None:
            m = self.store(
                "lived",
                1.3,
                t=0,
                kind="life",
                level=3,
                facts=list(peak_episode.facts),
                feel=peak_episode.feel,
                valence=v,
                contained=[],
                extra={},
            )
            self.life_episode = m.id
            m.last_retrieved = self.t
        m = L[self.life_episode]
        m.facts, m.feel, m.valence, m.contained = (
            list(peak_episode.facts), peak_episode.feel, v, list(self.phases)
        )
        self.retrieve(m)
        for i in self.phases:
            L[i].part_of = m.id
        self.life_tellings.append((self.t, [(b["since"], b["cause"], round(p, 2)) for p, _, b in told_ones]))

    @staticmethod
    def chronological(vs):
        return sorted(vs, key=lambda x: x[2]["since"])

    # --- Life projects ---

    def _remembered_acts(self, since, until):
        return [
            (m, w)
            for m, w in (
                (m, self.strength(m)) for m in self.episodes if m.kind == "act" and since <= m.t < until
            )
            if w > 0.05
        ]

    def _done_this_way(self, k, m):
        return m.extra["x"][IX[k]] > 0.5 if k in IX else self._manner_of(m.extra["how"]) == k

    def _outcomes_by_manner(self, remembered):
        """Estimate the effect of each manner or trait on the reactions of the partner and on their value.

        Ridge regression over the remembered acts, weighted by memory strength. Traits that occur together,
        such as talking too much and lying, are separated as far as the episodes allow.

        Return, for each one, the number of acts, its effect on the value and, for each reaction, its effect
        on the probability of the reaction and the frequency of the reaction in those acts.
        """
        ks = list(MANNER_AS_EVENT)
        X = np.array([[self._done_this_way(k, m) for k in ks] for m, _ in remembered], float)
        w = np.array([w for _, w in remembered])
        came = [m.extra["reaction"] or "went silent" for m, _ in remembered]
        rs = sorted(set(came))
        Y = np.array([[m.valence] + [v == r for r in rs] for (m, _), v in zip(remembered, came)], float)
        Z, U = X - w @ X / w.sum(), Y - w @ Y / w.sum()
        B = np.linalg.solve((Z * w[:, None]).T @ Z + np.eye(len(ks)), (Z * w[:, None]).T @ U)
        n = X.sum(0)
        return {
            k: (
                int(n[a]),
                float(B[a, 0]),
                {
                    r: (
                        float(B[a, 1 + b]),
                        float(w[X[:, a] > 0] @ Y[X[:, a] > 0, 1 + b] / max(1e-9, w[X[:, a] > 0].sum())),
                    )
                    for b, r in enumerate(rs)
                },
            )
            for a, k in enumerate(ks)
        }

    def lesson(self, k, comes, good=None):
        """Return what the agent has learned about one of its manners, or None.

        The result is (certainty, statement). The statement gives the reaction whose probability the manner
        raises most, for example that the partner finds out everything when the agent lies. It is estimated
        from the episodes that also weigh in the choice of acts. `comes` is the result of
        `_outcomes_by_manner`. `good` restricts the reactions to negative ones, for a manner to drop, or to
        positive ones, for a manner to acquire. At least three acts, an effect of 0.12 and a frequency of 0.2
        are required.
        """
        n, _, rs = comes[k]
        r = max(
            (r for r in rs if good is None or (TONES.get(r, 0.0) > 0) == good),
            key=lambda r: rs[r][0],
            default=None,
        )
        if n < 3 or r is None or rs[r][0] < 0.12 or rs[r][1] < 0.2:
            return None
        return (
            rs[r][0] * min(1.0, n / 6), ("usually", ("event", ME, MANNER_AS_EVENT[k]), ("event", PARTNER, r))
        )

    def lessons(self):
        """Return all that the agent has learned about its manners with the partner, most certain first."""
        remembered = self._remembered_acts(0, self.t + 1)
        if len(remembered) < 12:
            return []
        comes = self._outcomes_by_manner(remembered)
        return [
            p
            for _, p in sorted(
                (x for x in (self.lesson(k, comes) for k in MANNER_AS_EVENT) if x), key=lambda x: -x[0]
            )
        ]

    def _form_life_project(self, f):
        """Form a life project from the remembered acts of the phase that ended, or return None.

        The project is either to drop the trait with the most negative effect or to use more a manner with a
        positive effect that was little used. Lying is never a manner to acquire. None is formed while another
        is open, from fewer than six remembered acts, or if the best candidate scores below 0.15.
        """
        if "goals" in self.without or "story" in self.without or any(p["end"] is None for p in self.projects):
            return None
        remembered = self._remembered_acts(f.t, f.extra["until"])
        options = []
        if len(remembered) < 6:
            return None
        comes = self._outcomes_by_manner(remembered)
        acts_in_manner = lambda k: [m for m, _ in remembered if self._done_this_way(k, m)]
        N = len(remembered)
        for k in HURTING_TRAITS:
            n, v, _ = comes[k]
            if max(3, 0.08 * N) <= n <= N - 2:
                options.append(
                    (-v * min(1.0, n / 5), "refrain", k, min(acts_in_manner(k), key=lambda m: m.valence).id)
                )
        for k in MANNERS[:3]:
            n, v, _ = comes["is fiction" if k == "fiction" else k]
            if 2 <= n <= N - 2:
                options.append(
                    (
                        v * (1 - n / N) * min(1.0, n / 5),
                        "be",
                        k,
                        max(acts_in_manner(k), key=lambda m: m.valence).id,
                    )
                )
        if not options:
            return None
        g, kind, k, i = max(options)
        if g < 0.15:
            return None
        # The episode cited as the cause is, if possible, one of those from which this was learned.
        matching_lesson = (
            self.lesson("is fiction" if k == "fiction" else k, comes, kind == "be") or (0, None)
        )[1]
        matching = [
            m
            for m in acts_in_manner(k)
            if matching_lesson and (m.extra["reaction"] or "went silent") == matching_lesson[2][2]
        ]
        i = (max if kind == "be" else min)(matching, key=lambda m: m.valence).id if matching else i
        w = {
            "kind": kind,
            ("manner" if kind == "be" else "feature"): k,
            "strength": round(min(0.35, 0.15 + 0.25 * g), 2),
            "cause": i,
            "born": self.t,
            "until": math.inf,
            "uses": 0,
            "gave": 0,
            "project": True,
            "used_to_be": self._how_much_i_am(kind, k, f.t, f.extra["until"]),
            "lesson": matching_lesson,
            "end": None,
            "ended_at": None,
        }
        self.projects.append(w)
        self.goals.append(w)
        return w

    def _how_much_i_am(self, kind, k, since, until):
        remembered = [a for a in self.acts if since <= a["t"] < until]
        return (
            sum(
                (self._manner_of(a["how"]) == k) if kind == "be" else a["x"][IX[k]] > 0.5 for a in remembered
            ) / len(remembered)
            if remembered
            else 0.0
        )

    def _review_project(self):
        """Evaluate the open life project from the acts of the last five days.

        The evaluation requires four days and six acts. A manner to acquire must have gained 0.12 in share,
        and a trait to drop must have fallen to half its share or less. A project not achieved within
        PROJECT_DAYS is given up.
        """
        for w in [w for w in self.projects if w["end"] is None]:
            days = (self.t - w["born"]) / DAY
            n = sum(1 for a in self.acts if a["t"] >= max(w["born"], self.t - 5 * DAY))
            if days < 4 or n < 6:
                continue
            x = self._how_much_i_am(
                w["kind"], w.get("manner") or w["feature"], max(w["born"], self.t - 5 * DAY), self.t + 1
            )
            achieved = x >= w["used_to_be"] + 0.12 if w["kind"] == "be" else x <= 0.5 * w["used_to_be"]
            if not achieved and days < PROJECT_DAYS:
                continue
            w["end"], w["ended_at"], w["is_now"] = (
                achieved if w["uses"] or not achieved else "over", self.t, round(x, 2)
            )
            self.goals = [q for q in self.goals if q is not w]
            # The change came without the project ever having weighed in a choice, so it is not credited to
            # the agent.
            if w["end"] == "over":
                continue
            s = self.feel("pride" if achieved else "disappointment", 0.5, 0.4 if achieved else -0.3, ME)
            self.store(
                "lived",
                0.9,
                kind="project",
                facts=list(self.episodes[w["cause"]].facts),
                feel=s,
                valence=0.4 if achieved else -0.3,
                extra={"project": self.projects.index(w), "managed": achieved},
            )
