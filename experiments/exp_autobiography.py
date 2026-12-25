"""Simulate one life with an ablation of the autobiography (Experiment 5).

The autobiography is what the agent generates from its own life at night: the story of the day, the phases,
the life story, and the goals drawn from the day and from the phases. The conditions remove it, remove one of
the ways in which it feeds back into behaviour, or replace the content of its goals:

  no_autobiography   the story has no effect. The story of the day is still generated and stored, but it does
                     not strengthen memories, shift the mood or form goals; no phases are detected and no life
                     story is generated. The detection of lasting changes in the partner (regimes.py), which
                     the switch "story" would also turn off, stays active
  no_strengthening   memories that enter a story are not strengthened, and those left out do not fade sooner
  no_mood            the tone of the story of the day does not shift the mood
  no_goals           no goals are formed, neither for the next days nor self-directed
  no_life_goals      goals are formed for the next days, but none from a phase that ended
  no_self_idea       no self-model is formed, nor the summary of what the partner likes, which is part of it
  told_in_vain       the story of the day, the phases and the life story are generated as in the complete
                     agent, and nothing feeds back: no strengthening, no mood, no goals
  until_day_28       the complete agent until the end of day 27; from then on the story has no effect. Goals
                     that already exist run their course
  loose_episodes     there is no story. The same strengthening goes to the strongest episodes of the day, the
                     mood follows their mean valence, and self-directed goals are formed every seven days from
                     the acts of the last seven days, instead of from a phase that ended. The weekly cut falls
                     in the middle of the week, and not on the eve of the day on which services leave and join
  goals_of_another   goals are formed as often, as strong and for as long as in the agent's own life, but the
                     change in its manner of speaking that each one aims at is taken, in order, from the goals
                     of another complete agent, that of the next environment. The life of that agent is read
                     from the folder named by the environment variable DONORS; the program waits until the
                     file exists

Usage: exp_autobiography.py seed condition [what]     -> one line of json, the same as that of exp_four.py

The record also holds the motive of each utterance, the goals, the taste of the partner, and what the agent
would have said without its goals. The conditions of exp_four.py are also accepted.
"""

import json, os, sys, time, types
import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import exp_four as F
from partner_model import IX

O = F.O
D = 1440
# Seeds of the evaluation and of the development runs. The donor of each environment is the next one.
TEST, PRACTICE = list(range(1209, 1256, 2)), [601, 603]
STRENGTH = ("encoding_strength", "n_retrievals", "vividness", "last_retrieved")


class WithAccounts(O.Watched):
    """Record each decision to speak, recomputed without some of its terms; the agent is not changed.

    Keeps what the agent would have said without its goals, without the goals formed from a phase, and without
    its self-model, with the reaction expected from the partner in each case.
    """

    def _perform(self, o, cost, asked_at):
        options = sys._getframe(1).f_locals["options"]
        self.__dict__.setdefault("accounts", {})[len(self.acts)] = self._what_it_would_say(o, options)
        return super()._perform(o, cost, asked_at)

    def _goals_add(self, p, goals):
        """Return what these goals add to the value of option `p`, with the same sums as acting.py."""
        listens = self.partner_listening()
        added, q = 0.0, p["topic"][-1][1]
        if p["kind"] == "warned":
            f = next(f for f in self.threads if f.id == p["thread"])
            waited = self.presence_minutes - f.presence_minutes_at_open

            def counts(w):
                return (
                    w["kind"] == "warn" and w["u"] == f.u and waited >= w["minute"]
                    or self._is_about(w, q, False)
                    or w["kind"] == "be" and w["manner"] == "warning"
                )

        else:
            m = self.episodes[p["episode"]]

            def counts(w):
                return (
                    self._is_about(w, q, p["fiction_told"]) and not m.told_at
                    or w["kind"] == "be" and w["manner"] == self._manner_of(p["how"])
                )

        for w in goals:
            if counts(w):
                added = w["strength"] * listens
        plan = self.plan_of_day
        if (
            p["kind"] != "warned"
            and plan
            and plan["episode"] == p["episode"]
            and plan["fiction_told"] == p["fiction_told"]
        ):
            added = max(added, 0.25 * listens)
        return added - sum(
            w["strength"] for w in goals if w["kind"] == "refrain" and p["x"][IX[w["feature"]]] > 0.5
        )

    def _what_it_would_say(self, o, options):
        """Recompute the decision without each group of terms.

        Returns the reaction expected for the option chosen ("T"), the largest difference between recomputed
        and original values ("error"), and, for each group, 0 if the choice is the same, or the manner of the
        option chosen instead and the reaction expected for it ([None, 0.0] for silence).
        """
        def expected(p):
            return float(p["terms"]["please"] + p["terms"].get("try", 0.0))

        def rest(p):
            return p["net_value"] - p["terms"].get("decided", 0.0)

        off = max(abs(rest(p) + self._goals_add(p, self.goals) - p["u"]) for p in options)
        out = {"T": round(expected(o), 4), "error": round(off, 6)}
        # Options that the agent tried and could not put into words are excluded.
        can = [p for p in options if p.get("words", "") is not None]
        of_the_days = [w for w in self.goals if not w.get("project")]
        ways = {
            "no goals": lambda p: rest(p) + self._goals_add(p, []),
            "no phase goals": lambda p: rest(p) + self._goals_add(p, of_the_days),
            "no self idea": lambda p: p["u"] - p["terms"].get("be myself", 0.0),
        }
        for name, u in ways.items():
            q = max(can, key=u)
            if u(q) <= 0:
                out[name] = [None, 0.0]
            else:
                out[name] = 0 if q is o else [self._manner_of(q["how"]), round(expected(q), 4)]
        return out


class NoAutobiography(WithAccounts):
    """Remove the autobiography, and keep the detection of lasting changes in the partner.

    The two methods that detect these changes (regimes.py) are also turned off by the switch "story", which is
    therefore lifted while they run.
    """

    def _with_regimes(self, do, *x):
        self.without.discard("story")
        try:
            return do(*x)
        finally:
            self.without.add("story")

    def _update_regime(self, *x):
        return self._with_regimes(super()._update_regime, *x)

    def _heard_a_question(self, *x):
        return self._with_regimes(super()._heard_a_question, *x)


class NoStrengthening(WithAccounts):
    def _feed_back(self, h):
        self.mood += 0.2 * (h.valence - self.mood)
        h.dropped_at = self._drop_goals()
        self._review_project()
        h.want = self._form_goals()

    def _retell_life(self):
        before = [tuple(getattr(m, k) for k in STRENGTH) for m in self.episodes]
        r = super()._retell_life()
        for m, values in zip(self.episodes, before):
            for k, x in zip(STRENGTH, values):
                setattr(m, k, x)
        return r


class NoMood(WithAccounts):
    def _feed_back(self, h):
        mood = self.mood
        super()._feed_back(h)
        self.mood = mood


class NoLifeGoals(WithAccounts):
    def _form_life_project(self, f):
        return None


def aim(w):
    """Return the change in the manner of speaking that a goal aims at."""
    return (w["kind"], w.get("manner") or w.get("feature"))


def take_aim(w, at):
    w.pop("manner", None)
    w.pop("feature", None)
    w["kind"] = at[0]
    w["manner" if at[0] == "be" else "feature"] = at[1]


def donated(seed):
    """Return the aims of the donor's goals, in order: those formed from its days and from its phases.

    The donor is the complete agent of the next environment or, if it formed no such goal, that of the one
    after it. Waits until the donor's file exists.
    """
    batch = TEST if seed in TEST else PRACTICE
    i = batch.index(seed)
    out = {}
    for which in ("day", "phase"):
        for donor in batch[i + 1 :] + batch[:i]:
            path = os.path.join(os.environ["DONORS"], f"whole_{donor}.json")
            while not (os.path.exists(path) and os.path.getsize(path)):
                time.sleep(3)
            with open(path, encoding="utf-8") as f:
                life = json.loads([l for l in f if l.startswith("{")][-1])
            out[which] = [tuple(x[1:3]) for x in life["goals"][which] if x[1] in ("refrain", "be")]
            if out[which]:
                break
    return out


class GoalsOfAnother(WithAccounts):
    """Replace the aims of the agent's goals by those of another life.

    The time, strength and duration of each goal are those that its own life gave. When the agent checks
    whether it already has a goal, the aim that counts is the one that its own life produced, so that it forms
    goals as often as it would have done.
    """

    def _given(self, which):
        if self.__dict__.get("from_another") is None:
            self.from_another = donated(GoalsOfAnother.seed)
            self.given_so_far = {"day": 0, "phase": 0}
        aims = self.from_another[which]
        for _ in range(len(aims)):
            at = aims[self.given_so_far[which] % len(aims)]
            self.given_so_far[which] += 1
            if which == "phase" or not any(aim(w) == at for w in self.goals):
                return at
        return None

    def _form_goals(self):
        swapped = [(w, aim(w)) for w in self.goals if "asked for" in w]
        for w, _ in swapped:
            take_aim(w, w["asked for"])
        try:
            new_ones = super()._form_goals()
        finally:
            for w, at in swapped:
                take_aim(w, at)
        for w in [w for w in new_ones if w["kind"] == "refrain"]:
            w["asked for"] = aim(w)
            self.goals = [q for q in self.goals if q is not w]
            at = self._given("day")
            if at:
                take_aim(w, at)
                self.goals.append(w)
            else:
                # The agent already has goals with all the aims of the donor.
                new_ones = [q for q in new_ones if q is not w]
        return new_ones

    def _form_life_project(self, f):
        w = super()._form_life_project(f)
        if w is not None:
            w["asked for"] = aim(w)
            at = self._given("phase") or w["asked for"]
            take_aim(w, at)
            w["used_to_be"], w["lesson"] = self._how_much_i_am(*at, f.t, f.extra["until"]), None
        return w


class ToldInVain(NoStrengthening):
    def _feed_back(self, h):
        pass

    def _form_life_project(self, f):
        return None


class UntilDay28(WithAccounts):
    def _feed_back(self, h):
        if self.t < 28 * D:
            return super()._feed_back(h)
        # Without phases there is no life story and no self-directed goal.
        self.without.add("phases")
        h.dropped_at = self._drop_goals()
        self._review_project()


class LooseEpisodes(NoAutobiography):
    def _close_day(self, h):
        today = [m for m in self.episodes[-400:] if m.t >= self.woke_at]
        strongest = sorted(today, key=self.weight)[len(today) - len(h.parts) :]
        for m in today:
            if m in strongest:
                self.retrieve(m, 2.0)
                m.encoding_strength = min(1.5, m.encoding_strength + 0.15)
            else:
                m.encoding_strength *= 0.8
        if strongest:
            self.mood += 0.2 * (float(np.mean([m.valence for m in strongest])) - self.mood)
        h.dropped_at = self._drop_goals()
        self._review_project()
        h.want = self._form_goals()
        d = super()._close_day(h)
        if (self.t // D + 5) % 7 == 0:
            week = types.SimpleNamespace(t=self.t - 7 * D, extra={"until": self.t})
            self._with_regimes(self._form_life_project, week)
        return d


ARMS = {
    "no_autobiography": (("story", "phases"), NoAutobiography),
    "no_strengthening": ((), NoStrengthening),
    "no_mood": ((), NoMood),
    "no_goals": (("goals",), None),
    "no_life_goals": ((), NoLifeGoals),
    "no_self_idea": (("self_idea",), None),
    "goals_of_another": ((), GoalsOfAnother),
    "told_in_vain": ((), ToldInVain),
    "until_day_28": ((), UntilDay28),
    "loose_episodes": (("story", "phases"), LooseEpisodes),
}
for name, (switched_off, _) in ARMS.items():
    O.LACKS[name] = ((), switched_off)


def measure(seed, condition, what="all"):
    """Run exp_four.measure for this condition, and add the goals and the recomputed decisions."""
    agent = ARMS.get(condition, ((), None))[1] or WithAccounts
    O.Watched = agent
    agent.seed = seed
    at_the_end, simulate_life = {}, O.simulate_life

    def keep_it(*x, **k):
        m, e = simulate_life(*x, **k)
        at_the_end["world"], at_the_end["agent"] = m, e
        return m, e

    O.simulate_life = keep_it
    try:
        result = F.measure(seed, condition, what)
    finally:
        O.simulate_life = simulate_life
    m, e = at_the_end["world"], at_the_end["agent"]

    def in_short(w):
        own = [list(w["asked for"])] if "asked for" in w else []
        return [int(w["born"]), w["kind"], aim(w)[1] or w.get("topic"), w["strength"], w["uses"], *own]

    result["motives"] = [a["motive"] for a in e.acts]
    result["goals"] = {
        "day": [in_short(w) for h in e.day_stories for w in (h.want or [])],
        "phase": [in_short(w) for w in e.projects],
        "came true": [w["end"] for w in e.projects],
    }
    result["accounts"] = [e.__dict__.get("accounts", {}).get(a["id"]) for a in e.acts]
    result["taste"] = {k: v for k, v in m.likes.items() if k in ("fiction", "stranger", "feeling")}
    return result


if __name__ == "__main__":
    print(json.dumps(measure(int(sys.argv[1]), *sys.argv[2:4]), ensure_ascii=False, default=float))
