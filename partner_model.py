"""Partner model: the agent's estimates of the partner's knowledge, fatigue and tastes.

When the agent considers an utterance, it estimates three things separately:

  knowledge   the partner knows what the agent has told them and a part of what happened in their presence.
              The size of that part (`attention`) is inferred from how often the partner already knew such an
              event when the agent reported it. An event that calls for a response of the partner and has
              received none in the usual time was probably not noticed
  fatigue     the number of utterances made today, in total and on the same topic. Their effect on the
              reaction is learned
  taste       which actors and events the partner likes to hear about, and whether they like fiction,
              expressed emotion and unusual events. It is learned from every reaction and every lack of one

The three are kept apart because the same reaction can have different causes: already knowing something is not
the same as not being interested in it. A complaint is divided between two causes, that the partner already
knew and that the utterance annoyed them; fiction and lies cannot be known in advance, so the first cause does
not apply to them. The rate of annoyance is estimated separately for each manner of speaking (warning, report,
fiction, lie). Being ignored and being reprimanded have different values and count as different evidence.

Taste is estimated by a Bayesian logistic regression with a prior of zero mean: the agent starts without any
opinion about the partner's tastes. Uncertainty has a value of its own. The more uncertain the reaction to a
kind of utterance, the larger the bonus for trying it (`CURIOSITY`, `Beliefs.would_teach`), and the bonus
vanishes as reactions are observed. `PRIOR_WEIGHTS` is a hand-written prior that assumes a partner similar to
the agent; it is used only by earlier versions (option "guess").

The parameters of the model have no counters outside memory. They are updated after each act and refitted
every night to the remembered acts, each weighted by its remaining strength: as an act fades from memory, so
does its influence, and an act that was recorded wrongly biases the model. The records of what the partner has
been told and of what happened in their presence (`told_to_partner`, `seen_by_partner`), in contrast, do not
decay.
"""

import numpy as np

FEATURES = (
    "warning",
    "is fiction",
    "is lie",
    "novelty",
    "moves me",
    "overdue",
    "partner asks about this",
    "partner asked",
    "spoke recently",
    "spoke a lot",
    "partner got angry recently",
    "told this today",
    "long ago",
    "says what it felt",
    "ends well",
    "never seen",
    "about me",
)
# Columns of a situation vector: the features, then the codes of the action and of the actor.
IX = {n: k for k, n in enumerate(FEATURES)}
N = len(FEATURES)
VERB_COL, AGENT_COL = N, N + 1
MAX_THINGS = 40  # Actions and actors whose code is below this number have their own weights.
TASTE_FEATURES = (
    "warning",
    "is fiction",
    "is lie",
    "says what it felt",
    "never seen",
    "ends well",
    "partner asks about this",
    "partner asked",
    "moves me",
    "long ago",
    "about me",
    "overdue",
    "partner got angry recently",
    "spoke recently",
    "spoke a lot",
    "told this today",
)
# Columns of the design matrix: G for the intercept and the taste features, then the indicators of the action
# and of the actor, separately for non-fiction and for fiction; D in total.
G = 1 + len(TASTE_FEATURES)
D = G + 4 * MAX_THINGS
# Hand-written prior means of the taste weights (option "guess", earlier versions only). The last two assume
# that the partner tires as the agent does.
PRIOR_WEIGHTS = {
    "warning": 1.0,
    "partner asks about this": 0.8,
    "partner asked": 1.0,
    "moves me": 0.5,
    "partner got angry recently": -0.7,
    "spoke recently": -0.5,
    "spoke a lot": 1.0,
    "told this today": 1.0,
}
# Prior mean of the intercept (option "guess" only: about one news item in four is liked), default prior
# standard deviation of the weights, and scale of the daily random sample (option "guess" only).
PRIOR_LIKE, PRIOR_SD, EXPLORATION = -1.0, 0.6, 0.25
CURIOSITY = 2.0  # Weight of the information bonus in the value of an utterance.
KNEW_TONE, NO_REACTION, TELLING_OFF = -0.4, -0.25, -1.0  # Values of three outcomes, as in appraisal.INNATE.
# Option "guess" only: prior rate of annoyance of each manner, and the weight of this prior in number of
# observations.
ANNOYANCE_PRIOR = np.array([0.03, 0.03, 0.03, 1 / 6]), np.array([10.0, 10.0, 10.0, 6.0])


def design_matrix(xs):
    """Return the design matrix of the taste regression for situation vectors `xs`.

    The two fatigue features enter as log(1 - x), with 1 - x bounded below by 0.03. They therefore multiply
    the odds of a positive reaction, and a whole day on the same topic can cancel the strongest taste.
    """
    n = len(xs)
    f = np.zeros((n, D))
    f[:, 0] = 1
    invented = xs[:, 1] > 0.5
    f[:, 1:G - 2] = xs[:, [IX[k] for k in TASTE_FEATURES[:-2]]]
    f[:, G - 2] = np.log(np.maximum(0.03, 1 - xs[:, IX["spoke a lot"]]))
    f[:, G - 1] = np.log(np.maximum(0.03, 1 - xs[:, IX["told this today"]]))
    r = np.arange(n)
    for b, c in ((G, VERB_COL), (G + MAX_THINGS, AGENT_COL)):
        k = xs[:, c].astype(int)
        ok = (k >= 0) & (k < MAX_THINGS)
        f[r[ok], b + k[ok] + 2 * MAX_THINGS * invented[ok]] = 1
    return f


def already_knew_prior(xs):
    """Return the probability that the partner already knows each topic (0 for fiction and lies)."""
    return np.where(
        (xs[:, IX["is fiction"]] > 0.5) | (xs[:, IX["is lie"]] > 0.5), 0.0, 1 - xs[:, IX["novelty"]]
    )


def manner_index(xs):
    """Return the manner of each utterance: 0 for a warning, 1 for a report, 2 for fiction, 3 for a lie."""
    return np.where(
        xs[:, IX["is lie"]] > 0.5,
        3,
        np.where(xs[:, IX["is fiction"]] > 0.5, 2, np.where(xs[:, IX["warning"]] > 0.5, 0, 1)),
    )


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


class Beliefs:
    """Predict the partner's reactions from the remembered acts.

    The probability of a positive reaction is given by a Bayesian logistic regression with a Laplace
    approximation; a negative reaction comes from the topic being already known or from the rate of annoyance
    of the manner. `predict_tone` uses the point estimate of the weights, and `predict_tone_today` a sample
    drawn every morning. The sample differs from the point estimate only with the option "guess".
    """

    def __init__(self, rng, guess=False):
        self.push = EXPLORATION if guess else 0.0
        self.rng = rng
        self.mornings = []
        self.prior_b = np.zeros(D)
        dp = np.full(D, PRIOR_SD)
        dp[G - 2:G] = 0.3
        dp[G + 2 * MAX_THINGS:] = 0.3
        self.would_annoy = ANNOYANCE_PRIOR if guess else (np.full(4, 0.05), np.full(4, 4.0))
        if guess:
            self.prior_b[0] = PRIOR_LIKE
            for n, v in PRIOR_WEIGHTS.items():
                self.prior_b[1 + TASTE_FEATURES.index(n)] = v
        self.p = 1 / dp ** 2
        self.b = self.prior_b.copy()
        self.refit(np.zeros((0, N + 2)), np.zeros(0), np.zeros(0))

    def newborn(self):
        """Return a copy of the model with the initial prior and no data.

        Evaluation only; not available to the agent.
        """
        n = object.__new__(Beliefs)
        n.rng, n.prior_b, n.p, n.b, n.mornings, n.would_annoy, n.push = (
            np.random.default_rng(1),
            self.prior_b,
            self.p,
            self.prior_b.copy(),
            [],
            self.would_annoy,
            self.push,
        )
        return n

    def refit(self, X, y, w, ids=()):
        """Refit the model to the remembered acts and draw the sample of the day.

        `X` holds the situation vectors, `y` the tones received, `w` the weights of the acts and `ids` their
        episode ids.
        """
        self.X, self.F, self.y, self.ids = X, design_matrix(X), y, list(ids)
        self.w = w * self._taste_evidence(X, self.F, y)
        self._fit(8)
        self.wake_up()

    def _taste_evidence(self, X, F, y):
        """Return the weight of each reaction as evidence about taste.

        "Already knew" has weight 0. A complaint has the probability that it was not caused by the partner
        already knowing the topic. Any other outcome has weight 1.
        """
        s = already_knew_prior(X)
        no = (1 - s) * (1 - _sigmoid(F @ self.prior_b)) * 0.1
        return np.where(y == KNEW_TONE, 0.0, np.where(y == TELLING_OFF, no / np.maximum(1e-9, s + no), 1.0))

    def _fit(self, rounds):
        y = (self.y > 0).astype(float)
        b = self.b
        for _ in range(rounds):
            fitted = _sigmoid(self.F @ b)
            H = np.diag(self.p) + (self.F * (self.w * fitted * (1 - fitted))[:, None]).T @ self.F
            b = b + np.linalg.solve(H, self.F.T @ (self.w * (y - fitted)) - self.p * (b - self.prior_b))
        fitted = _sigmoid(self.F @ b)
        self.b, self.fitted = b, fitted
        self.covariance = np.linalg.inv(
            np.diag(self.p) + (self.F * (self.w * fitted * (1 - fitted))[:, None]).T @ self.F
        )
        # Rate of annoyance of each manner: the weighted fraction of strongly negative reactions (tone below
        # -0.5) among the remembered acts, combined with the prior.
        j = manner_index(self.X)
        a, n = self.would_annoy
        self.annoyance = np.array(
            [
                (a[k] * n[k] + (self.w * (self.y < -0.5))[j == k].sum()) / (n[k] + self.w[j == k].sum())
                for k in range(4)
            ]
        )

    def wake_up(self):
        """Draw the random sample of the day and record its deviation from the point estimate.

        The deviations of the last 20 days are kept for `how_much_exploration`.
        """
        self.exploration_draw = self.rng.standard_normal(D)
        self._sample_beliefs()
        self.mornings = (self.mornings + [self.push * self.sampled_noise])[-20:]

    def _sample_beliefs(self):
        self.sampled_noise = np.linalg.cholesky(self.covariance + 1e-10 * np.eye(D)) @ self.exploration_draw
        self.sampled_b = self.b + self.push * self.sampled_noise

    def forget(self, id=None):
        """Refit the current model without act `id`, keeping the random sample of the day.

        Evaluation only; not available to the agent. If `id` is None, no act is removed: this measures the
        change caused by the recomputation alone.
        """
        stays = np.array([i != id or id is None for i in self.ids], bool)
        self.X, self.F, self.y, self.w = self.X[stays], self.F[stays], self.y[stays], self.w[stays]
        self.ids = [i for i, f in zip(self.ids, stays) if f]
        self.b = self.prior_b.copy()
        self._fit(8)
        self.sampled_b = self.b + self.push * self.sampled_noise

    def update_online(self, x, y, w=1.0, id=None):
        """Add one act to the data and correct the estimate immediately, without waiting for the night."""
        f = design_matrix(x[None])
        self.X = np.vstack([self.X, x])
        self.F = np.vstack([self.F, f])
        self.y = np.append(self.y, y)
        self.w = np.append(self.w, w * self._taste_evidence(x[None], f, np.array([y]))[0])
        self.ids.append(id)
        self._fit(2)
        self.sampled_b = self.b + self.push * self.sampled_noise

    def reaction_probabilities(self, xs, b=None):
        """Return the probabilities of a positive reaction, a negative reaction and no reaction.

        A topic that the partner already knows counts as a negative reaction.
        """
        s = already_knew_prior(xs)
        P = _sigmoid(design_matrix(xs) @ (self.b if b is None else b))
        m = self.annoyance[manner_index(xs)]
        return (1 - s) * P, s + (1 - s) * (1 - P) * m, (1 - s) * (1 - P) * (1 - m)

    def _tone_of(self, xs, b):
        s = already_knew_prior(xs)
        P = _sigmoid(design_matrix(xs) @ b)
        m = self.annoyance[manner_index(xs)]
        return s * KNEW_TONE + (1 - s) * (P + (1 - P) * (m * TELLING_OFF + (1 - m) * NO_REACTION))

    def predict_tone(self, xs):
        return self._tone_of(xs, self.b)

    def predict_tone_today(self, xs):
        return self._tone_of(xs, self.sampled_b)

    def would_teach(self, xs):
        """Return how informative the partner's reaction to each option would be, in units of tone.

        This is the standard deviation of the predicted tone that results from the uncertainty of the weights
        (delta method), times the probability that the partner does not already know the topic. Only the
        intercept and the situation features are considered, without the fatigue features, the action and the
        actor. The value tends to zero as the weights become certain.
        """
        F = design_matrix(xs)
        P = _sigmoid(F @ self.b)
        g = F[:, :G - 2]
        return (1 - already_knew_prior(xs)) * 1.25 * P * (1 - P) * np.sqrt(
            np.einsum("ij,jk,ik->i", g, self.covariance[:G - 2, :G - 2], g)
        )

    def what_weighed(self, x):
        """Return the main reason for a positive reaction to `x`: (feature, contribution, episode id).

        The feature is the one that most raises the prediction in comparison with the average remembered act;
        its contribution is in log-odds, and in log ratio for novelty. The episode is that of the remembered
        act with the largest influence towards a positive reaction, or None if no influence exceeds 0.02. With
        too few data (total weight below 2) the result is (None, 0.0, None).
        """
        if self.w.sum() < 2:
            return None, 0.0, None
        f = design_matrix(x[None])[0]
        d = (f - np.average(self.F, axis=0, weights=self.w + 1e-9)) * self.b
        k0 = G + 2 * MAX_THINGS * (x[1] > 0.5)
        c = (
            [(float(d[1 + j]), n) for j, n in enumerate(TASTE_FEATURES)]
            + [
                (float(d[k0 + j * MAX_THINGS + int(x[k])]), n)
                for j, (k, n) in enumerate(((VERB_COL, "the event"), (AGENT_COL, "who")))
                if 0 <= x[k] < MAX_THINGS
            ]
        )
        if x[1] < 0.5 and x[2] < 0.5:
            s = already_knew_prior(self.X)
            c.append(
                (
                    float(
                        np.log(max(0.05, x[IX["novelty"]]))
                        - np.log(
                            max(
                                0.05,
                                1 - s[(self.X[:, 1] < 0.5) & (self.X[:, 2] < 0.5)].mean()
                                if ((self.X[:, 1] < 0.5) & (self.X[:, 2] < 0.5)).any()
                                else 0.5,
                            )
                        )
                    ),
                    "novelty",
                )
            )
        g, n = max(c)
        pulls = (self.F @ (self.covariance @ f)) * self.w * ((self.y > 0) - _sigmoid(self.F @ self.prior_b))
        k = int(np.argmax(pulls))
        return n, round(g, 2), self.ids[k] if pulls[k] > 0.02 else None

    def what_changed(self, new_x, old_x):
        """Return how much each remembered act favours the options `new_x` over the options `old_x`.

        The result is a list of pairs (episode id, influence), in log-odds. An act favours the former either
        because it supports them or because it weakens the latter.
        """
        if self.w.sum() < 2:
            return []
        pulls = self.F @ (
            self.covariance @ (design_matrix(new_x).mean(0) - design_matrix(old_x).mean(0))
        ) * self.w * ((self.y > 0) - _sigmoid(self.F @ self.prior_b))
        return [(i, float(p)) for i, p in zip(self.ids, pulls) if i is not None]

    def how_much_exploration(self, new_x, old_x, mornings):
        """Return how much the random samples of recent days favour `new_x` over `old_x`.

        The value is the mean over the last `mornings` daily samples, in log-odds. It is zero without the
        option "guess".
        """
        d = design_matrix(new_x).mean(0) - design_matrix(old_x).mean(0)
        return float(np.mean([d @ s for s in self.mornings[-max(1, mornings):]]))

    def without_one(self, x, k):
        """Return the change in today's predicted tone of `x` if remembered act `k` were removed.

        This is a one-step approximation of leave-one-out, without refitting.
        """
        f, fk = design_matrix(x[None])[0], self.F[k]
        g = self.covariance @ fk
        h = self.w[k] * self.fitted[k] * (1 - self.fitted[k]) * float(fk @ g)
        return float(
            self._tone_of(
                x[None],
                self.sampled_b - self.w[k] * ((self.y[k] > 0) - self.fitted[k]) / max(1e-6, 1 - h) * g,
            )[0]
            - self._tone_of(x[None], self.sampled_b)[0]
        )

    def without_one_in_the_sum(self, o, k):
        """Return the change in the value of option `o` if remembered act `k` were removed.

        Evaluation only; not available to the agent. The change includes the predicted tone and the
        information bonus.
        """
        x = o["x"]
        d = self.without_one(x, k)
        q, s = o["terms"].get("experiment", 0.0), float(self.would_teach(x[None])[0])
        if q <= 0 or s < 1e-9:
            return d
        f, fk = design_matrix(x[None])[0], self.F[k]
        g = self.covariance @ fk
        v = self.w[k] * self.fitted[k] * (1 - self.fitted[k])
        r = max(1e-6, 1 - v * float(fk @ g))
        P = _sigmoid(float(f @ (self.b - self.w[k] * ((self.y[k] > 0) - self.fitted[k]) / r * g)))
        u, a = f[:G - 2], g[:G - 2]
        return (
            d
            + q * (
                (1 - already_knew_prior(x[None])[0]) * 1.25 * P * (1 - P) * np.sqrt(
                    u @ self.covariance[:G - 2, :G - 2] @ u + v / r * float(a @ u) ** 2
                ) / s
                - 1
            )
        )

    def snapshot(self):
        """Return the weight of each feature and its ratio to the posterior standard deviation.

        Only features with enough evidence are included (total weight above 0.8). Actions and actors, for
        non-fiction only, have the key ("thing", code). The result is empty with fewer than 12 acts.
        """
        if len(self.y) < 12:
            return {}
        r = {}
        saw = np.abs(self.F).T @ self.w
        n = (
            [(k, 1 + j) for j, k in enumerate(TASTE_FEATURES[:-2])]
            + [(("thing", k), G + c * MAX_THINGS + k) for c in (0, 1) for k in range(MAX_THINGS)]
        )
        for k, j in n:
            if saw[j] > 0.8:
                r[k] = (
                    round(float(self.b[j]), 2), round(float(self.b[j] / np.sqrt(self.covariance[j, j])), 1)
                )
        return r

    def of_agent(self, k):
        """Return the partner's estimated interest in actor `k` and its standard deviation, in log-odds.

        The interest is relative to the other actors and refers to non-fiction. It is (0.0, 0.0) for an actor
        without a weight of its own.
        """
        j = G + MAX_THINGS + k
        return (
            (float(self.b[j]), float(np.sqrt(self.covariance[j, j]))) if 0 <= k < MAX_THINGS else (0.0, 0.0)
        )

    def taste_for(self, q, o):
        """Return how much the partner likes to hear about action `q` and actor `o` (codes).

        The value is a multiplier of the odds of a positive reaction.
        """
        return float(
            np.exp(
                self.sampled_b[G + q] * (0 <= q < MAX_THINGS)
                + self.sampled_b[G + MAX_THINGS + o] * (0 <= o < MAX_THINGS)
            )
        )


class Hastening:
    """Estimate how much a warning increases the probability that an open wait ends.

    The estimate is a single weighted mean over the remembered warnings. The prior mean is 0.5, with the
    weight of one observation; with the option "guess" it is 0.4, with the weight of three.
    """

    def __init__(self, guess=False):
        self.a0, self.n0 = (1.2, 3.0) if guess else (0.5, 1.0)
        self.a, self.n = self.a0, self.n0

    def refit(self, y, w):
        self.a, self.n = self.a0 + float((w * y).sum()), self.n0 + float(w.sum())

    def predict_tone(self):
        return min(1.0, max(0.0, self.a / self.n))


class PartnerModel:
    def _init_partner_model(self):
        self.attention = 0.5
        self.interest = {}
        self.asked = None
        self.told_to_partner = {}
        self.seen_by_partner = {}
        self.codes = {}

    def encode(self, s):
        return self.codes.setdefault(s, len(self.codes))

    def name_of(self, k):
        return next((s for s, c in self.codes.items() if c == k), "?")

    def partner_knows(self, f, i=None):
        """Return the probability that the partner already knows event `f`.

        It is 1 for an event that the agent has told them, for their own actions and for the agent's
        utterances; the estimated attention for any other event that occurred in their presence; and 0
        otherwise.
        """
        if (
            tuple(f) in self.told_to_partner
            or f[1] == "partner"
            or f[1] == "me" and f[2] in ("warned", "told")
        ):
            return 1.0
        i = self.place.get((self.graph.unit_index.get(tuple(f[1:])), f[0])) if i is None else i
        return self.attention if self.seen_by_partner.get(i) else 0.0

    def partner_missed_it(self, f):
        """Return the probability that the partner has not noticed the event that opened thread `f`.

        If the thread waits for a response of the partner, this probability increases as the response becomes
        overdue.
        """
        s = self.partner_knows(self.event_at(f.i), f.i)
        if 0 < s < 1 and any(pr for *_, pr in f.children):
            s = max(0.0, (s - f.late) / max(1e-6, 1 - f.late))
        return 1 - s

    def _on_question(self, topic):
        """Process a question of the partner and store it as an episode, as evidence of their interests.

        `topic` is an actor, "a_story" for a request for a story, "partner" for a question about the agent
        itself, or None if the question was not understood.
        """
        self.asked_at = self.last_pleased_at = self.t
        self.asked = topic
        self.store(
            "lived", 0.5, kind="question", facts=[(self.t, "partner", "asked")], extra={"about": topic}
        )
        self.suspicion = {}
        self.signs = []
        # A question shows that the partner has not withdrawn: a regime of silence or anger ends.
        if self.current_regime.kind in ("silence", "anger"):
            self._turn_regime("usual", self.t)

    def _what_partner_likes(self):
        c = {}
        for m in self.episodes:
            if m.kind == "question" and m.extra["about"]:
                c[m.extra["about"]] = c.get(m.extra["about"], 0.0) + self.strength(m)
        t = max(c.values(), default=0.0)
        self.interest = {k: v / t for k, v in c.items()} if t > 0 else {}

    def of_this(self, facts, fiction, felt):
        """Return how well an utterance matches the partner's usual questions and the latest question.

        The first value is the interest, estimated from past questions, in the topics of the utterance. The
        second is 1 if it is about what was just asked, 0.4 if it is about something else, and 0 if no
        question was asked in the last 30 minutes (15 with the option "guess").
        """
        d = {"a_story"} if fiction else {f[1] for f in facts}
        if felt:
            d = d | {"partner"}
        return (
            max((self.interest.get(k, 0.0) for k in d), default=0.0),
            (1.0 if self.asked in d else 0.4)
            if self.asked_at is not None and self.t - self.asked_at <= (15 if "guess" in self.also else 30)
            else 0.0,
        )

    def novelty(self, facts):
        return 1 - float(np.prod([self.partner_knows(f) for f in facts]))

    def _estimate_attention(self):
        """Estimate the fraction of the events in their presence that the partner notices (`attention`).

        The estimate is the posterior mean on a grid, with a uniform prior. The data are the acts that
        reported n events witnessed by the partner: with attention c, the partner already knew all of them
        with probability c ** n. Each act is weighted by its remaining strength.
        """
        c = np.linspace(0.05, 0.95, 19)
        L = np.zeros(19)
        for m in self.episodes:
            n = m.extra.get("with_partner") if m.kind == "act" else None
            if n and not m.extra["later"] and not m.extra["doubt"]:
                L += self.strength(m) * np.log(
                    c ** n if m.extra["reaction"] in ("already knew", "complained") else 1 - c ** n
                )
        p = np.exp(L - L.max())
        self.attention = float((p * c).sum() / p.sum())
