"""Measure the value of what the agent actually says, and test its reasons by recomputation.

exp_choice.py and exp_fair_choice.py ask which of all the things it has to say the agent would rank first if
it only wanted to please. In a run it chooses among what is in its workspace at that minute, and it has other
motives besides pleasing. For each utterance from the third week on, in the usual regime, the script records
the probability that the partner receives well:

  did                  what the agent said
  learned from life    among the options that it considered at that minute and had words for, the one that its
                       learned beliefs would rank first if it only wanted to please
  with the push        the same, with the random perturbation of the morning added to the beliefs
  prior only           the same, with its initial prior
  ridge                the same, with a ridge regression that starts from that prior and is fitted to the same
                       acts
  at random            the mean over the options
  the best             the maximum over the options

The reason is tested by recomputation: whether the first choice changes without the remembered act that
weighed most, against any other act. This is done for the beliefs of the agent and for the ridge regression,
which could also cite the row that weighed most. Nothing is re-run.

Usage:
  exp_utterances.py seed [days] [components removed]     one JSON line
  exp_utterances.py summary files...
"""

import copy, json, os, sys
import numpy as np

sys.path[:0] = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))
]
import world as M, narrator as N, partner_model as OU
from exp_fair_choice import columns

D = M.DAY
SINCE_WORDS, SHRINKAGE = 14 * D, 100.0
CHOOSERS = ("did", "learned from life", "with the push", "prior only", "ridge", "at random", "the best")
SEEN = {}


class InView(N.Narrator):
    """Log the options among which the agent chooses; its behaviour is unchanged."""

    def _consider_warning(self, *x):
        o = super()._consider_warning(*x)
        SEEN["ops"] += [o] * SEEN["open_now"]
        return o

    def _options_to_tell(self, *x):
        these = super()._options_to_tell(*x)
        SEEN["ops"] += list(these) * SEEN["open_now"]
        return these

    def _choose(self):
        SEEN.update(open_now=True, ops=[])
        try:
            return super()._choose()
        finally:
            SEEN["open_now"] = False

    def _perform(self, o, *a):
        if self.t >= SINCE_WORDS and self.current_regime.kind == "usual" and len(self.beliefs.y) >= 10:
            self._watch(o)
        return super()._perform(o, *a)

    def _watch(self, o):
        g = self.z_speech.bit_generator.state, self.used
        options = [p for p in SEEN["ops"] if "u" in p and (p is o or self.can_say(p))]
        self.z_speech.bit_generator.state, self.used = g
        m, O = SEEN["m"], self.beliefs
        X = np.array([p["x"] for p in options])
        received = np.array(
            [
                m.chance_of_liking(p["topic"], bool(p.get("fiction_told")), bool(p.get("felt")))
                for p in options
            ]
        )
        ms = [x for x in self.episodes if x.kind == "act" and x.extra.get("y") is not None]
        A, liked = np.array([x.extra["x"] for x in ms]), np.array([x.extra["y"] > 0 for x in ms], float)
        prior = lambda xs: O.reaction_probabilities(xs, O.prior_b)[0]
        C, Z = columns(A, "times"), columns(X, "times")
        inv = np.linalg.inv(C.T @ C + SHRINKAGE * np.eye(C.shape[1]))
        y = liked - prior(A)
        b = inv @ (C.T @ y)
        score = Z @ b + prior(X)
        worth = lambda v: float(received[int(np.argmax(v))])
        SEEN["utterances"].append(
            [
                float(received[next(k for k, p in enumerate(options) if p is o)]),
                worth(O.predict_tone(X)),
                worth(O.predict_tone_today(X)),
                worth(O._tone_of(X, O.prior_b)),
                worth(score),
                float(received.mean()),
                float(received.max()),
                len(options),
            ]
        )
        if len(options) < 2:
            return
        # The act that weighed most in the first choice of each model, and whether that choice changes
        # without it.
        z = SEEN["z"]
        k = int(np.argmax(O.predict_tone(X)))
        f = OU.design_matrix(X[k][None])[0]
        pull = (O.F @ (O.covariance @ f)) * O.w * ((O.y > 0) - OU._sigmoid(O.F @ O.prior_b))
        usable = [j for j, i in enumerate(O.ids) if i is not None and O.w[j] > 1e-3]

        def changes_for_agent(j):
            n = copy.copy(O)
            n.ids = list(O.ids)
            n.forget(O.ids[j])
            return int(np.argmax(n.predict_tone(X))) != k
        q = int(np.argmax(score))
        h = C @ (inv @ Z[q])
        r = y - C @ b
        leverage = np.einsum("ij,jk,ik->i", C, inv, C)

        def changes_for_ridge(j):
            return int(np.argmax(score - (Z @ (inv @ C[j])) * r[j] / max(1e-6, 1 - leverage[j]))) != q
        cited = max(usable, key=lambda j: pull[j], default=None)
        row = int(np.argmax(h * y))
        if cited is not None and pull[cited] > 0.02 and len(usable) > 1:
            j = [x for x in usable if x != cited]
            SEEN["ours"].append([changes_for_agent(cited), changes_for_agent(j[int(z.integers(len(j)))])])
        if (h * y)[row] > 0 and len(y) > 1:
            j = [x for x in range(len(y)) if x != row]
            SEEN["ridge"].append([changes_for_ridge(row), changes_for_ridge(j[int(z.integers(len(j)))])])


def measure(s, days=28, without=()):
    SEEN.clear()
    SEEN.update(open_now=False, ops=[], utterances=[], ours=[], ridge=[], z=np.random.default_rng(s * 17 + 5))
    m, e = N.simulate_life(
        s, days, without, agent_class=InView(s, without), intervene=lambda t, m, e: SEEN.update(m=m)
    )
    V = np.array(SEEN["utterances"])
    totals = lambda x: [int(sum(a for a, _ in x)), int(sum(b for _, b in x)), len(x)]
    return {
        "s": s,
        "without": sorted(without),
        "n": len(V),
        "options": round(float(V[:, 7].mean()), 1) if len(V) else 0,
        "value": {k: round(float(V[:, j].mean()), 4) for j, k in enumerate(CHOOSERS)} if len(V) else {},
        "on paper, the agent": totals(SEEN["ours"]),
        "on paper, the ridge": totals(SEEN["ridge"]),
    }


def summary(rs):
    rs = [r for r in rs if r["n"]]
    v = lambda k: np.array([r["value"][k] for r in rs])
    T = [
        f"{len(rs)} runs, {sum(r['n'] for r in rs)} utterances, {np.mean([r['options'] for r in rs]):.0f} "
        f"things to say in each: "
        + ", ".join(f"{k} {v(k).mean():.3f}" for k in CHOOSERS)
    ]
    for a, b in (
        ("did", "prior only"),
        ("learned from life", "prior only"),
        ("did", "learned from life"),
        ("with the push", "learned from life"),
        ("did", "ridge"),
        ("ridge", "prior only"),
    ):
        d = v(a) - v(b)
        z = np.random.default_rng(1).integers(len(d), size=(4000, len(d)))
        T.append(
            f"{a} minus {b} {d.mean():+.3f}, from {np.percentile(d[z].mean(1), 2.5):+.3f} to "
            f"{np.percentile(d[z].mean(1), 97.5):+.3f}, ahead in {int((d > 0).sum())}"
        )
    for k in ("on paper, the agent", "on paper, the ridge"):
        a, b, n = (sum(r[k][j] for r in rs) for j in range(3))
        T.append(
            f"{k}: without the time that weighed most the first one changes in {a / max(1, n):.1%} of {n}, "
            f"without any other in {b / max(1, n):.1%}"
        )
    return "; ".join(T)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        print(
            summary(
                [json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")]
            )
        )
    else:
        print(
            json.dumps(
                measure(
                    int(sys.argv[1]),
                    int(sys.argv[2]) if len(sys.argv) > 2 else 28,
                    tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else (),
                ),
                ensure_ascii=False,
                default=float,
            )
        )
