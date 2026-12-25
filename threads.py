"""Threads: open expectations that drive the agent's behaviour.

An event with a predictable consequence opens a thread; for example, a review that starts is expected either
to finish or to need the partner. While it is open, the thread has a tension that depends on the uncertainty
of its outcome and on how overdue it is. Its closing elicits relief, or a positive or negative emotion
(appraisal.py). The event that closes a thread usually opens the next one, so experience is stored in segments
that have a beginning, a wait and an end.
"""

import numpy as np
import event_graph as TC
from world import DAY, ME, PARTNER
from appraisal import INNATE


class Thread:
    __slots__ = (
        "id",
        "i",
        "u",
        "t0",
        "presence_minutes_at_open",
        "children",
        "value_of",
        "tension",
        "peak",
        "total",
        "mind",
        "looked",
        "acts",
        "scenes",
        "parts",
        "end",
        "came",
        "before",
        "remainder",
        "late",
        "spoken",
        "log_bet",
        "mine",
    )

    def __init__(self, id, i, u, t0, presence_minutes_at_open, children, mine=0):
        self.id, self.i, self.u, self.t0, self.presence_minutes_at_open, self.children = (
            id, i, u, t0, presence_minutes_at_open, children
        )
        self.value_of = self.tension = self.peak = self.total = self.late = 0.0
        self.mind = 0
        self.looked = self.spoken = -999
        self.acts, self.scenes, self.parts, self.remainder = [], [], [], []
        self.end = self.came = self.before = self.log_bet = None
        # 1 if opened by an act of the agent, whose delays count from one minute before it is perceived.
        self.mine = mine


class Threads:
    def _init_threads(self):
        self.threads, self.closed, self.thread_count, self.followers, self.known_outcomes = [], [], 0, {}, {}

    def _open_thread(self, i, u, t, presence_minutes):
        # The agent's own acts are not expected outcomes.
        fs = [(v, p, g) for v, p, g in self.graph.children(u) if p > 0.03 and self.unit_name(v)[0] != ME]
        if sum(p for _, p, _ in fs) < 0.3:
            return
        kids = []
        for v, p, g in self._given_the_state(u, i, self._at_this_hour(u, fs)):
            ac = np.concatenate([[0.0], np.cumsum(g[TC.BIN_OF_DELAY[1:121]])])
            kids.append((v, p, np.minimum(1.0, ac / max(ac[-1], 1e-9)), self.graph.on_presence_clock(v)))
        W = np.array([p for _, p, _, _ in kids])
        W = W / max(1.0, W.sum())
        V = np.array([self.value_of(v) for v, *_ in kids])
        m = float((W * V).sum())
        f = Thread(self.thread_count, i, u, t, presence_minutes, kids, int(self.unit_name(u)[0] == ME))
        f.value_of = 0.15 + min(0.85, float((W * np.abs(V - m)).sum()) + 0.5 * abs(m))
        f.remainder = [float(x) for x in W]
        self.thread_count += 1
        self.threads.append(f)

    def _update_pull(self):
        for f in list(self.threads):
            r, tot = [], 0.0
            for v, p, G, pr in f.children:
                e = ((self.presence_minutes - f.presence_minutes_at_open) if pr else (self.t - f.t0)) + f.mine
                r.append(p * (1 - float(G[min(max(e, 0), 120)])))
                tot += p
            s = sum(r)
            missing = max(0.0, 1 - tot)
            f.late = 1 - s / tot
            d = s + missing
            f.remainder = [x / d for x in r] if d > 1e-9 else r
            h = 1 - max(f.remainder + [missing / d if d > 1e-9 else 1])
            f.tension = INNATE["open_part"] * f.value_of * (0.5 * h + max(0.0, 2 * f.late - 1))
            f.peak = max(f.peak, f.tension)
            # Accumulated cost of waiting, in tension-hours; the prospect of a positive outcome reduces it.
            f.total += f.tension / 60 * (
                1 - 1.3 * sum(w for w, x in zip(f.remainder, f.children) if self.value_of(x[0]) > 0.2)
            )
            if s / tot < 0.05:
                self._close_thread(f, None, self._did_not_come(f), None)

    def _on_partner_reaction(self, i, s):
        """Close, on the partner's reaction `i`, the threads of the utterances of the last three minutes."""
        for f in [
            f
            for f in self.threads
            if f.mine and self.t - f.t0 <= 3 and self.unit_name(f.u)[1] in ("warned", "told")
        ]:
            self._close_thread(f, i, s, None)

    def _which_thread(self, top):
        for f in self.threads:
            if f.t0 == top[2] and f.u == top[1]:
                return f

    def _expected(self, thread, u):
        W = thread.remainder
        k = next((k for k, x in enumerate(thread.children) if x[0] == u), None)
        V = [self.value_of(x[0]) for x in thread.children]
        return {
            "p": W[k] if k is not None else 0.0,
            "event": sum(w * v for w, v in zip(W, V)),
            "tension": thread.tension,
            "late": thread.late,
            "fear": sum(w for w, v in zip(W, V) if v < -0.3),
            "wish": sum(w for w, v in zip(W, V) if v > 0.12),
        }

    def _close_or_follow(self, thread, i, u, s, before):
        a = self.followers.setdefault((thread.u, u), [0, 1])
        # This outcome has usually been followed by another one, so the thread stays open.
        if a[0] / a[1] > 0.5:
            thread.parts.append(i)
        else:
            self._close_thread(thread, i, s, before)

    def _more_came(self, top, except_for):
        for f in self.closed[-12:]:
            if f is not except_for and f.t0 == top[2] and f.u == top[1] and f.came is not None:
                self.followers.setdefault((f.u, self.graph.occurrences[f.came][1]), [0, 1])[0] += 1

    def _notice(self, i):
        """Strengthen the episode associated with event `i`, which has reached the workspace."""
        m = self.known_outcomes.get(i)
        if m is not None:
            m.encoding_strength = min(1.3, m.encoding_strength + 0.15)
            m.extra["noticed_day"] = round(self.clock - self.graph.occurrences[i][0], 1)

    def _close_thread(self, f, i, s, before):
        f.end, f.came, f.before = self.t, i, before
        self.threads.remove(f)
        self.closed.append(f)
        self._ended_this_way(f, self.graph.occurrences[i][1] if i is not None else None)
        a = self.sum_of.get(f.u, (0.0, 0.0))
        self.sum_of[f.u] = (0.98 * (a[0] + f.total), 0.98 * (a[1] + 1))
        if i is not None:
            self.graph.spent.add((f.u, f.t0))
            self.followers.setdefault((f.u, self.graph.occurrences[i][1]), [0, 1])[1] += 1
        # The agent's own acts and their outcomes are stored by acting.py.
        if f.mine:
            return
        if self.unit_name(f.u)[0] == PARTNER:
            self._heard_a_question(f, i)
        x = max(f.peak, s["strength"] if s else 0.0, 0.5 * bool(f.acts))
        # Ablation of appraisal: threads are stored at random, in a similar amount.
        if "appraisal" in self.without:
            x = 0.5 if self.rng.random() < 0.3 else 0.0
        if x < 0.2:
            return self._settle_bet(f, i) if f.log_bet is not None else None
        start = self.event_at(f.i)
        facts = []
        c, nothing = self.graph.cause_of(f.i)
        if c and c[0][0] > nothing and self.unit_name(c[0][1])[0] != TC.CLOCK:
            facts.append((c[0][2],) + self.unit_name(c[0][1]))
        facts.append(start)
        facts += [self.event_at(k) for k in f.parts]
        if i is not None:
            facts.append(self.event_at(i))
        # The missing outcome: the one hoped for if the emotion is negative, otherwise the one feared.
        missing = (
            self.unit_name(
                max(f.children, key=lambda x: x[1] * self.value_of(x[0]) * (1 if s["v"] < 0 else -1))[0]
            )
            if i is None and s
            else None
        )
        previous = next(
            (
                m.id
                for m in reversed(self.episodes[-40:])
                if m.kind == "thread" and tuple(m.facts[-1]) == start
            ),
            None,
        )
        a = before or {}
        m = self.store(
            "lived",
            0.1 + x,
            kind="thread",
            facts=facts,
            feel=s,
            valence=s["v"] if s else 0.0,
            expected=round(a.get("p", 0.0), 2),
            was_there=[
                bool(self.seen_by_partner.get(f.i, False)), bool(self.seen_by_partner.get(i, self.present))
            ],
            thread=f.id,
            before=previous,
            extra={
                "tension": round(f.peak, 2),
                "took_long": self.t - f.t0,
                "late": round(a.get("late", 1.0), 2),
                "feared": round(a.get("fear", 0.0), 2),
                "wished": round(a.get("wish", 0.0), 2),
                "did not come": i is None,
                "did_not_come": missing,
            },
        )
        if i is not None:
            self.known_outcomes[i] = m
        if previous is not None and self.episodes[previous].after_order is None:
            self.episodes[previous].after_order = m.id
        if f.log_bet is not None:
            self._settle_bet(f, i)
        if "imagination" not in self.without and f.total > 0.25 and any(pr for *_, pr in f.children):
            self.rework(f)
