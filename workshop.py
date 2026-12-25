"""Workshop simulator: the services and the partner, without the agent.

Eight services work for one simulated partner. Everything that the agent can perceive is an event (who, what),
such as ("code", "broke") or ("partner", "accepted"). The events follow a causal structure that the agent is
not told:

  code -> tests -> review -> release   a chain; a failed test sends the work back to code
  database -> backup                   every night, at about 02:00
  research                             twice on each weekday; reports findings, sometimes ends in a question
  mail                                 arrives at random times on weekdays, sometimes needs an answer

All services except the tests sometimes need the partner, each with its own delay. The partner arrives, has
lunch, takes breaks and leaves. They answer most questions soon; four in ten go unnoticed at first and are
answered 30 to 90 minutes later.

Every seven days a new configuration (`household`) is drawn: the active services, the partner's time of
arrival, the pace of work, and several probabilities of failure, request and approval. A regularity of one
configuration need not hold in the next.

Each service emits short first-person reports ("i started", "i finished", "broke", "i need you"), which
world.py converts into events about that service.
"""

import heapq
import numpy as np

DAY = 1440
CODE, TEST, REVIEW, RELEASE, RESEARCH, DATABASE, BACKUP, MAIL = AGENTS = (
    "code",
    "tests",
    "review",
    "release",
    "research",
    "database",
    "backup",
    "mail",
)
FINISHED, STARTED, BROKE, NEEDS, FOUND, RESUMED, ARRIVED = WORDS = (
    "i finished",
    "i started",
    "broke",
    "i need you",
    "i found",
    "i resumed",
    "arrived",
)
PARTNER = "partner"
HOUSEHOLD_DAYS = 7
P_MISSED = 0.4  # fraction of the questions that the partner does not notice at first


class World:
    def __init__(self, seed, control=None):
        self.seed, self.control = int(seed), control
        self.t = -1
        # One random stream per process, so that extra draws in one leave the others unchanged.
        self.g = np.random.default_rng(self.seed)  # the services, and the partner's schedule and answers
        self.gv = np.random.default_rng(self.seed * 1000 + 13)  # unnoticed questions and their delay
        self.gc = np.random.default_rng(self.seed * 1000 + 31)  # the seven-day configurations
        self.queue, self.order = [], 0  # scheduled events: (minute, order, kind, payload)
        self.open_tasks = {a: 0 for a in AGENTS}
        self.questions = []  # pending questions: {agent, t, answer_at}
        self.present, self.day_plan, self.paused_until = False, [], -1
        self.household, self.households, self.p_yes = None, [], {}
        self.counts, self.yes, self.no = {}, 0, 0

    def day(self):
        return self.t // DAY

    def weekday(self):
        return self.day() % 7  # 0 = Monday

    def step(self):
        """Advance the simulation by one minute and return the counts of that minute.

        For each service: how often it emitted each of WORDS, followed by its number of open tasks. For the
        partner: approvals, refusals, number of pending questions, and presence.
        """
        self.t += 1
        self.counts = {a: {w: 0 for w in WORDS} for a in AGENTS}
        self.yes = self.no = 0
        if self.t % DAY == 0:
            if self.day() % HOUSEHOLD_DAYS == 0:
                self._change_household()
            self._plan_day()
        self._update_presence()
        if self.present and self.open_tasks[CODE] < 3 and self.g.random() < self.household["pace"]:
            self._code_starts()
        while self.queue and self.queue[0][0] <= self.t:
            _, _, kind, payload = heapq.heappop(self.queue)
            getattr(self, "_" + kind)(**payload)
        self._reply()
        self._handle_inbox()
        out = {a: [self.counts[a][w] for w in WORDS] + [self.open_tasks[a]] for a in AGENTS}
        out[PARTNER] = [self.yes, self.no, len(self.questions), self.present]
        return out

    # --- Seven-day configurations ---

    def _change_household(self):
        g = self.gc
        self.household = {
            "since": self.t,
            "active": [CODE, TEST] + [a for a in AGENTS[2:] if g.random() < 0.8],
            "arrival": int(g.integers(7 * 60, 11 * 60)),
            "pace": float(g.uniform(1 / 45, 1 / 20)),
            "slowness": float(g.uniform(0.7, 1.5)),
            "p_code_breaks": float(g.uniform(0.1, 0.3)),
            "p_test_breaks": float(g.uniform(0.1, 0.35)),
            "p_review_asks": float(g.uniform(0.15, 0.45)),
            "p_release_breaks": float(g.uniform(0.05, 0.25)),
            "mail_per_day": float(g.uniform(2, 10)),
            "p_mail_asks": float(g.uniform(0.2, 0.6)),
        }
        self.households.append(self.household)
        self.p_yes = {a: float(g.uniform(0.5, 0.95)) for a in AGENTS}

    def _has(self, agent):
        return agent in self.household["active"]

    # --- Partner ---

    def _plan_day(self):
        g, h = self.g, self.household
        midnight, weekday = self.day() * DAY, self.weekday()
        if weekday < 5:
            arrives = h["arrival"] + int(g.integers(-20, 21))
            lunch = arrives + 195 + int(g.integers(-15, 16))
            back = lunch + 60 + int(g.integers(-15, 16))
            leaves = arrives + 570 + int(g.integers(-40, 41))
            self.day_plan = [(midnight + arrives, midnight + lunch), (midnight + back, midnight + leaves)]
            if self._has(RESEARCH):
                for base, slack in ((arrives + 30, 20), (back + 45, 30)):
                    start = midnight + base + int(g.integers(-slack, slack + 1))
                    self._schedule(start, "research_starts", {}, is_causal=False)
            if self._has(MAIL):
                for _ in range(int(g.poisson(h["mail_per_day"]))):
                    at = midnight + int(g.integers(arrives - 60, leaves + 60))
                    self._schedule(at, "mail_arrives", {}, is_causal=False)
        elif weekday == 5 and g.random() < 0.3:
            self.day_plan = [(midnight + 10 * 60, midnight + 13 * 60)]
        else:
            self.day_plan = []
        if self._has(DATABASE):
            self._schedule(midnight + 120 + int(g.integers(0, 4)), "database_starts", {}, is_causal=False)

    def _update_presence(self):
        t = self.t
        planned = any(a <= t < b for a, b in self.day_plan)
        if planned and t > self.paused_until and self.g.random() < 1 / 90:
            self.paused_until = t + int(self.g.integers(5, 16))
        self.present = planned and t > self.paused_until

    def _reply(self):
        """Answer the pending questions. Implemented in world.py, which also records the causes."""
        raise NotImplementedError

    def _handle_inbox(self):
        """Process what the agent said to the partner. Implemented in world.py."""

    # --- Scheduling of events ---

    def _emit(self, agent, word):
        self.counts[agent][word] += 1

    def _after(self, minutes):
        """Return the minute at which a consequence occurs: `minutes` from now, at least one.

        In the control environment without causal structure ("no_causes"), it is sampled uniformly at random
        from the next 24 hours.
        """
        if self.control == "no_causes":
            return self.t + 1 + int(self.g.integers(0, DAY))
        return self.t + max(1, int(round(minutes)))

    def _schedule(self, when, kind, payload, is_causal=True):
        self.order += 1
        heapq.heappush(self.queue, (int(when), self.order, kind, payload))

    def _lasts(self, mean, sigma=0.35):
        mean = mean * self.household["slowness"]
        return max(3, int(round(float(self.g.lognormal(np.log(mean), sigma)))))

    def _start(self, agent):
        self._emit(agent, STARTED)
        self.open_tasks[agent] += 1

    def _end(self, agent, word=FINISHED):
        self._emit(agent, word)
        self.open_tasks[agent] = max(0, self.open_tasks[agent] - 1)

    # --- Services ---

    def _code_starts(self, fix=False):
        self._start(CODE)
        lasts = self._lasts(10 if fix else 14)
        if not fix and self.g.random() < self.household["p_code_breaks"]:
            self._schedule(self._after(0.6 * lasts), "breaks", {"agent": CODE})
        else:
            self._schedule(self._after(lasts), "code_finishes", {})

    def _code_finishes(self):
        self._end(CODE)
        self._schedule(self._after(1 + int(self.g.integers(0, 2))), "test_starts", {})

    def _code_fix(self):
        self._code_starts(fix=True)

    def _test_starts(self):
        self._start(TEST)
        if self.g.random() < self.household["p_test_breaks"]:
            self._schedule(self._after(self._lasts(6, 0.15)), "test_breaks", {})
        else:
            self._schedule(self._after(self._lasts(9, 0.15)), "test_finishes", {})

    def _test_breaks(self):
        self._end(TEST, BROKE)
        self._schedule(self._after(3 + int(self.g.integers(0, 3))), "code_fix", {})

    def _test_finishes(self):
        self._end(TEST)
        if self._has(REVIEW):
            self._schedule(self._after(1 + int(self.g.integers(0, 3))), "review_starts", {})

    def _review_starts(self):
        self._start(REVIEW)
        if self.g.random() < self.household["p_review_asks"]:
            self._schedule(self._after(self._lasts(8, 0.2)), "request", {"agent": REVIEW})
        else:
            self._schedule(self._after(self._lasts(6, 0.2)), "review_finishes", {})

    def _review_finishes(self):
        self._end(REVIEW)
        if self._has(RELEASE):
            self._schedule(self._after(1 + int(self.g.integers(0, 2))), "release_starts", {})

    def _release_starts(self):
        self._start(RELEASE)
        if self.g.random() < self.household["p_release_breaks"]:
            self._schedule(self._after(2), "breaks", {"agent": RELEASE})
        else:
            self._schedule(self._after(self._lasts(4, 0.2)), "finishes", {"agent": RELEASE})

    def _breaks(self, agent):
        self._emit(agent, BROKE)
        delay = 1 if agent == RELEASE else 2 + int(self.g.integers(0, 3))
        self._schedule(self._after(delay), "request", {"agent": agent})

    def _request(self, agent):
        self._emit(agent, NEEDS)
        self.questions.append({"agent": agent, "t": self.t, "answer_at": None})

    def _resume(self, agent):
        self._emit(agent, RESUMED)
        if agent == CODE:
            self._schedule(self._after(float(self.g.normal(8, 2))), "code_finishes", {})
        elif agent == REVIEW:
            self._schedule(self._after(float(self.g.normal(4, 1))), "review_finishes", {})
        else:
            # This delay is drawn in every case, even when the service has a fixed one.
            drawn = int(self.g.integers(20, 41))
            delay = {RELEASE: 3, DATABASE: 30, BACKUP: 10, MAIL: 1}.get(agent, drawn)
            self._schedule(self._after(delay), "finishes", {"agent": agent})

    def _finishes(self, agent):
        self._end(agent)
        if agent == DATABASE and self._has(BACKUP):
            self._schedule(self._after(2 + int(self.g.integers(0, 3))), "backup_starts", {})

    def _research_starts(self):
        self._start(RESEARCH)
        lasts = int(self.g.integers(50, 91))
        for _ in range(int(self.g.integers(1, 4))):
            self._schedule(self._after(int(self.g.integers(8, lasts - 5))), "finds", {})
        at = self._after(lasts)
        self._schedule(at, "request" if self.g.random() < 0.3 else "finishes", {"agent": RESEARCH})

    def _finds(self):
        self._emit(RESEARCH, FOUND)

    def _database_starts(self):
        self._start(DATABASE)
        if self.g.random() < 1 / 8:
            self._schedule(self._after(18 + int(self.g.integers(-3, 4))), "breaks", {"agent": DATABASE})
        else:
            self._schedule(self._after(float(self.g.normal(30, 4))), "finishes", {"agent": DATABASE})

    def _backup_starts(self):
        self._start(BACKUP)
        if self.g.random() < 0.1:
            self._schedule(self._after(6), "breaks", {"agent": BACKUP})
        else:
            self._schedule(self._after(float(self.g.normal(12, 2))), "finishes", {"agent": BACKUP})

    def _mail_arrives(self):
        self._emit(MAIL, ARRIVED)
        if self.g.random() < self.household["p_mail_asks"]:
            self.open_tasks[MAIL] += 1
            self._schedule(self._after(int(self.g.integers(0, 2))), "request", {"agent": MAIL})
