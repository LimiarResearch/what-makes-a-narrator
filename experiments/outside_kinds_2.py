# -*- coding: utf-8 -*-
"""Define the second list of externally written sentence kinds, used by exp_new_kinds.py.

It has 16 kinds about one event (ONE_EVENT) and 8 about two (TWO_EVENTS). Each condition depends only on
H[0..k], uses no random numbers and keeps nothing between calls. An event is (t, who, what, cause). What the
agent itself does (LEARNER) is never commented on and does not count as an event of the environment.
"""


class OutsideKind:
    def __init__(self, name, rule, holds, means, about_two=False, by_chance=False):
        self.unit_name, self.rule, self.holds, self.phrase, self.about_two, self.by_chance = (
            name, rule, holds, means, about_two, by_chance
        )

# --- Helper functions ---
PARTNER, LEARNER = "partner", "me"
DAY = 1440
TROUBLE = ("broke", "asked for help")  # problems of a service
BAD_EVENTS = ("broke", "asked for help", "declined", "complained", "doubted", "moved out")
GOOD_EVENTS = (
    "finished",
    "found something",
    "came back",
    "accepted",
    "liked it",
    "laughed",
    "thanked",
    "found out",
    "moved in",
)
CLOSED = ("finished", "found something")  # events that end a job


def _is_agent(H, k):
    return H[k][1] not in (PARTNER, LEARNER)


def _back(H, k, minutes):
    """Yield the indices before `k`, newest first, up to `minutes` back."""
    t0 = H[k][0] - minutes
    j = k - 1
    while j >= 0 and H[j][0] >= t0:
        yield j
        j -= 1


def _today(H, k):
    """Yield the indices before `k` on the same day, newest first."""
    d = H[k][0] // DAY
    j = k - 1
    while j >= 0 and H[j][0] // DAY == d:
        yield j
        j -= 1


def _ancestors(H, k, steps):
    """Yield the index of the cause, of the cause of the cause, and so on, up to `steps` of them."""
    j = H[k][3]
    while j is not None and steps > 0:
        yield j
        j = H[j][3]
        steps -= 1


def _at_home(H, k):
    """Return whether the partner is at home: the last arrival or departure in three days was an arrival."""
    for j in _back(H, k, 3 * DAY):
        if H[j][1] == PARTNER and H[j][2] in ("arrived", "left"):
            return H[j][2] == "arrived"
    return False


def _unanswered(H, k, minutes):
    """Return the requests for help of the last `minutes` not accepted or declined up to `k`, newest first."""
    t0 = H[k][0] - minutes
    answered, open_ones = set(), []
    j = k
    while j >= 0 and H[j][0] >= t0:
        o = H[j][2]
        if o in ("accepted", "declined"):
            answered.add(H[j][3])
        elif o == "asked for help" and j not in answered:
            open_ones.append(j)
        j -= 1
    return open_ones


def _under_way(H, k, minutes):
    """Return the jobs started or resumed in the last `minutes` and still open at `k`, newest first.

    A job stays open until it causes another event of the same service.
    """
    t0 = H[k][0] - minutes
    continued, open_ones = set(), []
    j = k
    while j >= 0 and H[j][0] >= t0:
        c = H[j][3]
        if c is not None and H[c][1] == H[j][1]:
            continued.add(c)
        if H[j][2] in ("started", "came back") and j not in continued:
            open_ones.append(j)
        j -= 1
    return open_ones


def _start(H, k):
    """Return the index of the "started" event of the job that H[k] closes, or None.

    The search follows the causes back, through the request for help if there was one.
    """
    for j in _ancestors(H, k, 8):
        if H[j][2] == "started":
            return j if H[j][1] == H[k][1] else None
    return None


def _duration(H, k):
    """Return the minutes from start to end of the job that H[k] closes, or None if it closes none.

    The wait for help, if there was one, is included.
    """
    if H[k][2] not in CLOSED:
        return None
    i = _start(H, k)
    return None if i is None else H[k][0] - H[i][0]

# --- Conditions on one event ---


def _unprompted(H, k):
    return _is_agent(H, k) and H[k][2] == "started" and H[k][3] is None


def _out_of_hours(H, k):
    h = H[k][0] % DAY // 60
    return H[k][1] != LEARNER and (h < 8 or h >= 18)


def _twice_running(H, k):
    if H[k][1] == LEARNER or H[k][2] == "already knew":
        return False
    n = 1
    for j in _today(H, k):
        if H[j][1] == H[k][1]:
            if H[j][2] != H[k][2]:
                break
            n += 1
    return n == 2


def _missed(H, k):
    return _is_agent(H, k) and not _at_home(H, k)


def _in_full_swing(H, k):
    if not _is_agent(H, k) or H[k][2] in BAD_EVENTS:
        return False
    n = 1
    for j in _back(H, k, 30):
        if H[j][1] == H[k][1]:
            n += 1
            if n >= 6:
                return True
    return False


def _dry_spell(H, k):
    if not _is_agent(H, k) or H[k][2] not in CLOSED:
        return False
    for j in _back(H, k, 3 * DAY):
        if H[j][1] == H[k][1] and H[j][2] in CLOSED:
            return H[k][0] - H[j][0] > 60
    return False


def _coming_and_going(H, k):
    if H[k][1] != PARTNER or H[k][2] not in ("arrived", "left"):
        return False
    n = 1
    for j in _back(H, k, 180):
        if H[j][1] == PARTNER and H[j][2] in ("arrived", "left"):
            n += 1
            if n >= 3:
                return True
    return False


def _as_usual(H, k):
    if H[k][1] == LEARNER:
        return False
    days = set()
    for j in _back(H, k, 3 * DAY + 15):
        if H[j][1] == H[k][1] and H[j][2] == H[k][2]:
            missing = H[k][0] - H[j][0]
            d = (missing + DAY // 2) // DAY
            if d in (1, 2, 3) and abs(missing - d * DAY) <= 15:
                days.add(d)
                if len(days) >= 2:
                    return True
    return False


def _got_going(H, k):
    if not _is_agent(H, k) or H[k][2] != "finished":
        return False
    n = 1
    for j in _back(H, k, 120):
        if H[j][1] != H[k][1] or H[j][0] // DAY != H[k][0] // DAY:
            continue
        if H[j][2] in TROUBLE:
            return n >= 2
        if H[j][2] == "finished":
            n += 1
    return False


def _party(H, k):
    if H[k][1] == LEARNER or H[k][2] not in BAD_EVENTS:
        return False
    n = 0
    for j in _today(H, k):
        if H[j][2] in BAD_EVENTS:
            return False
        if H[j][2] in GOOD_EVENTS:
            n += 1
            if n >= 3:
                return True
    return False


def _domino(H, k):
    if H[k][1] == LEARNER:
        return False
    who, handovers = H[k][1], 0
    for j in _ancestors(H, k, 14):
        if H[j][1] == LEARNER or H[k][0] - H[j][0] > 180:
            return False
        if H[j][1] != who:
            who = H[j][1]
            handovers += 1
            if handovers >= 3:
                return True
    return False


def _queue(H, k):
    return H[k][1] != LEARNER and len(_unanswered(H, k, 3 * DAY)) >= 2


def _than_yesterday(H, k):
    if H[k][1] == LEARNER or H[k][2] == "already knew":
        return False
    d = H[k][0] // DAY
    predict_tone_today, yesterday = 1, 0
    j = k - 1
    while j >= 0 and H[j][0] // DAY >= d - 1:
        if H[j][1] == H[k][1] and H[j][2] == H[k][2]:
            if H[j][0] // DAY == d:
                predict_tone_today += 1
            else:
                yesterday += 1
        j -= 1
    return predict_tone_today > yesterday >= 1


def _last_missing(H, k):
    if not _is_agent(H, k) or H[k][2] not in CLOSED:
        return False
    if _under_way(H, k, DAY // 2):
        return False
    return any(H[j][2] in CLOSED and H[j][1] != H[k][1] for j in _back(H, k, 60))


def _faster(H, k):
    d = _duration(H, k) if _is_agent(H, k) else None
    if d is None:
        return False
    for j in _back(H, k, 3 * DAY):
        if H[j][1] == H[k][1]:
            before = _duration(H, j)
            if before is not None:
                return d < before
    return False


def _seen_before(H, k):
    if H[k][1] == LEARNER:
        return False
    day = [(H[k][1], H[k][2])] + [(H[j][1], H[j][2]) for j in _today(H, k) if H[j][1] != LEARNER]
    scene = day[:3]
    return len(scene) == 3 and any(day[i:i + 3] == scene for i in range(3, len(day) - 2))


ONE_EVENT = [
    OutsideKind(
        "mandar",
        "an agent started a job and nothing had caused it",
        _unprompted,
        lambda v, a, b=None: f"{v.subject_pronoun(a[0])} {v.v(*a)} sem ninguém mandar",
    ),
    OutsideKind(
        "expediente",
        "it happened before 8 in the morning or from 6 in the evening on",
        _out_of_hours,
        lambda v, a, b=None: f"{v.subject_pronoun(a[0])} {v.v(*a)} fora do expediente",
    ),
    OutsideKind(
        "seguidas",
        "it is the second time in a row, today, that the same one does the same thing with nothing else in "
        "between (the third time does not count)",
        _twice_running,
        lambda v, a, b=None: f"{v.subject_pronoun(a[0])} {v.v(*a)} duas vezes seguidas",
    ),
    OutsideKind(
        "perdeu",
        "an agent did something while the partner is out of the house",
        _missed,
        lambda v, a, b=None: f"essa {v.subject_pronoun('partner')} perdeu , {v.subject_pronoun(a[0])} {v.v(*a)}",
    ),
    OutsideKind(
        "corda",
        "it is at least the sixth thing this agent does in half an hour, and this one is not bad",
        _in_full_swing,
        lambda v, a, b=None: f"{v.subject_pronoun(a[0])} está com a corda toda , {v.v(*a)}",
    ),
    OutsideKind(
        "jejum",
        "it finished (or found something), and it had been more than an hour since it had finished or found "
        "anything",
        _dry_spell,
        lambda v, a, b=None: f"acabou o jejum {v.of_whom(a[0])} , {v.v(*a)}",
    ),
    OutsideKind(
        "vaivém",
        "the partner arrived or left, at least their third passage through the door in three hours",
        _coming_and_going,
        lambda v, a, b=None: f"{v.subject_pronoun(a[0])} {v.v(*a)} , que vaivém",
    ),
    OutsideKind(
        "costume",
        "it did this same thing at about this hour (15 minutes) on at least two of the three days before",
        _as_usual,
        lambda v, a, b=None: f"como de costume a essa hora , {v.subject_pronoun(a[0])} {v.v(*a)}",
    ),
    OutsideKind(
        "engrenou",
        "it had trouble at most two hours ago (it broke or asked for help) and has since finished at least "
        "twice, counting this one",
        _got_going,
        lambda v, a, b=None: f"agora {v.subject_pronoun(a[0])} engrenou , {v.v(*a)}",
    ),
    OutsideKind(
        "festa",
        "something bad happened just when the house had had, today, three or more good things with nothing "
        "bad in between",
        _party,
        lambda v, a, b=None: f"{v.subject_pronoun(a[0])} {v.v(*a)} e estragou a festa",
    ),
    OutsideKind(
        "dominó",
        "it is the end of a chain of causes that went from one to another at least three times in three hours",
        _domino,
        lambda v, a, b=None: f"foi efeito dominó , {v.subject_pronoun(a[0])} {v.v(*a)}",
    ),
    OutsideKind(
        "fila",
        "at this time there are at least two requests for help that nobody has answered",
        _queue,
        lambda v, a, b=None: f"{v.subject_pronoun(a[0])} {v.v(*a)} , e tem fila de pedidos sem resposta",
    ),
    OutsideKind(
        "ontem",
        "today it has already done this more often than in the whole day before (and the day before at "
        "least once)",
        _than_yesterday,
        lambda v, a, b=None: f"hoje {v.subject_pronoun(a[0])} já {v.v(*a)} mais vezes que ontem",
    ),
    OutsideKind(
        "faltava",
        "it finished (or found something), and it was the only job under way in the house; another one had "
        "closed its own at most an hour ago",
        _last_missing,
        lambda v, a, b=None: f"só faltava {v.subject_pronoun(a[0])} {v.v(a[0], a[1], 'inf')} , e {v.v(*a)}",
    ),
    OutsideKind(
        "depressa",
        "it finished (or found something) in fewer minutes, from start to end, than it took for the last "
        "job it had closed",
        _faster,
        lambda v, a, b=None: f"{v.subject_pronoun(a[0])} {v.v(*a)} mais depressa que da última vez",
    ),
    OutsideKind(
        "filme",
        "the last three events of the house, this one and the two before it, have already come today in "
        "this same order",
        _seen_before,
        lambda v, a, b=None: f"já vi esse filme hoje , {v.subject_pronoun(a[0])} {v.v(*a)}",
    ),
]

# --- Conditions on two events ---


def _order_done(H, k):
    if not _is_agent(H, k) or H[k][2] != "finished":
        return None
    i = _start(H, k)
    if i is None:
        return None
    j = H[i][3]
    return j if j is not None and _is_agent(H, j) and H[j][1] != H[k][1] else None


def _awaiting(H, k):
    if H[k][1] == LEARNER:
        return None
    for j in reversed(_unanswered(H, k, DAY)):
        if H[j][1] != H[k][1] and H[j][0] // DAY == H[k][0] // DAY and H[k][0] - H[j][0] >= 30:
            return j
    return None


def _coincidence(H, k):
    if H[k][1] == LEARNER:
        return None
    before = set(_ancestors(H, k, 12))
    for j in _back(H, k, 0):
        if H[j][1] in (H[k][1], LEARNER) or j in before:
            continue
        if H[k][3] is not None and H[j][3] == H[k][3]:
            continue
        return j
    return None


def _compensation(H, k):
    if not _is_agent(H, k) or H[k][2] not in ("finished", "found something", "came back"):
        return None
    before = set(_ancestors(H, k, 12))
    for j in _back(H, k, 15):
        if H[j][2] in ("broke", "asked for help", "declined") and H[j][1] != H[k][1] and j not in before:
            return j
    return None


def _splashed(H, k):
    j = H[k][3]
    if H[k][1] == LEARNER or j is None or H[j][1] in (H[k][1], LEARNER):
        return None
    return j if H[j][2] in ("broke", "asked for help", "declined") else None


def _good_time(H, k):
    if not _is_agent(H, k) or H[k][2] not in ("finished", "found something", "came back"):
        return None
    for j in _back(H, k, 20):
        if H[j][1] == PARTNER and H[j][2] in ("arrived", "left"):
            return j if H[j][2] == "arrived" else None
    return None


def _started_first(H, k):
    if not _is_agent(H, k) or H[k][2] not in CLOSED:
        return None
    i = _start(H, k)
    if i is None:
        return None
    for j in range(k - 1, i, -1):
        if H[j][2] in CLOSED and H[j][1] != H[k][1]:
            s = _start(H, j)
            if s is not None and H[s][0] > H[i][0]:
                return j
    return None


def _tied(H, k):
    if not _is_agent(H, k):
        return None
    how_many_times, last = {H[k][1]: 1}, {}
    for j in _today(H, k):
        if H[j][2] == H[k][2] and _is_agent(H, j):
            how_many_times[H[j][1]] = how_many_times.get(H[j][1], 0) + 1
            last.setdefault(H[j][1], j)
    n = how_many_times[H[k][1]]
    equals = [last[q] for q in last if q != H[k][1] and how_many_times[q] == n]
    return max(equals) if n >= 2 and equals else None


TWO_EVENTS = [
    OutsideKind(
        "encomenda",
        "a finished a job that only started because of what b, another agent, did",
        _order_done,
        lambda v, a, b: f"{v.subject_pronoun(a[0])} {v.v(*a)} a encomenda {v.of_whom(b[0])}",
        about_two=True,
    ),
    OutsideKind(
        "aguardo",
        "while a happens, another agent has been waiting for half an hour or more for an answer to the "
        "request for help b (the oldest of today)",
        _awaiting,
        lambda v, a, b: f"{v.subject_pronoun(a[0])} {v.v(*a)} , e {v.subject_pronoun(b[0])} segue no aguardo",
        about_two=True,
    ),
    OutsideKind(
        "coincidência",
        "a and b are by different ones, fell in the same minute, and neither came from the other nor both "
        "from the same cause",
        _coincidence,
        lambda v, a, b: f"que coincidência , {v.subject_pronoun(b[0])} {v.v(*b)} e {v.subject_pronoun(a[0])} {v.v(*a)} no mesmo minuto",
        about_two=True,
    ),
    OutsideKind(
        "compensação",
        "a is good, and in the last 15 minutes another one had something bad, b, which is not among the "
        "causes of a",
        _compensation,
        lambda v, a, b: f"{v.subject_pronoun(b[0])} {v.v(*b)} , em compensação {v.subject_pronoun(a[0])} {v.v(*a)}",
        about_two=True,
    ),
    OutsideKind(
        "respingou",
        "b is bad (broke, asked for help or declined) and was the direct cause of a, which is by another one",
        _splashed,
        lambda v, a, b: f"{v.subject_pronoun(b[0])} {v.v(*b)} e respingou {v.in_whom(a[0])} , que {v.v(*a)}",
        about_two=True,
    ),
    OutsideKind(
        "boa",
        "the partner arrived (b) at most 20 minutes ago, is still in the house, and an agent did something "
        "good (a)",
        _good_time,
        lambda v, a, b: f"{v.subject_pronoun(b[0])} {v.v(*b)} em boa hora , {v.subject_pronoun(a[0])} {v.v(*a)}",
        about_two=True,
    ),
    OutsideKind(
        "largou",
        "a closed a job that had started before the job of b, but b, by another one, closed first",
        _started_first,
        lambda v, a, b: f"{v.subject_pronoun(a[0])} largou na frente {v.of_whom(b[0])} , mas só {v.v(*a)} agora",
        about_two=True,
    ),
    OutsideKind(
        "empatou",
        "with this one, a has done this thing today as often as another agent, twice or more; b is the "
        "other's last",
        _tied,
        lambda v, a, b: f"{v.subject_pronoun(a[0])} {v.v(*a)} e empatou com {v.subject_pronoun(b[0])} no placar de hoje",
        about_two=True,
    ),
]
