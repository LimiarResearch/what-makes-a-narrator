# -*- coding: utf-8 -*-
"""Define the first list of externally written sentence kinds, used by exp_new_kinds.py.

Each kind is a comment on what happens in the environment, with the condition under which it is said. They
were written by a language model in a separate session, which was not told how the agent learns.

  ONE_EVENT     16 kinds that comment on one event: `holds`(H, k) gives True or False
  TWO_EVENTS    8 kinds that comment on H[k] together with an older event: `holds`(H, k) gives the index of
                the older one, or None

An event of the history H is (minute, who, what, index of the cause). Every condition depends only on H[0..k],
uses no random numbers, keeps nothing between calls and looks at most three days back. The exceptions are
"caras" and the test of whether the partner is at home, which go back to the last occurrence, and the chain of
causes, which goes back to its origin. The name of each kind is a word that only that kind uses.
"""

DAY = 1440
BAD_EVENTS = {"broke", "asked for help", "declined", "complained", "doubted"}
GOOD_EVENTS = {
    "finished", "came back", "found something", "accepted", "liked it", "laughed", "thanked", "found out"
}
REACTIONS = {"liked it", "laughed", "thanked", "already knew", "complained", "doubted", "found out"}


class OutsideKind:
    def __init__(self, name, rule, holds, means, about_two=False):
        self.unit_name, self.rule, self.holds, self.phrase, self.about_two, self.by_chance = (
            name, rule, holds, means, about_two, False
        )

# --- Helper functions ---


def _back_minutes(H, k, minutes):
    """Yield the indices before `k`, newest first, up to `minutes` back."""
    t = H[k][0]
    for i in range(k - 1, -1, -1):
        if t - H[i][0] > minutes:
            return
        yield i


def _back_days(H, k, days):
    """Yield the indices before `k`, newest first: the same day and up to `days` calendar days before it."""
    d = H[k][0] // DAY
    for i in range(k - 1, -1, -1):
        if d - H[i][0] // DAY > days:
            return
        yield i


def _cause_chain(H, k):
    """Yield the index of the cause, of the cause of the cause, and so on."""
    c = H[k][3]
    while c is not None:
        yield c
        c = H[c][3]


def _last_door(H, k):
    """Return the index of the partner's last arrival or departure before `k`, or None."""
    for i in range(k - 1, -1, -1):
        if H[i][1] == "partner" and H[i][2] in ("arrived", "left"):
            return i
    return None


def _outcome(o):
    """Return +1 for a good outcome, -1 for a bad one and 0 for an event that is not an outcome."""
    return 1 if o in ("finished", "accepted") else -1 if o in ("broke", "asked for help", "declined") else 0


def _still_open(H, k, fits, minutes=3 * DAY):
    """Return the events accepted by `fits` that had no continuation up to `k`, newest first.

    An event has a continuation if it caused another one; "found something" does not count as a continuation.
    """
    continued, r = set(), []
    for i in [k] + list(_back_minutes(H, k, minutes)):
        if H[i][3] is not None and H[i][2] != "found something":
            continued.add(H[i][3])
        if i not in continued and fits(i):
            r.append(i)
    return r


def _to(v, who):
    s = v.subject_pronoun(who)
    return "pro " + s[2:] if s.startswith("o ") else "pra " + s[2:] if s.startswith("a ") else "pra " + s


def _at(v, who):
    s = v.subject_pronoun(who)
    return "ao " + s[2:] if s.startswith("o ") else "à " + s[2:] if s.startswith("a ") else "a " + s

# --- Conditions on one event ---


def _lunchtime(H, k):
    return 12 <= H[k][0] % DAY // 60 < 14


def _out_of_nothing(H, k):
    return H[k][3] is None


def _long_time_no_see(H, k):
    if H[k][2] in ("left", "moved out"):
        return False
    for i in range(k - 1, -1, -1):
        if H[i][1] == H[k][1]:
            return H[k][0] - H[i][0] >= 120
    return False


def _after_a_lull(H, k):
    return k > 0 and H[k][0] - H[k - 1][0] >= 10


def _lost_count(H, k):
    n = 1
    for i in _back_days(H, k, 0):
        n += H[i][1] == H[k][1] and H[i][2] == H[k][2]
    return n >= 10


def _this_time(H, k):
    now = _outcome(H[k][2])
    if not now:
        return False
    for i in _back_minutes(H, k, 3 * DAY):
        if H[i][1] == H[k][1] and _outcome(H[i][2]):
            return _outcome(H[i][2]) != now
    return False


def _only_this_one(H, k):
    if k < 5 or H[k][0] - H[k - 5][0] > 180:
        return False
    return sum(H[i][1] == H[k][1] for i in range(k - 5, k + 1)) >= 4


def _on_a_roll(H, k):
    if _outcome(H[k][2]) != 1:
        return False
    n = 1
    for i in _back_minutes(H, k, 3 * DAY):
        if H[i][1] == H[k][1]:
            d = _outcome(H[i][2])
            if d == -1:
                return False
            n += d
            if n >= 5:
                return True
    return False


def _on_top_of_that(H, k):
    return (
        H[k][2] in BAD_EVENTS
        and any(H[i][2] in BAD_EVENTS and H[i][1] != H[k][1] for i in _back_minutes(H, k, 30))
    )


def _under_her_nose(H, k):
    if H[k][2] not in BAD_EVENTS or H[k][1] == "partner":
        return False
    p = _last_door(H, k)
    return p is not None and H[p][2] == "arrived"


def _every_single_day(H, k):
    if H[k][2] not in BAD_EVENTS:
        return False
    today = H[k][0] // DAY
    days = {H[i][0] // DAY for i in _back_days(H, k, 3) if H[i][1] == H[k][1] and H[i][2] == H[k][2]}
    return {today - 1, today - 2, today - 3} <= days


def _every_so_often(H, k):
    n = 0
    for i in _back_minutes(H, k, 2 * DAY):
        if H[i][1] == H[k][1] and H[i][2] == H[k][2]:
            if H[k][0] - H[i][0] <= 180:
                return False
            n += 1
    return n >= 3


def _with_difficulty(H, k):
    return (
        H[k][2] == "finished"
        and any(H[c][1] == H[k][1] and H[c][2] in ("broke", "asked for help") for c in _cause_chain(H, k))
    )


def _nothing_left_halfway(H, k):
    if H[k][2] != "finished":
        return False
    return not _still_open(
        H, k, lambda i: H[i][1] == H[k][1] and H[i][2] in ("started", "came back", "broke", "asked for help")
    )


def _later_than_normal(H, k):
    _, who, action, c = H[k][:4]
    if c is None or action not in ("finished", "found something", "accepted", "declined", "arrived"):
        return False
    usual_delay = H[k][0] - H[c][0]
    before = sorted(
        H[i][0] - H[H[i][3]][0]
        for i in _back_minutes(H, k, 3 * DAY)
        if H[i][1] == who and H[i][2] == action and H[i][3] is not None and H[H[i][3]][2] == H[c][2]
    )
    if len(before) < 3:
        return False
    m = len(before) // 2
    middle = before[m] if len(before) % 2 else (before[m - 1] + before[m]) / 2
    return usual_delay >= 1.25 * middle and usual_delay - middle >= 3


def _outside_its_hours(H, k):
    if H[k][2] in REACTIONS:
        return False
    today, clock, n = H[k][0] // DAY, H[k][0] % DAY, 0
    for i in _back_days(H, k, 3):
        if H[i][1] == H[k][1] and H[i][2] == H[k][2] and H[i][0] // DAY < today:
            if abs(H[i][0] % DAY - clock) <= 60:
                return False
            n += 1
    return n >= 3


def _say_under_her_nose(v, a, b=None):
    own = "do seu nariz" if v.r("partner") == "O" else f"do nariz {v.of_whom('partner')}"
    return f"bem debaixo {own} , {v.subject_pronoun(a[0])} {v.v(*a)}"


ONE_EVENT = [
    OutsideKind(
        "almoço",
        "it happened between noon and two in the afternoon",
        _lunchtime,
        lambda v, a, b=None: f"bem na hora do almoço , {v.subject_pronoun(a[0])} {v.v(*a)}",
    ),
    OutsideKind(
        "nem",
        "nothing brought it about: it has no cause",
        _out_of_nothing,
        lambda v, a, b=None: f"sem mais nem menos , {v.subject_pronoun(a[0])} {v.v(*a)}",
    ),
    OutsideKind(
        "caras",
        "whoever did it had done nothing of any kind for two hours or more; and it is not a goodbye "
        "(leaving, moving out)",
        _long_time_no_see,
        lambda v, a, b=None: f"olha quem deu as caras , {v.subject_pronoun(a[0])} {v.v(*a)}",
    ),
    OutsideKind(
        "calmo",
        "before this the whole house went ten minutes or more with nothing happening",
        _after_a_lull,
        lambda v, a, b=None: f"estava tudo calmo , aí {v.subject_pronoun(a[0])} {v.v(*a)}",
    ),
    OutsideKind(
        "conta",
        "the same one did the same thing at least ten times today, counting this one",
        _lost_count,
        lambda v, a, b=None: f"já perdi a conta de quantas vezes {v.subject_pronoun(a[0])} {v.v(*a)} hoje",
    ),
    OutsideKind(
        "dessa",
        "it turned out the opposite of the same one's last time: right (finished, accepted) where it had "
        "gone wrong (broke, asked for help, declined), or the reverse",
        _this_time,
        lambda v, a, b=None: f"dessa vez {v.subject_pronoun(a[0])} {v.v(*a)}",
    ),
    OutsideKind(
        "dá",
        "of the last six events of the house, counting this one and all within three hours, four or more "
        "are by the same one",
        _only_this_one,
        lambda v, a, b=None: f"agora só dá {v.subject_pronoun(a[0])} , {v.v(*a)}",
    ),
    OutsideKind(
        "segura",
        "it went right, and it is at least the fifth time in a row that things go right for it, with "
        "nothing wrong in between",
        _on_a_roll,
        lambda v, a, b=None: f"ninguém segura {v.subject_pronoun(a[0])} , {v.v(*a)}",
    ),
    OutsideKind(
        "cima",
        "it is a bad thing, and in the last half hour another one had already done a bad thing",
        _on_top_of_that,
        lambda v, a, b=None: f"e ainda por cima {v.subject_pronoun(a[0])} {v.v(*a)}",
    ),
    OutsideKind(
        "nariz",
        "it is a bad thing by an agent, with the partner at home",
        _under_her_nose,
        _say_under_her_nose,
    ),
    OutsideKind(
        "santo",
        "it is a bad thing, and the same one did the same thing on each of the three days before",
        _every_single_day,
        lambda v, a, b=None: f"todo santo dia é isso , {v.subject_pronoun(a[0])} {v.v(*a)}",
    ),
    OutsideKind(
        "vira",
        "the same one did the same thing three times or more in two days, but not in the last three hours",
        _every_so_often,
        lambda v, a, b=None: f"vira e mexe é isso , {v.subject_pronoun(a[0])} {v.v(*a)}",
    ),
    OutsideKind(
        "trancos",
        "it finished, and somewhere along the chain of causes that led here it had itself broken or asked "
        "for help",
        _with_difficulty,
        lambda v, a, b=None: f"aos trancos e barrancos , {v.subject_pronoun(a[0])} {v.v(*a)}",
    ),
    OutsideKind(
        "metade",
        "it finished, and nothing of its own is left open: nothing started without an end, nothing broken "
        "or asked without an answer",
        _nothing_left_halfway,
        lambda v, a, b=None: f"{v.subject_pronoun(a[0])} {v.v(*a)} e não deixou nada pela metade",
    ),
    OutsideKind(
        "normal",
        "the time since the cause was at least 1.25 times its own median over the last three days (three "
        "times or more, with the same kind of cause), and at least three minutes longer; for finishing, "
        "finding, accepting, declining and arriving",
        _later_than_normal,
        lambda v, a, b=None: f"{v.subject_pronoun(a[0])} demorou mais do que o normal pra {v.v(*a, 'inf')}",
    ),
    OutsideKind(
        "fora",
        "on the three days before, it did this three times or more, and never within an hour of this time "
        "of day; not for the partner's reactions to what they were told",
        _outside_its_hours,
        lambda v, a, b=None: f"{v.subject_pronoun(a[0])} {v.v(*a)} fora de hora",
    ),
]

# --- Conditions on two events ---


def _landed_on(H, k):
    c = H[k][3]
    if c is None or H[c][1] in (H[k][1], "me") or H[c][2] not in ("broke", "asked for help", "declined"):
        return None
    return c


def _thanks_to(H, k):
    if H[k][1] == "partner" or H[k][2] not in ("came back", "finished"):
        return None
    for step, c in enumerate(_cause_chain(H, k)):
        if step == 2:
            return None
        if H[c][1] == "partner" and H[c][2] == "accepted":
            return c
    return None


def _despite(H, k):
    if H[k][2] not in GOOD_EVENTS:
        return None
    chain = set(_cause_chain(H, k))
    for i in _back_minutes(H, k, 15):
        if (
            H[i][2] in BAD_EVENTS
            and H[i][2] != "asked for help"
            and H[i][1] not in (H[k][1], "me")
            and i not in chain
        ):
            return i
    return None


def _took_the_chance(H, k):
    if H[k][1] in ("partner", "me") or H[k][2] == "asked for help":
        return None
    p = _last_door(H, k)
    if p is None or H[p][2] != "left" or H[k][0] - H[p][0] > 30:
        return None
    return p


def _right_after(H, k):
    if H[k][2] != "started":
        return None
    for i in _back_minutes(H, k, 7):
        if H[i][1] == H[k][1]:
            return i if H[i][2] == "finished" else None
    return None


def _while_someone_waits(H, k):
    if H[k][1] != "partner":
        return None
    answered = H[H[k][3]][1] if H[k][2] in ("accepted", "declined") and H[k][3] is not None else None
    p = _still_open(
        H, k, lambda i: H[i][2] == "asked for help" and H[i][1] != answered and H[k][0] - H[i][0] >= 5
    )
    return p[-1] if p else None


def _meanwhile(H, k):
    p = _still_open(
        H,
        k,
        lambda i: H[i][2] in ("started", "came back") and H[i][1] != H[k][1] and H[k][0] - H[i][0] >= 15,
        DAY,
    )
    return p[-1] if p else None


def _jumped_ahead(H, k):
    c = H[k][3]
    if H[k][2] != "finished" or c is None or H[c][2] != "started":
        return None
    p = _still_open(
        H, k, lambda i: H[i][2] in ("started", "came back") and H[i][1] != H[k][1] and H[i][0] < H[c][0], DAY
    )
    return p[-1] if p else None


TWO_EVENTS = [
    OutsideKind(
        "sobrou",
        "the cause is another one's problem: that one broke, asked for help or declined, and this one had "
        "to answer for it",
        _landed_on,
        lambda v, a, b: f"{v.subject_pronoun(b[0])} {v.v(*b)} , e sobrou {_to(v, a[0])} , que {v.v(*a)}",
        True,
    ),
    OutsideKind(
        "graças",
        "an agent came back or finished because the partner agreed to help: the partner is the cause, or "
        "the cause of the cause",
        _thanks_to,
        lambda v, a, b: f"graças {_at(v, b[0])} , {v.subject_pronoun(a[0])} {v.v(*a)}",
        True,
    ),
    OutsideKind(
        "apesar",
        "it is a good thing, and in the last fifteen minutes another one broke, declined, complained or "
        "doubted, without being the cause of this",
        _despite,
        lambda v, a, b: f"apesar {v.of_whom(b[0])} {v.v(*b, 'inf')} , {v.subject_pronoun(a[0])} {v.v(*a)}",
        True,
    ),
    OutsideKind(
        "aproveitou",
        "the partner left half an hour ago or less and is not back yet, and an agent did something other "
        "than asking for help",
        _took_the_chance,
        lambda v, a, b: f"{v.subject_pronoun(a[0])} aproveitou que {v.subject_pronoun(b[0])} {v.v(*b)} e {v.v(*a)}",
        True,
    ),
    OutsideKind(
        "emendou",
        "it started, and the last thing the same one had done was to finish, seven minutes ago or less",
        _right_after,
        lambda v, a, b: f"{v.subject_pronoun(a[0])} {v.v(*b)} uma e já emendou outra",
        True,
    ),
    OutsideKind(
        "esperando",
        "the partner did something, and there is a request for help, five minutes old or more, that they "
        "have not answered yet, from someone other than the one they have just answered; it is the oldest "
        "request",
        _while_someone_waits,
        lambda v, a, b: f"{v.subject_pronoun(a[0])} {v.v(*a)} , e {v.subject_pronoun(b[0])} continua esperando",
        True,
    ),
    OutsideKind(
        "enquanto",
        "another agent has spent fifteen minutes or more on something it started (or resumed) and has not "
        "finished; it is the oldest one open",
        _meanwhile,
        lambda v, a, b: f"enquanto {v.subject_pronoun(b[0])} não termina , {v.subject_pronoun(a[0])} {v.v(*a)}",
        True,
    ),
    OutsideKind(
        "frente",
        "it finished something it had started after another one had started (or gone back to) its own, and "
        "the other's is still unfinished; it is the oldest",
        _jumped_ahead,
        lambda v, a, b: f"{v.subject_pronoun(a[0])} {v.v(*a)} e passou na frente {v.of_whom(b[0])} , que {v.v(*b)} antes",
        True,
    ),
]
