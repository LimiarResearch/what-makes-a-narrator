"""Evaluate the language that the agent acquires by listening.

Arms:

  full              the standard condition
  shuffled          the teacher talks about something other than what is in view
  no_order          those who tell their day or their life near the agent tell it out of order
  no_conversation   the agent never hears two people talking to each other
  no_roles          the agent does not represent who speaks and who listens: for it "eu" (I) and "você"
                    (you) can only be names of people
  given             the agent knows from the start that there are words for the speaker and for the hearer
  school            the same sentences with the same scenes, learned in order, shuffled and reversed, by
                    agents that do not live the run

The agent runs whether or not it acquires words; only its language is measured here, at five ages. Its
sentences are evaluated by the parser (teacher.py), which knows every way of saying things and does not know
what the agent meant. Order of telling: of every two parts of different types in a day or a life that the
agent tells, how many come in the conventional order.

Usage:
  exp_language.py seed days arm      one JSON line
  exp_language.py summary files...
"""

import collections, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import world as M, narrator as N, teacher as P
from world import DAY, ME, PARTNER
from language import HeardSentence, genre

AGES = (3, 7, 14, 21, 27)
ARMS = {
    "full": ({}, ()),
    "shuffled": (dict(shuffle_scene=True), ()),
    "no_order": (dict(no_order=True), ()),
    "no_conversation": (dict(conversation=False), ()),
    "no_roles": ({}, ("roles",)),
    "given": ({}, ("find_roles",)),
}
NO_NESTING = ("event", "not", "became", "is_feeling", "was_feeling")


def nesting_depth(p):
    return 1 + max([nesting_depth(x) for x in p[1:] if isinstance(x, tuple)], default=0)


def what_to_talk_about(e):
    """Return the recent events of the environment and of the partner, as topics for the tests.

    If the agent has lived nothing, return events that are typical of such an environment.
    """
    return (
        [
            ("event",) + e.unit_name(x[1])
            for x in e.graph.occurrences[-400:]
            if e.unit_name(x[1])[0] in P.ARTICLE or e.unit_name(x[1])[0] == PARTNER
        ]
        or [("event", q, o) for q in P.ARTICLE for o in ("started", "finished")]
    )


def language_test(e, z, heard_sentences, n=250):
    """Evaluate production: give the agent `n` random propositions to say.

    Return the counts (understood by the parser as intended, left unsaid, nested, never heard before, and the
    pronoun used for the agent itself) and [right, total] for each type of proposition.
    """
    G = P.Teacher(99)
    L = P.Parser()
    u = lambda xs: xs[int(z.integers(len(xs)))]
    found_events = what_to_talk_about(e)
    r = collections.Counter()
    kind = collections.defaultdict(lambda: [0, 0])
    for k in range(n):
        if k % 8 == 0:
            G.recent.extend((0, u(found_events), None) for _ in range(8))
        a, b = u(found_events), u(found_events)
        p = (
            G._random_topic(ME, PARTNER)
            if k % 5 > 1
            else (
                "when",
                u(["morning", "afternoon", "night", "yesterday", "today"]),
                u([a, ("then", a, b), ("cause", a, b)]),
            )
            if k % 5 == 0
            else u([("cause", a, b), ("then", a, b), ("usually", a, b), a, b])
        )
        ws = e.say(p)
        s = " ".join(ws) if ws else None
        ok = s is not None and p in L.parse(s)
        f = "nested" if nesting_depth(p) >= 3 else "simple"
        r["n"] += 1
        r["right"] += ok
        r["went silent"] += s is None
        r["n " + f] += 1
        r["right " + f] += ok
        kind[p[0]][0] += ok
        kind[p[0]][1] += 1
        if s is not None and s not in heard_sentences:
            r["never heard"] += 1
            r["never heard and right"] += ok
        if ME in p[1:2]:
            r["of itself"] += 1
            r["of itself, as I"] += s is not None and " eu " in f" {s} "
            r["of itself, as you"] += s is not None and "você" in s.split()[:1]
    return dict(r), {k: v for k, v in kind.items()}


def questions(e):
    """Return how many of the questions that the partner can ask the agent understands, and the total."""
    same = {
        "feared_it_would": ("feared_it_would", "hoped_it_would", "expected_it_would"),
        "really_happened": ("really_happened", "made up a story", "not_sure"),
        "day": ("day", "when", "in_the_end"),
    }
    c = n = 0
    for k, qs in P.QUESTION_PHRASES.items():
        for q in qs:
            r = e.what_is_asked(
                (
                    q.replace("{q}", "a revisão").replace("{d}", "da revisão").replace("{é}", "é") + " ?"
                ).split()
            )
            n += 1
            c += bool(r) and r[0][1].split(":")[0] in same.get(k, (k,))
    return [c, n]


def comprehension(e, z, n=150):
    """Evaluate comprehension: random sentences from the partner to the agent, with nothing in view.

    Return how many were understood (the intended proposition is among the first three readings), how many had
    no reading, and the total.
    """
    G = P.Teacher(98)
    found_events = what_to_talk_about(e)
    ok = nothing = 0
    for k in range(n):
        if k % 8 == 0:
            G.recent.extend((0, found_events[int(z.integers(len(found_events)))], None) for _ in range(8))
        p = G._random_topic(PARTNER, ME)
        s = P.Voice(PARTNER, ME).say(p)
        r = e.parse(s[int(z.integers(len(s)))].split())[:3]
        ok += p in r
        nothing += not r
    return [ok, nothing, n]


GENRE_RANK = {
    "day": 0,
    "first_memory": 1,
    "when:at first": 2,
    "when:back then": 3,
    "when:morning": 3,
    "when:afternoon": 4,
    "when:one day": 4,
    "when:night": 5,
    "turned_into": 6,
    "in_the_end": 7,
    "when:now": 7,
    "hopes_it_will": 8,
    "wants": 8,
    "wants_to_be": 8,
}


def order_score(ps):
    """Return how many pairs of parts are in the conventional order, and the number of pairs.

    Only the types of part that have a fixed place (`GENRE_RANK`) are compared.
    """
    v = [GENRE_RANK[g] for g in map(genre, ps) if g in GENRE_RANK]
    pairs = [(a, b) for k, a in enumerate(v) for b in v[k + 1:] if a != b]
    return [sum(a < b for a, b in pairs), len(pairs)]


def school(e, s, z, ages):
    """Teach the sentences of this run to three agents that do not live it: in order, shuffled, reversed.

    Each sentence keeps its scene. Return the result of the production test at each age.
    """
    however = [o for o in e.everything]
    day = [o.t // DAY for o in however]
    days = sorted(set(day))
    n = len(however)
    out = {}
    for label, order in (
        ("in order", np.arange(n)), ("shuffled", z.permutation(n)), ("reversed", np.arange(n)[::-1])
    ):
        x = N.Narrator(s)
        x.graph = e.graph
        queue_items = [however[k] for k in order]
        r = {}
        i = 0
        for d in days:
            k = day.count(d)
            x.new_sentences = [
                (".", HeardSentence(o.t, o.sender, o.to, o.ws, o.which_ones, o.f))
                for o in queue_items[i:i + k]
            ]
            i += k
            x.t = d * DAY
            x.study()
            if d + 1 in ages:
                r[d + 1] = language_test(x, np.random.default_rng(5), set())[0]
        out[label] = r
    return out


def measure(s, days, arm="full", whole=True):
    lessons_heard, without = ARMS.get(arm, ({}, ()))
    z = np.random.default_rng(5)
    out = {"s": s, "arm": arm, "ages": {}}
    heard_sentences = set()

    class RecordingNarrator(N.Narrator):
        everything = []

        def hear(self, f, counted=False):
            heard_sentences.add(" ".join(f.words))
            super().hear(f, counted)

        def study(self):
            self.everything = (
                self.everything + [o for k, o in self.new_sentences if k == "."] if arm == "school" else []
            )
            super().study()
            nights.append("".join(sorted(self.found)))
    remaining = [d for d in AGES if d < days]
    nights = []

    def intervene(t, m, e):
        # The tests are run in the morning, from 9:00 on, once the agent is awake.
        if not remaining or t < remaining[0] * DAY + 9 * 60 or e.asleep or e.t != t - 1:
            return
        remaining.pop(0)
        d = [o for o in e.heard_sentences if o.t >= t - 5 * DAY]
        own_scene = [o for o in d if o.f.means in o.which_ones]
        g = e.z_speech.bit_generator.state
        r, kind = language_test(e, z, heard_sentences)
        out["ages"][t // DAY] = {
            "was_told": len(e.heard_sentences),
            "templates": sum(len(c) for c in e.templates.values()),
            "in_scene": [len(own_scene), len(d)],
            "understands": [
                sum(o.k is not None and o.which_ones[o.k] == o.f.means for o in own_scene), len(own_scene)
            ],
            "says": r,
            "kinds": kind,
            "questions": questions(e),
            "reads": comprehension(e, z),
        }
        e.used = []
        e.z_speech.bit_generator.state = g
    m, e = N.simulate_life(
        s, days, school=lessons_heard, intervene=intervene, agent_class=RecordingNarrator(s, without)
    )
    u = m.listener.understood
    w = [c for t, c, _ in u if t >= (days - 7) * DAY]
    out["found something"] = {
        k: next((n + 1 for n, x in enumerate(nights) if all(k in y for y in nights[n:])), None) for k in "FO"
    }
    out["utterances to partner"] = [len(w), sum(w)]
    day = [order_score([p for p, _ in c]) for _, c in e.tale_order[-7:]]
    life_order = [order_score([p for p, _ in e.tell_life()])]
    out["order of day"], out["order of life"] = (
        [sum(x[k] for x in v) for k in (0, 1)] for v in (day, life_order)
    )
    if arm == "school":
        out["school"] = school(e, s, z, AGES + (days,))
    return out


def summary(rs):
    percent = lambda a, b: f"{a / max(1, b):.1%}"
    for b in dict.fromkeys(r["arm"] for r in rs):
        R = [r for r in rs if r["arm"] == b]
        print(f"{b} ({len(R)} runs)")
        for i in sorted({int(k) for r in R for k in r["ages"]}):
            X = [r["ages"].get(str(i)) or r["ages"].get(i) for r in R]
            d = collections.Counter()
            [d.update(x["says"]) for x in X]
            f = lambda k: (sum(x[k][0] for x in X), sum(x[k][-1] for x in X))
            print(
                f"  day {i:2d}: of what it wanted to say, says right {percent(d['right'], d['n'])} and stays "
                f"silent in {percent(d['went silent'], d['n'])}; with a sentence inside a sentence "
                f"{percent(d['right nested'], d['n nested'])}; never heard, {d['never heard']} said, "
                f"{percent(d['never heard and right'], d['never heard'])} right; understands what it is told "
                f"{percent(*f('reads'))}, and the questions {percent(*f('questions'))}; calls itself \"eu\" "
                f"{percent(d['of itself, as I'], d['of itself'])}, as \"você\" "
                f"{percent(d['of itself, as you'], d['of itself'])}"
            )
        print(
            f"  of the utterances of the last week, the partner understood what it meant in "
            f"{percent(sum(r['utterances to partner'][1] for r in R), sum(r['utterances to partner'][0] for r in R))}; "
            f"tells the day in order {percent(*(sum(r['order of day'][k] for r in R) for k in (0, 1)))}, the "
            f"life {percent(*(sum(r['order of life'][k] for r in R) for k in (0, 1)))}"
        )
        print(
            "  the night from which it knew, for good, who speaks and who hears:",
            [(r["found something"]["F"], r["found something"]["O"]) for r in R],
        )
        if b == "school":
            for label in R[0]["school"]:
                print(
                    "  ",
                    label,
                    {
                        i: percent(
                            sum(r["school"][label][i]["right"] for r in R),
                            sum(r["school"][label][i]["n"] for r in R),
                        )
                        for i in R[0]["school"][label]
                    },
                )


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary([json.loads(l) for f in sys.argv[2:] for l in open(f, encoding="utf-8") if l.startswith("{")])
    else:
        print(
            json.dumps(
                measure(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "full"),
                ensure_ascii=False,
                default=float,
            )
        )
