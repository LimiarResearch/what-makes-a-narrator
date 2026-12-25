"""Language learning from overheard speech, without labels for what is being talked about.

Each sentence is stored with the propositions that could be its meaning at the moment when it is heard: recent
events, their attributed causes, the agent's own feelings, acts and motives, and what can be observed of the
two speakers. The sentence expresses one of them; which one is a latent variable. The elementary parts of a
proposition (actor, action, feeling, time and others) are called atoms.

  words        Word meanings are estimated by EM (IBM model 1) from the co-occurrence of words and candidate
               atoms. Every night the stored sentences are read again with the current estimates, which
               corrects earlier misinterpretations.
  clitics      A function word that mostly occurs right before the words of one class ("a revisão", the
               review) becomes part of the form of those words.
  templates    Once a sentence is understood, its known parts are replaced by slots and the rest is stored as
               a template: "<A> porque <B>" (<A> because <B>), "eu fiquei <s> quando <A>" (I became <s> when
               <A>). An embedded proposition that can already be expressed fills a single slot, so templates
               can be nested.
  leftovers    If a template fits a sentence except for one part never heard before, the words left over are
               taken as the name of that part: knowing "de manhã <A>" (in the morning <A>), the agent
               extracts "um dia" (one day) from "um dia <A>".
  constants    A word that is almost never missing from one type of sentence belongs to the template and not
               to the name of a part.
  usage        Each template keeps count of the parts it was used with: "de manhã" (in the morning), but
               "ontem" (yesterday) and not "de ontem".
  forms        Each slot keeps the surface forms heard in it: "voltou" (came back), "voltar" (to come back),
               "da revisão" (of the review). A form never heard in a slot is derived by analogy: "terminou,
               terminar" (finished, to finish) and "quebrou" (broke) give "quebrar" (to break). The result
               is sometimes wrong, as in child language: "mintei" for "menti" (I lied). These forms are
               counted in experiments/word_forms.py.
  pronouns     A person mentioned in a sentence is described by two atoms: their identity and their role in
               the conversation (speaker, addressee or third person). By default a word used for a person is
               taken as their name. It is assigned to the role when the role predicts a thousand times
               better in which sentences the word occurs. An agent that hears only what is said to it takes
               "você" (you) for its own name; one that also overhears others finds that "eu" (I) is not a
               name and refers to the speaker.
  questions    The meaning of a question is learned from the answer that follows it.
  narratives   From whole days told by others, the agent learns which types of sentence come first and which
               close.

Generation is the inverse process: a proposition is matched to a template, and the slots are filled with
learned forms. No sentence is read from a file. What the agent cannot express, it does not say.
"""

import collections, itertools, math
import numpy as np
from scipy.special import betaln
from world import DAY, ME, PARTNER, TEACHER
from recorded_names import length
from teacher import PEOPLE, kind_of_day, joins, motive_proposition, role, part_of_day
from interoception import STATE_NAMES
from event_graph import LINK_THRESHOLD, ROLE_THRESHOLD

# NOTHING: the null meaning, a candidate in every sentence. A0: smoothing of the word distributions.
# OWN_THRESHOLD: minimum score for a word to name a part. MAX_REREAD: number of sentences kept and read again.
NOTHING = ("nothing",)
A0, OWN_THRESHOLD, MAX_REREAD = 0.02, 0.4, 4000
# Conversational roles: speaker (F), addressee (O) and third person (T).
PLACE_IN_TALK = tuple(("roles", r) for r in "FOT")


def arguments(p):
    """Decompose a proposition into (type, people, slots, embedded propositions).

    The type includes whatever is fixed in the wording. The slots are q (actor), o (action), s (feeling), p
    (time), n (number of days), c (topic) and k (length of an acquaintance). Embedded propositions have the
    keys A and B.
    """
    t = p[0]
    # The subject is a character in a story and not the agent, the partner or the teacher.
    if t in ("became", "used_to_be", "wanted", "could_have", "once_upon_a_time") and p[1] not in PEOPLE:
        return (
            (t, (), {"q": p[1], "s": p[2]}, {})
            if t == "became"
            else (t, (), {"q": p[1]}, {})
            if len(p) == 2
            else (
                t,
                (),
                {"q": p[1]},
                {"A": ({"used_to_be": "be", "wanted": "to_do", "could_have": "to_have_done"}[t], p[2])},
            )
        )
    if t in ("event", "not"):
        return t, (), {"q": p[1], "o": p[2]}, {}
    if t in ("became", "is_feeling", "was_feeling"):
        return t, (p[1],), {"s": p[2]}, {}
    if t in ("cause", "upon", "but", "usually", "how", "turned_into", "two"):
        return t, (), {}, {"A": p[1], "B": p[2]}
    if t == "then":
        return ("then=" if joins(p[1], p[2]) else "then"), (), {}, {"A": p[1], "B": p[2]}
    if t in (
        "expected_it_would",
        "hoped_it_would",
        "feared_it_would",
        "imagined",
        "dreamed",
        "remembered",
        "learned",
        "likes_when",
        "dislikes_when",
        "hopes_it_will",
        "fears_it_will",
        "bets_it_will",
        "first_memory",
    ):
        return t, (p[1],), {}, {"A": p[2]}
    if t in ("told", "warned", "a_story", "lied", "will_tell"):
        return t, (p[1], p[2]), {}, {"A": p[3]}
    if t in ("last_time", "in_the_end", "because", "what_if", "first_time", "again"):
        return t, (), {}, {"A": p[1]}
    if t in ("lives_here", "lived_here"):
        return t, (), {"q": p[1]}, {}
    if t == "known_since":
        return (
            (t, (p[1], p[2]), {"k": p[3]}, {}) if p[2] in PEOPLE else (t, (p[1],), {"q": p[2], "k": p[3]}, {})
        )
    if t == "keeps_thinking_of":
        return (t, (p[1], p[2]), {}, {}) if p[2] in PEOPLE else (t, (p[1],), {"q": p[2]}, {})
    if t == "my_story_about":
        return t, (p[1],), {"c": p[2]}, {}
    if t == "wants":
        return (
            (t, (p[1],), {}, {"A": p[2]})
            if isinstance(p[2], tuple)
            else ("want to do", (p[1],), {}, {"A": ("to_do", p[2])})
        )
    # The manner of speaking is an embedded proposition: "I was one to <tell stories>".
    if t in ("is_now", "used_to_be", "wants_to_be", "wanted_to_be"):
        return t, (p[1],), {}, {"A": ("be", p[2])}
    if t == "wanted":
        return t, (p[1],), {}, {"A": ("to_do", p[2])}
    if t == "could_have":
        return t, (p[1],), {}, {"A": ("to_have_done", p[2])}
    if t in ("be", "to_do", "to_have_done"):
        return f"{t}:{p[1]}", (), {}, {}
    if t in ("likes_hearing_of", "dislikes_hearing_of", "wants_to_find_out"):
        return (
            (f"{t}:{p[3]}", (p[1], p[2]), {}, {})
            if p[3] in ("a_story", "partner")
            else (t, (p[1], p[2]), {"c": p[3]}, {})
        )
    if t == "lasted":
        return t, (), {"n": p[1]}, {}
    if t == "day":
        return f"{t}:{p[1]}", (), {}, {}
    if t == "when":
        return t, (), {"p": p[1]}, {"A": p[2]}
    return t, p[1:], {}, {}  # set phrases: the type and the people only


def assemble(t, xs, s, d):
    """Rebuild a proposition from its parts (the inverse of `arguments`)."""
    if t in ("became", "used_to_be", "wanted", "could_have", "once_upon_a_time") and not xs:
        return (t, s["q"], s["s"]) if t == "became" else (t, s["q"], d["A"][1]) if d else (t, s["q"])
    if t in ("event", "not"):
        return (t, s["q"], s["o"])
    if t in ("became", "is_feeling", "was_feeling"):
        return (t, xs[0], s["s"])
    if t in ("cause", "upon", "but", "usually", "how", "turned_into", "then", "then=", "two"):
        return (t.rstrip("="), d["A"], d["B"])
    if t in ("lives_here", "lived_here"):
        return (t, s["q"])
    if t == "known_since":
        return (t, xs[0], s["q"] if "q" in s else xs[1], s["k"])
    if t == "keeps_thinking_of":
        return (t, xs[0], s["q"] if "q" in s else xs[1])
    if t == "my_story_about":
        return (t, xs[0], s["c"])
    if t in ("want to do", "is_now", "used_to_be", "wants_to_be", "wanted_to_be", "wanted", "could_have"):
        return ("wants" if t == "want to do" else t, xs[0], d["A"][1])
    if ":" in t:
        a, b = t.split(":")
        return (a,) + tuple(xs) + (b,)
    if t in ("likes_hearing_of", "dislikes_hearing_of", "wants_to_find_out"):
        return (t,) + tuple(xs) + (s["c"],)
    if t == "lasted":
        return (t, s["n"])
    if t == "when":
        return (t, s["p"], d["A"])
    return (t,) + tuple(xs) + ((d["A"],) if d else ())


def _same_stem(a, b):
    """Return whether two words share a stem, as "quebrou" (broke) and "quebrar" (to break) do.

    The common beginning must have at least 3 letters and at least half the length of the shorter word.
    """
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k >= 3 and k >= 0.5 * min(len(a), len(b))


LIFE_TIME_WORDS = ("at first", "back then", "one day", "since that day", "now")
SAME_AS = {"wanted_to_be": "wanted", "did_not_manage": "managed", "will_not_come": "will_come"}
DATE_WORDS = ("same day", "days later", "long after", "not long ago")


def genre(p):
    """Return the type of a sentence, as used to learn the order of narratives.

    Sentences that state the hour or the day share one type, "when". In a life story the type includes the
    period, as in "when:at first".
    """
    return (
        genre(p[1])
        if p[0] in ("cause", "upon", "but") and p[1][0] != "event"
        else "when:one day"
        if p[0] == "when" and p[1] in DATE_WORDS
        else "when:" + p[1]
        if p[0] == "when" and p[1] in LIFE_TIME_WORDS
        else SAME_AS.get(p[0], p[0])
    )


def _kinds_in(p):
    """Yield the kind of a proposition and of every proposition embedded in it."""
    yield p[0]
    for x in p[1:]:
        if isinstance(x, tuple):
            yield from _kinds_in(x)


class HeardSentence:
    """A heard sentence, its candidate meanings (`which_ones`) and the results of the nightly study.

    W: word indices. U: indices of the candidate atoms. B: weight of each atom in each candidate. before: log
    prior of the candidates. g: their posterior. k: the candidate chosen. m: (template key, template). i, j:
    for a sentence about two events, their occurrence indices.

    f: the original utterance. The agent reads only its `in_view`; the intended meaning that it carries is for
    evaluation only.
    """
    __slots__ = (
        "t", "sender", "to", "ws", "which_ones", "f", "W", "U", "B", "g", "k", "m", "i", "j", "pair", "before"
    )

    def __init__(self, t, sender, to, ws, which_ones, f):
        self.t, self.sender, self.to, self.ws, self.which_ones, self.f = (
            t, sender, to, tuple(ws), which_ones, f
        )
        self.g = self.k = self.m = None


class Language:
    def _init_language(self, seed):
        self.z_speech = np.random.default_rng(seed * 7 + 9)
        self.heard_sentences, self.new_sentences = [], []
        self.word_index, self.meaning_index = {}, {NOTHING: 0}
        self.T = np.zeros((1, 0))
        self._blank_grammar()
        self.owner, self.clitics = {}, {}
        self.my_sentences, self.used = collections.deque(maxlen=40), []
        self._rules, self._scene_of, self._memo = {}, (None, None), {}
        self.asks_for, self.asked_items, self.was_asked_at = {}, collections.Counter(), []
        self.after_order = collections.defaultdict(collections.Counter)
        self.always, self.comes_with = {}, {}
        self.nights = 0
        self.absolute_names, self.given, self.found = (
            "roles" in self.without, "find_roles" in self.without, frozenset()
        )
        # Kinds of proposition withheld from the candidate meanings ("kind:..." in `without`), for evaluation.
        self.hidden_kinds = {x[5:] for x in self.without if x.startswith("kind:")}

    def _blank_grammar(self):
        self.templates, self.forms = {}, {}
        self.embedded = collections.Counter()
        self.template_habit, self.known, self.in_place = {}, {}, {}

    # --- Atoms of a proposition, relative to speaker and addressee ---

    def _role_of(self, x, sender, to):
        """Return the code of a person in the learned grammar: the role once it is learned, or the identity.

        A role is learned when some word has been assigned to it (`_name_or_role`). With "find_roles" ablated,
        roles are given from the start.
        """
        r = role(x, sender, to)
        return r if self.given or r in self.found else x

    def _marks_of(self, x, sender, to):
        """Return the atoms that describe a person in a sentence: identity and conversational role.

        With "roles" ablated only the identity is used, and with "find_roles" ablated only the role.
        """
        return (
            [("roles", self._role_of(x, sender, to))]
            if self.given or self.absolute_names
            else [("roles", x), ("roles", role(x, sender, to))]
        )

    # The inverse: the person that an identity or a role denotes in this conversation.
    @staticmethod
    def _person_at(m, sender, to):
        return next((x for x in PEOPLE if m in (x, role(x, sender, to))), None)

    def _who(self, q, sender, to):
        return ("roles", self._role_of(q, sender, to)) if q in PEOPLE else ("who", q)

    # The form of the verb changes when speakers refer to themselves.
    def _self_marker(self, q, sender):
        return (
            "me"
            if q in PEOPLE
            and (q == ME if self.absolute_names else q == sender and (self.given or "F" in self.found))
            else "other"
        )

    def _loose_piece(self, t, slot_name, v, p, sender, to):
        """Return the atom that fills a slot and the class of surface forms that it takes there."""
        if slot_name == "q":
            return self._who(v, sender, to), ("q", t)
        if slot_name == "o":
            return ("did", v), ("o", t, self._self_marker(p[1], sender))
        # The word for a feeling agrees with its subject: one class of forms per person or per article.
        if slot_name == "s":
            return ("feels", v), ("s", p[1] if p[1] in PEOPLE else self._function_word(p[1]))
        return ({"p": "hour", "n": "how_much", "c": "who", "k": "since"}[slot_name], v), (slot_name,)

    # The first word of the usual form of a noun, that is, its article: "a" in "a revisão" (the review).
    def _function_word(self, q):
        f = self.forms.get(("q", "event"), {}).get(("who", q))
        return max(f, key=f.get)[0] if f else None

    def _atoms(self, p, sender, to):
        """Return all atoms of a proposition, including those of embedded propositions."""
        t, xs, s, d = arguments(p)
        out = [] if t == "event" else [("kind", t)]
        out += (
            [m for x in xs for m in self._marks_of(x, sender, to)]
            + [
                m
                for n, v in s.items()
                for m in (
                    self._marks_of(v, sender, to)
                    if n == "q" and v in PEOPLE
                    else [self._loose_piece(t, n, v, p, sender, to)[0]]
                )
            ]
        )
        for q in d.values():
            out += self._atoms(q, sender, to)
        return out

    # --- Hearing ---

    def scene_of_sentence(self, f, at_night=False):
        """Return the candidate meanings of a sentence heard now, at most 260.

        They cover the last 12 minutes: events with their attributed causes, the agent's feelings and internal
        states, and its last acts with their motives. With `at_night`, the sentence is part of a narrative
        told to the agent (five or more sentences addressed to it in the same minute), and the candidates
        cover the time since it woke up. If the utterance carries its own candidates (`f.in_view`, what can be
        observed of the speakers in a conversation), those are returned.
        """
        if f.in_view:
            return list(f.in_view)
        if self._scene_of[0] == (self.t, at_night):
            return self._scene_of[1]
        t = self.t
        out = []
        graph = self.graph
        since = self.woke_at if at_night else t - 12
        already = set()

        def put(p):
            if p not in already and not (self.hidden_kinds and self.hidden_kinds & set(_kinds_in(p))):
                already.add(p)
                out.append(p)
        found_events = []
        for k in range(len(graph.occurrences) - 1, -1, -1):
            if graph.occurrences[k][0] < since:
                break
            q, o = self.unit_name(graph.occurrences[k][1])
            if (
                q != "clock"
                and (q, o) not in ((ME, "warned"), (ME, "told"))
                and not self._only_inside(graph.occurrences[k][1])
            ):
                found_events.append((k, graph.occurrences[k][0], ("event", q, o)))
        for k, tk, e in found_events:
            causes, nothing = graph.cause_of(k)
            a = (
                ("event",) + self.unit_name(causes[0][1])
                if causes and causes[0][0] >= nothing and self.unit_name(causes[0][1])[0] not in ("clock", ME)
                else None
            )
            if at_night:
                for h in (part_of_day(tk), "today"):
                    put(("when", h, e))
                    if a:
                        put(("when", h, ("then", a, e)))
            else:
                put(e)
                if a:
                    put(("cause", e, a))
                    put(("then", a, e))
                    put(("usually", a, e))
                    put(("learned", ME, ("usually", a, e)))
                # The sentence may also join this event to an earlier one in a way that is not known yet.
                for b in self._just_before(k):
                    put(("two", e, b))
        if at_night and found_events:
            put(("in_the_end", found_events[0][2]))
        s = [x for x in self.feelings[-200:] if x["t"] >= since and x["name"] != "restraint"]
        if at_night:
            put(("day", kind_of_day([x["v"] for x in s], len(found_events))))
        for x in reversed(s[-12:] if not at_night else s):
            e = None if x["i"] is None else ("event",) + self.unit_name(graph.occurrences[x["i"]][1])
            e = None if e and e[1] == "clock" else e
            S = ("became", ME, x["name"])
            if at_night:
                if e:
                    put(("when", part_of_day(x["t"]), ("upon", S, e)))
            else:
                put(S)
                put(("is_feeling", ME, x["name"]))
                if e:
                    put(("cause", S, e))
                    put(("upon", S, e))
        if not at_night:
            for k in ("tiredness", "boredom"):
                if self._internal_level(k) > 0.5:
                    put(("is_feeling", ME, k))
                    put(("became", ME, k))
            for f in self.out_of_range.values():  # internal channels out of their normal range
                if (k := STATE_NAMES.get((f.channel, f.side))):
                    put(("is_feeling", ME, k))
            for a in self.acts[-2:]:
                if a["t"] < since:
                    continue
                p = (
                    ("told_own_story", ME, PARTNER)
                    if a.get("long story")
                    else (
                        "warned" if a["kind"] == "warned" else "a_story" if a.get("fiction_told") else "told",
                        ME,
                        PARTNER,
                        ("event",) + tuple(a["topic"][-1][1:]),
                    )
                )
                put(p)
                put(("cause", p, motive_proposition(a["motive"])))
                if a.get("explored"):
                    put(("cause", p, motive_proposition("experiment")))
        self._scene_of = ((t, at_night), out[:260])
        return self._scene_of[1]

    def listen(self, utterances):
        """Process the sentences heard in this minute; nothing is heard during sleep."""
        if self.asleep:
            return
        n = collections.Counter((f.sender, f.to) for f in utterances)
        for f in utterances:
            self.hear(f, f.to == ME and n[(f.sender, f.to)] >= 5)

    def hear(self, f, counted=False):
        """Store a heard sentence with its candidate meanings, for the nightly study.

        A question is stored without candidates; its meaning is learned from the answer that follows it.
        """
        if f.words[-1] == "?":
            # Questions addressed to the agent are answered by the agent itself and teach it nothing.
            if f.to != ME:
                self.new_sentences.append(("?", f))
            return
        c = self.scene_of_sentence(f, counted)
        if c:
            self.new_sentences.append((".", HeardSentence(self.t, f.sender, f.to, f.words, c, f)))

    # --- Nightly study: what the sentences were about ---

    def study(self):
        """Re-estimate the word meanings, then learn templates, narrative order and types of question."""
        new_sentences, self.new_sentences = self.new_sentences, []
        heard_today = [o for k, o in new_sentences if k == "."]
        self.nights += 1
        for o in heard_today + self.new_pair_readings:
            self._prepare(o)
        self.new_pair_readings = []
        n = len(self.heard_sentences)
        self.heard_sentences = (self.heard_sentences + heard_today)[-MAX_REREAD:]
        T = np.zeros((len(self.meaning_index), len(self.word_index)))
        a, b = self.T.shape
        T[:a, :b] = self.T
        self.T = T
        self._reread(5 if self.nights <= 5 else 4)
        self._name_or_role()
        self._assign_owners()
        found, self.found = (
            self.found, frozenset(m[1] for m in PLACE_IN_TALK if m in self.owner.values() and not self.given)
        )
        self._constant_words()
        self._rules = {}
        # The grammar is rebuilt from all stored sentences during the first 8 nights, then every 4th night and
        # whenever the set of learned roles changes.
        if self.nights <= 8 or self.nights % 4 == 0 or found != self.found:
            self._blank_grammar()
            which_ones = self.heard_sentences
            "new_kinds" in self.without or self._revise_causes()
        else:
            which_ones = heard_today
        # Short sentences first: their templates help to analyse the longer ones.
        left_over = sorted(which_ones, key=lambda o: len(o.ws))
        for _ in range(3):
            before = len(left_over)
            left_over = [o for o in left_over if not self._understand_and_store(o)]
            if len(left_over) == before:
                break
        # Unlisted kinds are searched for only when fewer than 40% of the sentences remain unexplained.
        if "new_kinds" not in self.without and len(left_over) < 0.4 * len(which_ones):
            [self._beyond_the_list(o) for o in left_over]
            self._one_kind_each(which_ones)
        self._learn_story_order([o for k, o in new_sentences if k == "."])
        for k, (kind, f) in enumerate(new_sentences[:-1]):  # a question asks for the type of its answer
            if kind == "?" and new_sentences[k + 1][0] == ".":
                o = new_sentences[k + 1][1]
                r = arguments(o.which_ones[o.k])[0] if o.k is not None else None
                if r:
                    self.was_asked_at.append((tuple(f.words), r))
        self.asked_items = collections.Counter(r for _, r in self.was_asked_at)
        self.asks_for = collections.defaultdict(collections.Counter)
        for ws, r in self.was_asked_at:
            for w in dict.fromkeys(map(self._word_class, ws)):
                self.asks_for[w][r] += 1

    # In a question, the names of all services form a single word class: the question is the same.
    def _word_class(self, w):
        return "alguém" if self.owner.get(w, ("",))[0] == "who" else w

    def _learn_story_order(self, heard_today):
        """Count which types of sentence precede which others in the narratives heard today.

        A narrative is a run of sentences from one speaker to one addressee in the same minute, of which at
        least five were interpreted.
        """
        for _, queue_items in itertools.groupby(heard_today, key=lambda o: (o.t, o.sender, o.to)):
            # Tales are counted apart from days and lives, which have an order of their own.
            ps = [o.which_ones[o.k] for o in queue_items if o.k is not None]
            g = [genre(p) for p in ps]
            g = (
                ["tale:" + x for x in g]
                if any(p[0] == "a_story" and p[3][0] == "once_upon_a_time" for p in ps)
                else g
            )
            if len(g) >= 5:
                for a, b in itertools.combinations(g, 2):
                    # a precedes b, adjacent or not.
                    if a != b:
                        self.after_order[a][b] += 1

    def _prepare(self, o):
        o.W = np.array([self.word_index.setdefault(w, len(self.word_index)) for w in o.ws])
        at = [
            [
                self.meaning_index.setdefault(m, len(self.meaning_index))
                for m in self._atoms(p, o.sender, o.to)
            ]
            + [0]
            for p in o.which_ones
        ]
        U = sorted({m for a in at for m in a})
        place = {m: k for k, m in enumerate(U)}
        B = np.zeros((len(at), len(U)))
        for j, a in enumerate(at):
            for m in a:
                B[j, place[m]] += 1 / len(a)
        # Readings that join two events in an unknown way have a prior ten times lower.
        o.U, o.B, o.before = (
            np.array(U)[:, None], B, np.array([-ROLE_THRESHOLD * (p[0] == "two") for p in o.which_ones])
        )

    def _reread(self, rounds):
        """Run EM over all stored sentences for the given number of iterations.

        Each iteration distributes every sentence over its candidate meanings and every word over the atoms of
        those meanings, and re-estimates the word counts of each atom from the result.
        """
        for _ in range(rounds):
            self.P = P = (self.T + A0) / (self.T.sum(1, keepdims=True) + A0 * (self.T.shape[1] + 1))
            N = np.zeros_like(self.T)
            for o in self.heard_sentences:
                p = P[o.U, o.W]
                L = o.B @ p
                l = np.log(L).sum(1) + o.before
                g = np.exp(l - l.max())
                g /= g.sum()
                np.add.at(N, (o.U, o.W), p * (o.B.T @ (g[:, None] / L)))
                o.g = g
            self.T = N
        self._weigh_places()

    def _weigh_places(self):
        self.P = (self.T + A0) / (self.T.sum(1, keepdims=True) + A0 * (self.T.shape[1] + 1))
        self.word_count = self.T.sum(0)

    def _p(self, w, m):
        a, b = self.meaning_index.get(m), self.word_index.get(w)
        return (
            float(self.P[a, b])
            if a is not None and b is not None and a < self.P.shape[0] and b < self.P.shape[1]
            else 0.0
        )

    def _name_or_role(self):
        """Assign the person-related use of each word to a single atom: an identity or a conversational role.

        The atom chosen is the one that, alone, best predicts in which sentences the word occurs and in which
        it does not (beta-Bernoulli marginal likelihood). A role is chosen over an identity only if it
        predicts a thousand times better.
        """
        ms = [m for m in self.meaning_index if m[0] == "roles"]
        if self.given or self.absolute_names or not ms or not self.heard_sentences:
            return
        n = len(self.heard_sentences)
        has, says = np.zeros((n, len(ms))), np.zeros((n, len(self.word_index)))
        place = {m: k for k, m in enumerate(ms)}
        for k, o in enumerate(self.heard_sentences):
            says[k, o.W] = 1
            has[
                k,
                [place[m] for m in self._atoms(o.which_ones[int(o.g.argmax())], o.sender, o.to) if m in place],
            ] = 1
        yes = has.T @ says
        no = says.sum(0) - yes
        comes = has.sum(0)[:, None]
        evidence_for = (
            betaln(yes + 0.5, comes - yes + 0.5)
            + betaln(no + 0.5, n - comes - no + 0.5)
            - LINK_THRESHOLD * np.array([[m in PLACE_IN_TALK] for m in ms])
        )
        evidence_for[yes * (n - comes) <= no * comes] = -np.inf
        unit_index = np.array([self.meaning_index[m] for m in ms])
        w = np.flatnonzero(evidence_for.max(0) > -np.inf)
        total = self.T[unit_index].sum(0)[w]
        self.T[np.ix_(unit_index, w)] = 0
        self.T[unit_index[evidence_for[:, w].argmax(0)], w] = total
        self._weigh_places()

    def _assign_owners(self):
        """Assign each well-attested word to the atom that it names, its owner, and identify the clitics.

        A clitic is a word that mostly occurs right before words of one class, before at least three different
        ones, provided that the words of this class usually have such a word in front: "código" (code) almost
        never occurs without "o" (the), whereas "você" (you) does. A word that occurs in one type of sentence
        only, such as "ficou" (became), is not a clitic; it belongs to the sentence.
        """
        ms = [
            m
            for m in self.meaning_index
            if m[0] in ("who", "did", "feels", "hour", "how_much", "since", "roles")
        ]
        tp = np.array([self.meaning_index[m] for m in self.meaning_index if m[0] == "kind"])
        unit_index = np.array([self.meaning_index[m] for m in ms])
        self.owner, self.clitics = {}, {}
        D = np.zeros((len(self.heard_sentences), len(self.word_index)))
        for k, o in enumerate(self.heard_sentences):
            D[k, o.W] = 1
        self.combined = D.T @ D  # number of sentences in which each pair of words occurs together
        if not len(unit_index):
            return
        C = self.T[unit_index]
        k = C.argmax(0)
        x = C.max(0)
        form_class = np.array([m[0] for m in ms])
        for w, j in self.word_index.items():
            # A frequent word shared by several atoms of one class belongs to none of them.
            if (
                x[j] > 1.5
                and x[j] > 0.55 * self.word_count[j]
                and (
                    self.word_count[j] < 15
                    or x[j] > 0.75 * self.word_count[j]
                    or C[
                        (form_class == form_class[k[j]]) & (np.arange(len(ms)) != k[j]), j
                    ].max(initial=0) < 0.2 * x[j]
                )
            ):
                self.owner[w] = ms[k[j]]
            # A name established in understood sentences remains one, even if it also occurs in sentences that
            # the agent does not understand.
            elif (
                len(v := self.known.get(w, {})) == 1
                and (m := next(iter(v)))[0] == "who"
                and v[m] >= 3
                and ms[k[j]] == m
                and x[j] > 0.75 * C[:, j].sum()
            ):
                self.owner[w] = m
        neigh, place, before = (collections.defaultdict(collections.Counter) for _ in range(3))
        candidates = {}
        for o in self.heard_sentences:
            for a, b in zip((None,) + o.ws, o.ws):
                neigh[a][self.owner.get(b)] += 1
                before[self.owner.get(b)][a] += 1
            ts = {m for m in self._atoms(o.which_ones[int(o.g.argmax())], o.sender, o.to) if m[0] == "kind"}
            for w in set(o.ws):
                place[w].update(ts)
                place[w][None] += 1
        for d, c in neigh.items():
            if (
                d is None
                or d in self.owner
                or self.word_count[self.word_index[d]] < 4
                or len(tp)
                and self.T[tp, self.word_index[d]].max() > 0.5 * self.word_count[self.word_index[d]]
            ):
                continue
            if max((n for t, n in place[d].items() if t), default=0) > 0.85 * place[d][None]:
                continue
            kind, n, m = max(
                (
                    (t, sum(n for x, n in c.items() if x and x[0] == t), sum(1 for x in c if x and x[0] == t))
                    for t in dict.fromkeys(x[0] for x in c if x)
                ),
                key=lambda z: z[1],
                default=(None, 0, 0),
            )
            if n > 0.55 * self.word_count[self.word_index[d]] and m >= 3:
                candidates[d] = (
                    kind, np.mean([before[x][d] / sum(before[x].values()) for x in c if x and x[0] == kind])
                )
        self.clitics = {
            d: t
            for d, (t, _) in candidates.items()
            if sum(f for t2, f in candidates.values() if t2 == t) > 0.5
        }

    def _template_key(self, t, xs, sender, to):
        return (t,) + tuple(self._role_of(x, sender, to) for x in xs)

    def _constant_words(self):
        """Find the constant words of each type of sentence, which are almost never missing from it.

        A constant word occurs in more than 75% of the sentences of the type and in at least half of those
        that lack any given atom.
        """
        g = collections.defaultdict(list)
        self.always, self.comes_with = {}, {}
        for o in self.heard_sentences:
            p = o.which_ones[int(o.g.argmax())]
            g[self._template_key(*arguments(p)[:2], o.sender, o.to)].append(
                (set(o.ws), {m for m in self._atoms(p, o.sender, o.to) if m[0] != "kind"})
            )
        for ch, fs in g.items():
            if len(fs) < 3:
                continue
            c = collections.Counter(w for ws, _ in fs for w in ws)
            cm, nm = collections.defaultdict(collections.Counter), collections.Counter()
            for ws, ms in fs:
                for m in ms:
                    nm[m] += 1
                    cm[m].update(ws)
            self.comes_with[ch] = (len(fs), c, nm, cm)
            things = set().union(*(ms for _, ms in fs))
            self.always[ch] = r = set()
            for w in (w for w, k in c.items() if k > 0.75 * len(fs) and w not in self.clitics):
                # The word must remain when any one atom is absent.
                if all(
                    sum(x) >= 0.5 * len(x)
                    for x in ([w in ws for ws, ms in fs if m not in ms] for m in things)
                ):
                    r.add(w)

    def _is_part_of_name(self, w, m, ch):
        """Return whether a word is part of the name of atom `m` in this type of sentence.

        It is if it occurs nearly always when `m` is present and seldom otherwise: "um dia" (one
        day), "pediu ajuda" (asked for help).
        """
        n, c, nm, cm = self.comes_with.get(ch, (0, {}, {}, {}))
        k = nm.get(m, 0)
        return k >= 3 and n > k and cm[m][w] > 0.85 * k and c[w] - cm[m][w] < 0.35 * (n - k)

    # --- Recognition: matching words to a proposition ---

    def _slot_part(self, p, sender, to, ws, i):
        """Return {end: template} for the spans of `ws` that start at `i` and express `p`.

        Only the templates learned so far are considered.
        """
        ch = (p, i)
        if ch in self._memo:
            return self._memo[ch]
        t, xs, s, d = arguments(p)
        r = {}
        self._memo[ch] = r
        n = len(ws)
        for template in self.templates.get((t,) + tuple(self._role_of(x, sender, to) for x in xs), ()):
            pos = {i}
            for z in template:
                if isinstance(z, str):
                    pos = {k + 1 for k in pos if k < n and ws[k] == z}
                else:
                    pos = {
                        j for k in pos if k < n for j in self._fill_slot(z[0], t, p, s, d, sender, to, ws, k)
                    }
                if not pos:
                    break
            for j in pos:
                r.setdefault(j, template)
        return r

    def _fill_slot(self, slot, t, p, s, d, sender, to, ws, k):
        if slot in d:
            return self._slot_part(d[slot], sender, to, ws, k)
        m, form_class = self._slot_piece(slot, t, p, s, d, sender, to)
        f = self.forms.get(form_class, {}).get(m, ())
        return [k + len(x) for x in f if ws[k:k + len(x)] == x]

    def _slot_piece(self, slot, t, p, s, d, sender, to):
        if "." in slot:
            a, b = slot.split(".")
            q = d[a]
            return (
                self._loose_piece(t, b, q[1] if b == "q" else q[2], q, sender, to)
                if q[0] == "event"
                else (NOTHING, NOTHING)
            )
        return self._loose_piece(t, slot, s[slot], p, sender, to)

    def _understand_and_store(self, o):
        """Choose the meaning of a sentence and extract its template; return whether one was stored.

        A candidate is scored by its word-level log posterior, plus a bonus if a known template covers the
        whole sentence.
        """
        self._memo = {}
        o.m = None
        n = len(o.ws)
        l = np.log(np.maximum(o.g, 1e-12))
        top_k = np.argsort(-l)[:6]
        best = None
        for k in top_k:
            x = l[k] + (3.4 if n in self._slot_part(o.which_ones[k], o.sender, o.to, o.ws, 0) else 0.0)
            if best is None or x > best[0]:
                best = (x, int(k))
        o.k = best[1]
        # Sentences about two events are handled separately (new_kinds.py).
        if o.which_ones[o.k][0] == "two":
            return False
        things = lambda k: {m for m in self._atoms(o.which_ones[k], o.sender, o.to) if m[0] != "kind"}
        e = things(o.k)
        remainder = [l[k] - 0.3 * (things(k) == e) for k in top_k if k != o.k]
        # Ambiguous sentences are skipped. The best candidate must lead by 0.4, or by 0.1 over a candidate
        # with the same atoms and another type, such as "ficou" (became) and "está" (is) with the
        # same feeling.
        if remainder and best[0] - max(remainder) < 0.4:
            return False
        return self._extract_template(o, o.which_ones[o.k])

    # --- Template extraction ---

    # Share of the occurrences of word `w` that is attributed to atom `m`.
    def _word_share(self, w, m):
        return (
            float(
                self.T[self.meaning_index[m], self.word_index[w]]
            ) / (self.word_count[self.word_index[w]] + 0.5)
            if m in self.meaning_index
            else 0.0
        )

    def _locate_part(self, ws, free, m, form_class, my_marks, near=None, ch=None):
        """Return the span (start, end) of `ws` that expresses atom `m`, or None.

        A known form comes first; otherwise the word with the largest share attributed to `m`, with a bonus if
        it has the stem of a known form. The span is then extended to the neighbouring words that belong to
        it. Ties go to the match closest to `near`, the span of a related part: an actor is close to its
        action.
        """
        n = len(ws)
        fs = {x for c, f in self.forms.items() if c[0] == form_class[0] for x in f.get(m, ())}
        far = lambda a, b: 0 if near is None else near[0] - b if b <= near[0] else 1 + a - near[1]
        c = [
            (len(x), -far(k, k + len(x)), k, k + len(x))
            for x in fs
            for k in range(n - len(x) + 1)
            if ws[k:k + len(x)] == x
            and all(free[k:k + len(x)])
            and (k == 0 or self.clitics.get(ws[k - 1]) != m[0] or not free[k - 1])
        ]
        # Whether word j belongs to this atom rather than to another one of the same proposition.
        belongs = lambda j: free[j] and ws[j] not in self.clitics and self._is_part_of_name(
            ws[j], m, ch
        ) and not any(
            self.owner.get(ws[j]) == x for x in my_marks if x != m
        ) or free[j] and ws[j] not in self.clitics and self.owner.get(ws[j], m) == m and self._word_share(
            ws[j], m
        ) > 0.35 and self._word_share(ws[j], m) >= max(self._word_share(ws[j], x) for x in my_marks) and any(
            self._goes_with(ws[j], y) for y in core_words
        )

        def stretch(a, b):
            # "achou uma coisa" (found something): a word between two that belong to the name is included.
            while a > 0 and (belongs(a - 1) or a > 1 and free[a - 1] and belongs(a - 2)):
                a -= 1 if belongs(a - 1) else 2
            if a > 0 and free[a - 1] and self.clitics.get(ws[a - 1]) == m[0]:
                a -= 1
            while b < n and (belongs(b) or b + 1 < n and free[b] and belongs(b + 1)):
                b += 1 if belongs(b) else 2
            return a, b
        if c:
            a, b = max(c)[2:]
            core_words = ws[a:b]
            return stretch(a, b)
        c = [
            (self._word_share(w, m) + 0.4 * any(_same_stem(w, y) for x in fs for y in x), -far(k, k + 1), k)
            for k, w in enumerate(ws)
            if free[k] and w not in self.clitics and self.owner.get(w, m) == m
        ]
        if not c:
            return None
        x, _, k = max(c)
        core_words = ws[k:k + 1]
        return stretch(k, k + 1) if x >= OWN_THRESHOLD else None

    def _goes_with(self, w, y):
        """Return whether word `w` is part of the name that contains `y`, judged by co-occurrence.

        It is if at least 50% of the sentences with `y` contain `w`, or at least 85% of those with `w` contain
        `y`.
        """
        a, b = self.word_index[w], self.word_index[y]
        j = self.combined[a, b]
        return j >= 0.5 * self.combined[b, b] or j >= 0.85 * self.combined[a, a]

    def _by_leftover(self, o, p):
        """Learn the name of an unheard part from a template that fits the rest of the sentence.

        The template must have been used at least three times. The words left over, at most four, are accepted
        if the word model associates them with the missing part. If several templates fit, the one with the
        most fixed words is used. Return whether a form was learned.
        """
        sender, to, ws = o.sender, o.to, o.ws
        t, xs, s, d = arguments(p)
        n = len(ws)
        ch = (t,) + tuple(self._role_of(x, sender, to) for x in xs)
        best = None
        for template, word_count in self.templates.get(ch, {}).items():
            if word_count < 3:
                continue
            queue_items = [(0, None)]  # (position reached, missing part with the words left for it)
            for z in template:
                extended = []
                for k, missing in queue_items:
                    if isinstance(z, str):
                        extended += [(k + 1, missing)] if k < n and ws[k] == z else []
                    elif k < n:
                        js = self._fill_slot(z[0], t, p, s, d, sender, to, ws, k)
                        extended += [(j, missing) for j in js]
                        if missing is None and z[0] not in d:
                            m, form_class = self._slot_piece(z[0], t, p, s, d, sender, to)
                            if m != NOTHING and not self.forms.get(form_class, {}).get(m):
                                extended += [
                                    (j, (z[0], form_class, m, ws[k:j]))
                                    for j in range(k + 1, min(n, k + 4) + 1)
                                ]
                queue_items = extended
                if not queue_items:
                    break
            for k, missing in queue_items:
                if (
                    k == n
                    and missing
                    and sum(self._p(w, missing[2]) for w in dict.fromkeys(missing[3])) > 0.3
                ):
                    x = (sum(isinstance(z, str) for z in template), -len(missing[3]), word_count)
                    if best is None or x > best[0]:
                        best = (x, template, missing)
        if best is None:
            return False
        _, template, (slot_name, form_class, m, x) = best
        o.m = (ch, template)
        self.templates[ch][template] += 1
        self.forms.setdefault(form_class, {}).setdefault(m, collections.Counter())[x] += 1
        self.template_habit.setdefault(
            (ch, slot_name), collections.defaultdict(collections.Counter)
        )[m][template] += 1
        self._knows_form(x, m)
        self.in_place.setdefault(
            (ch, template, slot_name, form_class), {}
        ).setdefault(m, collections.Counter())[x] += 1
        return True

    def _knows_form(self, x, m):
        for w in x:
            self.known.setdefault(w, collections.Counter())[m] += 1

    def _extract_template(self, o, p, loose=False):
        """Replace the parts of a sentence by slots and store the rest as a template of `p`.

        Return False if a part cannot be located or if a word with another known meaning is left over. With
        `loose`, words of time, number or feeling that are left over stay in the template.
        """
        if not loose and self._by_leftover(o, p):
            return True
        sender, to, ws = o.sender, o.to, o.ws
        t, xs, s, d = arguments(p)
        n = len(ws)
        free = [True] * n
        slots, keep, nested = [], [], []
        my_marks = set(self._atoms(p, sender, to))
        ch = self._template_key(t, xs, sender, to)
        # Words that belong to the type of sentence and not to one of its parts.
        belongs = [w in self.always.get(ch, ()) and self.owner.get(w) not in my_marks for w in ws]

        def occupy(a, b, slot_name):
            slots.append((a, b, slot_name))
            free[a:b] = [False] * (b - a)

        def piece(slot_name, near=None):
            m, form_class = self._slot_piece(slot_name, t, p, s, d, sender, to)
            v = self._locate_part(
                ws, [a and not b for a, b in zip(free, belongs)], m, form_class, my_marks, near, ch
            )
            if v is None:
                return None
            occupy(*v, slot_name)
            keep.append((slot_name, form_class, m, ws[v[0]:v[1]]))
            return v
        # An embedded proposition that can already be expressed becomes a single slot.
        for slot_name, q in sorted(d.items(), key=lambda x: -length(x[1])):
            # In a sentence about two events, each is always split into actor and action.
            go = (
                max(
                    (
                        (j - i, i, j, template)
                        for i in range(n)
                        if free[i]
                        for j, template in self._slot_part(q, sender, to, ws, i).items()
                        if all(free[i:j])
                    ),
                    key=lambda v: v[0],
                    default=None,
                )
                if t != "two"
                else None
            )
            if go:
                occupy(go[1], go[2], slot_name)
                nested.append((q, go[3]))
                continue
            # The embedded proposition cannot be expressed yet: leave the sentence for another night.
            if q[0] != "event":
                return False
            place = piece(slot_name + ".o")
            if t == "two":
                # Of each of the two events, only the actor is required.
                if not piece(slot_name + ".q", place):
                    return False
                continue
            if not place or not (t == "then=" and slot_name == "B") and not piece(slot_name + ".q", place):
                return False
        place = None
        for slot_name in sorted(s):
            place = piece(slot_name, place)
            if not place:
                return False
        foreign = lambda w: self.owner.get(w, NOTHING) not in my_marks | {NOTHING} and (
            not loose or self.owner[w][0] in ("who", "did", "roles") and self._is_name(w)
        ) or not loose and 0 < len(self.known.get(w, ())) <= 2 and not set(self.known[w]) & my_marks and sum(
            self.known[w].values()
        ) > 0.3 * self.word_count[self.word_index[w]]
        # A word with another meaning is left over: the interpretation is wrong.
        if any(
            free[k]
            and not belongs[k]
            and (
                foreign(ws[k])
                or ws[k] in self.clitics
                and k + 1 < n
                and ws[k + 1] in self.owner
                and (not loose or self._is_name(ws[k + 1], self.clitics[ws[k]]))
            )
            for k in range(n)
        ):
            return False
        slots.sort()
        out, k = [], 0
        # Both events have the same action, and it was mentioned only once.
        if t == "two" and d["A"][2] == d["B"][2] and not any(slot_name == "A.o" for *_, slot_name in slots):
            slots = [(a, b, "A.o" if slot_name == "B.o" else slot_name) for a, b, slot_name in slots]
        for a, b, slot_name in slots:
            out += list(ws[k:a]) + [(slot_name,)]
            k = b
        template = tuple(out + list(ws[k:]))
        o.m = (ch, template)
        self.templates.setdefault(ch, collections.Counter())[template] += 1
        for slot_name, form_class, m, x in keep:
            self.forms.setdefault(form_class, {}).setdefault(m, collections.Counter())[x] += 1
            self.template_habit.setdefault(
                (ch, slot_name), collections.defaultdict(collections.Counter)
            )[m][template] += 1
            self._knows_form(x, m)
            self.in_place.setdefault(
                (ch, template, slot_name, form_class), {}
            ).setdefault(m, collections.Counter())[x] += 1
        for q, template in nested:
            self.embedded[(arguments(q)[0], template)] += 1
        return True

    # --- Generation ---

    def say(self, p, sender=ME, to=PARTNER, nested=False):
        """Return the words that express `p`, or None if the agent cannot express it.

        The templates used are left in `self.used`. Once `commit_said` has added them to `my_sentences`, their
        score decreases, which varies the wording. `nested` marks a proposition inside another sentence.
        """
        if not nested:
            self.used = []
        t, xs, s, d = arguments(p)
        ch = (t,) + tuple(self._role_of(x, sender, to) for x in xs)
        ms = self.templates.get(ch)
        if not ms:
            return None
        # Inside another sentence, only the templates heard in that position, or else the most frequent.
        options = (
            {m: n for m, n in ms.items() if self.embedded[(t, m)] > 0} or {max(ms, key=ms.get): 1}
            if nested
            else dict(ms)
        )
        # A template of a discovered kind is used only when its condition holds, and never when nested.
        if t == "two" or t == "event" and self.kinds:
            options = (
                (
                    {
                        m: n
                        for m, n in options.items()
                        if (ch, m) not in self.kinds and (ch, m) not in self.not_understood
                    }
                    or {m: n for m, n in options.items() if (ch, m) not in self.kinds}
                )
                if nested
                else self._at_its_time(ch, p, options)
            )
        if not options:
            return None
        hs = [
            self._usual_template(ch, slot_name, self._slot_piece(slot_name, t, p, s, d, sender, to)[0])
            for slot_name in s
        ]
        fits = lambda m: all(m in h for slot_name, h in zip(s, hs) if h and slot_name in ("p", "k", "n"))
        # No template for nested use was heard with this time (p), duration (k) or number of days (n): use
        # those that were, with the fewest fixed words.
        if nested and not any(map(fits, options)):
            bare = {m: sum(isinstance(z, str) for z in m) for m in ms if fits(m)}
            options = {m: ms[m] for m, k in bare.items() if k == min(bare.values())} or options
        top_k = max(options.values())
        options = {
            m: n
            for m, n in options.items()
            if n >= max(0.05 * top_k, min(2, top_k)) or any(m in h for h in hs)
        }
        tot = sum(options.values())
        weight = {m: n / tot for m, n in options.items()}
        # The weight of a template of a discovered kind already reflects its condition and is not changed by
        # the parts of the sentence.
        of_this_hour = {m for m in options if (ch, m) in self.kinds}
        before = sum(weight[m] for m in options if m not in of_this_hour)
        # The other templates are weighted by how often they were heard with each of these parts, smoothed by
        # their overall frequency.
        for h in hs:
            k = 0.3 + sum(h[m] for m in options if m in h)
            weight = {
                m: weight[m]
                if m in of_this_hour
                else weight[m] * (h.get(m, 0) + 0.3 * options[m] / tot) / k / (options[m] / tot)
                for m in options
            }
        if of_this_hour:
            after_order = sum(weight[m] for m in options if m not in of_this_hour) or 1.0
            weight = {m: x if m in of_this_hour else x / after_order * before for m, x in weight.items()}
        top_k = max(weight.values())
        options = {m: x / top_k for m, x in weight.items() if x > 0.1 * top_k}
        note = {
            m: math.log(n)
            - 0.8 * sum(1 for x in self.my_sentences if x == (t, m)) / (1 + 0.1 * len(self.my_sentences))
            + 0.5 * self.z_speech.random()
            for m, n in options.items()
        }
        for m in sorted(note, key=lambda m: -note[m]):
            out = []
            for z in m:
                if isinstance(z, str):
                    out.append(z)
                    continue
                x = (
                    self.say(d[z[0]], sender, to, True)
                    if z[0] in d
                    else self._surface_form(*self._slot_piece(z[0], t, p, s, d, sender, to), (ch, m, z[0]))
                )
                if x is None:
                    break
                out += x
            else:
                self.used.append((t, m))
                return tuple(out)
        return None

    def commit_said(self):
        self.my_sentences.extend(self.used)
        self.used = []

    def _usual_template(self, ch, slot_name, m):
        """Count the templates heard with atom `m` in this slot.

        For a noun never heard there, the counts of the nouns with the same article are used: "era uma vez um
        código" (once upon a time there was a code) allows "era uma vez um banco" (a database).
        """
        h = self.template_habit.get((ch, slot_name), {})
        a = self._function_word(m[1]) if m[0] == "who" and m not in h else None
        c = collections.Counter(h.get(m) or {})
        if a:
            for x, n in h.items():
                if x[0] == "who" and self._function_word(x[1]) == a:
                    c.update(n)
        return c

    def _surface_form(self, m, form_class, place=()):
        """Return the form of atom `m` in this slot, or None.

        The form heard in this position of the template comes first, then the usual form of the class, then a
        form derived by analogy.
        """
        in_place, overall = self.in_place.get(place + (form_class,), {}), self.forms.get(form_class, {})
        commonest = lambda c: max(c, key=c.get)
        if m in in_place:
            return commonest(in_place[m])
        only = self.forms.get(("q", "event"), {}) if form_class[0] == "q" else overall
        ps = [(commonest(only[k]), commonest(c)) for k, c in in_place.items() if k in only]
        # Most atoms change form in this position ("depois DO teste", after the test):
        # derive the form, or return None.
        if m in only and len(ps) >= 3 and sum(a != b for a, b in ps) > 0.5 * len(ps):
            return self._derive_form(commonest(only[m]), ps)[0]
        if m in overall:
            return commonest(overall[m])
        best = None
        changes = self._which_word_changes(m, form_class[0])
        # Never heard in this class: derive the form by analogy with the atoms heard in both classes.
        for c2, fs in self.forms.items():
            if c2 == form_class or c2[0] != form_class[0] or m not in fs:
                continue
            pairs, fe = self._form_pairs(c2, form_class)
            y, note = self._derive_form(max(fs[m], key=fs[m].get), pairs, changes)
            note *= fe
            if y and (best is None or note > best[0]):
                best = (note, y)
        return best[1] if best else None

    def _which_word_changes(self, m, c0):
        """Return the positions of the words that vary across the forms of a name of several words.

        In "já sabia" (already knew) and "já sabe" (already knows) it is the second word. If words owned by `m`
        are among those that vary, only they are returned: "se calou" (went silent), "me calei" (I went silent).
        """
        fs = [x for c, f in self.forms.items() if c[0] == c0 for x in f.get(m, ())]
        n = max(map(len, fs), default=0)
        js = {j for j in range(n) if len({x[j] for x in fs if len(x) == n}) > 1}
        return {j for j in js if any(self.owner.get(x[j]) == m for x in fs if len(x) == n)} or js

    def _form_pairs(self, a, b):
        """Return the pairs of forms heard in both classes, and the reliability of the derivation.

        The reliability is the smoothed leave-one-out accuracy of `_derive_form` on these pairs.
        """
        if (a, b) not in self._rules:
            A, B = self.forms.get(a, {}), self.forms.get(b, {})
            ps = [(max(A[m], key=A[m].get), max(B[m], key=B[m].get)) for m in A if m in B]
            self._rules[(a, b)] = (
                ps,
                (
                    sum(self._derive_form(x, ps[:k] + ps[k + 1:])[0] == y for k, (x, y) in enumerate(ps))
                    + 0.3
                ) / (len(ps) + 1),
            )
        return self._rules[(a, b)]

    @staticmethod
    def _derive_form(x, pairs, changes=()):
        """Derive a form of `x` by analogy with `pairs`; return (form or None, share of the votes).

        From "terminou, terminar" (finished, to finish), "quebrou" (broke) gives "quebrar" (to break). Each
        pair votes with a weight that grows with its similarity to `x`: number of words, first word, and
        length of the common ending.
        """
        votes = collections.Counter()
        for A, B in pairs:
            # The second form lacks the function word in front.
            if A[1:] == B and len(x) == len(A) and A[0] == x[0]:
                votes[tuple(x[1:])] += math.exp(4)
            if len(A) != len(B):
                continue
            difference = [k for k in range(len(A)) if A[k] != B[k]]
            y = list(x)
            j = len(x) - 1 if len(A) == 1 else 0
            if len(difference) > 1:
                continue
            if difference:
                u, v = A[difference[0]], B[difference[0]]
                j = min(difference[0], len(x) - 1) if len(A) == len(x) else j
                j = j if not changes or j in changes else min(changes)
                k = 0
                if j >= len(x):
                    continue
                while k < min(len(u), len(v)) and u[k] == v[k]:
                    k += 1
                # The same word changes in the same way: "o código, um código" (the code, a code) gives
                # "um banco" (a database).
                if x[j] != u and (not k or not x[j].endswith(u[k:]) or len(x[j]) <= len(u) - k):
                    continue
                y[j] = v if x[j] == u else x[j][:len(x[j]) - len(u) + k] + v[k:]
            a, b, rhyme = A[difference[0] if difference else -1], x[j], 0
            while rhyme < min(len(a), len(b)) and a[-1 - rhyme] == b[-1 - rhyme]:
                rhyme += 1
            votes[tuple(y)] += math.exp(rhyme + 2 * (len(A) == len(x)) + 2 * (len(x) > 1 and A[0] == x[0]))
        if not votes:
            return None, 0.0
        y, n = votes.most_common(1)[0]
        return y, n / sum(votes.values())

    # --- Comprehension without candidate meanings ---

    def parse(self, ws, sender=PARTNER, to=ME):
        """Return the readings of a sentence under the learned templates, the most frequent first."""
        ws = tuple(ws)
        inv = collections.defaultdict(lambda: collections.defaultdict(dict))
        has = set(ws)
        memo = {}
        who = lambda m: self._person_at(m, sender, to)
        for c, fs in self.forms.items():
            for m, xs in fs.items():
                # In the order of learning, so that no tie is settled by the name of a thing.
                for x in xs:
                    inv[c][x][m] = None
        ms = [
            (ch, m, n)
            for ch, c in self.templates.items()
            for m, n in c.items()
            if all(z in has for z in m if isinstance(z, str))
        ]
        valence = lambda m: who(m[1]) if m[0] == "roles" else m[1]

        def chunk(i, j):
            if (i, j) in memo:
                return memo[(i, j)]
            memo[(i, j)] = out = {}
            for ch, m, n in ms:
                if len(m) > j - i:
                    continue
                for s, d in advance(m, 0, i, j, ch, {}, {}):
                    try:
                        p = assemble(ch[0], [who(x) for x in ch[1:]], self._reassemble_event(s, d), d)
                        is_right = arguments(p)[0] == ch[0]
                    # The parts do not form a proposition.
                    except (KeyError, IndexError):
                        continue
                    if is_right:
                        out[p] = max(out.get(p, 0), n)
            return out

        def advance(m, a, k, j, ch, s, d):
            if a == len(m):
                if k == j:
                    yield s, d
                return
            z = m[a]
            if isinstance(z, str):
                if k < j and ws[k] == z:
                    yield from advance(m, a + 1, k + 1, j, ch, s, d)
                return
            slot = z[0]
            missing = len(m) - a - 1
            for b in range(k + 1, j - missing + 1):
                if slot in ("A", "B"):
                    if (k, b) == (0, len(ws)):
                        continue
                    for p in list(chunk(k, b))[:6]:
                        yield from advance(m, a + 1, b, j, ch, s, {**d, slot: p})
                else:
                    x = slot.split(".")[-1]
                    found = {}
                    for c, t in inv.items():
                        if c[0] == x and (x not in "qo" or c[1] == ch[0]):
                            found.update(t.get(ws[k:b], {}))
                    for v in found:
                        yield from advance(m, a + 1, b, j, ch, {**s, slot: valence(v)}, d)
        r = chunk(0, len(ws))
        return sorted(r, key=lambda p: -r[p])

    @staticmethod
    def _reassemble_event(s, d):
        """Rebuild the embedded events that the template had split into actor and action."""
        for a in ("A", "B"):
            if a + ".o" in s:
                q = s.get(a + ".q", d["A"][1] if a == "B" and "A" in d else s.get("A.q"))
                d[a] = ("event", q, s[a + ".o"])
        return s

    def what_is_asked(self, ws):
        """Return the types of answer that a question asks for, as (probability, type), best first.

        Naive Bayes over the words of the questions overheard and the types of the answers that followed them.
        At most four types are returned.
        """
        ws = [w for w in map(self._word_class, ws) if w in self.asks_for]
        tot = sum(self.asked_items.values())
        if not ws or not tot:
            return []
        # Absent words are evidence as well: "do que você gosta" (what you like) has no "não" (not).
        has = set(ws)
        r = {
            t: math.log(n / tot)
            + sum(
                math.log((c[t] + 0.1) / (n + 0.4)) if w in has else math.log(1 - (c[t] + 0.1) / (n + 0.4))
                for w, c in self.asks_for.items()
            )
            for t, n in self.asked_items.items()
        }
        m = max(r.values())
        z = sum(math.exp(x - m) for x in r.values())
        return sorted(((round(math.exp(x - m) / z, 3), t) for t, x in r.items()), key=lambda y: -y[0])[:4]
