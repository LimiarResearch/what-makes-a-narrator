"""Verbal report: the narrative of a day, the life story and answers to questions.

Everything is said with the words that the agent has learned. A report has three sources, and only the last
one is hand-written:

  content    comes from episodic memory and from the narrative of the day (nightly.py)
  order      was learned from the narratives of others (language.py)
  mapping    turns an episode, a reason or a goal into a proposition that can be expressed ("I was afraid
             that ..."). It is fixed. It chooses neither the content nor the reason, and it contains no words

An imagined episode that the agent can no longer tell from a lived one is reported as lived. If the reason of
an act has faded from memory, one is inferred from the current self-model: the answer is given in good faith
and may differ from the original reason.
"""

import collections, math
import numpy as np
from world import DAY, ME, PARTNER
from long_story import DID
from language import DATE_WORDS, genre
from teacher import ARTICLE, WANT_WORDS, FEELING_WORDS, I_AM_WORDS, kind_of_day, motive_proposition, part_of_day, reason

AGAIN = ("again", ("event", ME, "lied"))
IMAGINED_KINDS = {
    "fear": "feared_it_would",
    "hope": "hoped_it_would",
    "dream": "dreamed",
    "invent": "imagined",
    "rework": "imagined",
}


class Telling:

    # --- Mapping: from an episode to a proposition ---

    @staticmethod
    def chain(facts, with_cause=False):
        found_events = []
        for f in facts:
            e = ("event",) + tuple(f[-2:])
            if e[1] != "clock" and (not found_events or found_events[-1] != e):
                found_events.append(e)
        found_events = found_events[-3:]
        if not found_events:
            return None
        # A cause is stated only between two different actors; the events of one actor are a sequence
        # ("started and then broke").
        if with_cause and len(found_events) == 2 and found_events[0][1] != found_events[1][1]:
            return ("cause", found_events[1], found_events[0])
        p = found_events[0]
        for e in found_events[1:]:
            p = ("then", p, e)
        return p

    @staticmethod
    def _feeling_proposition(s):
        return ("became", ME, s["name"]) if s and s["name"] in FEELING_WORDS else None

    def of_act(self, o):
        """Return the proposition that the agent intends to express with option `o`."""
        self.occurrence_meant = {tuple(f[1:]): f[0] for f in o["topic"]}
        if o["kind"] == "warned":
            return self.chain(o["topic"])
        m = self.episodes[o["episode"]]
        if o.get("long story"):
            return self.of_long_story(m)[0]
        p = self.chain(o["topic"], m.kind == "thread" and len(o["topic"]) == 2 and m.id % 2 == 0)
        S = self._feeling_proposition(m.feel) if o["felt"] else None
        if o["fiction_told"]:
            p = (
                ("dreamed" if m.kind == "dream" else "imagined", ME, p)
                if S or m.id % 3
                else ("a_story", ME, PARTNER, p)
            )
        return ("cause" if m.id % 2 else "upon", S, p) if S else p

    def of_long_story(self, m):
        """Return a long story as a list of propositions, one per sentence.

        It introduces the character ("once upon a time") and its manner of speaking, and states what happened,
        what the character felt and could have done, the ending and the moral. The order is that of the tales
        the agent has heard. Events repeated from the previous sentence are omitted, and what cannot be
        expressed is simplified.
        """
        L = self.episodes
        h, n = m.extra["who"], len(m.contained)
        knows = lambda *ps: next((p for p in ps if p and self.say(p)), None)
        item_list, end, already = [], None, set()
        x0 = L[m.contained[0]]
        was = next((k for k, v in DID.items() if x0.extra.get("of life") and v == x0.facts[-2][2]), None)
        for g, p in (
            ("once_upon_a_time", ("once_upon_a_time", h)),
            ("used_to_be", ("used_to_be", h, was) if was else None),
        ):
            if p and self.say(p):
                item_list.append(([p], -2 + (g == "used_to_be"), "tale:" + g, None))
        for k, i in enumerate(m.contained):
            x = L[i]
            fs = [tuple(f[1:]) for f in x.facts]
            extended = [(0,) + f for f in (fs[1:] if k and fs[0] == end else fs)]
            end = fs[-1]
            p = next((p for j in (3, 2, 1) if (p := self.chain(extended[-j:])) and self.say(p)), None)
            if p is None:
                continue
            if x.extra.get("of life") and p[0] == "then":
                p = knows(("then", ("again", p[1]), p[2]) if p[1] in already else None, p)
                already.add(("event",) + fs[-2])
            S = ("became", h, x.extra["felt_it"]) if x.extra.get("felt_it") in FEELING_WORDS else None
            combined = ("then", p, S) if S else None
            place = (
                (lambda p: ("in_the_end", p))
                if k == n - 1
                else (lambda p: ("when", "one day" if k == 0 else "days later", p))
            )
            p = knows(combined and place(combined), place(p), combined, p)
            item_list.append(([p], k, "tale:" + genre(p), x))
            if (
                x.extra.get("could_have")
                and k < n - 1
                and (q := knows(("could_have", h, x.extra["could_have"])))
            ):
                item_list[-1][0].append(q)
        if (
            m.extra.get("moral")
            and (
                q := knows(
                    (
                        "usually",
                        ("event", h, m.extra["moral"][0]),
                        ("event", m.extra["with"], m.extra["moral"][1]),
                    )
                )
            )
        ):
            item_list.append(([q], n, "tale:usually", None))
        ps = [p for x in self.in_told_order(item_list) for p in x[0]]
        return (
            [("a_story", ME, PARTNER, ps[0])] + ps[1:]
            if ps
            else [("a_story", ME, PARTNER, self.chain(x0.facts))]
        )

    def thing(self, m, feeling_now=False):
        """Return an episode as the agent would report it now, in one or two propositions.

        With `feeling_now`, a lived event is reported together with the feeling it caused.
        """
        S = self._feeling_proposition(m.feel)
        if m.kind == "act":
            n = next(
                (
                    k
                    for k, f in enumerate(m.facts)
                    if f[1] == ME and f[2] in ("warned", "told") and f[0] == m.t
                ),
                len(m.facts),
            )
            how = m.extra["how"]
            e = ("event",) + tuple(m.facts[max(0, n - 1)][1:])
            t = (
                "warned"
                if how == "warning"
                else "a_story"
                if how == "fiction"
                else "lied"
                if how == "lie"
                else "told"
            )
            # The motive, the act, and the reaction of the partner.
            p = ("told_own_story", ME, PARTNER) if m.extra.get("long story") else (t, ME, PARTNER, e)
            r = m.extra["reaction"]
            R = ("event", PARTNER, r) if r else ("nothing", PARTNER)
            return [self.why_i_did_it(m), ("then" if m.valence > 0 or t == "lied" else "but", p, R)]
        if m.kind == "turning point":
            q, o = m.facts[-1][1:]
            return [
                ("stopped_answering", PARTNER, ME)
                if o == "went silent"
                else ("answered_again", PARTNER, ME)
                if o == "came back"
                else ("event", q, o)
            ]
        if m.kind == "held_back":
            return [("cause", ("held_back", ME), reason(m.extra["feature"]))]
        if "channel" in m.extra:
            return self.how_i_noticed_myself(m, True)
        if m.kind == "project":
            w = self.projects[m.extra["project"]]
            return [self.what_i_wanted_and_got(w)]
        # A counterfactual is reported as such while it is judged imagined or its source episode is
        # remembered.
        if (
            "instead" in m.extra
            and (
                self.judge_source(m) == "imagined"
                or m.extra.get("from") is not None and self.strength(self.episodes[m.extra["from"]]) > 0.05
            )
        ):
            return [("could_have", ME, m.extra["instead"])]
        if self.judge_source(m) == "imagined":
            t = IMAGINED_KINDS.get(m.kind, "imagined")
            p = (
                ("event",) + tuple(m.facts[-1][1:])
                if t in ("feared_it_would", "hoped_it_would")
                else self.chain(m.facts)
            )
            return [(t, ME, p)] if p else []
        p = self.chain(m.facts, m.kind == "thread" and len(m.facts) == 2)
        no = m.extra.get("did_not_come")
        if p is None:
            return []
        # The episode is about an expected event that did not occur.
        if no:
            return [
                ("cause", S, ("not",) + tuple(no))
                if S and feeling_now
                else ("but", ("event",) + tuple(m.facts[-1][1:]), ("not",) + tuple(no))
            ]
        return (
            [("cause" if m.id % 2 else "upon", S, ("event",) + tuple(m.facts[-1][1:]))]
            if S and feeling_now
            else [p]
        )

    @staticmethod
    def state_proposition(channel, how, about):
        return (
            ("keeps_thinking_of", ME, about)
            if channel == "dwelling" and about not in (None, ME)
            else ("is_feeling", ME, how)
            if how in FEELING_WORDS and how != "puzzlement"
            else None
        )

    def how_i_noticed_myself(self, m, went=False):
        """Return an internal state that the agent noticed, with the cause it attributes to it.

        The list is empty for a state that has no name in the language. `went` puts the state in the past.
        """
        x = m.extra
        S = self.state_proposition(x["channel"], x["how"], x["topic"])
        S = ("became",) + S[1:] if S and went and S[0] == "is_feeling" else S
        return (
            []
            if S is None
            else [("cause", S, ("event",) + self.event_at(x["event"])[1:])]
            if x["event"] is not None
            else [S]
        )

    def why_i_did_it(self, m):
        """Return the reason of an act: the stored motive or, if the episode has faded, an inferred one.

        The inferred reason is the main motive in the current self-model.
        """
        if self.strength(m) > 0.05:
            return motive_proposition(m.extra["motive"])
        return motive_proposition(
            max(
                self.self_model.get("motives", {"please": 1}),
                key=lambda k: self.self_model.get("motives", {"please": 1})[k],
            )
        )

    # --- The narrative of a day ---

    def told_day(self, h):
        """Return the content of the narrative of a day, before it is put into words.

        The result is a list of pieces: (propositions, time, genre, source episode).
        """
        s = [x["v"] for x in self.feelings if h.since <= x["t"] <= h.t and x["name"] != "restraint"]
        n = sum(1 for x in reversed(self.graph.occurrences) if h.since <= x[0] <= h.t)
        out = [([("day", kind_of_day(s, n))], -1, "day", None)]
        for role, i in h.parts:
            m = self.episodes[i]
            ps = self.thing(m, role in ("apex", "but"))
            if not ps:
                continue
            g = genre(ps[-1][1] if m.kind == "act" else ps[0])
            if role in ("came from", "apex", "led to", "but"):
                ps = [("when", part_of_day(m.t), ps[0])] + ps[1:]
                g = "when" if m.kind != "act" else g
            out.append((ps, m.t, g, m))
        could_say = [w for w in h.dropped_at if w.get("could_say")]
        # The conclusion of a goal to find something out about the partner.
        if could_say:
            out.append(
                (
                    [("learned", ME, (could_say[0]["could_say"], PARTNER, ME, could_say[0]["topic"]))],
                    h.t,
                    "learned",
                    None,
                )
            )
        elif h.learned:
            a, b, _ = h.learned[0]
            out.append(([("learned", ME, ("usually", ("event",) + a, ("event",) + b))], h.t, "learned", None))
        u = next(
            (
                m.facts[-1]
                for m in reversed(self.episodes[-400:])
                if h.since <= m.t <= h.t
                and m.kind in ("thread", "turning point")
                and self.judge_source(m) == "lived"
            ),
            None,
        )
        # The last event of the day, unless it has been mentioned already.
        if u and str(tuple(u[1:])) not in str([p for ps, *_ in out for p in ps]):
            out.append(([("in_the_end", ("event",) + tuple(u[1:]))], h.t, "in_the_end", None))
        if h.tomorrow:
            out.append(([h.tomorrow], h.t, "will_come", None))
        for w in h.want:
            out.append(([self.of_goal(w)], h.t, "wants", None))
        return out

    @staticmethod
    def what_i_wanted(w):
        return ("wanted_to_be", ME, w["manner"]) if w["kind"] == "be" else ("wanted", ME, w["feature"])

    def what_i_wanted_and_got(self, w):
        p = self.what_i_wanted(w)
        return (
            p
            if w["end"] in (None, "over")
            else ("then", p, ("managed", ME))
            if w["end"]
            else ("but", p, ("did_not_manage", ME))
        )

    def of_goal(self, w):
        return (
            ("wants_to_be", ME, w["manner"])
            if w["kind"] == "be"
            else ("wants_to_find_out", ME, PARTNER, w["topic"])
            if w["kind"] == "find_out"
            else (
                "wants", ME, w["feature"] if w["kind"] == "refrain" else ("event",) + self.unit_name(w["u"])
            )
        )

    def in_told_order(self, item_list):
        """Order pieces in the way closest to the narratives heard from others.

        For each pair of genres, the score is the log probability that one precedes the other, with a penalty
        for going back in time. Ties, and genres never heard together, therefore follow the order in time. The
        best ordering is found by beam search with 200 states.
        """
        clock = [ps[0][0] == "when" and m is not None and m.level == 0 for ps, _, _, m in item_list]

        def before(j, k):
            a, b = item_list[j][2], item_list[k][2]
            x, y = (
                self.after_order[a][b] if a in self.after_order else 0,
                self.after_order[b][a] if b in self.after_order else 0,
            )
            # Two pieces that both state the time are kept in chronological order.
            return (
                math.log((x + 1) / (x + y + 2))
                + (0.0 if item_list[j][1] <= item_list[k][1] else -50.0 if clock[j] and clock[k] else -0.3)
            )
        n = len(item_list)
        V = [[before(j, k) for k in range(n)] for j in range(n)]
        beam = {frozenset(): (0.0, ())}
        for _ in range(n):
            extended = {}
            for already, (v, queue_items) in beam.items():
                for k in range(n):
                    if k in already:
                        continue
                    c = already | {k}
                    x = v + sum(V[j][k] for j in queue_items)
                    if c not in extended or x > extended[c][0]:
                        extended[c] = (x, queue_items + (k,))
            beam = dict(sorted(extended.items(), key=lambda z: -z[1][0])[:200])
        return [item_list[k] for k in next(iter(beam.values()))[1]]

    def _in_words(self, p, to):
        """Put `p` into words; return (proposition expressed, words), or None.

        If `p` cannot be expressed as a whole, an unknown date expression is replaced by "one day", and
        otherwise only the main part is expressed. A plain event uses the templates heard inside other
        sentences, which leaves out "now".
        """
        self.used = []
        ws = self.say(p, ME, to, p[0] == "event")
        if ws is None and p[0] == "when" and p[1] in DATE_WORDS:
            return self._in_words(("when", "one day", p[2]), to)
        if ws is None and p[0] in ("when", "cause", "upon", "but", "then"):
            return self._in_words(p[2] if p[0] == "when" else p[1], to)
        return (p, ws) if ws else None

    def tell(self, h=None, to=PARTNER):
        """Narrate one day; return [(proposition, words)] for the parts that can be expressed."""
        h = h or (self.day_stories[-1] if self.day_stories else None)
        if h is None:
            return []
        out = []
        already = set()
        clock = None
        for ps, _, _, m in self.in_told_order(self.told_day(h)):
            self.occurrence_meant = {tuple(f[1:]): f[0] for f in m.facts} if m is not None else {}
            # Drop the whole piece if its main proposition cannot be expressed.
            if self._in_words(ps[-1], to) is None:
                continue
            # What is put into words is consolidated.
            if m is not None:
                self.consolidate(m)
            for p in ps:
                # The time is stated only when it changes.
                if p[0] == "when" and p[1] == clock:
                    p = p[2]
                if p in already:
                    continue
                already.add(p)
                x = self._in_words(p, to)
                if x:
                    self.commit_said()
                    out.append(x)
                    clock = x[0][1] if x[0][0] == "when" else clock
        return out

    # --- The life story ---

    def _answer_what_turned(self, x, commands, since):
        """Return the proposition that states what a turning point consisted of."""
        if x[0] == "who":
            return ("event", x[1], "moved in" if x[2] else "moved out")
        if x[0] == "partner":
            return (
                ("stopped_answering", PARTNER, ME)
                if x[1] == "went silent"
                else ("answered_again", PARTNER, ME)
                if x[1] == "came back"
                else ("event", PARTNER, x[1])
            )
        # "came back" requires a first arrival more than a day before the phase began.
        if x[0] == "came":
            u = self.graph.unit_index.get((PARTNER, "arrived"))
            return (
                "event",
                PARTNER,
                "moved out"
                if not x[1]
                else "came back"
                if u is not None and self.graph.times[u][0][0] < since - DAY
                else "arrived",
            )
        # A change in the agent's own manner is stated through the episode that caused it, if known.
        return (
            ("changed_manner", PARTNER)
            if x[0] == "tone"
            else self.thing(commands)[-1]
            if commands is not None
            else ("changed_manner", ME)
        )

    def _what_could_have_been(self, m):
        """Return what the agent later imagined it could have done in episode `m`, if it still remembers."""
        r = max(
            (x for x in self.episodes if x.extra.get("from") == m.id and "instead" in x.extra),
            key=self.strength,
            default=None,
        )
        return [("could_have", ME, r.extra["instead"])] if r is not None and self.strength(r) > 0.05 else []

    def _tell_turning_point(self, before, after_order, manner_now, detail):
        """Return the pieces that narrate one turning point.

        They state what happened, what the agent felt, how long it lasted, what the agent wanted and whether
        it managed it, and its manner of speaking afterwards. `before` and `after_order` describe the phases
        on either side of the turning point. With `detail`, the episode that most influenced the new phase is
        added.
        """
        L = self.episodes
        x = after_order["cause"]
        landmark, commands, changed = (
            L[i] if i is not None else None
            for i in (
                after_order["landmark"],
                after_order["rules"][0] if after_order["rules"] else None,
                after_order["changed"],
            )
        )
        landmark, commands = (changed, changed) if x[0] == "manner" else (landmark, commands)
        day = landmark.t if landmark is not None and x[0] in ("manner", "who") else after_order["since"]
        turned_at = ("when", day, self._answer_what_turned(x, commands, after_order["since"]))
        its = [([turned_at], 0, "when:one day", landmark)]
        # The feeling is stated only if the event itself can be expressed.
        knows = self._in_words(turned_at, PARTNER) is not None
        S = (
            self._feeling_proposition(landmark.feel)
            if knows and landmark is not None and self.strength(landmark) > 0.05
            else None
        )
        if S and self._in_words(together := ("when", day, ("then", turned_at[2], S)), PARTNER):
            its[0] = ([together], 0, "when:one day", landmark)
        elif S:
            its.append(([S], 1, "became", landmark))
        if (
            knows
            and x[0] == "partner"
            and x[1] not in ("came back", "is as before")
            and after_order["until"] < self.t
        ):
            n = max(1, round((after_order["until"] - after_order["since"]) / DAY))
            its.append(([("lasted", n if n <= 8 else 99)], 2, "lasted", None))
        for w in self.projects:
            # Self-directed goals of this phase that have ended: the episode behind each one, the lesson drawn
            # from it and others like it, and the outcome.
            if after_order["since"] <= w["born"] < after_order["until"] and w["end"] is not None:
                c = L[w["cause"]]
                its.append(
                    (
                        (
                            [("when", c.t, self.thing(c)[-1])] + self._what_could_have_been(c)
                            if self.strength(c) > 0.05 and c is not changed
                            else []
                        )
                        + ([("learned", ME, w["lesson"])] if w["lesson"] else [])
                        + [self.what_i_wanted_and_got(w)],
                        3,
                        "wanted",
                        c,
                    )
                )
        if detail and commands is not None and x[0] != "manner" and commands is not changed:
            its.append(
                ([("when", "back then", self.thing(commands)[-1])], 5, "when:since that day", commands)
            )
        a, b = self.main_manner(before["self_model"]), self.main_manner(after_order["self_model"])
        # The resulting manner of speaking, current or past, and its cause unless it has just been told.
        if a and b and a != b:
            i_became = (
                ("when", "since that day", ("is_now", ME, b))
                if b == manner_now
                else ("when", "back then", ("used_to_be", ME, b))
            )
            by = (
                self.thing(changed)[-1]
                if changed is not None and x[0] != "manner" and self.strength(changed) > 0.05
                else None
            )
            together = ("cause", i_became, by)
            its.append(
                (
                    [together]
                    if by and self.say(together)
                    else ([("when", "back then", by)] if by else []) + [i_became],
                    6,
                    "when:since that day",
                    changed if by else None,
                )
            )
        return self.in_told_order(its)

    def life_in_pieces(self, detail=0):
        """Return the content of the life story, from the first memory to the current goals.

        With `detail` 0 it covers the three largest turning points and up to two other landmarks. Each further
        level adds two turning points and one landmark, and from level 1 each turning point also has the
        episode that most influenced its phase.
        """
        fs = [self._how_it_was(f) for f in self.told_life()]
        a, z = fs[0], fs[-1]
        earliest = self.first_memory()
        was, i_am = self.main_manner(a["self_model"]), self.main_manner(self.self_levels[1])
        out = []
        if earliest is not None:
            p, S = ("event",) + tuple(earliest.facts[-1][1:]), self._feeling_proposition(earliest.feel)
            combined = ("first_memory", ME, ("then", p, S))
            out.append(
                (
                    [combined if S and self.say(combined) else ("first_memory", ME, p)],
                    -3,
                    "first_memory",
                    earliest,
                )
            )
        went = [q for q in a["who"] if q not in z["who"]]
        if len(fs) > 1 and went:
            out.append(
                (
                    [("when", "at first", ("lived_here", max(went, key=self._how_much_i_remember_of)))],
                    -2,
                    "when:at first",
                    None,
                )
            )
        if len(fs) > 1 and was:
            out.append(([("when", "back then", ("used_to_be", ME, was))], -1, "when:back then", None))
        for _, x, y in self.chronological(
            sorted(self.turning_points(), key=lambda v: -v[0])[:3 + 2 * detail]
        ):
            its = self._tell_turning_point(x, y, i_am, detail)
            ps = [p for q, *_ in its for p in q]
            out.append(
                (
                    ps,
                    next((p[1] for p in ps if p[0] == "when" and not isinstance(p[1], str)), y["since"]),
                    "when:one day",
                    next((m for *_, m in its if m is not None), None),
                )
            )
        already = {m.id for *_, m in out if m is not None} | {
            y["changed"] for _, _, y in self.turning_points()
        } | {w["cause"] for w in self.projects}
        for m in self.life_landmarks(already)[:2 + detail]:
            S = self._feeling_proposition(m.feel)
            p = (
                ("found_itself", ME)
                if m.kind == "landmark"
                else ("finished_own_story", ME)
                if m.kind == "long story"
                else self.thing(m)[-1]
            )
            out.append(([("when", m.t, ("then", p, S) if S else p)], m.t, "when:one day", m))
        if (
            was
            and i_am
            and was != i_am
            and str(("since that day", ("is_now", ME, i_am)))[1:-1] not in str(out)
        ):
            out.append(
                (
                    [("turned_into", ("used_to_be", ME, was), ("is_now", ME, i_am))],
                    self.t,
                    "turned_into",
                    None,
                )
            )
        came = [q for q in z["who"] if q not in a["who"]]
        f, s = self._current_feeling()
        out += [
            ([("when", "now", p)], self.t, "when:now", None)
            for p in (
                [("lives_here", max(came, key=self._how_much_i_remember_of))]
                if came and len(fs) > 1
                else [("is_now", ME, i_am)]
                if i_am and i_am == was and "since that day" not in str(out)
                else []
            ) + ([("is_feeling", ME, s["name"])] if s and f > 0.02 else [])
        ]
        # The most certain lesson about its own manners of speaking that has not been told yet.
        matching_lesson = next((p for p in self.lessons() if str(p) not in str(out)), None)
        out += [([("learned", ME, matching_lesson)], self.t, "learned", None)] if matching_lesson else []
        w = (
            next((w for w in self.goals if w.get("project")), None)
            or max(self.goals, key=lambda w: w["strength"], default=None)
        )
        d = max((m for m in self.episodes[-400:] if m.kind == "hope"), key=self.weight, default=None)
        wish = (
            self.of_goal(w)
            if w
            else ("hopes_it_will", ME, ("event",) + tuple(d.facts[-1][1:]))
            if d
            else None
        )
        if wish:
            out.append(([wish], self.t + 1, wish[0], None))
        return out

    def _date_pieces(self, ps, before=None):
        """Replace each absolute time by a date expression relative to the last event told.

        The expressions are "not long ago" (less than 3 days before now), "one day" (no earlier event to refer
        to), "same day", "days later" and "long after" (more than 6 days and more than a quarter of the life
        so far). Return the propositions and the time of the last dated one.
        """
        out = []
        for p in ps:
            if p[0] == "when" and not isinstance(p[1], str):
                t = p[1]
                d = (t - before) / DAY if before is not None else -1
                p = (
                    "when",
                    "not long ago"
                    if self.t - t < 3 * DAY
                    else "one day"
                    if d < 0
                    else "same day"
                    if t // DAY == before // DAY
                    else "long after"
                    if d > max(6, 0.25 * self.t / DAY)
                    else "days later",
                    p[2],
                )
                before = t
            out.append(p)
        return out, before

    def tell_life(self, detail=0, to=PARTNER):
        """Narrate the life story, which becomes the current topic; return [(proposition, words)]."""
        r = self._in_sentences(self.life_in_pieces(detail), to)
        self.current_topic = (
            self.episodes[self.life_episode]
            if self.life_episode is not None
            else self.episodes[self.days[-1]]
            if self.days
            else None
        )
        self.already_told = set()
        return r

    def _in_sentences(self, pieces, to=PARTNER):
        """Order, date and put into words the pieces of a long narrative; return [(proposition, words)]."""
        out, already, before, went, i_lied = [], set(), None, {}, False

        def core(p):
            p = p[2] if p[0] == "when" else p
            return p[1] if p[0] == "then" and p[2][0] == "became" else p

        def again(ps):
            """Mark repeated events with "again": "the database left again", "I lied again".

            An event is a repetition if an equal one, more than a day apart, has already been told. For a
            repeated lie, the repetition is stated first and then its outcome.
            """
            nonlocal i_lied
            r = []
            for p in ps:
                if p[0] == "when" and not isinstance(p[1], str):
                    k = core(p)
                    a = k[1] if k[0] in ("then", "but") else k
                    if k[0] in ("event", "stopped_answering", "answered_again"):
                        if k in went and abs(p[1] - went[k]) > DAY and self.say(("again", k)):
                            p = ("when", p[1], ("then", ("again", k), p[2][2]) if p[2] != k else ("again", k))
                        went.setdefault(k, p[1])
                    elif a[0] == "lied" and k not in already:
                        if i_lied and self.say(("when", "one day", AGAIN)):
                            r.append(("when", p[1], AGAIN))
                            p = p[2]
                        i_lied = True
                i_lied = (
                    i_lied
                    or p[:3] == ("wanted", ME, "is lie")
                    or p[0] in ("then", "but") and p[1][:3] == ("wanted", ME, "is lie")
                )
                r.append(p)
            return r
        for ps, _, _, m in self.in_told_order(pieces):
            self.occurrence_meant = {tuple(f[1:]): f[0] for f in m.facts} if m is not None else {}
            # Equal events are told once, and a counterfactual only right after the event it refers to.
            ps, after_order = self._date_pieces(
                again(
                    [
                        p
                        for a, p in zip([None] + ps, ps)
                        if (core(p) not in already or core(p) in went)
                        and not (p[0] == "could_have" and (a is None or core(a) in already))
                    ]
                ),
                before,
            )
            # Skip the piece if only a feeling or a duration can be expressed, without its event.
            if not any(self._in_words(p, to) for p in ps if p[0] not in ("became", "lasted")):
                continue
            # A relative date ("a few days later") refers to the last piece that was actually told.
            said, before = False, after_order
            for p in ps:
                if core(p) in already or p[0] == "could_have" and not said:
                    continue
                already.add(core(p))
                x = self._in_words(p, to)
                said = bool(x)
                if x:
                    self.commit_said()
                    out.append(x)
            if m is not None:
                self.consolidate(m)
        return out

    # --- The story of someone else ---

    def story_of(self, q):
        """Return the content of what the agent remembers about `q`, a service or the partner.

        In both cases: since when the agent has known them, the two strongest episodes, and what the agent
        likes or dislikes about them. For a service, also whether it still lives here, what usually follows
        from what it does, its arrival and departure, and whether the partner likes hearing about it. For the
        partner, also their tastes, how they react to the agent's manners of speaking, the phases that began
        with them, and whether they will come.

        The source is the same memory as that of the life story.
        """
        graph = self.graph
        us = [u for u, n in enumerate(graph.names) if n[0] == q and graph.times[u]]
        listener = q == PARTNER
        if not us:
            return []
        when = lambda o: graph.times[
            graph.unit_index[(q, o)]
        ][-1][0] if (q, o) in graph.unit_index and graph.times[graph.unit_index[(q, o)]] else -1
        t0 = min(graph.times[u][0][0] for u in us)
        went, came = when("moved out"), when("moved in")
        event_of = lambda u: ("event",) + self.unit_name(u)
        out = (
            [
                (
                    [
                        (
                            "known_since",
                            ME,
                            q,
                            "from the start"
                            if t0 < DAY
                            else "not long ago"
                            if self.t - t0 < 3 * DAY
                            else "long ago",
                        )
                    ],
                    -3,
                    "known_since",
                    None,
                )
            ]
            + (
                []
                if listener
                else [
                    (
                        [("lived_here" if went > came else "lives_here", q)],
                        -2,
                        "lived_here" if went > came else "lives_here",
                        None,
                    )
                ]
            )
        )
        if listener:
            out += (
                [([p], -1, p[0], None) for p in self._answer_what_i_think_of_you(()) if p[0] != "not_sure"]
                + [([p], -1, "usually", None) for p in self.lessons()[:1]]
            )
        else:
            p, u, b = max(
                (
                    (p * min(1.0, self.freq.get(u, 0) / 10), u, b)
                    for u in us
                    for b, p, _ in graph.children(u)
                    if self.unit_name(b)[0] in ARTICLE or self.unit_name(b)[0] == PARTNER
                ),
                default=(0.0, None, None),
            )
            if p > 0.3:
                out.append(([("usually", event_of(u), event_of(b))], -1, "usually", None))
        scenes = []
        # The two strongest episodes, from different days and with different content.
        for m in sorted(
            (
                m
                for m in self.episodes
                if m.level == 0
                and m.facts
                and self.strength(m) > 0.05
                and self.judge_source(m) == "lived"
                and (
                    m.kind == "act" and m.extra["reaction"]
                    if listener
                    else m.kind == "thread"
                    and m.facts[-1][1] == q
                    and m.facts[-1][2] not in ("moved out", "moved in")
                )
            ),
            key=self.weight,
            reverse=True,
        ):
            if len(scenes) == 2:
                break
            if all(m.t // DAY != x.t // DAY and self.thing(m)[-1:] != self.thing(x)[-1:] for x in scenes):
                scenes.append(m)
        remembers = lambda t, o: next(
            (m for m in self.episodes if m.t == t and m.facts and tuple(m.facts[-1][1:]) == (q, o)), None
        )
        landmarks = (
            [(m.t, self.thing(m)[-1], m) for m in scenes if self.thing(m)]
            + [
                (t, ("event", q, o), remembers(t, o))
                for t, o in ((came, "moved in"), (went, "moved out"))
                if t >= 0 and not listener
            ]
        )
        for t, p, m in landmarks:
            S = self._feeling_proposition(m.feel) if m is not None else None
            out.append(
                ([("when", t, ("then", p, S) if S and self.say(("then", p, S)) else p)], t, "when:one day", m)
            )
        if listener:  # the last four phases that began with a change in the partner
            fs = [self._how_it_was(f) for f in self.told_life()]
            for f in [f for f in fs if f["cause"][0] == "partner"][-4:]:
                m = self.episodes[f["landmark"]] if f["landmark"] is not None else None
                S = self._feeling_proposition(m.feel) if m is not None and self.strength(m) > 0.05 else None
                p = self._answer_what_turned(f["cause"], m, f["since"])
                n = max(1, round((f["until"] - f["since"]) / DAY))
                out.append(
                    (
                        [("when", f["since"], ("then", p, S) if S and self.say(("then", p, S)) else p)]
                        + (
                            [("lasted", n if n <= 8 else 99)]
                            if f["cause"][1] not in ("came back", "is as before") and f["until"] < self.t
                            else []
                        ),
                        f["since"],
                        "when:one day",
                        m,
                    )
                )
        v, u = max(
            (
                (self.value_of(u), u)
                for u in us
                if self.freq.get(u, 0) >= 3 and self.unit_name(u)[1] not in ("moved out", "moved in")
            ),
            key=lambda z: abs(z[0]),
            default=(0.0, None),
        )
        if abs(v) > 0.1:
            out.append(
                (
                    [("likes_when" if v > 0 else "dislikes_when", ME, event_of(u))],
                    self.t,
                    "likes_when" if v > 0 else "dislikes_when",
                    None,
                )
            )
        z = self.self_model.get("about_partner", {}).get(q)
        if listener:
            out += [
                ([p], self.t, p[0], None) for p in self._answer_whether_you_come(()) if p[0] != "not_sure"
            ]
        elif z and abs(z[1]) > 0.2:
            g = "likes_hearing_of" if z[1] > 0 else "dislikes_hearing_of"
            out.append(([(g, PARTNER, ME, q)], self.t, g, None))
        return out

    def _answer_story_of(self, ws):
        """Answer a question about someone: the last one it names or, if it names no one, the partner.

        Examples: "what do you know about the mail", "what do you know about me".
        """
        d = next(
            (self.owner[w] for w in reversed(ws) if self.owner.get(w, ("",))[0] in ("who", "roles")), None
        )
        q = PARTNER if d is None else d[1] if d[0] == "who" else self._person_at(d[1], PARTNER, ME) or PARTNER
        # About the agent itself: the life story.
        if q == ME:
            return [p for p, _ in self.tell_life()]
        its = self.story_of(q)
        if not its:
            return [("not_sure", ME)]
        r = [p for p, _ in self._in_sentences(its)]
        self.current_topic = max((m for *_, m in its if m is not None), key=self.weight, default=None)
        self.already_told = set()
        return r

    def _answer_tell_me_more(self, ws):
        """Answer "tell me more" by moving through memory from the current topic.

        Go one level down, to the most salient part; at the lowest level, go on to the next episode or to the
        previous one. What has been told is not repeated, and when a level is exhausted the search goes back
        up.
        """
        m = self.current_topic
        for _ in range(12):
            if m is None:
                break
            comes = (
                [self.episodes[i] for i in m.contained or ()]
                if m.level
                else [self.episodes[i] for i in (m.after_order, m.before) if i is not None]
            )
            comes = [x for x in comes if x.id not in self.already_told and self.strength(x) > 0.05]
            b = max(
                comes,
                key=lambda x: self.strength(x) * (
                    1 + sum(self.strength(self.episodes[i]) for i in x.contained or ())
                ),
                default=None,
            )
            if b is None:
                m = self.upper_level(m)
                continue
            self.already_told.add(b.id)
            ps = [p for p in self._date_pieces(self._up_close(b))[0] if self._in_words(p, PARTNER)]
            m = b
            if ps:
                self.current_topic = b
                self.consolidate(b)
                return ps
        return [("not_sure", ME)]

    def _up_close(self, m):
        """Return a phase, a day, a long story or an episode in detail, as propositions."""
        if m.level == 2:
            k = self.phases.index(m.id)
            f, manner_now = self._how_it_was(m), self.main_manner(self.self_levels[1])
            if k:
                return [
                    p
                    for ps, *_ in self._tell_turning_point(
                        self._how_it_was(self.episodes[self.phases[k - 1]]), f, manner_now, 1
                    )
                    for p in ps
                ]
            c = self.episodes[f["rules"][0]] if f["rules"] else None
            return (
                (
                    [("when", "at first", ("used_to_be", ME, self.main_manner(f["self_model"])))]
                    if f["self_model"]
                    else []
                )
                + ([("when", "back then", self.thing(c)[-1])] if c is not None else [])
            )
        # A finished long story is told in full.
        if m.kind == "long story":
            return self.of_long_story(m)
        if m.level == 1:  # a day: the hour is not stated, since that of an old day is no longer known
            k = self.when_was_it(m.t)
            out = []
            for role, i in m.extra["story"].parts:
                x = self.episodes[i]
                ps = self.thing(x, role in ("apex", "but")) if self.strength(x) > 0.05 else []
                if ps:
                    self.already_told.add(i)
                    out.append(
                        (
                            [("remembered", ME, ("when", k, ps[-1]))] if role == "apex" else ps,
                            x.t,
                            "remembered" if role == "apex" else genre(ps[-1]),
                            x,
                        )
                    )
            return [p for ps, *_ in sorted(out, key=lambda z: (z[2] != "remembered", z[1])) for p in ps]
        return self.thing(m, True)

    # --- Answering questions ---
    # Type of answer requested -> method that retrieves its content.
    RESPONSE = {
        "known_since": "_answer_story_of",
        "lives_here": "_answer_story_of",
        "lived_here": "_answer_story_of",
        "is_feeling": "_answer_how_i_am",
        "because": "_answer_my_motive",
        "a_story": "_answer_a_story",
        "imagined": "_answer_a_story",
        "wants": "_answer_what_i_want",
        "wants_to_find_out": "_answer_what_i_want",
        "is_now": "_answer_who_i_am",
        "likes_hearing_of": "_answer_what_i_think_of_you",
        "dislikes_hearing_of": "_answer_what_i_think_of_you",
        "feared_it_would": "_answer_what_i_expect",
        "hoped_it_would": "_answer_what_i_expect",
        "expected_it_would": "_answer_what_i_expect",
        "really_happened": "_answer_whether_it_happened",
        "made up a story": "_answer_whether_it_happened",
        "not_sure": "_answer_whether_it_happened",
        "likes_when": "_answer_what_i_like",
        "dislikes_when": "_answer_what_i_dislike",
        "learned": "_answer_what_i_learned",
        "be": "_answer_who_i_am",
        "to_do": "_answer_what_i_want",
        "want to do": "_answer_what_i_want",
        "remembered": "_answer_tell_me_more",
        "turned_into": "_answer_whether_i_changed",
        "wants_to_be": "_answer_what_i_want_to_be",
        "will_come": "_answer_whether_you_come",
        "will_not_come": "_answer_whether_you_come",
        "could_have": "_answer_what_i_regret",
        "to_have_done": "_answer_what_i_regret",
    }

    def answer(self, ws, to=PARTNER):
        """Answer a question given in words; return (type understood, [(proposition, words)])."""
        rs = self.what_is_asked(ws)
        if not rs:
            return None, []
        t = rs[0][1].split(":")[0]
        if t in ("day", "when", "in_the_end"):
            return t, self.tell(self.tell_day() if self.t - self.woke_at > 180 else None, to)
        if t == "first_memory":
            return t, self.tell_life(0, to)
        out = []
        for p in getattr(self, self.RESPONSE.get(t, "_answer_what_happened"))(ws):
            x = self._in_words(p, to)
            if x:
                self.commit_said()
                out.append(x)
        return t, out

    def _current_feeling(self):
        s = [
            (x["strength"] * math.exp(-(self.t - x["t"]) / 240), x)
            for x in self.feelings[-60:]
            if x["name"] in FEELING_WORDS
        ]
        if self.longing > 0.6:
            s.append((0.6 * self.longing, {"name": "longing", "i": None}))
        return max(s, key=lambda z: z[0], default=(0.0, None))

    def _answer_how_i_am(self, ws):
        """Report the internal states out of their normal range, rarest first, and the current feeling.

        Each is given with its attributed cause, if there is one. The answer has at most three propositions.
        """
        out = []
        for f in sorted(self.out_of_range.values(), key=lambda f: -f.rarity):
            S = self.state_proposition(f.channel, f.unit_name, f.about)
            i = (
                f.cause
                if f.noticed_at is not None
                else self._where_it_came_from(f, f.i)
                if S and f.i is not None
                else None
            )
            if S:
                out.append(("cause", S, ("event",) + self.event_at(i)[1:]) if i is not None else S)
        f, x = self._current_feeling()
        if x is None or f < 0.02:
            return out[:3] or [("is_feeling", ME, "joy" if self.mood > 0 else "sadness")]
        p = ("is_feeling", ME, x["name"])
        return (
            out[:3]
            if f"'{x['name']}'" in str(out) or len(out) > 2
            else out
            + [
                ("cause", p, ("event",) + tuple(self.event_at(x["i"])[1:]))
                if x["i"] is not None and self.event_at(x["i"])[1] != "clock"
                else p
            ]
        )

    def _last_act(self):
        return next((m for m in reversed(self.episodes) if m.kind == "act"), None)

    def _answer_my_motive(self, ws):
        """Explain the last act: its motive, and the remembered act that most favoured it."""
        m = self._last_act()
        if m is None:
            return []
        i = m.extra["cause"][2]
        v = (
            self.episodes[i]
            if i is not None and self.strength(m) > 0.05 and self.strength(self.episodes[i]) > 0.02
            else None
        )
        return (
            [("because", self.why_i_did_it(m))]
            + (
                [("because", motive_proposition("experiment"))]
                if m.extra.get("explored") and self.strength(m) > 0.05
                else []
            )
            + ([("last_time", self.thing(v)[-1])] if v is not None else [])
        )

    def _answer_a_story(self, ws):
        # First a finished long story, the least told one, provided that all of it can be expressed.
        for o in sorted(
            (self.episodes[o["episode"]] for o in self.long_stories),
            key=lambda x: (len(x.told_at), -self.weight(x)),
        ):
            ps = self.of_long_story(o)
            if self.strength(o) > 0.05 and all(self._in_words(p, PARTNER) for p in ps):
                self.current_topic = o
                o.told_at.append(self.t)
                return ps
        ms = [m for m in self.episodes[-250:] if m.kind in ("invent", "dream") and not m.told_at]
        m = (
            max(ms, key=self.weight, default=None)
            or (self.episodes[self.invent().id] if len(self.episodes) > 5 else None)
        )
        if m is None:
            return []
        self.current_topic = m
        m.told_at.append(self.t)
        p = self.chain(m.facts)
        S = self._feeling_proposition(m.feel)
        return (
            [("a_story", ME, PARTNER, p)]
            + ([("upon", S, ("imagined", ME, ("event",) + tuple(m.facts[-1][1:])))] if S else [])
        )

    def _answer_what_i_want(self, ws):
        return (
            [self.of_goal(w) for w in sorted(self.goals, key=lambda w: -w["strength"])[:2]]
            or self._answer_what_i_expect(ws)[-1:]
        )

    def _answer_who_i_am(self, ws):
        k = self.main_manner(self.self_levels[1])
        out = [("is_now", ME, k)] if k else []
        for t, k in (("likes_when", "likes_when"), ("dislikes_when", "dislikes")):
            out += [(t, ME, ("event",) + n) for n, v in self.self_model.get(k, [])[:1]]
        return out + self._answer_what_i_think_of_you(ws)

    def _answer_whether_i_changed(self, ws):
        """Report a change in the agent's manner of speaking: the episode behind it, the old and the new.

        If the manner has not changed, only the current one is reported.
        """
        z = self.main_manner(self.self_levels[1])
        fs = [self._how_it_was(f) for f in reversed(self.told_life())]
        a = next((j for j in (self.main_manner(f["self_model"]) for f in fs) if j and j != z), None)
        if not z or a is None:
            return [("is_now", ME, z)] if z else []
        i = next(
            (f["changed"] for f in fs if f["changed"] is not None and self.main_manner(f["self_model"]) == z),
            None,
        )
        return (
            (
                [
                    (
                        "when",
                        self._date_pieces([("when", self.episodes[i].t, None)])[0][0][1],
                        self.thing(self.episodes[i])[-1],
                    )
                ]
                if i is not None and self.strength(self.episodes[i]) > 0.05
                else []
            )
            + [("turned_into", ("used_to_be", ME, a), ("is_now", ME, z))]
        )

    def _answer_what_i_want_to_be(self, ws):
        w = next((w for w in reversed(self.projects)), None)
        z = self.main_manner(self.self_levels[1])
        if w is None:
            return [("is_now", ME, z)] if z else [("not_sure", ME)]
        return [self.of_goal(w)] if w["end"] is None else [self.what_i_wanted_and_got(w)]

    def _answer_what_i_regret(self, ws):
        """Report the episode with the strongest counterfactual, and what the agent could have done.

        The strength of the counterfactual in memory is multiplied by its valence.
        """
        r = max(
            (x for x in self.episodes if "instead" in x.extra and x.extra.get("from") is not None),
            key=lambda x: self.strength(x) * x.valence,
            default=None,
        )
        return (
            [self.thing(self.episodes[r.extra["from"]])[-1], ("could_have", ME, r.extra["instead"])]
            if r is not None and self.strength(r) > 0.05
            else [("not_sure", ME)]
        )

    def _answer_whether_you_come(self, ws):
        p = self.partner_comes()
        return [
            ("will_come" if p > 0.5 else "will_not_come", PARTNER) if abs(p - 0.5) > 0.2 else ("not_sure", ME)
        ]

    def _answer_what_i_like(self, ws):
        return [("likes_when", ME, ("event",) + n) for n, _ in self.self_model.get("likes_when", [])[:2]]

    def _answer_what_i_dislike(self, ws):
        return [("dislikes_when", ME, ("event",) + n) for n, _ in self.self_model.get("dislikes", [])[:2]]

    def _answer_what_i_think_of_you(self, ws):
        z = self.self_model.get("about_partner", {})
        c = (
            [(z[k][1], k) for k in ARTICLE if k in z]
            + [
                (z[k][1], n)
                for k, n in (("is fiction", "a_story"), ("says what it felt", "partner"))
                if k in z
            ]
        )
        return (
            ([("likes_hearing_of", PARTNER, ME, max(c)[1])] if c and max(c)[0] > 0.2 else [])
            + ([("dislikes_hearing_of", PARTNER, ME, min(c)[1])] if c and min(c)[0] < -0.2 else [])
            or [("not_sure", ME)]
        )

    def _answer_what_i_expect(self, ws):
        """Report what the agent fears and hopes for, in at most two propositions.

        They come from its open threads and, after those, from what it imagined in the last two days.
        """
        out = []
        for f in sorted(self.threads, key=lambda f: -f.value_of)[:3]:
            vs = sorted(((self.value_of(v), v) for v, p, _, _ in f.children if p > 0.1), key=lambda z: z[0])
            if vs and vs[0][0] < -0.2:
                out.append(("feared_it_would", ME, ("event",) + self.unit_name(vs[0][1])))
            if vs and vs[-1][0] > 0.1:
                out.append(("hoped_it_would", ME, ("event",) + self.unit_name(vs[-1][1])))
        for kind, t in (("fear", "feared_it_would"), ("hope", "hoped_it_would")):
            m = max(
                (m for m in self.episodes[-300:] if m.kind == kind and self.t - m.t < 2 * DAY),
                key=self.weight,
                default=None,
            )
            if m:
                out.append((t, ME, ("event",) + tuple(m.facts[-1][1:])))
        return list(dict.fromkeys(out))[:2]

    def _answer_whether_it_happened(self, ws):
        m = (
            self.current_topic
            or next((self.episodes[a["episode"]] for a in reversed(self.acts) if a["kind"] == "told"), None)
        )
        if m is None or m.kind == "long story":
            return [("made up a story", ME) if m else ("not_sure", ME)]
        n, f = self.remaining_traces(m)
        d = n - f - self.source_criterion * math.exp(-(self.t - m.t) / DAY / 25)
        return [
            ("not_sure", ME)
            if abs(d) < 0.06 and not m.corrected
            else ("really_happened",)
            if self.judge_source(m) == "lived"
            else ("made up a story", ME)
        ]

    def _answer_what_i_learned(self, ws):
        ls = sorted(
            (
                (l["p"], a, b)
                for (a, b), l in self.graph.links.items()
                if l["direct"] and self.unit_name(a)[0] not in ("clock", ME) and self.unit_name(b)[0] != ME
            ),
            reverse=True,
        )[:12]
        m = next((m for m in reversed(self.episodes) if m.kind == "found out"), None)
        of_partner = [("learned", ME, (m.extra["could_say"], PARTNER, ME, m.extra["topic"]))] if m else []
        of_partner = [("learned", ME, p) for p in self.lessons()[:1]] + of_partner
        if not ls:
            return of_partner
        _, a, b = ls[int(self.z_speech.integers(len(ls)))]
        return (
            of_partner
            + [("learned", ME, ("usually", ("event",) + self.unit_name(a), ("event",) + self.unit_name(b)))]
        )

    def _answer_what_happened(self, ws):
        q = next((self.owner[w][1] for w in ws if self.owner.get(w, ("",))[0] == "who"), None)
        ks = [
            k
            for k in range(max(0, len(self.graph.occurrences) - 600), len(self.graph.occurrences))
            if (
                self.unit_name(self.graph.occurrences[k][1])[0] == q
                if q
                else self.unit_name(self.graph.occurrences[k][1])[0] in ARTICLE
            )
        ][-3:]
        if not ks:
            return [("not_sure", ME)]
        e = self.unit_name(self.graph.occurrences[ks[-1]][1])
        c, nothing = self.graph.cause_of(ks[-1])
        a = self.unit_name(c[0][1]) if c and c[0][0] > nothing else None
        # The cause, if it was another actor; otherwise the most recent events.
        return [
            ("cause", ("event",) + e, ("event",) + a)
            if a and a[0] not in ("clock", ME, e[0])
            else self.chain(
                [
                    self.event_at(k)
                    for k in ks
                    if self.t - self.graph.occurrences[k][0] < DAY / 2 or k == ks[-1]
                ]
            )
        ]
