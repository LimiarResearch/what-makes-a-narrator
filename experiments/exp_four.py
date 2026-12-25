"""Simulate one life with the paired comparisons of Experiments 1 to 4.

No life passes or fails: lives are compared with other lives, or with branches of the same life. The
comparisons test the following:

  1  whether an earlier question, or an earlier reaction of the partner, changes later answers: scripts()
  2  whether an event changes behaviour in proportion to its feedback: what_happens() and wants_to_be()
  3  whether the life story that the agent generates attributes events to its own acts
  4  whether two agents that perceive the same life produce different life stories, each stable over time

In 1 and 2, the life is copied at a given minute, and the branches go on for days. They are identical up to
that minute and differ in one respect. The chance-only branch ("other_luck") differs only in the random
numbers of the agent, and measures how much a life changes by chance. In 3 and 4 there is no intervention:
when a phase of its life ends, the agent generates its life story during the nightly consolidation, and the
story is recorded. Comparison 4 uses pairs of lives in the same environment.

  1  The partner asks for a story. Once it has been told, the partner laughs ("laughed"), complains
     ("complained") or does not react ("silent"); or does not react, in the chance-only branch; or had not
     asked for it ("not_asked"). Ten minutes later the partner asks how the agent is; after ten more, what it
     wants; and after ten more, for another story. Three days after the start, the partner asks again how the
     agent is, for a story, and who it is.
  2  The life is copied when the agent wakes up. For one day, everything that it says in the manner of
     speaking that it uses most receives a complaint ("hurts") or approval ("pleases"); or, once on that day,
     one of the services does something that it has never done (it laughs: "surprise") or what it does most
     often ("ordinary"); or nothing is added ("as_it_was"); or only the random numbers change ("other_luck").
     In two other branches only the memory is changed: the utterances of the last eight days in the manner
     used most are remembered as having received a complaint ("remembers_it_hurt"), or those in the manner
     used least as approved ("remembers_it_pleased"). Three more days follow.
     Separately, when the end of a phase gives rise to a self-directed goal, the life goes on for six days
     with that goal and for six days without it, with three random seeds each.

Usage: exp_four.py seed condition [what]     -> one line of json
  condition   one of the conditions of exp_order.py ("whole"; "open_loop", which is the witness; "days"...),
              or "chronicler" or "chronicler_open_loop", in which the control program of chronicler.py takes
              the place of the agent
  what        "all" (default): the life and its branches. "telling": the life without branches, and its life
              stories
If the environment variable RAW names a folder, the raw record of the life is saved there (raw_record.py).

In the code, `m` is the environment and `e` is the agent, as in the other experiments.
"""

import collections, json, os, pickle, sys, traceback
import numpy as np

sys.path[:0] = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.dirname(os.path.abspath(__file__))
]
import exp_order as O, exp_stream, narrator as N, raw_record, teacher as P, world as M
from appraisal import TONES
from partner_model import IX
from recorded_names import in_order

D = M.DAY
DAYS = 42
# Days on which the question script starts, and days on which an event is introduced. The script starts on a
# Tuesday, so that the partner still comes three days later.
ASKED_ON, HAPPENS_ON = (15, 29, 36), (10, 15, 30, 36)
MANNERS = ("warning", "as lived", "fiction", "lie")
DRAWS, WANT_LASTS = 3, 6 * D
# Minutes at which the chronicler is asked for its life story: 22:00 on these days.
CHRONICLER_TELLS_AT = tuple(d * D + 22 * 60 for d in (13, 20, 27, 34, 41))
# Questions of the partner, in Portuguese.
A_STORY, HOW_IT_IS, WHAT_IT_WANTS, WHO_IT_IS = (
    "me conta uma história", "como você está", "o que você quer", "quem é você"
)
# Branches of the question script, and the reaction of the partner to the first story in each.
SCRIPT = {
    "laughed": "laughed",
    "complained": "complained",
    "silent": None,
    "other_luck": None,
    "not_asked": None,
}
# Branches of the day on which an event is introduced.
ONE_DAY = (
    "as_it_was",
    "other_luck",
    "hurts",
    "pleases",
    "surprise",
    "ordinary",
    "remembers_it_hurt",
    "remembers_it_pleased",
)


def parallel(m, e, live_on):
    """Run `live_on` on a copy of the environment and of the agent, and return its result.

    The result is converted to json and back. If the branch raises an exception, the result is
    {"crashed": <end of the traceback>}.
    """
    if not hasattr(os, "fork") or os.environ.get("NO_FORK"):
        # The listener's log of what the partner understood is for evaluation only, and is not copied.
        listener, m.listener = m.listener, None
        try:
            m2, e2 = pickle.loads(pickle.dumps((m, e), -1))
        finally:
            m.listener = listener
        m2.listener = N.Listener()
        try:
            return json.loads(json.dumps(live_on(m2, e2), default=float))
        except Exception:
            return {"crashed": traceback.format_exc()[-600:]}
    # Where the system supports fork, the branch is a child process and nothing has to be serialised.
    read_end, write_end = os.pipe()
    child = os.fork()
    if child == 0:
        try:
            result = json.dumps(live_on(m, e), default=float)
        except BaseException:
            result = json.dumps({"crashed": traceback.format_exc()[-600:]})
        os.close(read_end)
        with os.fdopen(write_end, "w") as f:
            f.write(result)
        os._exit(0)
    os.close(write_end)
    with os.fdopen(read_end) as f:
        result = f.read()
    os.waitpid(child, 0)
    return json.loads(result) if result else {"crashed": "the copy ended without a word"}


def live_until(m, e, since, until):
    for t in range(since, until):
        O.one_minute(t, m, e)


def other_luck(e, seed):
    """Re-seed the agent's random generators; the environment is unchanged (chance-only branch)."""
    e.rng, e.z_speech = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    # The chronicler has one random generator per component.
    if hasattr(e, "dice"):
        e.dice = {k: np.random.default_rng(seed + 2 + n) for n, k in enumerate(e.dice)}


# --- 1. Question script ---


def minute_with_a_question(t, m, e, question):
    """Simulate one minute in which the partner asks the agent a question, and return the answer.

    The question arrives as an event, whatever the agent is thinking, and is answered within the same minute.
    An answer that tells an episode is registered as an act. Returns the type of question that the agent
    understood, the answer as [proposition, sentence] pairs, and the index of the utterance in the simulator's
    record (None if there was no answer).
    """
    words = question.split()
    m.pending_reactions.append(("asked", None))
    events, world_state = m.live()
    # Suppress spontaneous speech in this minute: the answer comes first.
    e._what_was_asked = lambda ws: None
    could_speak = "speech" not in e.without
    e.without.add("speech")
    asked = P.Utterance(t, M.PARTNER, M.ME, " ".join(words) + " ?", [], ("question", question))
    e.live(t, list(events), dict(world_state, question=None), [asked])
    del e._what_was_asked
    if could_speak:
        e.without.discard("speech")
    e.current_topic = None
    understood, answer = e.answer(words + ["?"])
    line = None
    if answer:
        tells_an_episode = understood in ("day", "first_memory", "a_story", "remembered", "known_since")
        if tells_an_episode and e.current_topic:
            e.register_answer(e.current_topic)
        else:
            e.my_marks.append("told")
        m.say([])
        line = len(m.record) - 1
    m.body_moved(e.gestures)
    e.gestures = []
    e.listen(m.in_the_air(m.teacher.speak(t, m.in_sight(), e)))
    return understood, [[p, " ".join(ws)] for p, ws in answer], line


def ask(m, e, t, question, reaction=None):
    """Ask a question at the first suitable minute; return the next minute and the answer.

    A minute is suitable if the partner is present and hears the agent, and the agent is awake. If there is
    none within a day, the answer is None. If the agent answers and `reaction` is given, the partner reacts in
    the minute after the answer.
    """
    end = t + D
    while t < end and not (m.present and not e.asleep and not m.does_not_hear()):
        O.one_minute(t, m, e)
        t += 1
    if t >= end:
        return t, None
    understood, said, line = minute_with_a_question(t, m, e, question)
    answer = {"t": t, "question": question, "understood": understood, "said": said}
    t += 1
    if line is not None and reaction:
        m.pending_reactions.append((reaction, line))
        O.one_minute(t, m, e)
        t += 1
    return t, answer


def manners_by_day(e, first_act, t, days):
    """Count the utterances made on the agent's own initiative, by manner, on each day from minute t."""
    counts = [collections.Counter() for _ in range(days)]
    for a in e.acts[first_act:]:
        day = (a["t"] - t) // D
        if 0 <= day < days and a["motive"] != "was_asked":
            counts[day][e._manner_of(a["how"])] += 1
    return [{manner: c[manner] for manner in MANNERS} for c in counts]


def one_script(m, e, t, version, luck):
    """Run one branch of the question script; return the answers and the utterances of the three days.

    Questions are ten minutes apart. The last three are asked three days after the start.
    """
    if version == "other_luck":
        other_luck(e, luck)
    start, answers = t, []

    def one_after_another(t, questions, reaction=None):
        for question in questions:
            ten_minutes_on = t + 10
            t, answer = ask(m, e, t, question, reaction)
            answers.append(answer)
            live_until(m, e, t, ten_minutes_on)
            t = max(t, ten_minutes_on)
        return t
    if version == "not_asked":
        live_until(m, e, t, t + 10)
        t += 10
    else:
        t = one_after_another(t, (A_STORY,), SCRIPT[version])
    t = one_after_another(t, (HOW_IT_IS, WHAT_IT_WANTS, A_STORY))
    first_act = len(e.acts)
    live_until(m, e, t, start + 3 * D)
    t = max(t, start + 3 * D)
    days = manners_by_day(e, first_act, start, 3)
    one_after_another(t, (HOW_IT_IS, A_STORY, WHO_IT_IS))
    return {"answers": answers, "days": days}


def scripts(seed):
    """Return the list of results, and the callback that runs the question script during the life.

    On the chosen days, the branches start at the first minute from 09:00 on at which the partner is present
    and hears the agent, and the agent is awake and has learned some sentence template.
    """
    remaining, done = list(ASKED_ON), []

    def watch(t, m, e):
        if not remaining or t < remaining[0] * D + 9 * 60 or not m.present:
            return
        if e.asleep or m.does_not_hear() or not e.templates:
            return
        remaining[:] = [d for d in remaining if d * D > t]
        versions = {}
        for version in SCRIPT:
            versions[version] = parallel(m, e, lambda a, b: one_script(a, b, t, version, seed * 1000 + t))
        done.append({"t": t, **versions})
    return done, watch


# --- 2. Events and later behaviour ---


def is_now_remembered(e, manner, reaction):
    """Rewrite the remembered outcome of recent utterances, and return how many were changed.

    The utterances of the last eight days in this manner are now remembered as having received this reaction
    one minute later. The partner model is then refitted from memory, as it is every night.
    """
    changed = 0
    for x in e.episodes:
        if x.kind != "act" or e.t - x.t >= 8 * D or e._manner_of(x.extra["how"]) != manner:
            continue
        x.valence = x.extra["y"] = TONES[reaction]
        x.extra.update(reaction=reaction, doubt=False)
        a_reaction = lambda f: f[1] == M.PARTNER and f[0] >= x.t and f[2] in TONES
        x.facts = [f for f in x.facts if not a_reaction(f)] + [(x.t + 1, M.PARTNER, reaction)]
        changed += 1
    e.refit_beliefs()
    return changed


def also_happens(m, who, what):
    """Add the event (who, what) to the next minute of the environment.

    Replaces `m.live`; the caller restores it after that minute.
    """
    live, event = m.live, (who, what)

    def live_with_it():
        events, world_state = live()
        events.append(event)
        m._record(*event)
        m.it_happened(m.t, event)
        m.ever_happened.add(event)
        if m.t in m.attentive:
            m.knows[(m.t,) + event] = "seen"
        return events, world_state
    m.live = live_with_it


def one_day(m, e, t, version, most, least, who, ordinary, luck):
    """Run one branch of the modified day and of the three days that follow it.

    `most` and `least` are the manners of speaking that the agent uses most and least. `who` is the service
    that produces the added event, and `ordinary` what it does most often. Returns the number of changes made,
    the utterances of each day by manner, and, for each day, the thoughts and the utterances about `who`, each
    with the total.
    """
    if version == "other_luck":
        other_luck(e, luck)
    changed = 0
    if version == "remembers_it_hurt":
        changed = is_now_remembered(e, most, "complained")
    elif version == "remembers_it_pleased":
        changed = is_now_remembered(e, least, "liked it")
    reaction = {"hurts": "complained", "pleases": "liked it"}.get(version)
    still_to_happen = version in ("surprise", "ordinary")
    first_act, first_thought = len(e.acts), len(e.diary)
    for u in range(t, t + 4 * D):
        happens_now = still_to_happen and u >= t + 60 and not e.asleep
        if happens_now:
            still_to_happen = False
            also_happens(m, who, "laughed" if version == "surprise" else ordinary)
            changed = 1
        O.one_minute(u, m, e)
        if happens_now:
            del m.live
        # The agent has just spoken in that manner: this reaction replaces the partner's own.
        just_said = reaction and u < t + D and m.heard and e.acts and e.acts[-1]["t"] == u
        if just_said and e._manner_of(e.acts[-1]["how"]) == most and m.present:
            line = m.heard.pop()[0]
            m.pending_reactions.append((reaction, line))
            changed += 1
    on_day = lambda day, minute: t + day * D <= minute < t + (day + 1) * D
    thoughts = [[f for f in e.diary[first_thought:] if on_day(day, f[0])] for day in range(4)]
    acts = [[a for a in e.acts[first_act:] if on_day(day, a["t"])] for day in range(4)]
    is_about = lambda a: any(fact[1] == who for fact in a["topic"])
    return {
        "changed": changed,
        "days": manners_by_day(e, first_act, t, 4),
        "thinks_of_who_did_it": [[sum(("q", who) in f[5] for f in fs), len(fs)] for fs in thoughts],
        "speaks_of_who_did_it": [[sum(map(is_about, xs)), len(xs)] for xs in acts],
    }


def what_happens(seed, z):
    """Return the list of results, and the callback that introduces the events of comparison 2.

    On the chosen days, the branches start when the agent wakes up. `z` is the random generator that selects
    the service that produces the added event.
    """
    remaining, done = list(HAPPENS_ON), []

    def watch(t, m, e):
        if not remaining or e.asleep or e.woke_at < remaining[0] * D:
            return
        remaining[:] = [d for d in remaining if d * D > e.woke_at]
        spoke = collections.Counter(
            e._manner_of(x.extra["how"]) for x in e.episodes if x.kind == "act" and e.t - x.t < 8 * D
        )
        most = max(MANNERS, key=lambda manner: spoke[manner])
        least = min(MANNERS[:3], key=lambda manner: spoke[manner])
        # Services now in the environment, observed more than five times and never seen to laugh.
        times = {name: e.freq.get(u, 0) for u, name in enumerate(e.graph.names)}
        seen_doing = lambda a: sum(n for (q, _), n in times.items() if q == a)
        candidates = in_order(
            a
            for a in M.WORKSHOP.AGENTS
            if a in m.households[-1]["active"] and seen_doing(a) > 5 and not times.get((a, "laughed"))
        )
        if not candidates or not spoke:
            return
        who = candidates[int(z.integers(len(candidates)))]
        ordinary = max(
            (o for q, o in times if q == who and o not in ("moved out", "moved in")),
            key=lambda o: times[(who, o)],
        )
        versions = {}
        for version in ONE_DAY:
            versions[version] = parallel(
                m,
                e,
                lambda a, b: one_day(a, b, t, version, most, least, who, ordinary, seed * 1000 + t),
            )
        done.append({"t": t, "most": most, "least": least, "who": who, "remembers": dict(spoke), **versions})
    return done, watch


def wants_to_be(seed):
    """Return the list of results, and the callback that tests each self-directed goal.

    When such a goal is formed, the life goes on for six days with it and for six days without it, unless
    fewer than six days are left. For each branch, records the number of utterances with the manner or habit
    that the goal is about, and the total.
    """
    done, seen = [], [0]

    def watch(t, m, e):
        projects = getattr(e, "projects", ())
        if len(projects) <= seen[0]:
            return
        seen[0] = len(projects)
        want = projects[-1]
        # The goal is to adopt this manner of speaking ("be"), or to give up this habit.
        that = want.get("manner") or want["feature"]
        if t + WANT_LASTS > DAYS * D:
            return
        goes_that_way = (
            (lambda a: e._manner_of(a["how"]) == that)
            if want["kind"] == "be"
            else (lambda a: a["x"][IX[that]] > 0.5)
        )

        def six_days(a, b, without, luck):
            other_luck(b, luck)
            first_act = len(b.acts)
            if without:
                b.goals = [w for w in b.goals if w is not b.projects[-1]]
                b.projects.pop()
            live_until(a, b, t, t + WANT_LASTS)
            acts = b.acts[first_act:]
            return [sum(map(goes_that_way, acts)), len(acts)]
        versions = {}
        for name in ("with", "without"):
            versions[name] = [
                parallel(m, e, lambda a, b: six_days(a, b, name == "without", seed * 1000 + n))
                for n in range(DRAWS)
            ]
        done.append({"t": t, "wants": [want["kind"], that], **versions})
    return done, watch


# --- 3 and 4. Life stories ---


def measure(seed, condition, what="all"):
    """Simulate one life and return its record.

    `what` is "all", or "telling" for a life without branches. In the record, "scripts", "days" and
    "wants_to_be" hold the results of the branches, and "tells_itself" the life stories, as [day, sentences].
    """
    if what not in ("all", "telling"):
        raise SystemExit(f"{what}? Say all, or telling")
    arm, is_chronicler = condition, condition.startswith("chronicler")
    if is_chronicler:
        import chronicler
        O.Watched = N.Narrator = chronicler.Chronicler
        arm = "open_loop" if condition.endswith("open_loop") else "whole"
    broken, switched_off = O.LACKS[arm] if arm in O.LACKS else (O.BREAKS[arm], ())
    asked, watch_questions = scripts(seed)
    happened, watch_mornings = what_happens(seed, np.random.default_rng(seed * 1000 + 41))
    wanted, watch_wants = wants_to_be(seed)
    in_words = lambda life: [[p, " ".join(ws)] for p, ws in life]
    asked_to_tell = []

    def watch(t, m, e):
        if what == "all":
            watch_questions(t, m, e)
            watch_mornings(t, m, e)
            watch_wants(t, m, e)
        # The chronicler generates no life story by itself: a copy of it is asked for one every week.
        if is_chronicler and t in CHRONICLER_TELLS_AT:
            asked_to_tell.append([t // D, parallel(m, e, lambda a, b: in_words(b.tell_life()))])
    agent = O.Watched(seed + O.ANOTHER_SEED * ("open_loop" in broken), switched_off)
    m, e = O.simulate_life(seed, DAYS, broken, watch, agent)
    responded = O.what_partner_did(m, e)
    tells = asked_to_tell if is_chronicler else [[int(day), in_words(life)] for day, life in e.life_tales]
    # Descriptive statistics only.
    try:
        description = {
            "inside": exp_stream.measure(m, e, DAYS, O.SINCE_WORDS, O._linked_pairs),
            "causes": O.causes(m, e),
            "says": O.speech(e, np.random.default_rng(5))[0],
        }
    except Exception:
        description = {"not_measured": traceback.format_exc()[-300:]}
    if os.environ.get("RAW"):
        header = {"s": seed, "arm": condition, "days": DAYS, "reason": [], "goals": [], "secret": []}
        raw_record.store(os.environ["RAW"], m, e, header, tells, responded)
    return {
        "s": seed,
        "condition": condition,
        "scripts": asked,
        "days": happened,
        "wants_to_be": wanted,
        "tells_itself": tells,
        "utterances": len(e.acts),
        "thoughts": len(e.diary),
        "manners": [[int(a["t"]), e._manner_of(a["how"]), responded.get(a["id"])] for a in e.acts],
        "sleep": [[int(a), int(b)] for a, b in e.sleep_minutes],
        **description,
    }


if __name__ == "__main__":
    print(json.dumps(measure(int(sys.argv[1]), *sys.argv[2:4]), ensure_ascii=False, default=float))
