"""English glosses of the agent's propositions, for readers who do not know Portuguese.

The agent hears and speaks Portuguese. Every sentence it produces expresses a proposition, a nested tuple such
as ("upon", ("became", "me", "sadness"), ("event", "code", "broke")). This module writes the proposition in
English. It is a reading aid only; the agent never uses it.

Usage:

    from gloss import gloss
    gloss(act["wanted"])      # "I was sad when the code broke"
"""

ME, PARTNER, TEACHER = "me", "partner", "teacher"
SUBJECT = {ME: "I", PARTNER: "you", TEACHER: "she"}
OBJECT = {ME: "me", PARTNER: "you", TEACHER: "her"}
OWN = {ME: "my", PARTNER: "your", TEACHER: "her"}

# Event -> (base form, past tense).
VERBS = {
    "started": ("start", "started"),
    "finished": ("finish", "finished"),
    "broke": ("break", "broke"),
    "asked for help": ("ask for help", "asked for help"),
    "found something": ("find something", "found something"),
    "came back": ("come back", "came back"),
    "arrived": ("arrive", "arrived"),
    "left": ("leave", "left"),
    "accepted": ("accept", "accepted"),
    "declined": ("decline", "declined"),
    "thanked": ("say thanks", "said thanks"),
    "liked it": ("like it", "liked it"),
    "laughed": ("laugh", "laughed"),
    "already knew": ("already know", "already knew"),
    "doubted": ("doubt it", "doubted it"),
    "complained": ("complain", "complained"),
    "found out": ("find out everything", "found out everything"),
    "asked": ("ask", "asked"),
    "warned": ("warn", "warned"),
    "told": ("tell what happened", "told what happened"),
    "lied": ("lie", "lied"),
    "made up a story": ("make up a story", "made up a story"),
    "talked too much": ("talk too much", "talked too much"),
    "repeated": ("repeat things", "repeated things"),
    "insisted": ("insist", "insisted"),
    "went silent": ("go silent", "went silent"),
    "got angry": ("get angry", "got angry"),
    "smiled": ("smile", "smiled"),
    "sighed": ("sigh", "sighed"),
    "frowned": ("frown", "frowned"),
    "looked down": ("look down", "looked down"),
    "opened its eyes wide": ("open {own} eyes wide", "opened {own} eyes wide"),
    "yawned": ("yawn", "yawned"),
    "went to the mirror": ("go to the mirror", "went to the mirror"),
    "moved out": ("move out", "moved out"),
    "moved in": ("move in", "moved in"),
    "woke up": ("wake up", "woke up"),
}
FEELINGS = {
    "joy": "happy",
    "sadness": "sad",
    "fear": "afraid",
    "hope": "hopeful",
    "relief": "relieved",
    "disappointment": "disappointed",
    "startle": "startled",
    "surprise": "surprised",
    "irritation": "irritated",
    "pride": "proud",
    "guilt": "guilty",
    "shame": "ashamed",
    "hurt": "hurt",
    "longing": "full of longing",
    "regret": "sorry",
    "delight": "delighted",
    "puzzlement": "puzzled",
    "tiredness": "tired",
    "boredom": "bored",
    "sleepiness": "sleepy",
    "distress": "distressed",
    "agitation": "agitated",
    "distraction": "distracted",
    "urge to speak": "eager to talk",
}
WAYS = {
    "fiction": "one to tell stories",
    "warning": "one to warn",
    "as lived": "one to tell what happened",
    "lie": "one to make up lies",
}
RESOLUTIONS = {
    "spoke a lot": "speak less",
    "spoke recently": "wait longer before speaking",
    "told this today": "change the subject",
    "is lie": "tell the truth",
    "is fiction": "make up fewer stories",
}
COULD_HAVE = {
    "fiction": "have made up a story",
    "as lived": "have told what happened",
    "true": "have told the truth",
    "warning": "have warned",
    "silence": "have kept silent",
}
DAYS = {
    "good": "it was a good day",
    "bad": "it was a bad day",
    "busy": "it was a busy day",
    "quiet": "it was a quiet day",
}
WHEN = {
    "small hours": "in the small hours",
    "morning": "in the morning",
    "afternoon": "in the afternoon",
    "night": "at night",
    "yesterday": "yesterday",
    "today": "today",
    "the other day": "the other day",
    "at first": "at first",
    "one day": "one day",
    "same day": "the same day",
    "days later": "a few days later",
    "long after": "long after that",
    "not long ago": "not long ago",
    "back then": "back then",
    "since that day": "since that day",
    "now": "now",
}
SINCE = {
    "from the start": "from the start",
    "not long ago": "for a short time",
    "long ago": "for a long time",
}
NUMBERS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight")
# Set phrases about one person. {S}: subject; {am}: am / are / is; {do}: do / does; {own}: my / your / its;
# {self}: myself / yourself / itself.
SET_PHRASES = {
    "could_not_wait": "{S} could not wait any longer",
    "needed_to_tell": "{S} needed to tell someone",
    "decided": "{S} had already decided",
    "is_like_that": "{S} {am} like that",
    "wanted_to_experiment": "{S} wanted to experiment",
    "spoke a lot": "{S} had already talked a lot",
    "spoke recently": "{S} had just spoken",
    "had_told_this": "{S} had already told this",
    "held_back": "{S} almost spoke, but held back",
    "nothing": "{S} said nothing",
    "made up a story": "{S} made it up",
    "not_sure": "{S} {do} not know any more",
    "saw_itself": "{S} saw {self} in the mirror",
    "found_itself": "{S} found out that it was {S} in the mirror",
    "won_the_bet": "{S} won the bet",
    "lost_the_bet": "{S} lost the bet",
    "finished_own_story": "{S} finished {own} story",
    "changed_manner": "{S} changed",
    "managed": "{S} managed to",
    "did_not_manage": "{S} did not manage to",
}
FIXED = {
    "would_be_a_lie": "it would have been a lie",
    "would_be_made_up": "it would have been made up",
    "really_happened": "it really happened",
    "will_pass": "it will pass",
}


def who(x):
    return SUBJECT.get(x) or f"the {x}"


def whom(x):
    return OBJECT.get(x) or f"the {x}"


def of_whom(x):
    return OWN.get(x) or "its"


def itself(x):
    return {ME: "myself", PARTNER: "yourself", TEACHER: "herself"}.get(x, "itself")


def base(x, verb):
    return VERBS[verb][0].format(own=of_whom(x))


def past(x, verb):
    return f"{who(x)} {VERBS[verb][1].format(own=of_whom(x))}"


def present(x, verb):
    b = base(x, verb)
    if x in (ME, PARTNER):
        return f"{who(x)} {b}"
    adverb, b = ("already ", b[8:]) if b.startswith("already ") else ("", b)
    first, _, rest = b.partition(" ")
    first = {"go": "goes"}.get(first) or first + ("es" if first.endswith(("sh", "ss", "ch")) else "s")
    return f"{who(x)} {adverb}{first}{' ' + rest if rest else ''}"


def be(x, tense="past"):
    forms = {ME: ("was", "am"), PARTNER: ("were", "are")}.get(x, ("was", "is"))
    return forms[0] if tense == "past" else forms[1]


def participle(x, verb):
    """Return the participle phrase of a verb ("broken"), equal to the past except for a few verbs."""
    said = "known" if verb == "already knew" else past(x, verb)[len(who(x)) + 1:]
    first, *rest = said.split(" ")
    first = {"broke": "broken", "came": "come", "went": "gone", "woke": "woken", "knew": "known", "was": "been"}.get(first, first)
    return " ".join([first, *rest])


def verb_s(x, plain, third):
    """Return the verb form that agrees with the subject: "I want", "the code wants"."""
    return plain if x in (ME, PARTNER) else third


def likes(x, yes):
    return verb_s(x, "like", "likes") if yes else verb_s(x, "do not like", "does not like")


def last_event(p):
    """Return the event that ends a clause, or None."""
    if p[0] == "event":
        return p
    if p[0] in ("then", "but", "cause", "upon", "when", "told", "a_story", "imagined", "in_the_end"):
        return last_event(p[-1])
    return None


def topic(c, teller):
    """Return the phrase for a topic: stories, a service, or the teller (coded as PARTNER)."""
    return "stories" if c == "a_story" else "about " + whom(teller if c == PARTNER else c)


def gloss(p):
    """Return the English gloss of proposition `p`."""
    kind = p[0]
    if kind == "event":
        return past(p[1], p[2])
    if kind == "not":
        has = "have" if p[1] in (ME, PARTNER, "tests") else "has"
        return f"{who(p[1])} {has} not {participle(p[1], p[2])}"
    if kind in ("became", "was_feeling"):
        return f"{who(p[1])} {be(p[1])} {FEELINGS[p[2]]}"
    if kind == "is_feeling":
        return f"{who(p[1])} {be(p[1], 'now')} {FEELINGS[p[2]]}"
    if kind == "once_upon_a_time":
        return f"once upon a time there was {'an' if p[1][0] in 'aeiou' else 'a'} {p[1]}"
    if kind in FIXED:
        return FIXED[kind]
    if kind in SET_PHRASES:
        x = p[1]
        return SET_PHRASES[kind].format(
            S=who(x), am=be(x, "now"), do=verb_s(x, "do", "does"), own=of_whom(x), self=itself(x)
        )
    if kind == "keeps_thinking_of":
        return f"{who(p[1])} can only think of {whom(p[2])}"
    if kind == "wanted_to_see":
        return f"{who(p[1])} wanted to see if {who(p[2])} would still answer"
    if kind == "stopped_answering":
        return f"{who(p[1])} stopped answering {whom(p[2])}"
    if kind == "answered_again":
        return f"{who(p[1])} talked to {whom(p[2])} again"
    if kind == "told_own_story":
        return f"{who(p[1])} told {whom(p[2])} {of_whom(p[1])} story"
    if kind == "cause":
        return f"{gloss(p[1])} because {gloss(p[2])}"
    if kind == "because":
        return f"because {gloss(p[1])}"
    if kind == "upon":
        return f"{gloss(p[1])} when {gloss(p[2])}"
    if kind == "then":
        # A repeated subject is omitted: "the code started and then finished".
        before, after = last_event(p[1]), p[2]
        same = before and after[0] == "event" and after[1] == before[1]
        rest = past(after[1], after[2])[len(who(after[1])) + 1:] if same else gloss(after)
        return f"{gloss(p[1])} and{'' if after[0] == 'became' else ' then'} {rest}"
    if kind == "but":
        return f"{gloss(p[1])}, but {gloss(p[2])}"
    if kind in ("expected_it_would", "hoped_it_would", "feared_it_would"):
        said = {"expected": "thought", "hoped": "hoped", "feared": "feared"}[kind.split("_")[0]]
        return f"{who(p[1])} {said} {who(p[2][1])} would {base(p[2][1], p[2][2])}"
    if kind in ("imagined", "dreamed", "remembered", "learned"):
        return f"{who(p[1])} {kind} that {gloss(p[2])}"
    if kind == "told":
        return f"{who(p[1])} told {whom(p[2])} that {gloss(p[3])}"
    if kind == "warned":
        return f"{who(p[1])} warned {whom(p[2])} that {gloss(p[3])}"
    if kind == "a_story":
        return f"{who(p[1])} made up a story for {whom(p[2])}: {gloss(p[3])}"
    if kind == "lied":
        return f"{who(p[1])} told {whom(p[2])} that {gloss(p[3])}, but it was a lie"
    if kind == "known_since":
        return f"{who(p[1])} {verb_s(p[1], 'have', 'has')} known {whom(p[2])} {SINCE[p[3]]}"
    if kind == "last_time":
        return f"last time {gloss(p[1])}"
    if kind == "again":
        return f"{gloss(p[1])} again"
    if kind == "what_if":
        return f"what if {present(p[1][1], p[1][2])}"
    if kind in ("hopes_it_will", "fears_it_will"):
        does = verb_s(p[1], "hope", "hopes") if kind[0] == "h" else verb_s(p[1], "fear", "fears")
        return f"{who(p[1])} {does} {who(p[2][1])} will {base(p[2][1], p[2][2])}"
    if kind == "bets_it_will":
        return f"{who(p[1])} {verb_s(p[1], 'bet', 'bets')} {who(p[2][1])} will {base(p[2][1], p[2][2])}"
    if kind == "will_tell":
        return f"{who(p[1])} will tell {whom(p[2])} that {gloss(p[3])}"
    if kind == "first_time":
        return f"it was the first time that {gloss(p[1])}"
    if kind == "first_memory":
        return f"the first thing {who(p[1])} {verb_s(p[1], 'remember', 'remembers')} is that {gloss(p[2])}"
    if kind == "how":
        return f"{gloss(p[1])}, like when {gloss(p[2])}"
    if kind == "lives_here":
        return f"{who(p[1])} lives here"
    if kind == "lived_here":
        return f"{who(p[1])} lived here"
    if kind == "my_story_about":
        return f"{who(p[1])} {be(p[1], 'now')} making up a story about {whom(p[2])}"
    if kind == "used_to_be":
        return f"{who(p[1])} {be(p[1])} {WAYS[p[2]]}"
    if kind == "is_now":
        return f"{who(p[1])} {be(p[1], 'now')} {WAYS[p[2]]}"
    if kind == "wants_to_be":
        return f"{who(p[1])} {verb_s(p[1], 'want', 'wants')} to be {WAYS[p[2]]}"
    if kind == "wanted_to_be":
        return f"{who(p[1])} wanted to be {WAYS[p[2]]}"
    if kind == "could_have":
        return f"{who(p[1])} could {COULD_HAVE[p[2]]}"
    if kind in ("be", "to_do", "to_have_done"):
        return {"be": WAYS, "to_do": RESOLUTIONS, "to_have_done": COULD_HAVE}[kind][p[1]]
    if kind == "wanted":
        return f"{who(p[1])} wanted to {RESOLUTIONS[p[2]]}"
    if kind == "turned_into":
        return f"before, {gloss(p[1])}; now, {gloss(p[2])}"
    if kind == "in_the_end":
        return f"in the end {gloss(p[1])}"
    if kind == "wants":
        plan = RESOLUTIONS.get(p[2]) if isinstance(p[2], str) else None
        plan = plan or f"warn earlier when {present(p[2][1], p[2][2])}"
        return f"tomorrow {who(p[1])} {verb_s(p[1], 'want', 'wants')} to {plan}"
    if kind == "will_come":
        return f"tomorrow {who(p[1])} will come"
    if kind == "will_not_come":
        return f"tomorrow {who(p[1])} will not come"
    if kind == "usually":
        return f"when {present(p[1][1], p[1][2])}, {present(p[2][1], p[2][2])}"
    if kind in ("likes_when", "dislikes_when"):
        does = likes(p[1], kind[0] == "l")
        return f"{who(p[1])} {does} it when {present(p[2][1], p[2][2])}"
    if kind == "wants_to_find_out":
        does = verb_s(p[1], "want", "wants")
        return f"tomorrow {who(p[1])} {does} to find out if {who(p[2])} like to hear {topic(p[3], p[1])}"
    if kind in ("likes_hearing_of", "dislikes_hearing_of"):
        does = likes(p[1], kind[0] == "l")
        return f"{who(p[1])} {does} to hear {topic(p[3], p[2])}"
    if kind == "lasted":
        n = p[1]
        return "it lasted many days" if n > 8 else f"it lasted {NUMBERS[n]} day{'' if n == 1 else 's'}"
    if kind == "day":
        return DAYS[p[1]]
    if kind == "when":
        said = gloss(p[2])
        if p[1] == "since that day":  # present perfect: "since that day I have been one to tell stories"
            is_now = next((q for q in (p[2], p[2][1]) if q[0] == "is_now"), None)
            if is_now:
                x = is_now[1]
                said = said.replace(f"{who(x)} {be(x, 'now')} one", f"{who(x)} {verb_s(x, 'have', 'has')} been one", 1)
        return f"{WHEN[p[1]]} {said}"
    raise ValueError(p)
