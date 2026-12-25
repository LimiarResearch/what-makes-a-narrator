"""Original names of the symbols, needed to reproduce the recorded lives.

The recorded results come from a version of this program with Portuguese symbols. What the agent does should
not depend on the name of a symbol, but two operations did, only by changing the sequence of random draws:
sampling from a list of names in alphabetical order, and trying the longer clause first. Both follow the
original spelling here, so that this code reproduces the recorded runs draw by draw.

The reproduction is not complete. Of 24 whole lives run again with this code, 22 were identical word for word,
one differed in a single sentence, whose order was inverted, and one diverged from day 12. The most likely
cause is the order of some sums while the agent learns words.

The table is also a glossary. It gives the symbol used in this code and the Portuguese one, which is nearly
always the word that the agent hears for it.
"""

ORIGINAL = {
    # agents
    "me": "eu", "partner": "você", "teacher": "professora", "clock": "relógio", "code": "código",
    "review": "revisão", "tests": "teste", "release": "publicação", "research": "pesquisa",
    "mail": "correio", "database": "banco", "backup": "cópia", "mirror": "espelho",
    # actions and events
    "started": "começou", "finished": "terminou", "broke": "quebrou", "asked for help": "precisou",
    "found something": "achou", "came back": "voltou", "arrived": "chegou", "left": "saiu",
    "accepted": "aceitou", "declined": "recusou", "thanked": "agradeceu", "liked it": "gostou",
    "laughed": "riu", "already knew": "sabia", "doubted": "duvidou", "complained": "reclamou",
    "found out": "descobriu", "asked": "perguntou", "warned": "avisei", "told": "contei", "lied": "menti",
    "made up a story": "inventei", "talked too much": "falei demais", "repeated": "repeti",
    "insisted": "insisti", "went silent": "calou", "got angry": "se zangou", "smiled": "sorriu",
    "sighed": "suspirou", "frowned": "fechou a cara", "looked down": "baixou a cabeça",
    "opened its eyes wide": "arregalou os olhos", "yawned": "bocejou",
    "went to the mirror": "foi ao espelho", "woke up": "acordou", "moved out": "foi embora",
    "moved in": "veio morar",
    # emotions and internal states
    "joy": "alegria", "sadness": "tristeza", "fear": "medo", "hope": "esperança", "relief": "alívio",
    "disappointment": "decepção", "startle": "susto", "surprise": "espanto", "irritation": "irritação",
    "pride": "orgulho", "guilt": "culpa", "shame": "vergonha", "hurt": "mágoa", "longing": "saudade",
    "regret": "arrependimento", "delight": "encanto", "puzzlement": "estranheza", "tiredness": "cansaço",
    "boredom": "tédio", "sleepiness": "sono", "distress": "aflição", "agitation": "agitação",
    "distraction": "distração", "urge to speak": "vontade de falar",
    # kinds of statement and their parts
    "event": "ev", "not": "não", "became": "sinto", "is_feeling": "estou", "was_feeling": "estava",
    "once_upon_a_time": "era uma vez", "cause": "porque", "because": "pois", "upon": "na hora",
    "then": "aí", "but": "mas", "expected_it_would": "achei", "hoped_it_would": "torci",
    "feared_it_would": "temi", "imagined": "imaginei", "dreamed": "sonhei", "remembered": "lembrei",
    "learned": "aprendi", "a_story": "história", "known_since": "conheço",
    "keeps_thinking_of": "penso em", "last_time": "da outra vez", "again": "de novo", "what_if": "e se",
    "hopes_it_will": "torço", "fears_it_will": "receio", "bets_it_will": "aposto",
    "will_tell": "vou contar", "first_time": "primeira vez", "first_memory": "primeira", "how": "como",
    "lives_here": "mora", "lived_here": "morava", "my_story_about": "minha história", "used_to_be": "era",
    "could_have": "podia", "be": "ser", "to_do": "fazer", "to_have_done": "ter",
    "wants_to_be": "quero ser", "wanted_to_be": "quis ser", "wanted": "quis", "turned_into": "virei",
    "in_the_end": "no fim", "wants": "quero", "will_come": "vem", "will_not_come": "não vem",
    "usually": "costuma", "likes_when": "gosto", "dislikes_when": "não gosto",
    "wants_to_find_out": "quero descobrir", "likes_hearing_of": "gosta de",
    "dislikes_hearing_of": "não gosta de", "lasted": "durou", "is_now": "sou", "day": "dia",
    "when": "quando", "could_not_wait": "não aguentava", "needed_to_tell": "precisava",
    "wanted_to_see": "queria ver", "decided": "decidi", "is_like_that": "sou assim",
    "wanted_to_experiment": "quis experimentar", "spoke a lot": "falei muito",
    "spoke recently": "falei há pouco", "had_told_this": "falei disso",
    "would_be_a_lie": "ia ser mentira", "would_be_made_up": "ia ser invenção", "held_back": "segurei",
    "nothing": "nada", "stopped_answering": "sumiu", "answered_again": "voltou a falar",
    "told_own_story": "contei a minha", "really_happened": "aconteceu", "not_sure": "não sei",
    "saw_itself": "me vi", "found_itself": "me achei", "won_the_bet": "ganhei", "lost_the_bet": "perdi",
    "finished_own_story": "acabei a história", "changed_manner": "mudei", "managed": "consegui",
    "did_not_manage": "não consegui", "will_pass": "vai passar",
    # manners of speaking
    "fiction": "ficção", "warning": "aviso", "as lived": "vivido", "lie": "mentira",
    # traits that a goal may aim to avoid
    "told this today": "falei disso hoje", "is lie": "minto", "is fiction": "invenção",
    # alternatives in imagined scenes
    "true": "verdade", "silence": "silêncio",
    # times
    "small hours": "madrugada", "morning": "manhã", "afternoon": "tarde", "night": "noite",
    "yesterday": "ontem", "today": "hoje", "the other day": "outro dia", "at first": "no começo",
    "one day": "um dia", "same day": "mesmo dia", "days later": "dias depois",
    "long after": "muito depois", "not long ago": "faz pouco", "back then": "naquele tempo",
    "since that day": "desde aquele dia", "now": "agora",
    # since when
    "from the start": "desde o começo", "long ago": "faz tempo",
    # types of day
    "good": "bom", "bad": "ruim", "busy": "cheio", "quiet": "parado",
}


def as_recorded(x):
    """Return the value in the original spelling, also inside tuples and lists."""
    if isinstance(x, str):
        return ORIGINAL.get(x, x)
    return type(x)(map(as_recorded, x)) if isinstance(x, (tuple, list)) else x


def in_order(names, reverse=False):
    """Return the names sorted by their original spelling, as in the recorded lives."""
    return sorted(names, key=as_recorded, reverse=reverse)


def length(clause):
    """Return the number of characters of a proposition written in the original spelling."""
    return len(str(as_recorded(clause)))
