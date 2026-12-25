"""Teacher: the simulated speaker from whom the agent learns Portuguese, and the parser of its grammar.

The teacher belongs to the environment and not to the agent. All its sentences come from the hand-written
grammar in this file. The agent has no access to that grammar: its modules import only proposition labels and
helper functions. It hears the sentences one at a time while events occur, and has to infer what each one
refers to (language.py). The teacher talks about:

  events          what just happened, sometimes with its true cause, both read from the simulator's record
  emotions        the agent's emotion, as if read from its face ("você ficou com medo", you got scared):
                  it is taken from the agent's state and replaced by a random one with probability 0.2
  acts            what the agent just did and its motive, replaced by a random one with probability 0.2
  conversations   exchanges with the partner that the agent overhears, in which "eu" (I) is said by each
                  speaker and "você" (you) to someone other than the agent: remarks; questions and their
                  answers; a whole day, from "foi um dia ruim" (it was a bad day) to "amanhã eu quero"
                  (tomorrow I want); a whole life, from the first memory to the present; the portrait of a
                  service or a person; and tales, "era uma vez um código" (once upon a time there was a code)
  recapitulation  the agent's day retold in order, when the agent yawns at the end of it

A sentence expresses a proposition, and propositions can be nested: "de manhã o código quebrou e aí você ficou
triste" (in the morning the code broke, and then you got sad).
"""

import collections
import numpy as np
from world import REACTIONS, DAY, MANNER_EVENTS, ME, PARTNER

TEACHER = "teacher"
PEOPLE = (ME, PARTNER, TEACHER)
ARTICLE = {
    "code": "o",
    "review": "a",
    "tests": "o",
    "release": "a",
    "research": "a",
    "mail": "o",
    "database": "o",
    "backup": "a",
    "mirror": "o",
}
SPOKEN_NAME = {
    "code": "código",
    "review": "revisão",
    "tests": "teste",
    "release": "publicação",
    "research": "pesquisa",
    "mail": "correio",
    "database": "banco",
    "backup": "cópia",
    "mirror": "espelho",
}
# Forms of each verb: infinitive, past (third person, first person), present (third person, first person).
VERB = {
    k: v.split("|")
    for k, v in {
        "started": "começar|começou|comecei|começa|começo",
        "finished": "terminar|terminou|terminei|termina|termino",
        "broke": "quebrar|quebrou|quebrei|quebra|quebro",
        "asked for help": "pedir ajuda|pediu ajuda|pedi ajuda|pede ajuda|peço ajuda",
        "found something": "achar uma coisa|achou uma coisa|achei uma coisa|acha uma coisa|acho uma coisa",
        "came back": "voltar|voltou|voltei|volta|volto",
        "arrived": "chegar|chegou|cheguei|chega|chego",
        "left": "sair|saiu|saí|sai|saio",
        "accepted": "aceitar|aceitou|aceitei|aceita|aceito",
        "declined": "recusar|recusou|recusei|recusa|recuso",
        "thanked": "agradecer|agradeceu|agradeci|agradece|agradeço",
        "liked it": "gostar|gostou|gostei|gosta|gosto",
        "laughed": "rir|riu|ri|ri|rio",
        "already knew": "já saber|já sabia|já sabia|já sabe|já sei",
        "doubted": "duvidar|duvidou|duvidei|duvida|duvido",
        "complained": "reclamar|reclamou|reclamei|reclama|reclamo",
        "found out": "descobrir tudo|descobriu tudo|descobri tudo|descobre tudo|descubro tudo",
        "asked": "perguntar|perguntou|perguntei|pergunta|pergunto",
        "warned": "avisar|avisou|avisei|avisa|aviso",
        "told": "contar|contou|contei|conta|conto",
        "lied": "mentir|mentiu|menti|mente|minto",
        "made up a story": "inventar uma história|inventou uma história|inventei uma história|inventa uma história|invento uma história",
        "talked too much": "falar demais|falou demais|falei demais|fala demais|falo demais",
        "repeated": "repetir|repetiu|repeti|repete|repito",
        "insisted": "insistir|insistiu|insisti|insiste|insisto",
        "went silent": "se calar|se calou|me calei|se cala|me calo",
        "got angry": "se zangar|se zangou|me zanguei|se zanga|me zango",
        "smiled": "sorrir|sorriu|sorri|sorri|sorrio",
        "sighed": "suspirar|suspirou|suspirei|suspira|suspiro",
        "frowned": "fechar a cara|fechou a cara|fechei a cara|fecha a cara|fecho a cara",
        "looked down": "baixar a cabeça|baixou a cabeça|baixei a cabeça|baixa a cabeça|baixo a cabeça",
        "opened its eyes wide": "arregalar os olhos|arregalou os olhos|arregalei os olhos|arregala os olhos|arregalo os olhos",
        "yawned": "bocejar|bocejou|bocejei|boceja|bocejo",
        "went to the mirror": "ir ao espelho|foi ao espelho|fui ao espelho|vai ao espelho|vou ao espelho",
        "woke up": "acordar|acordou|acordei|acorda|acordo",
        "moved out": "ir embora|foi embora|fui embora|vai embora|vou embora",
        "moved in": "vir morar aqui|veio morar aqui|vim morar aqui|vem morar aqui|venho morar aqui",
    }.items()
}
BODY_EVENTS = (
    "smiled",
    "sighed",
    "frowned",
    "looked down",
    "opened its eyes wide",
    "yawned",
    "went to the mirror",
    "woke up",
)
HOUSE_EVENTS = ("moved out", "moved in")
# Acts of a character in a tale, each with the reaction of another character: bad and good outcomes.
BAD_SCENES = (
    ("lied", "found out"),
    ("lied", "doubted"),
    ("insisted", "complained"),
    ("repeated", "already knew"),
    ("talked too much", "went silent"),
    ("made up a story", "went silent"),
    ("told", "went silent"),
)
GOOD_SCENES = (("warned", "thanked"), ("told", "liked it"), ("made up a story", "laughed"))
PAINFUL, PLEASANT = (
    ("sadness", "fear", "disappointment", "shame", "regret", "guilt", "hurt", "irritation"),
    ("joy", "pride", "relief", "delight", "hope"),
)
# Emotion words: masculine and feminine forms.
FEELING_WORDS = {
    "joy": ("feliz", "feliz"),
    "sadness": ("triste", "triste"),
    "fear": ("com medo", "com medo"),
    "hope": ("com esperança", "com esperança"),
    "relief": ("aliviado", "aliviada"),
    "disappointment": ("decepcionado", "decepcionada"),
    "startle": ("assustado", "assustada"),
    "surprise": ("espantado", "espantada"),
    "irritation": ("irritado", "irritada"),
    "pride": ("orgulhoso", "orgulhosa"),
    "guilt": ("com culpa", "com culpa"),
    "shame": ("com vergonha", "com vergonha"),
    "hurt": ("magoado", "magoada"),
    "longing": ("com saudade", "com saudade"),
    "regret": ("arrependido", "arrependida"),
    "delight": ("encantado", "encantada"),
    "puzzlement": ("confuso", "confusa"),
    "tiredness": ("cansado", "cansada"),
    "boredom": ("entediado", "entediada"),
    "sleepiness": ("com sono", "com sono"),
    "distress": ("aflito", "aflita"),
    "agitation": ("agitado", "agitada"),
    "distraction": ("distraído", "distraída"),
    "urge to speak": ("com vontade de falar", "com vontade de falar"),
}
# Fixed phrases: form in the first person | form for any other subject. {S} is the subject, {y} the other
# participant, and {me} and {comigo} the other participant as recipient.
SET_PHRASES = {
    "could_not_wait": "{S} não aguentava mais esperar",
    "needed_to_tell": "{S} precisava contar para alguém",
    "wanted_to_see": "{S} queria ver se {y} ainda respondia",
    "decided": "{S} já tinha decidido",
    "is_like_that": "{S} sou assim|{S} é assim",
    "wanted_to_experiment": "{S} quis experimentar",
    "spoke a lot": "{S} já tinha falado muito",
    "spoke recently": "{S} tinha acabado de falar",
    "had_told_this": "{S} já tinha falado disso",
    "would_be_a_lie": "ia ser mentira",
    "would_be_made_up": "ia ser invenção",
    "held_back": "{S} quase falei , mas me segurei|{S} quase falou , mas se segurou",
    "nothing": "{S} não disse nada",
    "stopped_answering": "{S} parei de {me}responder|{S} parou de {me}responder",
    "answered_again": "{S} voltei a falar {comigo}|{S} voltou a falar {comigo}",
    "told_own_story": "{S} {me}contei a minha história|{S} {me}contou a sua história",
    "really_happened": "aconteceu mesmo",
    "made up a story": "{S} inventei|{S} inventou",
    "not_sure": "{S} não sei mais|{S} não sabe mais",
    "saw_itself": "{S} me vi no espelho|{S} se viu no espelho",
    "found_itself": "{S} descobri que era eu no espelho|{S} descobriu quem era no espelho",
    "won_the_bet": "{S} ganhei a aposta|{S} ganhou a aposta",
    "lost_the_bet": "{S} perdi a aposta|{S} perdeu a aposta",
    "finished_own_story": "{S} terminei a minha história|{S} terminou a sua história",
    "changed_manner": "{S} mudei|{S} mudou",
    "managed": "{S} consegui|{S} conseguiu",
    "did_not_manage": "{S} não consegui|{S} não conseguiu",
    "will_pass": "vai passar",
}
SAID_BY_TWO = ("wanted_to_see", "stopped_answering", "answered_again", "told_own_story")
NEVER_SAID = ("would_be_a_lie", "would_be_made_up", "really_happened", "will_pass")
# Motives for speaking and reasons for staying silent, expressed as ordinary propositions.
def motive_proposition(m, x=ME, y=PARTNER):
    return {
        "please": ("expected_it_would", x, ("event", y, "liked it")),
        "unburden": ("needed_to_tell", x),
        "was_asked": ("event", y, "asked"),
        "longing": ("was_feeling", x, "longing"),
        "thread": ("could_not_wait", x),
        "try": ("wanted_to_see", x, y),
        "decided": ("decided", x),
        "be myself": ("is_like_that", x),
        "experiment": ("wanted_to_experiment", x),
    }[m]


def reason(k, x=ME):
    return {
        "spoke a lot": ("spoke a lot", x),
        "spoke recently": ("spoke recently", x),
        "told this today": ("had_told_this", x),
        "is lie": ("would_be_a_lie",),
        "is fiction": ("would_be_made_up",),
    }[k]


MOTIVES = (
    "please", "unburden", "was_asked", "longing", "thread", "try", "decided", "be myself", "experiment"
)
WANT_WORDS = {
    "spoke a lot": "falar menos",
    "spoke recently": "esperar mais antes de falar",
    "told this today": "mudar de assunto",
    "is lie": "falar a verdade",
    "is fiction": "inventar menos",
}
I_AM_WORDS = {
    "fiction": "de contar história",
    "warning": "de avisar",
    "as lived": "de contar o que aconteceu",
    "lie": "de inventar mentira",
}
# Alternatives to what was done.
COULD_HAVE_WORDS = {
    "fiction": "ter inventado uma história",
    "as lived": "ter contado o que aconteceu",
    "true": "ter falado a verdade",
    "warning": "ter avisado",
    "silence": "ter ficado em silêncio",
}
LIKES_PHRASES = {"a_story": "de história", "partner": "de saber {de mim}"}
DAY_KINDS = {
    "good": "foi um dia bom",
    "bad": "foi um dia ruim",
    "busy": "foi um dia cheio",
    "quiet": "foi um dia parado",
}
PART_OF_DAY_WORDS = {
    "small hours": "de madrugada",
    "morning": "de manhã",
    "afternoon": "de tarde",
    "night": "de noite",
    "yesterday": "ontem",
    "today": "hoje",
    "the other day": "outro dia",
    "at first": "no começo",
    "one day": "um dia",
    "same day": "no mesmo dia",
    "days later": "uns dias depois",
    "long after": "muito tempo depois",
    "not long ago": "faz pouco tempo",
    "back then": "naquele tempo",
    "since that day": "desde aquele dia",
    "now": "agora",
}
# How long a person or a service has been known.
SINCE_WORDS = {
    "from the start": "desde o começo", "not long ago": "faz pouco tempo", "long ago": "faz muito tempo"
}
# Questions, by the type of proposition that answers them. {q} is the person or service asked about,
# {d} the same preceded by "de", and {é} the verb "ser" in the matching person.
QUESTION_PHRASES = {
    "known_since": ("me conta {d}", "me fala {d}", "quem {é} {q}", "o que você sabe {d}"),
    "is_feeling": ("como você está", "e você , como está", "tudo bem com você"),
    "day": ("como foi o seu dia", "me conta o seu dia", "o que aconteceu hoje"),
    "because": ("por que você fez isso", "por quê", "por que você me contou isso"),
    "a_story": ("me conta uma história", "inventa uma história"),
    "wants": ("o que você quer fazer amanhã", "o que você quer"),
    "is_now": ("quem é você", "como você é", "me fala de você"),
    "likes_hearing_of": ("do que eu gosto", "o que você acha de mim"),
    "feared_it_would": ("do que você teve medo", "o que você esperava"),
    "really_happened": ("isso aconteceu mesmo", "é verdade", "isso é verdade"),
    "likes_when": ("do que você gosta",),
    "dislikes_when": ("do que você não gosta",),
    "learned": ("o que você aprendeu", "o que você sabe"),
    "event": ("e {q}", "o que aconteceu com {q}"),
    "first_memory": ("me conta a sua vida", "como foi a sua vida até aqui"),
    "remembered": ("me conta mais", "o que mais você lembra"),
    "turned_into": ("você mudou", "o que mudou em você"),
    "wants_to_be": ("como você quer ser", "o que você quer ser"),
    "could_have": ("do que você se arrepende", "o que você podia ter feito"),
    "will_come": ("você acha que eu venho amanhã", "eu venho amanhã"),
}
NUMBER_WORDS = {
    1: "um", 2: "dois", 3: "três", 4: "quatro", 5: "cinco", 6: "seis", 7: "sete", 8: "oito", 99: "muitos"
}


def question(z, k, speaker, hearer, q):
    """Return a random phrasing of question type `k` about `q`, asked by `speaker` to `hearer`."""
    v = Voice(speaker, hearer)
    return QUESTION_PHRASES[k][
        int(z.integers(len(QUESTION_PHRASES[k])))
    ].replace("{q}", v.subject_pronoun(q)).replace("{d}", v.of_whom(q)).replace(
        "{é}", "sou" if q == speaker else "é"
    )


def role(x, speaker, hearer):
    return "F" if x == speaker else "O" if x == hearer else "T" if x in PEOPLE else "A"


class Voice:
    """Render propositions as Portuguese sentences, from a given speaker to a given hearer."""

    def __init__(self, speaker, hearer):
        self.f, self.o = speaker, hearer

    def r(self, x):
        return role(x, self.f, self.o)

    def is_speaker(self, x):
        return x in PEOPLE and self.r(x) == "F"

    def subject_pronoun(self, x):
        r = self.r(x)
        return (
            {"F": "eu", "O": "você", "T": "ele" if x == ME else "ela"}[r]
            if x in PEOPLE
            else f"{ARTICLE.get(x, 'o')} {SPOKEN_NAME.get(x, x)}"
        )

    def of_whom(self, x):
        r = self.r(x)
        return (
            {"F": "de mim", "O": "de você", "T": "dele" if x == ME else "dela"}[r]
            if x in PEOPLE
            else f"d{ARTICLE.get(x, 'o')} {SPOKEN_NAME.get(x, x)}"
        )

    def in_whom(self, x):
        r = self.r(x)
        return (
            {"F": "em mim", "O": "em você", "T": "nele" if x == ME else "nela"}[r]
            if x in PEOPLE
            else f"n{ARTICLE.get(x, 'o')} {SPOKEN_NAME.get(x, x)}"
        )

    def v(self, x, o, tense="foi"):
        a = VERB[o]
        return (
            a[0]
            if tense == "inf"
            else a[2 if self.is_speaker(x) else 1]
            if tense == "foi"
            else a[4 if self.is_speaker(x) else 3]
        )

    def event_phrase(self, e, tense="foi"):
        return f"{self.subject_pronoun(e[1])} {self.v(e[1], e[2], tense)}"

    def a(self, x, y, done):
        """Return a clause with a recipient: "eu te contei" (I told you), "você contou para ela" (you told her)."""
        r = self.r(y)
        return (
            f"{self.subject_pronoun(x)} {'te' if r == 'O' else 'me'} {done}"
            if r in "OF"
            else f"{self.subject_pronoun(x)} {done} para {'ele' if y == ME else 'ela'}"
        )

    def by_speaker(self, x, if_speaker, if_other):
        return if_speaker if self.is_speaker(x) else if_other

    def say(self, p):
        """Return all the ways of expressing proposition `p`."""
        t = p[0]
        d = self.by_speaker
        D = self.plain_form
        if t == "event":
            s = self.event_phrase(p)
            return [s, s, s, "olha , " + s, s + " agora"]
        if t == "not":
            return [
                f"{self.subject_pronoun(p[1])} não {self.v(p[1], p[2])}",
                f"{self.subject_pronoun(p[1])} ainda não {self.v(p[1], p[2])}",
            ]
        if t in ("became", "is_feeling", "was_feeling"):
            x = p[1]
            return [
                f"{self.subject_pronoun(x)} "
                f"{d(x, *{'became': ('fiquei', 'ficou'), 'is_feeling': ('estou', 'está'), 'was_feeling': ('estava', 'estava')}[t])} "
                f"{FEELING_WORDS[p[2]][0 if x == ME or ARTICLE.get(x) == 'o' else 1]}"
            ]
        if t == "once_upon_a_time":
            return [
                f"era uma vez {'um' if ARTICLE.get(p[1], 'o') == 'o' else 'uma'} "
                f"{SPOKEN_NAME.get(p[1], p[1])}"
            ]
        if t in SET_PHRASES:
            x = p[1] if len(p) > 1 else None
            y = p[2] if len(p) > 2 else None
            a = SET_PHRASES[t].split("|")
            s = a[0] if len(a) == 1 or self.is_speaker(x) else a[1]
            r = self.r(y) if y else ""
            return [
                s.format(
                    S=self.subject_pronoun(x) if x else "",
                    y=self.subject_pronoun(y) if y else "",
                    me={"F": "me ", "O": "te "}.get(r, ""),
                    comigo={"F": "comigo", "O": "com você"}.get(r, "com " + ("ele" if y == ME else "ela")),
                )
            ]
        if t == "cause":
            return [f"{D(p[1])} porque {D(p[2])}", f"{D(p[2])} , por isso {D(p[1])}"]
        if t == "because":
            return [f"porque {D(p[1])}"]
        if t == "upon":
            return [f"{D(p[1])} quando {D(p[2])}"]
        if t == "then":
            a, b = p[1], p[2]
            if joins(a, b):
                return [f"{D(a)} e aí {self.v(b[1], b[2])}", f"{D(a)} e depois {self.v(b[1], b[2])}"]
            return [f"{D(a)} e aí {D(b)}", f"{D(a)} e depois {D(b)}"]
        if t == "but":
            return [f"{D(p[1])} , mas {D(p[2])}"]
        if t in ("expected_it_would", "hoped_it_would", "feared_it_would"):
            x, e = p[1], p[2]
            S = self.subject_pronoun(x)
            q, i = self.subject_pronoun(e[1]), self.v(e[1], e[2], "inf")
            return {
                "expected_it_would": [f"{S} {d(x, 'achei', 'achou')} que {q} ia {i}"],
                "hoped_it_would": [f"{S} {d(x, 'torci', 'torceu')} para {q} {i}"],
                "feared_it_would": [f"{S} {d(x, 'tive', 'teve')} medo de {q} {i}"],
            }[t]
        if t in ("imagined", "dreamed", "remembered", "learned"):
            x = p[1]
            return [
                f"{self.subject_pronoun(x)} "
                f"{d(x, *{'imagined': ('imaginei', 'imaginou'), 'dreamed': ('sonhei', 'sonhou'), 'remembered': ('lembrei', 'lembrou'), 'learned': ('aprendi', 'aprendeu')}[t])} "
                f"que {D(p[2])}"
            ]
        if t in ("told", "warned", "a_story", "lied"):
            x, y, e = p[1:4]
            V = d(x, "contei", "contou")
            if t == "told":
                return [f"{self.a(x, y, V)} que {D(e)}"]
            if t == "warned":
                return [f"{self.a(x, y, d(x, 'avisei', 'avisou'))} que {D(e)}"]
            if t == "a_story":
                return [
                    f"{self.a(x, y, d(x, 'inventei', 'inventou'))} uma história : {D(e)}",
                    f"{self.a(x, y, V)} uma história : {D(e)}",
                ]
            return [f"{self.a(x, y, 'disse')} que {D(e)} , mas era mentira"]
        if t == "known_since":
            x, y, k = p[1:4]
            r = self.r(y)
            V = d(x, "conheço", "conhece")
            return [
                (
                    f"{self.subject_pronoun(x)} {'te' if r == 'O' else 'me'} {V}"
                    if r in "OF"
                    else f"{self.subject_pronoun(x)} {V} {self.subject_pronoun(y)}"
                )
                + f" {SINCE_WORDS[k]}"
            ]
        if t == "keeps_thinking_of":
            x = p[1]
            return [
                f"{self.subject_pronoun(x)} não {d(x, 'paro', 'para')} de pensar {self.in_whom(p[2])}",
                f"{self.subject_pronoun(x)} só {d(x, 'penso', 'pensa')} {self.in_whom(p[2])}",
            ]
        if t == "last_time":
            return [f"da outra vez {D(p[1])}"]
        if t == "again":
            return [f"{D(p[1])} de novo"]
        if t == "what_if":
            return [f"e se {self.event_phrase(p[1], 'é')}"]
        if t in ("hopes_it_will", "fears_it_will"):
            x, e = p[1], p[2]
            return [
                f"{self.subject_pronoun(x)} {d(x, 'estou', 'está')} "
                f"{'torcendo para' if t == 'hopes_it_will' else 'com medo de'} {self.subject_pronoun(e[1])} "
                f"{self.v(e[1], e[2], 'inf')}"
            ]
        if t == "bets_it_will":
            x = p[1]
            return [
                f"{self.subject_pronoun(x)} {d(x, 'aposto', 'aposta')} que {self.event_phrase(p[2], 'é')}"
            ]
        if t == "will_tell":
            x, y, e = p[1:4]
            r = self.r(y)
            return [
                f"{self.subject_pronoun(x)} {d(x, 'vou', 'vai')} "
                f"{'te ' if r == 'O' else 'me ' if r == 'F' else ''}contar "
                f"{'' if r in 'OF' else 'para ele ' if y == ME else 'para ela '}que {D(e)}"
            ]
        if t == "first_time":
            return [f"foi a primeira vez que {D(p[1])}"]
        if t == "first_memory":
            x = p[1]
            return [
                f"a primeira coisa que {self.subject_pronoun(x)} {d(x, 'lembro', 'lembra')} é que {D(p[2])}"
            ]
        if t == "how":
            return [f"{D(p[1])} , como quando {D(p[2])}"]
        if t in ("lives_here", "lived_here"):
            return [f"{self.subject_pronoun(p[1])} {'mora' if t == 'lives_here' else 'morava'} aqui"]
        if t == "my_story_about":
            x = p[1]
            return [
                f"{self.subject_pronoun(x)} {d(x, 'estou', 'está')} inventando uma história "
                f"{self.of_whom(p[2])}"
            ]
        if t == "used_to_be":
            x = p[1]
            return [f"{self.subject_pronoun(x)} era {I_AM_WORDS[p[2]]}"]
        if t == "could_have":
            x = p[1]
            return [f"{self.subject_pronoun(x)} podia {COULD_HAVE_WORDS[p[2]]}"]
        # Elliptical answers, without a subject: "de contar história" (telling stories), "falar a verdade" (to
        # tell the truth).
        if t in ("be", "to_do", "to_have_done"):
            return [{"be": I_AM_WORDS, "to_do": WANT_WORDS, "to_have_done": COULD_HAVE_WORDS}[t][p[1]]]
        if t in ("wants_to_be", "wanted_to_be"):
            x = p[1]
            return [
                f"{self.subject_pronoun(x)} {d(x, 'quero', 'quer') if t == 'wants_to_be' else 'queria'} ser "
                f"{I_AM_WORDS[p[2]]}"
            ]
        if t == "wanted":
            x = p[1]
            return [f"{self.subject_pronoun(x)} queria {WANT_WORDS[p[2]]}"]
        if t == "turned_into":
            return [f"antes {D(p[1])} , agora {D(p[2])}"]
        if t == "in_the_end":
            return [f"no fim {D(p[1])}"]
        if t == "wants":
            x = p[1]
            b = f"amanhã {self.subject_pronoun(x)} {d(x, 'quero', 'quer')} "
            return (
                [b + WANT_WORDS[p[2]]]
                if p[2] in WANT_WORDS
                else [f"{b}avisar mais cedo quando {self.event_phrase(p[2], 'é')}"]
            )
        if t in ("will_come", "will_not_come"):
            x = p[1]
            return [
                f"amanhã {self.subject_pronoun(x)} "
                f"{'não ' if t == 'will_not_come' else ''}{d(x, 'venho', 'vem')}"
            ]
        if t == "usually":
            return [f"quando {self.event_phrase(p[1], 'é')} , {self.event_phrase(p[2], 'é')}"]
        if t in ("likes_when", "dislikes_when"):
            x = p[1]
            return [
                f"{self.subject_pronoun(x)} {'não ' if t == 'dislikes_when' else ''}{d(x, 'gosto', 'gosta')} "
                f"quando {self.event_phrase(p[2], 'é')}"
            ]
        if t == "wants_to_find_out":
            x, y, c = p[1:4]
            return [
                f"amanhã {self.subject_pronoun(x)} {d(x, 'quero', 'quer')} descobrir se "
                f"{self.subject_pronoun(y)} {d(y, 'gosto', 'gosta')} de saber {self.of_whom(c)}"
            ]
        if t in ("likes_hearing_of", "dislikes_hearing_of"):
            x, y, c = p[1:4]
            return [
                f"{self.subject_pronoun(x)} "
                f"{'não ' if t == 'dislikes_hearing_of' else ''}{d(x, 'gosto', 'gosta')} "
                f"{LIKES_PHRASES[c].replace('{de mim}', self.of_whom(y)) if c in LIKES_PHRASES else 'de saber ' + self.of_whom(c)}"
            ]
        if t == "lasted":
            return [f"isso durou {NUMBER_WORDS[p[1]]} {'dia' if p[1] == 1 else 'dias'}"]
        if t == "is_now":
            x = p[1]
            return [f"{self.subject_pronoun(x)} {d(x, 'sou', 'é')} {I_AM_WORDS[p[2]]}"]
        if t == "day":
            return [DAY_KINDS[p[1]]]
        if t == "when":
            return [f"{PART_OF_DAY_WORDS[p[1]]} {D(p[2])}"]
        raise ValueError(p)

    def plain_form(self, p):
        return self.say(p)[0]


# Two events of the same subject share it in one sentence: "o código começou e aí quebrou" (the code started and
# then broke).
def joins(a, b):
    return a[0] == "event" and b[0] == "event" and a[1] == b[1]


def part_of_day(t):
    h = t % DAY // 60
    return "small hours" if h < 6 else "morning" if h < 12 else "afternoon" if h < 18 else "night"


class Utterance:
    """Hold a spoken sentence: time, speaker, addressee, words and the propositions in view.

    `in_view` lists candidate meanings; if it is empty, the agent uses its own recent context. `means` is the
    intended proposition, and `new_kind` the additional construction in which it was expressed, if any. These
    two are for evaluation only; not available to the agent.
    """
    __slots__ = ("t", "sender", "to", "words", "in_view", "means", "new_kind")

    def __init__(self, t, sender, to, sentence, in_view, means, new_kind=None):
        self.t, self.sender, self.to, self.words, self.in_view, self.means, self.new_kind = (
            t, sender, to, sentence.split(), in_view, means, new_kind
        )


class Teacher:
    """Generate the teacher's speech: about one hundred sentences a day, between 07:00 and 22:00.

    `error_rate` is the probability of replacing an emotion or a motive by a random one. The control
    conditions are `conversation=False` (no exchanges with the partner), `shuffle_scene` (sentences unrelated
    to what is in view), `no_order` (the parts of an account are shuffled) and `only_to_the_agent` (see
    `_who_to_whom`).

    `new_ones` are additional constructions, absent from the tables above and used only when their condition
    holds. Each one has a `unit_name`; a method `holds(H, k)`, which receives the history of observed events,
    [(t, who, what, index of the cause)], and returns whether the condition holds for event k, or the index of
    the other event to be mentioned; and a method `phrase(voice, a, b)`, which returns the words.
    """

    def __init__(
        self,
        seed,
        error_rate=0.2,
        conversation=True,
        shuffle_scene=False,
        no_order=False,
        new_ones=(),
        only_to_the_agent=0,
        exploration=False,
    ):
        self.new_ones, self.H, self.index_in_history = list(new_ones), [], {}
        self.motives = MOTIVES
        self.z = np.random.default_rng(seed * 11 + 5)
        self.error_rate, self.conversation, self.shuffle_scene, self.no_order, self.only_to_the_agent = (
            error_rate, conversation, shuffle_scene, no_order, only_to_the_agent
        )
        self.reads = 0
        self.seen_items = 0
        self.acts = 0
        self.day = []
        self.told = -1
        self.recent = collections.deque(maxlen=8)

    def _pick(self, xs):
        return xs[int(self.z.integers(len(xs)))]

    def _say_about(self, t, sender, to, p, in_view=()):
        # Control condition: the sentence is unrelated to what is in view.
        q = self._another_topic(sender, to) if self.shuffle_scene and self.recent else p
        return Utterance(t, sender, to, self._pick(Voice(sender, to).say(q)), list(in_view), p)

    def _another_topic(self, sender, to):
        xs = self.day or [x for _, x, _ in self.recent]
        a, b = self._pick(xs), self._pick(xs)
        s = self._pick(list(FEELING_WORDS))
        return self._pick(
            [
                a,
                b,
                ("cause", a, b),
                ("then", a, b),
                ("upon", ("became", to, s), a),
                ("became", to, s),
                self._random_topic(sender, to),
                self._random_topic(sender, to),
            ]
        )

    def speak(self, t, m, e):
        """Return the utterances of this minute, by the teacher and, in conversations, by the partner.

        `m` is the environment, whose record provides the events and their true causes. `e` is the agent,
        whose emotions and acts are read from its state.
        """
        out = []
        new_ones = m.record[self.reads:]
        self.reads = len(m.record)
        z = self.z
        event_of = lambda h: ("event", h[1], h[2])
        if t % DAY == 0:
            self.day = []
        # The agent's utterances are handled below; the teacher's remarks to the partner are included here.
        new_ones = [
            h
            for h in new_ones
            if (h[2] not in ("warned", "told") or h[1] == TEACHER) and (h[1] in ARTICLE or h[1] in PEOPLE)
        ]
        for h in new_ones:
            self.day.append(event_of(h))
            self.recent.append((h[0], event_of(h), h[3]))
        outside = self._off_list_now(m) if self.new_ones else ()
        if not 7 * 60 <= t % DAY < 22 * 60:
            self.seen_items = len(e.feelings)
            self.acts = len(e.acts)
            return out
        to = lambda: ME if not m.present or not self.conversation or z.random() < 0.7 or self.only_to_the_agent else PARTNER
        for h in new_ones:
            x = z.random()
            c = m.record[h[3]] if h[3] is not None else None
            c = c if c and (c[2] not in ("warned", "told") or c[1] == TEACHER) else None
            if x < 0.2:
                out.append(self._say_about(t, TEACHER, to(), event_of(h)))
            elif x < 0.32 and c:
                out.append(
                    self._say_about(
                        t,
                        TEACHER,
                        to(),
                        ("cause", event_of(h), event_of(c))
                        if z.random() < 0.5
                        else ("then", event_of(c), event_of(h)),
                    )
                )
            elif x < 0.38 and c:
                q = ("usually", event_of(c), event_of(h))
                out.append(self._say_about(t, TEACHER, ME, ("learned", ME, q) if z.random() < 0.3 else q))
        for n, a, b in outside:
            if z.random() < 0.35:
                sender, p = TEACHER, to()
                out.append(
                    Utterance(
                        t,
                        sender,
                        p,
                        n.phrase(Voice(sender, p), a, b),
                        [],
                        ("event",) + a if b is None else ("two", ("event",) + a, ("event",) + b),
                        n.unit_name,
                    )
                )
        for s in e.feelings[self.seen_items:]:  # the agent's new emotions
            if z.random() < 0.16 and s["name"] in FEELING_WORDS:
                n = s["name"] if z.random() > self.error_rate else self._pick(list(FEELING_WORDS))
                f = None if s["i"] is None else ("event",) + tuple(e.event_at(s["i"])[1:])
                f = None if f and f[1] == "clock" else f
                S = ("became", ME, n)
                out.append(
                    self._say_about(
                        t,
                        TEACHER,
                        ME,
                        (self._pick(("cause", "upon")), S, f)
                        if f and z.random() < 0.6
                        else ("is_feeling", ME, n)
                        if z.random() < 0.4
                        else S,
                    )
                )
        self.seen_items = len(e.feelings)
        # The agent's latest acts, as they were understood; those that were not understood are not mentioned.
        for a in e.acts[self.acts:]:
            how, was_heard = m.listener.was_heard.get(a["id"], (None, ()))
            if z.random() < 0.7 and was_heard:
                p = (
                    ("told_own_story", ME, PARTNER)
                    if a.get("long story")
                    else (how, ME, PARTNER, ("event",) + was_heard[-1])
                )
                m_ = (
                    ("experiment" if a.get("explored") and z.random() < 0.5 else a["motive"])
                    if z.random() > self.error_rate
                    else self._pick(self.motives)
                )
                out.append(
                    self._say_about(
                        t, TEACHER, ME, ("cause", p, motive_proposition(m_)) if z.random() < 0.5 else p
                    )
                )
        self.acts = len(e.acts)
        if self.conversation and m.present and z.random() < 1 / 12:
            out += self._conversation(t)
        elif self.conversation and m.present and z.random() < 1 / 20:
            out += self._question_phrase(t)
        elif self.conversation and m.present and z.random() < 1 / 160:
            out += self._her_day(t)
        elif self.conversation and m.present and z.random() < 1 / 300:
            out += self._her_life(t)
        elif self.conversation and m.present and z.random() < 1 / 300:
            out += self._tell_who_someone_is(t)
        elif self.conversation and m.present and z.random() < 1 / 250:
            out += self._tell_tale(t)
        # The day is retold once, when the agent yawns more than eight hours after waking.
        if (
            "yawned" in [h[2] for h in new_ones if h[1] == ME]
            and t - e.woke_at > 8 * 60
            and self.told < e.woke_at
        ):
            self.told = t
            out += self._retell_day(t, m, e)
        return out

    def _off_list_now(self, m):
        """Return the additional constructions that apply to the latest events, at most one per event.

        If several conditions hold for an event, one construction is chosen uniformly at random. Each entry is
        (construction, event, other event or None).
        """
        H, out = self.H, []
        for k in range(self.__dict__.setdefault("until", 0), len(m.record)):
            t, q, o, c, _ = m.record[k]
            if q in ARTICLE or q == PARTNER or q == ME and o in ("told", "warned"):
                self.index_in_history[k] = len(H)
                H.append((t, q, o, self.index_in_history.get(c)))
        new_ones = range(self.__dict__.setdefault("history_until", 0), len(H))
        self.until, self.history_until = len(m.record), len(H)
        for k in new_ones:
            fits = [
                (n, r)
                for n in self.new_ones
                if H[k][1] != ME
                and not getattr(n, "on_the_list", False)
                and (r := n.holds(H, k)) not in (None, False)
            ]
            if fits:
                n, r = self._pick(fits)
                out.append((n, H[k][1:3], None if r is True else H[r][1:3]))
        return out

    def _who_to_whom(self, p):
        """Choose the speaker and the addressee of a turn between the teacher and the partner.

        The teacher speaks with probability `p`, otherwise the partner does. In the conditions in which the
        agent never overhears other speakers, every sentence is addressed to the agent, by either of them
        (`only_to_the_agent` = 1) or by the teacher alone (2).
        """
        sender, to = (TEACHER, PARTNER) if self.z.random() < p else (PARTNER, TEACHER)
        return (
            (sender, to)
            if not self.only_to_the_agent
            else (sender if self.only_to_the_agent == 1 else TEACHER, ME)
        )

    def _conversation(self, t):
        """Generate one to three remarks between the teacher and the partner, overheard by the agent."""
        z = self.z
        out = []
        for _ in range(int(z.integers(1, 4))):
            sender, to = self._who_to_whom(0.6)
            out.append(self._among_four(t, sender, to, self._random_topic(sender, to)))
        return out

    def _among_four(self, t, sender, to, meant):
        in_view = [meant] + [self._random_topic(sender, to) for _ in range(3)]
        return self._say_about(t, sender, to, meant, [in_view[k] for k in self.z.permutation(4)])

    def _question_phrase(self, t):
        """Generate a question and its answer.

        The question carries no scene of its own: its meaning has to be inferred from the answer.
        """
        z = self.z
        u = self._pick
        sender, to = self._who_to_whom(0.5)
        asker = TEACHER if self.only_to_the_agent == 2 or sender == PARTNER else PARTNER
        k = u(list(QUESTION_PHRASES))
        r = [p for _, p, _ in self.recent] or [("event", "code", "started")]
        a = u(r)
        y = asker if z.random() < 0.35 else u(list(ARTICLE)[:8])
        meant = {
            "known_since": ("known_since", sender, y, u(list(SINCE_WORDS))),
            "is_feeling": ("is_feeling", sender, u(list(FEELING_WORDS))),
            "day": ("day", u(list(DAY_KINDS))),
            "because": ("because", motive_proposition(u(self.motives), sender, to)),
            "a_story": ("a_story", sender, to, u((a, ("then", a, u(r))))),
            "wants": u(
                (
                    ("wants", sender, u(list(WANT_WORDS) + [a])),
                    ("to_do", u(list(WANT_WORDS))),
                    ("wants_to_find_out", sender, to, u(list(ARTICLE))),
                )
            ),
            "is_now": u((("is_now", sender, u(list(I_AM_WORDS))), ("be", u(list(I_AM_WORDS))))),
            "likes_hearing_of": (
                u(("likes_hearing_of", "likes_hearing_of", "dislikes_hearing_of")),
                to,
                sender,
                u(list(ARTICLE) + ["a_story", "partner"]),
            ),
            "feared_it_would": (u(("feared_it_would", "hoped_it_would", "expected_it_would")), sender, a),
            "really_happened": u((("really_happened",), ("made up a story", sender), ("not_sure", sender))),
            "likes_when": ("likes_when", sender, a),
            "dislikes_when": ("dislikes_when", sender, a),
            "learned": ("learned", sender, u((("usually", a, u(r)), self._random_lesson(sender, to)))),
            "event": a,
            "first_memory": ("first_memory", sender, a),
            "remembered": ("remembered", sender, u((a, ("then", a, u(r))))),
            "turned_into": (
                "turned_into",
                ("used_to_be", sender, u(list(I_AM_WORDS))),
                ("is_now", sender, u(list(I_AM_WORDS))),
            ),
            "wants_to_be": u((("wants_to_be", sender, u(list(I_AM_WORDS))), ("be", u(list(I_AM_WORDS))))),
            "could_have": u(
                (
                    ("could_have", sender, u(list(COULD_HAVE_WORDS))),
                    ("to_have_done", u(list(COULD_HAVE_WORDS))),
                )
            ),
            "will_come": (u(("will_come", "will_not_come")), to),
        }[k]
        q = question(
            z,
            u(list(QUESTION_PHRASES)) if self.shuffle_scene else k,
            asker,
            ME if self.only_to_the_agent else sender,
            y if k == "known_since" else a[1],
        )
        return [
            Utterance(t, asker, ME if self.only_to_the_agent else sender, q + " ?", [], ("question", k)),
            self._among_four(t, sender, to, meant),
        ]

    def _her_day(self, t):
        """Generate the account of a whole day, told by the teacher or the partner.

        These accounts show the agent how a day is told and in which order.
        """
        z = self.z
        u = self._pick
        sender, to = self._who_to_whom(0.6)
        r = [p for _, p, _ in self.recent] or [("event", "code", "started")]
        a = lambda: u(r)
        S = lambda: ("became", sender, u(list(FEELING_WORDS)))
        x = a()
        parts = [
            ("day", u(list(DAY_KINDS))),
            ("when", "morning", a()),
            ("when", "afternoon", ("upon", S(), x)),
            (u(("cause", "then")), a(), x),
            (
                "cause",
                (u(("told", "warned", "a_story")), sender, to, x),
                motive_proposition(u(self.motives), sender, to),
            ),
            (
                "but",
                u((S(), a())),
                u((("nothing", to), ("event", to, u(("liked it", "laughed", "complained", "already knew"))))),
            ),
            ("could_have", sender, u(list(COULD_HAVE_WORDS))),
            (u(("imagined", "feared_it_would", "hoped_it_would", "dreamed")), sender, a()),
            ("cause", ("held_back", sender), reason(u(list(WANT_WORDS)), sender)),
            (
                "learned",
                sender,
                u(
                    (
                        ("usually", a(), a()),
                        (u(("likes_hearing_of", "dislikes_hearing_of")), to, sender, u(list(ARTICLE))),
                    )
                ),
            ),
            ("in_the_end", a()),
            (u(("will_come", "will_not_come")), u((sender, to))),
            u(
                (
                    ("wants", sender, u(list(WANT_WORDS) + [a()])),
                    ("wants_to_find_out", sender, to, u(list(ARTICLE))),
                )
            ),
        ]
        parts = [p for k, p in enumerate(parts) if k in (0, 10) or z.random() < 0.7]
        if self.no_order:
            parts = [parts[k] for k in z.permutation(len(parts))]
        return [self._among_four(t, sender, to, p) for p in parts]

    def _her_life(self, t):
        """Generate the account of a life, told by the teacher or the partner.

        It goes from the first memory and the initial way of being, through one to three turning points, to
        the present. These accounts show the agent that a life can be told.
        """
        z = self.z
        u = self._pick
        sender, to = self._who_to_whom(0.6)
        r = [p for _, p, _ in self.recent] or [("event", "code", "started")]
        a = lambda: u(r)
        q = lambda: u(list(ARTICLE)[:8])
        k = list(I_AM_WORDS)
        i, j = (int(x) for x in z.permutation(len(k))[:2])
        S = lambda: ("became", sender, u(list(FEELING_WORDS)))

        # Some events of a life are told as repetitions ("de novo").
        def another(p):
            return (
                ("when", p[1], ("again", p[2]))
                if p[2][0] in ("event", "stopped_answering") and z.random() < 0.3
                else p
            )
        parts = [
            ("first_memory", sender, u((a(), ("then", a(), S())))),
            ("when", "at first", u((("lived_here", q()), ("used_to_be", sender, k[i]), a()))),
            ("when", "back then", u((("used_to_be", sender, k[i]), ("lived_here", q())))),
        ]
        for n in range(int(z.integers(1, 4))):
            parts += [
                another(
                    (
                        "when",
                        "one day"
                        if n == 0
                        else u(("one day", "same day", "days later", "long after", "not long ago")),
                        u(
                            (
                                ("event", q(), u(HOUSE_EVENTS)),
                                ("stopped_answering", to, sender),
                                ("event", to, "got angry"),
                                ("event", sender, "lied"),
                                (u(("told", "a_story")), sender, to, a()),
                                a(),
                                (u(("found_itself", "finished_own_story", "changed_manner")), sender),
                            )
                        ),
                    )
                ),
                u((S(), ("upon", S(), a()))),
                ("lasted", u(list(NUMBER_WORDS))),
                ("could_have", sender, u(list(COULD_HAVE_WORDS))),
                ("learned", sender, self._random_lesson(sender, to)),
                u((("wanted", sender, u(list(WANT_WORDS))), ("wanted_to_be", sender, k[j]))),
                (u(("managed", "did_not_manage")), sender),
                u(
                    (
                        i_became := ("when", "since that day", ("is_now", sender, k[j])),
                        (
                            "cause",
                            i_became,
                            u(
                                (
                                    ("but", ("told", sender, to, a()), ("nothing", to)),
                                    ("then", ("lied", sender, to, a()), ("event", to, "found out")),
                                    ("then", ("a_story", sender, to, a()), ("event", to, "laughed")),
                                )
                            ),
                        ),
                    )
                ),
            ]
        parts = (
            [p for n, p in enumerate(parts) if n == 0 or z.random() < 0.75]
            + [
                ("turned_into", ("used_to_be", sender, k[i]), ("is_now", sender, k[j])),
                (
                    "when",
                    "now",
                    u(
                        (
                            ("is_now", sender, k[j]),
                            ("lives_here", q()),
                            ("is_feeling", sender, u(list(FEELING_WORDS))),
                        )
                    ),
                ),
                u(
                    (
                        ("hopes_it_will", sender, a()),
                        ("wants_to_be", sender, u(k)),
                        ("wants", sender, u(list(WANT_WORDS) + [a()])),
                    )
                ),
            ]
        )
        if self.no_order:
            parts = [parts[k] for k in z.permutation(len(parts))]
        return [self._among_four(t, sender, to, p) for p in parts]

    def _tell_who_someone_is(self, t):
        """Generate the portrait of a service or of the addressee, told by the teacher or the partner.

        It states since when the speaker has known them, what they are like, which scenes are remembered and
        what the speaker feels about them.
        """
        z = self.z
        u = self._pick
        sender, to = self._who_to_whom(0.6)
        r = [p for _, p, _ in self.recent] or [("event", "code", "started")]
        S = lambda: ("became", sender, u(list(FEELING_WORDS)))
        done = z.random() < 0.4
        q = to if z.random() < 0.35 else u(list(ARTICLE)[:8])
        of_him = lambda: (
            "event",
            q,
            u(
                REACTIONS
                if q == to
                else ("started", "finished", "broke", "asked for help", "found something", "came back")
            ),
        )
        scene = lambda k: (
            "when",
            k,
            u(
                (
                    of_him(),
                    ("then", of_him(), S()),
                    ("then", u((("told", sender, to, u(r)), ("a_story", sender, to, u(r)))), of_him())
                    if q == to
                    else ("then", u(r), of_him()),
                )
            ),
        )
        parts = (
            [("known_since", sender, q, u(list(SINCE_WORDS)))]
            + (
                [
                    (
                        u(("likes_hearing_of", "dislikes_hearing_of")),
                        to,
                        sender,
                        u(list(ARTICLE) + ["a_story", "partner"]),
                    ),
                    self._random_lesson(sender, to),
                ]
                if q == to
                else [("lived_here" if done else "lives_here", q), ("usually", of_him(), u(r))]
            )
            + [scene("one day"), S()]
        )
        parts += (
            [
                ("when", u(("one day", "days later", "long after")), ("stopped_answering", to, sender)),
                ("lasted", u(list(NUMBER_WORDS))),
                ("when", u(("days later", "long after")), ("answered_again", to, sender)),
            ]
            if q == to
            else [scene(u(("same day", "days later", "long after", "not long ago")))]
            + (
                [
                    (
                        "when",
                        u(("one day", "days later", "long after", "not long ago")),
                        u((("event", q, "moved out"), ("then", ("event", q, "moved out"), S()))),
                    )
                ]
                if done
                else []
            )
        )
        parts += [
            (u(("likes_when", "dislikes_when")), sender, of_him()),
            (u(("will_come", "will_not_come")), to)
            if q == to
            else (u(("likes_hearing_of", "dislikes_hearing_of")), to, sender, q),
        ]
        parts = [p for n, p in enumerate(parts) if n == 0 or z.random() < 0.8]
        if self.no_order:
            parts = [parts[k] for k in z.permutation(len(parts))]
        return [self._among_four(t, sender, to, p) for p in parts]

    def _tell_tale(self, t):
        """Generate an invented tale, told by the teacher or the partner.

        It introduces a character and tells what it was like, what it did and how another one reacted, what it
        felt, what it could have done, and the ending. These tales show the agent that a character can be
        invented.
        """
        z = self.z
        u = self._pick
        sender, to = self._who_to_whom(0.6)
        i, j = (int(x) for x in z.permutation(8)[:2])
        h, o = list(ARTICLE)[i], list(ARTICLE)[j]
        bad, well = u(BAD_SCENES), z.random() < 0.6
        end = u(GOOD_SCENES) if well else bad

        def scene(c, another=False, good=False):
            p = ("event", h, c[0])
            p = ("then", ("again", p) if another else p, ("event", o, c[1]))
            return ("then", p, ("became", h, u(PLEASANT if good else PAINFUL))) if z.random() < 0.6 else p
        parts = [
            ("a_story", sender, to, ("once_upon_a_time", h)),
            u((("used_to_be", h, u(list(I_AM_WORDS))), ("wanted", h, u(list(WANT_WORDS))))),
            ("when", "one day", scene(bad)),
            ("could_have", h, u(list(COULD_HAVE_WORDS))),
            (
                "when",
                u(("same day", "days later", "long after")),
                u(
                    (
                        scene(bad, True),
                        ("event", o, "moved out"),
                        ("event", h, u(("broke", "asked for help", "came back", "found something"))),
                    )
                ),
            ),
            ("in_the_end", scene(end, not well, well)),
            ("usually", ("event", h, bad[0]), ("event", o, bad[1])),
        ]
        parts = [p for n, p in enumerate(parts) if n in (0, 2, 5) or z.random() < 0.7]
        if self.no_order:
            parts = [parts[k] for k in z.permutation(len(parts))]
        return [self._among_four(t, sender, to, p) for p in parts]

    # A random regularity: a certain reaction of `y` follows a certain act of speaking of `x`.
    def _random_lesson(self, x, y):
        return ("usually", ("event", x, self._pick(MANNER_EVENTS)), ("event", y, self._pick(REACTIONS)))

    def _random_topic(self, x, y):
        """Sample a proposition that `x` could say to `y` about either of them or about something else."""
        z = self.z
        u = self._pick
        r = [p for _, p, _ in self.recent] or [("event", "code", "started")]
        a = u(r)
        b = u(r)
        S = ("became", x, u(list(FEELING_WORDS)))
        mt = motive_proposition(u(self.motives), x, y)
        t = u(
            (
                "event",
                "event",
                "not",
                "became",
                "became",
                "is_feeling",
                "was_feeling",
                "but",
                "but",
                "expected_it_would",
                "hoped_it_would",
                "feared_it_would",
                "imagined",
                "dreamed",
                "remembered",
                "told",
                "told",
                "warned",
                "a_story",
                "lied",
                "nothing",
                "last_time",
                "in_the_end",
                "held_back",
                "held_back",
                "wants",
                "wants_to_find_out",
                "likes_when",
                "dislikes_when",
                "likes_hearing_of",
                "dislikes_hearing_of",
                "stopped_answering",
                "answered_again",
                "told_own_story",
                "lasted",
                "is_now",
                "day",
                "a_reason",
                "a_reason",
                "motive",
                "motive",
                "when",
                "when",
                "what_if",
                "hopes_it_will",
                "fears_it_will",
                "bets_it_will",
                "again",
                "again",
                "tale",
                "tale",
                "tale",
                "will_tell",
                "first_time",
                "how",
                "lives_here",
                "lived_here",
                "my_story_about",
                "used_to_be",
                "turned_into",
                "body_event",
                "house_event",
                "set_phrase",
                "set_phrase",
                "be",
                "to_do",
                "wants_to_be",
                "wanted",
                "wanted_to_be",
                "could_have",
                "could_have",
                "to_have_done",
                "will_pass",
                "will_come",
                "known_since",
                "known_since",
                "a_lesson",
                "a_lesson",
                "a_lesson",
                "a_lesson",
                "keeps_thinking_of",
            )
        )
        personal = (
            "event",
            u((x, y)),
            u(
                (
                    "arrived",
                    "left",
                    "came back",
                    "accepted",
                    "declined",
                    "laughed",
                    "liked it",
                    "doubted",
                    "complained",
                    "asked",
                    "thanked",
                    "found out",
                    "already knew",
                )
            ),
        )
        e = u((a, personal))
        if t == "event":
            return personal
        if t == "will_come":
            return (u(("will_come", "will_not_come")), u((x, y)))
        if t == "known_since":
            return (t, x, y if z.random() < 0.35 else u(list(ARTICLE)[:8]), u(list(SINCE_WORDS)))
        if t == "a_lesson":
            q = self._random_lesson(x, y)
            return u((q, ("learned", x, q)))
        if t == "keeps_thinking_of":
            return (t, x, y if z.random() < 0.35 else u(list(ARTICLE)[:8]))
        if t == "body_event":
            return ("event", u((x, y)), u(BODY_EVENTS))
        if t == "house_event":
            return ("event", u(list(ARTICLE)[:8]), u(HOUSE_EVENTS))
        if t in ("what_if", "first_time"):
            return (t, e)
        if t == "tale":
            q = u(list(ARTICLE)[:8])
            return u(
                (
                    ("once_upon_a_time", q),
                    ("became", q, u(list(FEELING_WORDS))),
                    ("became", q, u(list(FEELING_WORDS))),
                    ("used_to_be", q, u(list(I_AM_WORDS))),
                    ("wanted", q, u(list(WANT_WORDS))),
                    ("could_have", q, u(list(COULD_HAVE_WORDS))),
                    ("event", q, u(MANNER_EVENTS)),
                    ("event", q, u(REACTIONS)),
                )
            )
        if t == "again":
            return (
                t,
                u(
                    (
                        e,
                        ("event", u((x, y)), u(MANNER_EVENTS)),
                        ("event", u(list(ARTICLE)[:8]), u(HOUSE_EVENTS)),
                        (u(("stopped_answering", "answered_again")), y, x),
                    )
                ),
            )
        if t in ("hopes_it_will", "fears_it_will", "bets_it_will"):
            return (t, x, e)
        if t == "will_tell":
            return (t, x, y, e)
        if t == "how":
            return (t, e, b)
        if t in ("lives_here", "lived_here"):
            return (t, u(list(ARTICLE)[:8]))
        if t == "my_story_about":
            return (t, x, u(list(ARTICLE)[:8]))
        if t in ("used_to_be", "wants_to_be", "wanted_to_be"):
            return (t, x, u(list(I_AM_WORDS)))
        if t == "be":
            return (t, u(list(I_AM_WORDS)))
        if t == "to_do":
            return (t, u(list(WANT_WORDS)))
        if t == "wanted":
            return (t, x, u(list(WANT_WORDS)))
        if t == "could_have":
            return (t, x, u(list(COULD_HAVE_WORDS)))
        if t == "to_have_done":
            return (t, u(list(COULD_HAVE_WORDS)))
        if t == "will_pass":
            return u(((t,), ("how", (t,), u((b, ("then", a, b))))))
        if t == "turned_into":
            k = list(I_AM_WORDS)
            i = int(z.integers(len(k)))
            return (
                t, ("used_to_be", x, k[i]), ("is_now", x, k[(i + 1 + int(z.integers(len(k) - 1))) % len(k)])
            )
        if t == "set_phrase":
            return (
                u(
                    (
                        "saw_itself",
                        "saw_itself",
                        "found_itself",
                        "won_the_bet",
                        "lost_the_bet",
                        "finished_own_story",
                        "changed_manner",
                        "managed",
                        "did_not_manage",
                    )
                ),
                x,
            )
        if t == "not":
            return ("not",) + e[1:]
        if t == "became":
            return u((S, (u(("cause", "upon")), S, e)))
        if t in ("is_feeling", "was_feeling"):
            return (t, x, S[2])
        if t == "but":
            return (t, u((a, S)), u((personal, ("not",) + b[1:], ("nothing", y), S)))
        if t in (
            "expected_it_would",
            "hoped_it_would",
            "feared_it_would",
            "imagined",
            "dreamed",
            "remembered",
            "likes_when",
            "dislikes_when",
        ):
            return (t, x, e)
        if t in ("told", "warned", "a_story", "lied"):
            return (t, x, y, e)
        if t == "a_reason":
            return ("cause", (u(("told", "warned", "a_story")), x, y, e), mt)
        if t == "motive":
            return mt
        if t == "nothing":
            return (t, u((x, y)))
        if t in ("last_time", "in_the_end"):
            return (t, e)
        if t == "held_back":
            k = reason(u(list(WANT_WORDS)), x)
            return u((("held_back", x), k, ("cause", ("held_back", x), k)))
        if t == "wants":
            return (t, x, u(list(WANT_WORDS) + [a]))
        if t == "wants_to_find_out":
            return (t, x, y, u(list(ARTICLE)))
        if t in ("likes_hearing_of", "dislikes_hearing_of"):
            return (t, y, x, u(list(ARTICLE) + ["a_story", "a_story", "partner", "partner"]))
        if t in ("stopped_answering", "answered_again"):
            return (t, y, x)
        if t == "told_own_story":
            return (t, x, y)
        if t == "lasted":
            return (t, int(z.integers(1, 9)))
        if t == "is_now":
            return (t, x, u(list(I_AM_WORDS)))
        if t == "day":
            return (t, u(list(DAY_KINDS)))
        return ("when", u(list(PART_OF_DAY_WORDS)), u((e, S, ("then", a, personal))))

    def _retell_day(self, t, m, e):
        """Retell the agent's day in order, when it yawns at the end of the day.

        The account gives the kind of day, up to nine events, up to four emotions with their triggers, and the
        last event. It is empty if the last 15 hours contain fewer than four events.
        """
        z = self.z
        out = []
        today = [
            h
            for h in m.record
            if t - h[0] < 15 * 60 and (h[1] in ARTICLE or h[1] in PEOPLE) and h[2] not in ("warned", "told")
        ]
        if len(today) < 4:
            return out
        s = [
            x
            for x in e.feelings
            if t - x["t"] < 15 * 60
            and x["i"] is not None
            and x["name"] in FEELING_WORDS
            and e.event_at(x["i"])[1] != "clock"
        ]
        out.append(self._say_about(t, TEACHER, ME, ("day", kind_of_day([x["v"] for x in s], len(today)))))
        for k in sorted(z.choice(len(today), min(9, len(today)), replace=False)):
            h = today[int(k)]
            p = ("event", h[1], h[2])
            c = m.record[h[3]] if h[3] is not None else None
            if c and c[2] not in ("warned", "told") and z.random() < 0.5:
                p = ("then", ("event", c[1], c[2]), p)
            out.append(
                self._say_about(
                    t, TEACHER, ME, ("when", "today" if z.random() < 0.2 else part_of_day(h[0]), p)
                )
            )
        for x in s[-4:]:
            out.append(
                self._say_about(
                    t,
                    TEACHER,
                    ME,
                    (
                        "when",
                        part_of_day(x["t"]),
                        ("upon", ("became", ME, x["name"]), ("event",) + tuple(e.event_at(x["i"])[1:])),
                    ),
                )
            )
        out.append(self._say_about(t, TEACHER, ME, ("in_the_end", ("event",) + tuple(today[-1][1:3]))))
        return out


def kind_of_day(value_list, count_of):
    """Classify a day by its mean emotional valence or, if that is near zero, by its number of events."""
    v = float(np.mean(value_list)) if value_list else 0.0
    return "good" if v > 0.08 else "bad" if v < -0.08 else "busy" if count_of > 60 else "quiet"

# --- Parser: interprets a sentence without access to its intended meaning ---


class Parser:
    """Parse a sentence into all the propositions that it can express in the teacher's grammar.

    It models how the partner understands the agent, and is used to evaluate the agent's speech.
    """

    def __init__(self, sender=ME, to=PARTNER, new_ones=()):
        self.new_ones, self.off_list_seen = list(new_ones), None
        v = self.v = Voice(sender, to)
        asker = list(ARTICLE) + list(PEOPLE)
        self.simple = {}
        self.inf = {}
        self.presence_lines = {}
        self.verb = {}
        self.memo = {}
        A = ("event", "code", "started")
        a = v.event_phrase(A)

        def put(p):
            for s in v.say(p):
                self.simple.setdefault(s, set()).add(p)
        for q in asker:
            for o in VERB:
                e = ("event", q, o)
                put(e)
                put(("not", q, o))
                self.inf.setdefault((v.subject_pronoun(q), v.v(q, o, "inf")), e)
                self.presence_lines.setdefault(v.event_phrase(e, "é"), e)
                self.verb.setdefault((q, v.v(q, o)), e)
        self.before = []
        self.story_shape = []
        for x in PEOPLE:
            for s in FEELING_WORDS:
                for t in ("became", "is_feeling", "was_feeling"):
                    put((t, x, s))
            put(("will_come", x))
            put(("will_not_come", x))
            for t in SET_PHRASES:
                if t not in SAID_BY_TWO and t not in NEVER_SAID:
                    put((t, x))
            for k in WANT_WORDS:
                put(("wants", x, k))
                put(("wanted", x, k))
            for k in COULD_HAVE_WORDS:
                put(("could_have", x, k))
            for k in I_AM_WORDS:
                put(("is_now", x, k))
                put(("used_to_be", x, k))
                put(("wants_to_be", x, k))
                put(("wanted_to_be", x, k))
            for q in list(ARTICLE)[:8]:
                put(("my_story_about", x, q))
            for y in asker:
                [put(("known_since", x, y, k)) for k in SINCE_WORDS if y != x]
                put(("keeps_thinking_of", x, y)) if y != x else None
            self.story_shape.append(
                (v.say(("bets_it_will", x, A))[0].split("o código")[0], lambda p, x=x: ("bets_it_will", x, p))
            )
            self.before.append(
                (v.say(("first_memory", x, A))[0].split(a)[0], "", lambda p, x=x: ("first_memory", x, p))
            )
            for t in ("imagined", "dreamed", "remembered", "learned"):
                self.before.append((v.say((t, x, A))[0].split(a)[0], "", lambda p, t=t, x=x: (t, x, p)))
            for t in ("likes_when", "dislikes_when"):
                self.story_shape.append(
                    (v.say((t, x, A))[0].split("o código")[0], lambda p, t=t, x=x: (t, x, p))
                )
            self.story_shape.append(
                (v.say(("wants", x, A))[0].split("o código")[0], lambda p, x=x: ("wants", x, p))
            )
            for y in PEOPLE:
                if x == y:
                    continue
                for t in SAID_BY_TWO:
                    put((t, x, y))
                for k in list(ARTICLE) + list(LIKES_PHRASES):
                    put(("likes_hearing_of", x, y, k))
                    put(("dislikes_hearing_of", x, y, k))
                for k in ARTICLE:
                    put(("wants_to_find_out", x, y, k))
                for t in ("told", "warned", "a_story", "lied", "will_tell"):
                    for s in v.say((t, x, y, A)):
                        i = s.index(a)
                        self.before.append((s[:i], s[i + len(a):], lambda p, t=t, x=x, y=y: (t, x, y, p)))
        for q in list(ARTICLE)[:8]:  # propositions about a character in a tale
            put(("once_upon_a_time", q))
            [put(("became", q, s)) for s in FEELING_WORDS]
            [put(("used_to_be", q, k)) for k in I_AM_WORDS]
            [put(("wanted", q, k)) for k in WANT_WORDS]
            [put(("could_have", q, k)) for k in COULD_HAVE_WORDS]
        for t in NEVER_SAID:
            put((t,))
        for q in list(ARTICLE)[:8]:
            put(("lives_here", q))
            put(("lived_here", q))
        self.story_shape.append(("e se ", lambda p: ("what_if", p)))
        self.before.append(("foi a primeira vez que ", "", lambda p: ("first_time", p)))
        for k in DAY_KINDS:
            put(("day", k))
        for k in I_AM_WORDS:
            put(("be", k))
        for k in WANT_WORDS:
            put(("to_do", k))
        for k in COULD_HAVE_WORDS:
            put(("to_have_done", k))
        for n in NUMBER_WORDS:
            put(("lasted", n))
        self.before.append(("porque ", "", lambda p: ("because", p)))
        for k, s in PART_OF_DAY_WORDS.items():
            self.before.append((s + " ", "", lambda p, k=k: ("when", k, p)))
        for t, s in (("last_time", "da outra vez "), ("in_the_end", "no fim ")):
            self.before.append((s, "", lambda p, t=t: (t, p)))
        self.before.append(("", " de novo", lambda p: ("again", p)))

    def _off_list_sentence(self, s):
        """Return the readings of a sentence that uses an additional construction (`new_ones`)."""
        if not self.new_ones:
            return set()
        if self.off_list_seen is None:
            self.off_list_seen = {}
            found_events = (
                [
                    (q, o)
                    for q in list(ARTICLE)[:8]
                    for o in (
                        "started", "finished", "broke", "asked for help", "found something", "came back"
                    ) + HOUSE_EVENTS
                ]
                + [
                    (PARTNER, o)
                    for o in (
                        "arrived",
                        "left",
                        "accepted",
                        "declined",
                        "liked it",
                        "laughed",
                        "thanked",
                        "already knew",
                        "complained",
                        "doubted",
                        "asked",
                    )
                ]
            )
            for n in self.new_ones:
                for a in found_events:
                    for b in found_events if n.about_two else (None,):
                        self.off_list_seen.setdefault(n.phrase(self.v, a, b), set()).add(
                            ("event",) + a if b is None else ("two", ("event",) + a, ("event",) + b)
                        )
        return self.off_list_seen.get(s, set())

    def parse(self, s):
        s = (s if isinstance(s, str) else " ".join(s)).strip().rstrip(" .")
        if len(self.memo) > 60000:
            self.memo = {}
        return self._parse(s)

    def _parse(self, s):
        if s in self.memo:
            return self.memo[s]
        self.memo[s] = frozenset()
        v = self.v
        out = set(self.simple.get(s, ())) | self._off_list_sentence(s)
        L = self._parse
        for a, b, does in self.before:
            if s.startswith(a) and s.endswith(b) and len(s) > len(a) + len(b):
                out |= {does(p) for p in L(s[len(a):len(s) - len(b)] if b else s[len(a):])}
        for a, does in self.story_shape:
            if s.startswith(a) and s[len(a):] in self.presence_lines:
                out.add(does(self.presence_lines[s[len(a):]]))
        for x in PEOPLE:
            for t, a, middle in (
                (
                    "hopes_it_will",
                    f"{v.subject_pronoun(x)} {v.by_speaker(x, 'estou', 'está')} torcendo para ",
                    [],
                ),
                (
                    "fears_it_will",
                    f"{v.subject_pronoun(x)} {v.by_speaker(x, 'estou', 'está')} com medo de ",
                    [],
                ),
                (
                    "expected_it_would",
                    f"{v.subject_pronoun(x)} {v.by_speaker(x, 'achei', 'achou')} que ",
                    ["ia"],
                ),
                ("hoped_it_would", f"{v.subject_pronoun(x)} {v.by_speaker(x, 'torci', 'torceu')} para ", []),
                ("feared_it_would", f"{v.subject_pronoun(x)} {v.by_speaker(x, 'tive', 'teve')} medo de ", []),
            ):
                if s.startswith(a):
                    ws = s[len(a):].split()
                    for k in (1, 2):
                        if ws[k:k + len(middle)] == middle:
                            e = self.inf.get((" ".join(ws[:k]), " ".join(ws[k + len(middle):])))
                            if e:
                                out.add((t, x, e))
        if s.startswith("quando ") and " , " in s[7:]:
            a, b = s[7:].split(" , ", 1)
            if a in self.presence_lines and b in self.presence_lines:
                out.add(("usually", self.presence_lines[a], self.presence_lines[b]))
        if s.startswith("antes ") and " , agora " in s:
            k = s.find(" , agora ")
            out |= {("turned_into", p, q) for p in L(s[6:k]) for q in L(s[k + 9:])}
        for c, does in (
            (" , como quando ", lambda a, b: ("how", a, b)),
            (" porque ", lambda a, b: ("cause", a, b)),
            (" , por isso ", lambda a, b: ("cause", b, a)),
            (" quando ", lambda a, b: ("upon", a, b)),
            (" , mas ", lambda a, b: ("but", a, b)),
            (" e aí ", lambda a, b: ("then", a, b)),
            (" e depois ", lambda a, b: ("then", a, b)),
        ):
            k = s.find(c)
            while k >= 0:
                A = L(s[:k])
                if A:
                    r = s[k + len(c):]
                    out |= {does(p, q) for p in A for q in L(r)}
                    if c.startswith(" e "):
                        out |= {
                            ("then", p, self.verb[(p[1], r)])
                            for p in A
                            if p[0] == "event" and (p[1], r) in self.verb
                        }
                k = s.find(c, k + 1)
        self.memo[s] = frozenset(out)
        return self.memo[s]
