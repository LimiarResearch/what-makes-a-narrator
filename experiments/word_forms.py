"""Count the word forms that the agent produces without having heard them.

When the agent needs a form that it has not heard, it derives one by analogy with those that it has: from
"terminou, terminar" (finished, to finish) and "quebrou" (broke) it makes "quebrar" (to break). The analogy is
part of the program (`language.py`); the words that come out of it are not. Some are right. In others a verb is
conjugated like another one, as children do: "mintei" for "menti" (I lied).

  recorded   words thought or said in the recorded lives of the complete agent that are not in the grammar with
             which the teacher and the partner speak, so that nobody can have said them to the agent. The output
             has every form, how often and in how many lives it occurs, the first time that it occurs, with its
             sentence, and the forms of each life.
  asked      one life of the language test (exp_language.py, condition "full"), run again with the same seed.
             At each age, which of the 250 requested sentences contain a form that the agent has not heard in
             its life, and whether they are right. It also returns the words heard that are not in the grammar
             as `recorded` reads it, which must be none.
  summary    the numbers of the paper, from the outputs of the other two

This analysis is exploratory: it was made after the results of the paper were known. It shows that the agent
produces new forms, and not that it has learned a rule of conjugation.

Usage:
  word_forms.py recorded results recorded.json
  word_forms.py asked seed                                                one JSON line
  word_forms.py summary recorded.json asked_folder word_forms_numbers.json
"""

import ast, collections, gzip, json, os, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path[:0] = [HERE, ROOT]

WORD = re.compile(r"[a-zà-ÿ]+")
# Files that hold the grammar and the words of the environment.
SPOKEN_FROM = ("teacher.py", "world.py", "workshop.py", "recorded_names.py")
# Folders with the raw records of the complete agent (whole_*), one life per environment.
LIVES = ("four-comparisons", "autobiography", "order-of-life")


def words_of_the_grammar():
    """Return every word written in the grammar of the teacher and in the environment."""
    words = set()
    for name in SPOKEN_FROM:
        with open(os.path.join(ROOT, name), encoding="utf-8") as f:
            for node in ast.walk(ast.parse(f.read())):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    words |= set(WORD.findall(node.value.lower()))
    return words


def forms_in_a_life(path, known):
    """Return the number of words of a life, and {form outside the grammar: [times, first day, first sentence]}.

    The words are those of its thoughts, the last field of each entry of "mind". What it says is one of them.
    """
    with gzip.open(path, "rt", encoding="utf-8") as f:
        mind = json.load(f)["mind"]
    total, forms = 0, {}
    for minute, *_, sentence in mind:
        if not isinstance(sentence, str):
            continue
        words = WORD.findall(sentence.lower())
        total += len(words)
        for w in words:
            if w not in known:
                forms.setdefault(w, [0, int(minute // 1440), sentence])[0] += 1
    return total, forms


def recorded(results):
    """Find the forms outside the grammar in the recorded lives of the complete agent."""
    known, lives, forms = words_of_the_grammar(), {}, {}
    for folder in LIVES:
        raw = os.path.join(results, folder, "raw")
        for name in sorted(f for f in os.listdir(raw) if f.startswith("whole_")):
            seed = name.split(".")[0].split("_")[1]
            total, found = forms_in_a_life(os.path.join(raw, name), known)
            lives[seed] = {
                "record": f"{folder}/raw/{name}",
                "words": total,
                "forms": {w: {"times": n, "first day": day} for w, (n, day, _) in sorted(found.items())},
            }
            for w, (n, day, sentence) in found.items():
                form = forms.setdefault(w, {"times": 0, "lives": 0, "first": None})
                form["times"] += n
                form["lives"] += 1
                if form["first"] is None or day < form["first"]["day"]:
                    form["first"] = {"day": day, "life": seed, "sentence": sentence}
    by_frequency = sorted(forms.items(), key=lambda x: (-x[1]["lives"], -x[1]["times"], x[0]))
    return {"lives": lives, "forms": dict(by_frequency)}


def asked(seed):
    """Run a life of the language test, and return the requested sentences that contain a form never heard."""
    import exp_language as test, teacher

    ages, outside, known, measure = {}, set(), words_of_the_grammar(), test.language_test

    def with_forms(agent, z, heard_sentences, n=250):
        heard = {w for sentence in heard_sentences for w in sentence.split()}
        outside.update(w for w in heard if WORD.fullmatch(w) and w not in known)
        said, say = [], agent.say

        def recorded_say(proposition, *nested):
            words = say(proposition, *nested)
            if not nested:  # a requested sentence, and not a part of one
                said.append((proposition, words))
            return words

        agent.say = recorded_say
        try:
            result = measure(agent, z, heard_sentences, n)
        finally:
            del agent.say
        parser, new = teacher.Parser(), []
        for proposition, words in said:
            forms = [w for w in words or () if w not in heard]
            if forms:
                sentence = " ".join(words)
                new.append({"forms": forms, "sentence": sentence, "right": proposition in parser.parse(sentence)})
        ages[agent.t // 1440] = {"says": result[0], "words heard": len(heard), "with a new form": new}
        return result

    test.language_test = with_forms
    test.measure(seed, 28, "full")
    return {"s": seed, "ages": ages, "heard outside the grammar": sorted(outside)}


def summary(lives, folder):
    """Return the numbers of the paper."""
    per_life = [len(x["forms"]) for x in lives["lives"].values()]
    times = sum(form["times"] for form in lives["forms"].values())
    runs = []
    for name in sorted(os.listdir(folder)):
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            runs.append(json.loads([line for line in f if line.startswith("{")][-1]))
    ages = {}
    for age in runs[0]["ages"]:
        at_age = [r["ages"][age] for r in runs]
        new = [x["right"] for a in at_age for x in a["with a new form"]]
        ages[age] = {"asked": sum(a["says"]["n"] for a in at_age), "with a new form": len(new), "right": sum(new)}
    return {
        "lives": len(per_life),
        "lives with a form": sum(n > 0 for n in per_life),
        "forms": len(lives["forms"]),
        "forms per life": [statistics.median(per_life), min(per_life), max(per_life)],
        "share of the words": times / sum(x["words"] for x in lives["lives"].values()),
        "asked": {k: sum(x[k] for x in ages.values()) for k in ("asked", "with a new form", "right")},
        "asked, by age": ages,
        "asked lives": len(runs),
        "heard outside the grammar": sorted({w for r in runs for w in r["heard outside the grammar"]}),
    }


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    if command == "asked":
        print(json.dumps(asked(int(rest[0])), ensure_ascii=False))
    else:
        if command == "recorded":
            result = recorded(rest[0])
        else:
            with open(rest[0], encoding="utf-8") as f:
                result = summary(json.load(f), rest[1])
        with open(rest[-1], "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        print({k: len(v) for k, v in result.items()} if command == "recorded" else json.dumps(result, ensure_ascii=False))
