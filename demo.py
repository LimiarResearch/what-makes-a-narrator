"""Run the complete agent and an ablated copy side by side, and print their thoughts and answers.

The two lives have the same seed and the same number of days. The copy lacks one group of components, one
order of events or the closed loop. For each life, the program prints:

  - half an hour of the stream of thought on the last morning, from ten o'clock, with the transition that led
    from one thought to the next and the place of each thought (see experiments/exp_stream.py);
  - the answers at noon of that day to three questions: who the agent is, what its life has been, and why it
    made its last utterance.

The agent hears and speaks Portuguese. The English line under each sentence is a literal gloss, which is not
available to the agent. The output is one unselected example: the numbers of the paper come from the programs
listed in the README.

Usage:
    python demo.py [what the copy lacks] [seed] [days]        two or three minutes

What the copy lacks is a condition of experiments/exp_order.py, `outward_only` by default:
  words, scene, hours, days    one order of events is shuffled
  everything                   all the orders are shuffled
  void                         nothing ever happens
  open_loop                    the witness: it receives everything that another agent receives, and nothing
                               that it does reaches the environment
  outward_only, no_ideas, no_story, no_routines, no_feeling
                               a group of components is switched off: the inward senses and the self-model,
                               the imagination, the story, the routines, or the appraisal
"""

import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "experiments"))
STEPS = {
    "why": "why?", "and after that": "and then?", "as when": "as when?", "what_if": "what if?", "and_then": "what if?",
    "part of what": "part of what?", "how was it": "how was it?",
}
QUESTIONS = {
    "quem é você ?": "Who are you?",
    "me conta a sua vida ?": "Tell me your life.",
    "por que você fez isso ?": "Why did you say that? (about its last utterance)",
}


def one_life(lack, seed, days):
    """Simulate one of the two lives and print its report."""
    import exp_deletion as X, exp_order as O, teacher as P, world as M
    from exp_stream import THE_WORLD, where_it_is
    from gloss import gloss
    broken, switched_off = O.LACKS[lack] if lack in O.LACKS else (O.BREAKS[lack], ())
    parser = P.Parser(M.ME, M.PARTNER)
    morning, noon = (days - 1) * M.DAY + 10 * 60, (days - 1) * M.DAY + 12 * 60

    def show(p, words, indent):
        print(f"{indent}{' '.join(words).replace(' ,', ',').replace(' :', ':')}")
        print(
            f"{indent}    ("
            f"{gloss(p) if p in parser.parse(words) else 'does not express the intended content'})"
        )

    def at_noon(t, m, e):
        """Print the report at noon of the last day. The questions go to copies; the life is unaffected."""
        THE_WORLD["m"] = m
        if t != noon:
            return
        print("  Stream of thought, half an hour from ten in the morning of the last day:")
        thoughts = [f for f in e.diary if morning <= f[0] < morning + 30]
        for at, kind, of, step, *_, n, _ in thoughts:
            if n is not None:
                came = STEPS.get(step, step) if step else ""
                print(f"    {int(at) % 1440 // 60}:{int(at) % 60:02d}  {came:15s} [{where_it_is(kind, of)}]")
                _, _, p, words = e.inside[n]
                show(p, words, "           ")
        mute = sum(f[6] is None for f in thoughts)
        print(f"    ({len(thoughts)} thoughts, {mute} of them without words)")
        saved = O.store(m, e)
        for question, in_english in QUESTIONS.items():
            print(f"  {in_english}")
            _, answer = X.identical_copy(saved, parser)[1].answer(question.split())
            for p, words in answer:
                show(p, words, "    ")
            if not answer:
                print("    (no answer)")
    O.simulate_life(seed, days, broken, at_noon, O.Watched(seed + O.ANOTHER_SEED * (lack == "open_loop"), switched_off))


def main(lack="outward_only", seed="605", days="21"):
    command = [sys.executable, os.path.abspath(__file__), "one"]
    names = {"whole": "COMPLETE AGENT, ordered life", lack: f"ABLATED COPY: {lack.replace('_', ' ')}"}
    print(f"Running two lives of {days} days in parallel...", flush=True)
    settings = dict(os.environ, PYTHONUTF8="1", PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1")
    lives = {k: subprocess.Popen(command + [k, seed, days], stdout=subprocess.PIPE, env=settings) for k in names}
    for k, title in names.items():
        print(f"\n{title}\n" + lives[k].communicate()[0].decode("utf-8"), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["one"]:
        one_life(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        main(*sys.argv[1:4])
