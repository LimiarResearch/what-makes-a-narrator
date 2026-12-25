"""Evaluate the control program (chronicler.py) on the fourteen criteria of the version 7 protocol.

The chronicler takes the place of the agent in the ordered life, in the same twelve environments, with the
same measures and thresholds. The evaluation was added after the agent had missed the main criterion of that
protocol by one life (Appendix B of the paper), to test whether the criteria separate a narrator from a
program written to resemble one.

Usage: exp_chronicler_exam.py seed [days] [acts]          -> one json line, as exp_order.py seed whole
       exp_chronicler_exam.py judge folder [numbers.json]    the criteria that each life meets; the number of
                                                             lives that meet them all is added to the file
"""
import glob, json, os, sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import exp_order as O, narrator as N


def judge(folder, numbers=None):
    lives = [
        json.loads([l for l in open(f, encoding="utf-8") if l.startswith("{")][-1])
        for f in sorted(glob.glob(os.path.join(folder, "*.json")))
    ]
    has = O.parts(lives)
    for r, parts in zip(lives, has):
        missing = [k for k, there in parts.items() if not there]
        print(
            f"  {r['s']}: {sum(parts.values())} of {len(parts)} criteria met; not met: "
            f"{', '.join(missing) or 'none'}"
        )
    together = sum(all(parts.values()) for parts in has)
    print(f"  lives that meet all the criteria: {together} of {len(has)}")
    if numbers:
        kept = json.load(open(numbers, encoding="utf-8")) if os.path.exists(numbers) else {}
        kept["exam.chronicler"] = [together, len(has)]
        json.dump(kept, open(numbers, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "judge":
        judge(*sys.argv[2:4])
    else:
        import chronicler
        O.Watched = N.Narrator = chronicler.Chronicler
        days, acts = (int(sys.argv[k]) if len(sys.argv) > k else d for k, d in ((2, 42), (3, 16)))
        print(json.dumps(O.measure(int(sys.argv[1]), "whole", days, acts), ensure_ascii=False, default=float))
