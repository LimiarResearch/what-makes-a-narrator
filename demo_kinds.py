"""Run one life in which the agent has to discover kinds of utterance that it was not given.

The teacher uses six ways of commenting on events that are not in the agent's inventory, each only when its
condition holds, and three ornaments used at random. The agent is not told that they are kinds of statement,
nor when they apply. The six kinds were written by a language model that was not told how the agent learns
(experiments/outside_kinds.py).

For each kind, the program prints the condition with which it was defined, the condition found by the agent,
and how often the agent used the kind when its condition held, in thought or aloud, over the last seven days.
The output is one unselected run. The paper reports no number about these kinds; their measurements are in
results/held-out/hidden_kinds.

Usage:
    python demo_kinds.py [seed] [days]          two minutes
"""

import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments"))
import exp_new_kinds as X
from paper_numbers import KINDS_IN_ENGLISH


def main(seed=605, days=28):
    planted = X.draw_kinds(seed)
    author_says = {k.unit_name: getattr(k, "rule", "") for k in planted}
    print(f"Running {days} days with a teacher that uses six kinds unknown to the agent...", flush=True)
    kinds = X.measure(seed, days, planted)["new_kinds"]
    for k in kinds:
        if k["chance"]:
            continue
        print(f"\n{KINDS_IN_ENGLISH[k['name']]}   (Portuguese: {k['name']}; heard {k['was_told']} times)")
        print(f"  condition of use, as defined: {author_says[k['name']]}")
        if not k["found something"]:
            print("  condition found by the agent: none")
            continue
        condition, _, _ = max(k["conditions"], key=lambda c: c[2])
        print(f"  condition found by the agent, on night {k['night']}: {condition}")
        right, times = k.get("used", (0, 0))
        used = f"{times} time{'' if times == 1 else 's'}"
        print(f"  used by the agent {used} in the last seven days, {right} of them when the condition held")
        for sentence in k.get("sentences", []):
            print(f"      {sentence}")
    ornaments = [k for k in kinds if k["chance"]]
    print(f"\nOrnaments taken for kinds: {sum(k['found something'] > 0 for k in ornaments)} of {len(ornaments)}")


if __name__ == "__main__":
    main(*(int(x) for x in sys.argv[1:3]))
