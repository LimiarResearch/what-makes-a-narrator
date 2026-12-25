"""Record the life stories of the out-of-the-void condition, in the format of exp_four.py.

Runs `exp_four.py seed condition telling` on a life of 84 days: six weeks in which nothing happens, followed
by the usual six weeks in the environment. The descriptive statistics are computed from day 56 on.

Usage: exp_out_of_the_void.py seed     -> one line of json
"""
import json, os, sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import exp_order as O, exp_four as Q

Q.DAYS, O.SINCE_WORDS = 84, 56 * O.D

if __name__ == "__main__":
    print(json.dumps(Q.measure(int(sys.argv[1]), "out_of_the_void", "telling"), ensure_ascii=False, default=float))
