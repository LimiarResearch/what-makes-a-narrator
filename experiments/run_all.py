"""Run the experiments on the earlier versions of the agent and evaluate their criteria.

Each life runs in a process of its own at low priority, three at a time by default, and leaves one JSON file
in the results folder. A life whose file already exists is not run again. After the runs, the criteria of the
protocols are evaluated on the results in the folder. The commands of earlier versions select the seeds and
the conditions used then; the lives always use the agent of this repository.

Usage:
  run_all.py command folder [processes]
  run_all.py rehearsal folder [processes] [first]
  run_all.py judge folder

Commands, with the first seed of each (the seeds advance in steps of two):

  earlier             criteria 1 to 11, on the seeds of an earlier protocol (755)
  held-out            the experiments of version 3, on seeds whose results were inspected once (795; new
                      kinds, 801); it also runs the next four commands
  to-whom             first complement of held-out: from whom the agent learns "I" and "you" (795)
  more                second complement of held-out: deletion of every episode, learners with the same
                      information as the agent, origin of the causes given for internal states, and false
                      causal links (795)
  exploration         the component that lets the agent say that it wanted to experiment (849)
  order               the same life with one order undone (873)
  thesis              main experiment of version 7: the whole agent and its ablations, fourteen conditions in
                      all, the agent that leaves the void, and the twin (1041)
  faculties           each faculty evaluated separately with the same agent, on seeds that `thesis` does not
                      use (1065)
  ages                the lives of the whole agent of `thesis`, at one, two and three weeks (1041)
  thesis-6            the main experiment of version 6, in which the partner received more than the words and
                      reacted only to the agent (993)
  faculties-6         `faculties` for version 6 (993)
  ages-6              `ages` for version 6 (993)
  thesis-before       main experiment of version 4, with ten conditions (897)
  faculties-before    each faculty evaluated separately; never run (897)
  ages-before         `ages` on the seeds of `thesis-before` (897)
  thesis-interrupted  main experiment of version 5, which had an initial guess about the partner; stopped at
                      23 lives and never evaluated (945)
  rehearsal           development runs, fewer of each, which do not count as evidence; `first` is the first
                      seed (625 by default)
  judge               only evaluate the criteria on the results already in the folder
"""

import collections, glob, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from exp_order import LACKS, PARTS, BREAKS

odd = lambda a, n: [a + 2 * k for k in range(n)]
COMPONENTS = ("memory", "appraisal", "imagination", "story", "routines", "regimes", "self_model")
TWO_SILENCES, ONE_SILENCE = '{"deaf_phases":[[14,18],[28,32]]}', '{"deaf_phases":[[28,32]]}'


def what_to_run(start, n):
    """Return the runs for criteria 1 to 11 as (folder, script, seed, other arguments), slowest first.

    `n` maps each experiment to its number of runs.
    """
    q = (
        [("turning_point", "exp_turning_point", s, ["28", "5"]) for s in odd(start, n["turning_point"])]
        + [("fork", "exp_fork", s, ["27"]) for s in odd(start, n["fork"])]
        + [("deletion", "exp_deletion", s, ["28", "36"]) for s in odd(start, n["deletion"])]
    )
    q += (
        [("other_self", "exp_self_model", s, ["27"]) for s in odd(start, n["other_self"])]
        + [("life_story", "exp_life_story", s, ["56"]) for s in odd(start, n["life_story"])]
        + [("choice", "exp_choice", s, ["28"]) for s in odd(start, n["choice"])]
        + [("causes", "exp_reasons", s, ["28"]) for s in odd(start, n["causes"])]
    )
    q += [
        (p, "exp_run", s, ["34", "full", j])
        for p, j in (("two_silences", TWO_SILENCES), ("one_silence", ONE_SILENCE))
        for s in odd(start, n["silence"])
    ]
    return (
        q
        + [
            (os.path.join("without", o), "exp_choice", s, ["28", o])
            for o in COMPONENTS
            for s in odd(start, n["components"])
        ]
    )
# The two Hawkes-process baselines, with the settings tuned on six development runs, and the assisted one with
# the settings that find the most causes.
CLASSIC, ASSISTED, CAUSES_ONLY = (
    ("hawkes", 0, 30, 256), ("assisted hawkes", 0, 100, 16384), ("assisted hawkes", 0, 30, 0.25)
)
LANGUAGE_ARMS, REMOVED = ("full", "given", "no_conversation", "shuffled"), "kind:cause,kind:then,kind:usually"
TO_WHOM_ARMS = ("overhears", "two_speak_to_it", "one_speaks_to_it")


def what_to_run_full(start, n, first_kinds_seed):
    """Return the runs that the held-out evaluation adds to those of criteria 1 to 11.

    `first_kinds_seed` is the first seed of the experiments on new kinds.
    """
    q = (
        [("interoception", "exp_inner_reasons", s, ["28"]) for s in odd(start, n["interoception"])]
        + [
            ("new_kinds", "exp_new_kinds", s, ["28", "outside", "draw"])
            for s in odd(first_kinds_seed, n["new_kinds"])
        ]
        + [
            ("new_kinds_off", "exp_new_kinds", s, ["28", "outside", "draw", "new_kinds"])
            for s in odd(first_kinds_seed, n["new_kinds"])
        ]
    )
    q += (
        [
            ("hidden_kinds", "exp_new_kinds", s, ["28", "hidden", "porque", REMOVED])
            for s in odd(first_kinds_seed, n["hidden_kinds"])
        ]
        + [
            (os.path.join("language", b), "exp_language", s, ["28", b])
            for b in LANGUAGE_ARMS
            for s in odd(start, n["language"])
        ]
        + [
            (os.path.join("language", "school"), "exp_language", s, ["28", "school"])
            for s in odd(start, n["school"])
        ]
    )
    q += (
        [
            (
                "baselines",
                "exp_hawkes",
                s,
                ["28"] + [",".join(map(str, g)) for g in (CLASSIC, ASSISTED, CAUSES_ONLY)],
            )
            for s in odd(start, n["baselines"])
        ]
        + [("memory_span", "exp_memory_span", s, ["28"]) for s in odd(start, n["memory_span"])]
    )
    return (
        q
        + [
            (os.path.join("without", o), "exp_choice", s, ["28", o])
            for o in ("interoception", "new_kinds")
            for s in odd(start, n["components"])
        ]
    )


def what_to_run_to_whom(start, n):
    """Return the runs of the first complement of the held-out evaluation (exp_overheard.py).

    The teaching is the same in three conditions: the teacher and the partner talk to each other near the
    agent, both talk to the agent, or only the teacher does.
    """
    return [
        (os.path.join("who_to_whom", b), "exp_overheard", s, ["28", b])
        for b in TO_WHOM_ARMS
        for s in odd(start, n)
    ]
# Alternative learners for the choice, with the best settings on six development runs (exp_fair_choice.py
# tune).
FAIR_SETTINGS = {
    "ridge": [["times", 30]],
    "ridge from the prior": [["times", 100]],
    "logistic": [["times", 10]],
    "nearest": [[4, 10]],
    "nearest from the prior": [[8, 10]],
}


def what_to_run_more(start, n=12):
    """Return the runs of the second complement of the held-out evaluation.

    They delete every episode in turn, trace the origin of the causes given for internal states, compare the
    agent with learners that have the same information, and check the learned causal links.
    """
    q = (
        [("every_episode", "exp_every_deletion", s, ["28", "36"]) for s in odd(start, n)]
        + [("where_from", "exp_where_from", s, ["28"]) for s in odd(start, n)]
    )
    return (
        q
        + [
            ("fair_choice", "exp_fair_choice", s, ["28", json.dumps(FAIR_SETTINGS, ensure_ascii=False)])
            for s in odd(start, 20)
        ]
        + [("learner", "exp_causes", s, ["28"]) for s in odd(start, n)]
    )


def what_to_run_exploration(start, n=12):
    """Return the runs that test whether the agent identifies its own exploratory utterances."""
    return [("exploration", "exp_exploration", s, ["28", "36"]) for s in odd(start, n)]


WORLDS = WHOLE, WORDS, SCENE, HOURS, DAYS, EVERYTHING = tuple(
    b for b in BREAKS if b not in ("house", "answers", "history", "history_and_words")
)
HOUSE, ANSWERS = "house", "answers"


def what_to_run_order(start, n=12):
    """Return the runs of the same life with one order undone.

    The conditions are the unchanged life; the life without the order of the words in a sentence, of the
    sentence and its scene, of the hours, or of the days; and the life without any of the four.
    """
    return [
        (os.path.join("order", b), "exp_order", s, [b, "42", "20"]) for s in odd(start, n) for b in WORLDS
    ]


OPEN_LOOP, VOID, OUT_OF_THE_VOID, OUTWARD_ONLY, NO_IDEAS, NO_STORY, NO_ROUTINES, NO_FEELING = tuple(LACKS)
COPIES = (OPEN_LOOP, OUTWARD_ONLY, NO_IDEAS, NO_STORY)
CONDITIONS = WORLDS + COPIES
# Conditions named by the thesis and, for comparison, conditions that it does not name.
OF_THE_THESIS = WORLDS + (VOID,) + COPIES
NOT_NAMED = (NO_ROUTINES, NO_FEELING)
# Version 7: the order of the hours is split into that of the events of the services and that of the partner's
# reactions.
OF_THE_THESIS_NOW = (WHOLE, WORDS, SCENE, HOUSE, ANSWERS, DAYS, EVERYTHING, VOID) + COPIES


def runs_of_the_thirteen(start, n=12):
    """Return the runs of the main experiment of versions 5 and 6, with thirteen conditions.

    The runs include the agent that leaves the void for the environment, and the twin.
    """
    return (
        [
            (os.path.join("thesis", b), "exp_order", s, [b, "42", "16"])
            for s in odd(start, n)
            for b in OF_THE_THESIS + NOT_NAMED
        ]
        + [(OUT_OF_THE_VOID, "exp_order", s, [OUT_OF_THE_VOID, "84", "16", "56"]) for s in odd(start, n)]
        + [("twin", "exp_twin", s, ["21"]) for s in odd(start, n)]
    )


def what_runs_thesis_now(start, n=12):
    """Return the runs of the main experiment of version 7, with fourteen conditions.

    In this version only the words of the agent reach the partner, who also reacts to the teacher. The runs
    include the agent that leaves the void for the environment, and the twin.
    """
    return (
        [
            (os.path.join("thesis", b), "exp_order", s, [b, "42", "16"])
            for s in odd(start, n)
            for b in OF_THE_THESIS_NOW + NOT_NAMED
        ]
        + [(OUT_OF_THE_VOID, "exp_order", s, [OUT_OF_THE_VOID, "84", "16", "56"]) for s in odd(start, n)]
        + [("twin", "exp_twin", s, ["21"]) for s in odd(start, n)]
    )


def what_to_run_thesis(start, n=12):
    """Return the runs of the main experiment of version 4, with ten conditions, ordered by seed.

    The conditions are the whole agent in the ordered life, and the same agent with one of the orders or all
    of them undone, with the loop open, or without one of its components.
    """
    return [
        (os.path.join("thesis", b), "exp_order", s, [b, "42", "16"])
        for s in odd(start, n)
        for b in CONDITIONS
    ]


def what_runs_ages(start, n=12):
    """Return the runs of the whole agent in its ordered life at one, two and three weeks.

    Up to day 21 these are the same lives, minute by minute, as those of the main experiment on the same
    seeds. They show which parts are already present at each age.
    """
    return [
        (os.path.join("ages", str(days)), "exp_order", s, [WHOLE, str(days), "16", str(since)])
        for s in odd(start, n)
        for days, since in AGES
    ]


AGES = ((7, 0), (14, 0), (21, 7))  # (length of the life in days, first day of the measures)


def what_to_run_faculties(start, in_all=12):
    """Return the runs that evaluate each faculty separately.

    These are the experiments of the earlier versions, repeated with the agent of the main experiment.
    `in_all` is the number of lives in which every episode is deleted, one at a time.
    """
    q = (
        what_to_run(
            start,
            dict(
                turning_point=20,
                fork=12,
                deletion=12,
                other_self=12,
                life_story=12,
                choice=20,
                causes=12,
                silence=0,
                components=0,
            ),
        )
        + what_to_run_full(
            start,
            dict(
                interoception=12,
                new_kinds=24,
                hidden_kinds=12,
                language=12,
                school=0,
                baselines=12,
                memory_span=0,
                components=0,
            ),
            start,
        )
        + what_to_run_to_whom(start, 12)
    )
    return (
        [("stretch", "exp_stream", start, ["stretch", "35", "600", "660"])]
        + [("utterances", "exp_utterances", s, ["28"]) for s in odd(start, 20)]
        + [("every_episode", "exp_every_deletion", s, ["28", "24"]) for s in odd(start, in_all)]
        + q
        + [x for x in what_to_run_more(start) if x[0] != "every_episode"]
    )


def run_queue(queue_items, folder, k=3):
    env = dict(
        os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0"
    )
    low_priority = {"creationflags": 0x4000} if os.name == "nt" else {"preexec_fn": lambda: os.nice(10)}

    def one(x):
        place, measure_name, s, remainder = x
        d = os.path.join(folder, place)
        os.makedirs(d, exist_ok=True)
        f = os.path.join(d, f"{s}.json")
        if os.path.exists(f):
            return
        r = subprocess.run(
            [sys.executable, os.path.join(HERE, measure_name + ".py"), str(s)] + remainder,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            stdin=subprocess.DEVNULL,
            **low_priority,
        )
        ls = [l for l in r.stdout.splitlines() if l.startswith("{")]
        os.makedirs(d, exist_ok=True)  # the empty folder may have been removed during the run
        if ls:
            open(f + ".tmp", "w", encoding="utf-8", newline="\n").write(ls[-1] + "\n")
            os.replace(f + ".tmp", f)
        else:
            open(f[:-5] + ".err", "w", encoding="utf-8").write(r.stderr)
        print(place, s, "done" if ls else "FAILED: " + r.stderr.strip()[-200:], flush=True)
    with ThreadPoolExecutor(k) as P:
        list(P.map(one, queue_items))

# --- Evaluation ---

# Each criterion is a function of the results folder that returns (met, result, required). `met` is None if
# there are too few cases to decide. Functions without a criterion return only the text of the result.


# Results sorted by the number of the seed: 993 comes before 1001.
def load(folder, place):
    return [
        json.loads(open(f, encoding="utf-8").readline())
        for f in sorted(
            glob.glob(os.path.join(folder, place, "*.json")), key=lambda f: (len(os.path.basename(f)), f)
        )
    ]


mean_of = lambda v: float(np.mean([x for x in v if x is not None])) if len(v) else float("nan")
# Whether the bootstrap interval is corrected for small samples. Set for version 7; the earlier versions keep
# the interval with which they were first evaluated.
TRUE_INTERVAL = {"on": False}


def cut_points(n):
    """Return the percentiles of the bootstrap distribution that bound a 95% interval for `n` lives.

    Resampling the same lives varies less than sampling new ones: with twelve lives, the interval between the
    2.5% and 97.5% percentiles covers 92%. The corrected percentiles give, for a mean, the interval of
    Student's t (Hesterberg, 2015). They are used only if TRUE_INTERVAL is on.
    """
    if not TRUE_INTERVAL["on"]:
        return 2.5, 97.5
    from scipy.stats import norm, t
    a = 100 * float(norm.cdf(-np.sqrt(n / (n - 1)) * t.ppf(0.975, n - 1)))
    return a, 100 - a


def bootstrap_interval(d, n=4000):
    """Return the 95% bootstrap interval of the mean, resampling the runs."""
    d = np.array(d, float)
    z = np.random.default_rng(1)
    q = [d[z.integers(len(d), size=len(d))].mean() for _ in range(n)]
    return tuple(float(x) for x in np.percentile(q, cut_points(len(d))))


def exact_interval(k, n):
    """Return the exact (Clopper-Pearson) 95% interval of the proportion, for `k` of `n` lives."""
    from scipy.stats import beta
    return (
        (float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0),
        (float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0),
    )


percent = lambda a, b: f"{a} of {b} ({a / max(1, b):.1%})"


def choice_quality(p):
    r = [x["value"] for x in load(p, "choice")]
    f = lambda k: mean_of([x[k] for x in r])
    d = [x["ours"] - x["shuffled reactions"] for x in r]
    i = [x["ours"] - x["prior only"] for x in r]
    n = sum(x > 0 for x in d)
    a, b = bootstrap_interval(d)
    c, e = bootstrap_interval(i)
    need = int(np.ceil(10 / 12 * len(r)))
    return (
        n >= need and mean_of(d) >= 0.04 and mean_of(i) >= 0.02,
        f"value of the first choice {f('ours'):.3f}; with the reactions shuffled "
        f"{f('shuffled reactions'):.3f} (+{mean_of(d):.3f}, from {a:+.3f} to {b:+.3f}; higher in {n} of "
        f"{len(r)}); with the initial beliefs only {f('prior only'):.3f} ({mean_of(i):+.3f}, from {c:+.3f} "
        f"to {e:+.3f}); chance {f('chance'):.3f}; with full knowledge of the partner's taste "
        f"{f('ceiling'):.3f}; with full knowledge of everything {f('oracle'):.3f}. Other methods on the same "
        f"acts: "
        + ", ".join(
            f"{k} {f(k):.3f}"
            for k in ("no forgetting", "linear bandit", "ten most similar", "mean per manner")
            if k in r[0]
        ),
        f"at least +0.04, and higher in {need} of {len(r)}; at least +0.02 over the initial beliefs",
    )


def reason(p):
    R = load(p, "deletion")
    V = [[x for x in r["r"] if x["same"]["upon"]] for r in R]
    v = [x for y in V for x in y]
    t = lambda n, w=v: (sum(not x[n]["same_act"] for x in w if x[n]), sum(1 for x in w if x[n]))
    q = lambda n: (lambda a, b: a / max(1, b))(*t(n))
    higher_in = sum(t("without the cited", y)[0] > t("without another", y)[0] for y in V)
    need = int(np.ceil(10 / 12 * len(R)))
    w = [x for x in v if x["decisive"][0]]
    hit_rate = lambda f: sum(f(x) in x["decisive"][0] for x in w) / max(1, len(w))
    cited = hit_rate(lambda x: x["k"])
    neigh = {n: hit_rate(lambda x: x["who"][n]) for n in ("most similar", "most recent", "strongest")}
    ok = (
        q("without the cited") >= 0.25
        and q("without another") <= 0.12
        and higher_in >= need
        and q("without the motive") >= 0.60
        and q("without the motive") > q("without the runner-up")
        and cited >= 0.85
        and q("without the cited") >= max(q("without the most recent"), q("without the strongest")) + 0.05
        and q("without the cited") >= q("without the most similar") - 0.03
    )
    return (
        ok,
        f"in the replay of the minute, the utterance disappears without the cited episode in "
        f"{percent(*t('without the cited'))}; without another of equal weight in "
        f"{percent(*t('without another'))}; more often in {higher_in} of {len(R)} runs. Without the most "
        f"recent {q('without the most recent'):.1%}, the most similar {q('without the most similar'):.1%}, "
        f"the strongest {q('without the strongest'):.1%}. Without the motive {q('without the motive'):.1%}, "
        f"without the runner-up motive {q('without the runner-up'):.1%}. In {percent(len(w), len(v))} a "
        f"single episode was decisive, and the cited one was among the decisive ones in {cited:.1%} (most "
        f"similar {neigh['most similar']:.1%}, most recent {neigh['most recent']:.1%}, strongest "
        f"{neigh['strongest']:.1%}, by chance "
        f"{mean_of([len(x['decisive'][0]) / x['decisive'][1] for x in w]):.1%}). The unchanged replay "
        f"repeated the utterance in {len(v)} of {sum(len(r['r']) for r in R)}",
        f"at least 25%; at most 12%; {need} of {len(R)}; motive at least 60% and above the runner-up; cited "
        f"episode among the decisive ones in at least 85%; at least 5 points above the most recent and the "
        f"strongest, and at most 3 below the most similar",
    )


def turning_point(p):
    R = load(p, "turning_point")
    v = [x for r in R for x in r["turning points"]]
    f = lambda x, n: sum(a[0] for a in x["r"][n]) / max(1, sum(a[2] for a in x["r"][n]))
    a, b, c = (
        np.array([f(x, n) for x in v])
        for n in ("without the cited habit", "without another habit", "full run")
    )
    if len(v) < 8:
        return (
            None,
            f"only {len(v)} turning points in {len(R)} runs"
            + (
                f"; without the cited habit {a.mean():.1%}, without another habit {b.mean():.1%}, with "
                f"nothing removed {c.mean():.1%}"
                if len(v)
                else ""
            ),
            "at least 8 turning points",
        )
    i, j = bootstrap_interval(b - a)
    n = int((a < b).sum())
    return (
        bool((b - a).mean() >= 0.06 and n >= 0.6 * len(v)),
        f"{len(v)} changes of manner in {len(R)} runs: share of the new manner with nothing removed "
        f"{c.mean():.1%}; without the cited habit {a.mean():.1%}; without another habit {b.mean():.1%} "
        f"(difference {(b - a).mean():+.1%}, from {i:+.1%} to {j:+.1%}); lower in {n} of {len(v)}",
        "at least 6 points, and lower in at least 60%",
    )


def life_project(p):
    P = [x for r in load(p, "turning_point") for x in r.get("projects", [])]
    g = lambda x, n: sum(a[0] for a in x["r"][n]) / max(1, sum(a[1] for a in x["r"][n]))
    d = np.array([(1 if x["kind"] == "be" else -1) * (g(x, "with") - g(x, "without")) for x in P])
    if len(P) < 10:
        return None, f"only {len(P)} self-directed goals", "at least 10 self-directed goals"
    i, j = bootstrap_interval(d)
    n = int((d > 0).sum())
    return (
        bool(d.mean() >= 0.04 and n >= 0.6 * len(P)),
        f"{len(P)} self-directed goals: with the goal, behaviour changes in the intended direction in {n} of "
        f"{len(P)} ({int((d < 0).sum())} in the opposite one), {d.mean():+.1%} on average (from {i:+.1%} to "
        f"{j:+.1%})",
        "at least 4 points, and in the intended direction in at least 60%",
    )


def other_self(p):
    v = [
        (r["s"],)
        + tuple(
            sum(a for x in r["nights"] for a, _ in x[n]) / max(
                1, sum(b for x in r["nights"] for _, b in x[n])
            )
            for n in ("free", "other")
        )
        for r in load(p, "other_self")
    ]
    d = np.array([b - a for _, a, b in v])
    i, j = bootstrap_interval(d)
    n = int((d > 0).sum())
    need = int(np.ceil(10 / 12 * len(v)))
    return (
        bool(d.mean() >= 0.04 and n >= need),
        f"utterances in its least used manner {mean_of([a for _, a, _ in v]):.1%}; with that manner set as "
        f"its own in the self-model {mean_of([b for *_, b in v]):.1%} ({d.mean():+.1%}, from {i:+.1%} to "
        f"{j:+.1%}); higher in {n} of {len(v)}",
        f"at least 4 points, and higher in {need} of {len(v)}",
    )


def memory_governs(p):
    B = load(p, "fork")
    t = lambda r, g, k: sum(b[g][k] for b in r["bif"])
    q = lambda g, a, b: sum(t(r, g, a) for r in B) / max(1, sum(t(r, g, b) for r in B))
    need = int(np.ceil(10 / 12 * len(B)))
    x, y = (
        sum(t(r, "m", "hurt much") < t(r, "m", "free") for r in B),
        sum(t(r, "n", "liked") > t(r, "n", "hurt") for r in B),
    )
    old_ruler = [
        mean_of([mean_of([b["n"][k] - b["n"]["free"] for b in r["bif"]]) for r in B])
        for k in ("liked", "hurt", "chance")
    ]
    return (
        q("m", "hurt much", "free") <= 0.6
        and x >= need
        and q("n", "hurt", "liked") <= 0.5
        and y >= need
        and abs(q("m", "chance", "free") - 1) <= 0.15,
        f"over three days, its most used manner: {sum(t(r, 'm', 'free') for r in B)} utterances in the "
        f"unchanged run, {sum(t(r, 'm', 'hurt much') for r in B)} with remembered negative feedback "
        f"({q('m', 'hurt much', 'free') - 1:+.0%}, fewer in {x} of {len(B)} runs), "
        f"{sum(t(r, 'm', 'chance') for r in B)} with only the random seed changed "
        f"({q('m', 'chance', 'free') - 1:+.0%}); its least used manner: {sum(t(r, 'n', 'liked') for r in B)} "
        f"with remembered positive feedback, {sum(t(r, 'n', 'hurt') for r in B)} with remembered negative "
        f"feedback ({y} of {len(B)}), {sum(t(r, 'n', 'free') for r in B)} in the unchanged run. By the "
        f"earlier criterion: {old_ruler[0]:+.2f} acts, {old_ruler[1]:+.2f}, and with only the seed changed "
        f"{old_ruler[2]:+.2f}",
        f"with remembered negative feedback, the most used manner falls by at least 40%, with fewer "
        f"utterances in {need} of {len(B)}, and the least used manner appears at most half as often as with "
        f"remembered positive feedback, with fewer utterances in {need} of {len(B)}; the seed changes the "
        f"most used manner by at most 15%",
    )


def silence(p):
    D, U = ({r["s"]: r for r in load(p, k)} for k in ("two_silences", "one_silence"))
    S = sorted(set(D) & set(U))
    note = lambda f: f["noticed"] if f["noticed"] is not None else 5.0
    v = [(D[s]["phases"][1], U[s]["phases"][0]) for s in S]
    n = sum(note(a) < note(b) for a, b in v)
    a, b = mean_of([x["in_vain"] for x, _ in v]), mean_of([y["in_vain"] for _, y in v])
    need = int(np.ceil(9 / 12 * len(S)))
    return (
        n >= need and a <= 0.85 * b,
        f"the second silence is noticed after {mean_of([note(x) for x, _ in v]):.2f} days, and the first "
        f"silence of another run on the same days after {mean_of([note(y) for _, y in v]):.2f}; earlier in "
        f"{n} of {len(S)}; utterances during the silence {a:.1f} against {b:.1f} ({a / b - 1:+.0%})",
        f"earlier in {need} of {len(S)}; at least 15% fewer utterances during the silence",
    )


def add_up(R):
    T = collections.Counter()
    [T.update(r["causes"]) for r in R]
    return T


def reasons(p):
    T = add_up(load(p, "causes"))
    t = lambda a, b: T[a] / max(1, T[b])
    d, u, r, w, z = (
        t("reactions right cause", "reactions cause"),
        t("reactions last", "reactions cause"),
        t("rest right cause", "rest cause"),
        t("rest last", "rest cause"),
        t("rest nothing right", "rest nothing"),
    )
    return (
        d >= 0.65 and r >= 0.80 and z >= 0.90 and r - w >= 0.25,
        f"reactions of the partner linked to the right act "
        f"{percent(T['reactions right cause'], T['reactions cause'])}, and by the last-event baseline "
        f"{u:.1%}; other events linked to the right cause {percent(T['rest right cause'], T['rest cause'])}, "
        f"and by the last-event baseline {w:.1%}; events without a cause identified as such "
        f"{percent(T['rest nothing right'], T['rest nothing'])}",
        "at least 65%; at least 80%, and 25 points above the last-event baseline; at least 90%",
    )


def week(p):
    R = load(p, "causes")
    W = [[sum(r["tomorrow"][w][k] for r in R) for k in (0, 1)] for w in range(4)]
    return (
        W[3][0] / max(1, W[3][1]) >= 0.85,
        "correct predictions of whether the partner comes on the next day, by week of life: "
        + ", ".join(percent(*w) for w in W)
        + "; always predicting yes is correct in 75%",
        "at least 85% in the fourth week",
    )


def source(p):
    O = collections.defaultdict(lambda: [0, 0])
    for r in load(p, "causes"):
        for k, (a, n) in r["source"].items():
            O[k][0] += a
            O[k][1] += n
    f = lambda k: O[k][0] / max(1, O[k][1])
    v = [sum(O[k][j] for k in O if k.startswith("lived")) for j in (0, 1)]
    return (
        f("idea<7") <= 0.03 and 0.15 <= f("idea>21") <= 0.60 and v[0] / max(1, v[1]) <= 0.02,
        f"imagined episodes classified as lived {f('idea<7'):.1%} in the first week, {f('idea<21'):.1%} "
        f"until the third, {f('idea>21'):.1%} after that; lived episodes classified as imagined "
        f"{v[0] / max(1, v[1]):.1%}",
        "at most 3%; between 15% and 60%; at most 2%",
    )


def told_life(p):
    import exp_life_story as C
    m = C.judge(load(p, "life_story"))
    need = int(np.ceil(10 / 12 * m["lives"]))
    return (
        m["dated"] >= 0.95
        and m["dated, other life"] <= 0.40
        and m["true"] >= 0.95
        and (m["pairs"] < 6 or m["continues"] >= m["continues, chance"] + 0.10)
        and m["says who it is"] >= 0.65
        and m["likes_when"] >= 0.65
        and m["recognized"] >= need,
        m["text"],
        f"dated scenes true in at least 95%, and in at most 40% against the life of another run; sentences "
        f"true in at least 95%; turning points kept at least 10 points above chance (with six pairs or "
        f"more); self-model better in at least 65% of the ages; order of the partner's preferences right in "
        f"at least 65%; recognised in {need} of {m['lives']}",
    )

# --- Interoception, new kinds, "eu" (I) and "você" (you), baselines ---


def sum_of(ts, k):
    return [sum(t.get(k, [0, 0])[j] for t in ts) for j in (0, 1)]


def kinds_in(p, place="new_kinds", **how):
    return [t for r in load(p, place) for t in r["new_kinds"] if all(t[k] == v for k, v in how.items())]


def inner_reason(p):
    import exp_inner_reasons as D
    r = D.summary(load(p, "interoception"))
    a, b, u, x = (
        r[k][2]
        for k in (
            "without the cause", "without another", "without the last one", "without the most moving one"
        )
    )
    return (
        bool(a >= 0.60 and a >= b + 0.25 and a >= x + 0.10),
        f"notices its internal state {r['noticed per day']} times a day, and states a cause in "
        f"{r['with a cause']:.1%}. In the replay without that cause, the state was absent in "
        f"{percent(*r['without the cause'][:2])}; without another event {b:.1%}; without the last event "
        f"{u:.1%}; without the most emotional event {x:.1%}; with nothing changed, the state was the same in "
        f"{percent(*r['same'])}",
        "at least 60%; at least 25 points above another event and 10 above the most emotional event",
    )


def changed_in_secret(p):
    import exp_inner_reasons as D
    x = D.summary(load(p, "interoception"))["in secret"]
    return (
        bool(x["noticed"] >= 0.70 and x["twin noticed"] <= 0.10),
        f"unannounced change of an internal state noticed in {x['noticed']:.1%} of {x['n']} cases, "
        f"{x['took_long']:.0f} minute(s) later; by the unaltered twin in {x['twin noticed']:.1%}; in "
        f"{x['invented a reason']:.1%} of the noticed cases the agent states a cause, although there was "
        f"none",
        "at least 70%, and the twin at most 10%",
    )


def finds_kinds(p):
    T = kinds_in(p, chance=False)
    v = [t for t in T if t["was_told"] >= 20]
    f = kinds_in(p, chance=True)
    a, e = sum(t["found something"] > 0 for t in v), sum(t["found something"] > 0 for t in f)
    names = collections.defaultdict(list)
    [names[t["name"]].append(t["found something"] > 0) for t in v]
    return (
        a >= 0.5 * len(v) and e <= 0.05 * len(f),
        f"kinds found, of those heard at least twenty times, {percent(a, len(v))}; of all of them, "
        f"{percent(sum(t['found something'] > 0 for t in T), len(T))}; ornaments taken for kinds, "
        f"{percent(e, len(f))}; kinds found that were not planted, "
        f"{sum(len(r['others']) for r in load(p, 'new_kinds'))}. By kind: "
        + ", ".join(f"{k} {sum(x)}/{len(x)}" for k, x in sorted(names.items(), key=lambda x: -np.mean(x[1]))),
        "at least half; ornaments, at most 5%",
    )


def time_of_kinds(p):
    v = [t for t in kinds_in(p, chance=False) if t["found something"]]
    a, b = sum_of(v, "when it holds"), sum_of(v, "when it does not")
    x = (a[0] / max(1, a[1]) + b[0] / max(1, b[1])) / 2
    n = sum(t["f1"] > t["shortcut"] for t in v)
    return (
        bool(x >= 0.70 and 3 * n >= 2 * len(v)),
        f"over the next seven days, the learned condition held when the kind applied in {percent(*a)}, and "
        f"did not hold when the kind did not apply in {percent(*b)} (mean {x:.1%}; by chance, 50%). Against "
        f"the best single-column shortcut, F1 {mean_of([t['f1'] for t in v]):.2f} against "
        f"{mean_of([t['shortcut'] for t in v]):.2f}, better in {percent(n, len(v))}{beside(p)}",
        "mean of at least 70%, and better than the shortcut in at least two out of three",
    )


def beside(p):
    """Return the comparison with the decision-tree baselines, as text. No criterion.

    It covers every kind that the agent heard at least twenty times; a kind that was not found counts as zero.
    """
    v = [t for t in kinds_in(p, chance=False) if t["was_told"] >= 20 and "tree" in t]
    x = lambda k: f"{mean_of([t.get(k, 0.0) for t in v]):.2f}"
    return (
        f". Counting zero for the kinds that were not found, the agent {x('f1')}, the shortcut "
        f"{x('shortcut')}, a decision tree with the same columns and told which event each sentence was "
        f"about {x('tree')}, and the same tree given the right answer for every event "
        f"{x('tree told the truth')}"
        if v
        else ""
    )


def range_of_shares(a, b, n=4000):
    """Return the difference between two pooled proportions, and its 95% bootstrap interval.

    `a` and `b` hold one pair (successes, trials) per run. The same resampled runs are used for both.
    """
    a, b = np.array(a, float), np.array(b, float)
    q = lambda x: x[..., 0].sum(-1) / np.maximum(1e-9, x[..., 1].sum(-1))
    k = np.random.default_rng(1).integers(len(a), size=(n, len(a)))
    return (float(q(a) - q(b)), *(float(x) for x in np.percentile(q(a[k]) - q(b[k]), cut_points(len(a)))))


def uses_kinds(p):
    A, B = ({r["seed"]: r for r in load(p, k)} for k in ("new_kinds", "new_kinds_off"))
    u = lambda r, d: sum_of([t for t in r["new_kinds"] if not t["chance"] and t["two"] == d], "used")
    S = [s for s in A if s in B]
    d, i, j = range_of_shares([u(A[s], False) for s in S], [u(B[s], False) for s in S])
    single, without, double = (
        [sum(x) for x in zip(*(u(r, k) for r in R.values()))] for R, k in ((A, False), (B, False), (A, True))
    )
    T = kinds_in(p, chance=False)
    at_random = [sum_of([t for t in T if t["two"] == k], "by chance") for k in (False, True)]
    latest = sum_of([t for t in T if t["two"]], "with the last one")
    n = sum_of(T, "never heard")
    aloud = sum_of(T, "used aloud")
    if single[1] < 50 or double[1] < 50:
        return None, f"used only {single[1]} and {double[1]} times", "at least 50 times"
    return (
        bool(
            single[0] >= 0.60 * single[1]
            and d >= 0.30
            and i > 0
            and double[0] >= 0.50 * double[1]
            and double[0] / double[1] >= 3 * at_random[1][0] / max(1, at_random[1][1])
        ),
        f"uses of the new kinds, in thought or aloud, in which the condition of the kind held: kinds about "
        f"one event {percent(*single)}, and for the agent without the component {percent(*without)} "
        f"({d:+.1%}, from {i:+.1%} to {j:+.1%}, {len(S)} runs); kinds about two events {percent(*double)}, "
        f"with one of the eight previous events at random {at_random[1][0] / max(1, at_random[1][1]):.1%}, "
        f"always with the last one {latest[0] / max(1, latest[1]):.1%}; for contents never heard with that "
        f"kind, {percent(*n)}; aloud, {percent(*aloud)}",
        "one event: right in at least 60% of the uses and at least 30 points above the agent without the "
        "component, with the interval above zero; two events: the right event in at least 50% of the uses "
        "and at least three times chance",
    )


def refit(p):
    v = kinds_in(p, "hidden_kinds", name="porque")
    a = sum(t["found something"] > 0 for t in v)
    u, s, c = (sum_of(v, k) for k in ("used", "by chance", "with the last one"))
    q = u[0] / max(1, u[1])
    need = int(np.ceil(10 / 12 * len(v)))
    siblings = {
        n: percent(sum(t["found something"] > 0 for t in x), len(x))
        for n in ("por isso", "e aí", "e depois")
        for x in [kinds_in(p, "hidden_kinds", name=n)]
    }
    return (
        bool(a >= need and q >= 0.65 and q >= c[0] / max(1, c[1]) + 0.20),
        f"without \"because\" on the initial list, the agent reconstructs \"porque\" in {a} of {len(v)} "
        f"runs, and uses it correctly in {percent(*u)}; linking to one of the eight previous events at "
        f"random would give {s[0] / max(1, s[1]):.1%}, and always to the last one {c[0] / max(1, c[1]):.1%}. "
        f"The conditions: "
        + "; ".join(
            f"{k} ({n})"
            for k, n in collections.Counter(c[0] for t in v for c in t["conditions"]).most_common(3)
        )
        + f". Related kinds: {siblings}",
        f"in {need} runs; correct in at least 65%, and at least 20 points above linking to the last event",
    )


def says_at(p, b, age="27"):
    R = load(p, os.path.join("language", b))
    c = collections.Counter()
    [c.update(r["ages"][age]["says"]) for r in R]
    return R, c


def i_and_you(p):
    R, c = says_at(p, "full")
    S, d = says_at(p, "no_conversation")
    in_time = lambda r: all(
        r["found something"][k] is not None and r["found something"][k] <= 7 for k in "FO"
    )
    n = sum(map(in_time, R))
    need = int(np.ceil(10 / 12 * len(R)))
    q = lambda c, k: c[k] / max(1, c["of itself"])
    return (
        bool(
            n >= need
            and q(c, "of itself, as I") >= 0.95
            and q(c, "of itself, as you") <= 0.01
            and q(d, "of itself, as I") <= 0.10
        ),
        f"by the seventh night, the agent has permanently found that one word belongs to the speaker and "
        f"another to the hearer in {n} of {len(R)} runs (the nights: "
        f"{[(r['found something']['F'], r['found something']['O']) for r in R]}); at 27 days it refers to "
        f"itself as \"eu\" (I) in {percent(c['of itself, as I'], c['of itself'])} and as \"você\" (you) in "
        f"{percent(c['of itself, as you'], c['of itself'])}. Without overheard conversation: \"eu\" "
        f"{percent(d['of itself, as I'], d['of itself'])}, \"você\" "
        f"{percent(d['of itself, as you'], d['of itself'])}",
        f"{need} runs; at least 95% and at most 1%; without overheard conversation, \"eu\" in at most 10%",
    )


def language(p):
    R, c = says_at(p, "full")
    _, d = says_at(p, "given")
    _, e = says_at(p, "shuffled")
    q = lambda c, a="right", b="n": c[a] / max(1, c[b])
    f = lambda k: [sum(r["ages"]["27"][k][j] for r in R) for j in (0, -1)]
    ages = {i: f"{q(says_at(p, 'full', i)[1]):.1%}" for i in ("3", "7", "14", "21", "27")}
    return (
        bool(
            q(c) >= 0.90
            and q(c, "never heard and right", "never heard") >= 0.92
            and q(c) >= q(d) - 0.03
            and q(e) <= 0.5 * q(c)
        ),
        f"propositions expressed correctly {percent(c['right'], c['n'])} at 27 days, with no sentence in "
        f"{c['went silent'] / max(1, c['n']):.1%} (by age: {ages}); sentences never heard before, correct "
        f"{percent(c['never heard and right'], c['never heard'])}; nested sentences "
        f"{percent(c['right nested'], c['n nested'])}; understands {percent(*f('reads'))} of what it is told "
        f"and {percent(*f('questions'))} of the questions. With \"eu\" and \"você\" given as initial values "
        f"{q(d):.1%}; with the teacher speaking of something other than what is in view {q(e):.1%}",
        "at least 90%; at least 92% for sentences never heard before; at most 3 points below the condition "
        "with the roles given; with the scenes shuffled, at most half",
    )


def hit_rates(p, who):
    """Return the accuracy of the causal attribution of `who`, one row per run.

    The columns are the share of the events with a cause for which the right cause was named, and the share of
    the events without a cause that were identified as such.
    """
    who = who if isinstance(who, str) else " ".join([who[0]] + [f"{x:g}" for x in who[1:]])
    cs = [collections.Counter(r["who"][who]) for r in load(p, "baselines")]
    return np.array(
        [
            (
                (c["reactions right"] + c["rest right"]) / max(1, c["reactions"] + c["rest"]),
                c["nothing right"] / max(1, c["nothing"]),
            )
            for c in cs
        ]
    )


def baselines(p):
    agent_rates = hit_rates(p, "ours")
    need = int(np.ceil(10 / 12 * len(agent_rates)))
    ok, t = True, []
    for name, q, how_much in (
        ("the last-event baseline", "last event", 0.05),
        ("most frequent pair", "most frequent pair", 0.05),
        ("the Hawkes process", CLASSIC, 0.05),
        ("the assisted Hawkes process", ASSISTED, -0.02),
    ):
        v = hit_rates(p, q)
        d = (agent_rates - v).mean(1)
        i, j = bootstrap_interval(d)
        n = int((d > 0).sum())
        ok &= bool(d.mean() >= how_much and (n >= need or how_much < 0))
        t.append(
            f"{name} {v[:, 0].mean():.1%} and {v[:, 1].mean():.1%} (difference in favour of the agent "
            f"{d.mean():+.1%}, from {i:+.1%} to {j:+.1%}; agent higher in {n} of {len(d)})"
        )
    c = hit_rates(p, CAUSES_ONLY)
    return (
        ok,
        f"events linked to the right cause, and events without a cause identified as such: the agent "
        f"{agent_rates[:, 0].mean():.1%} and {agent_rates[:, 1].mean():.1%}; "
        + "; ".join(t)
        + f"; the assisted Hawkes process with the settings that find the most causes, {c[:, 0].mean():.1%} "
        f"and {c[:, 1].mean():.1%}",
        f"on the mean of the two, at least 5 points above the first three, in {need} runs; and at most 2 "
        f"points below the assisted Hawkes process",
    )


def memory_span(p):
    R = load(p, "memory_span")
    V = [r["value"] for r in R]
    t = []
    ages = np.array([x for r in R for x in r["age"]])
    for d, name in ((1, "the last day"), (2, "the last two days"), (7, "the last week")):
        x = [v["ours"] - v[f"last {d}"] for v in V]
        i, j = bootstrap_interval(x)
        t.append(
            f"with only {name} {mean_of([v[f'last {d}'] for v in V]):.3f} (difference in favour of the agent "
            f"{mean_of(x):+.3f}, from {i:+.3f} to {j:+.3f}; agent higher in {sum(y > 0 for y in x)} of "
            f"{len(V)})"
        )
    return (
        f"value of the first choice {mean_of([v['ours'] for v in V]):.3f}; "
        + "; ".join(t)
        + f"; with only what is older than 7 days {mean_of([v['before the last 7'] for v in V]):.3f}; of "
        f"{len(ages)} cited episodes, half are older than {np.median(ages):.1f} days, and "
        f"{np.mean(ages > 7):.1%} are older than a week"
    )


def order(p):
    """Report the accuracy of three language-only learners, given the same sentences in different orders.

    An age at which a run had no night is left out for that run.
    """
    R = load(p, os.path.join("language", "school"))
    t = []
    for n in R[0]["school"]:
        q = {i: [r["school"][n][i] for r in R if i in r["school"][n]] for i in R[0]["school"][n]}
        t.append(
            f"{n}: "
            + ", ".join(
                f"day {i} {sum(x['right'] for x in v) / max(1, sum(x['n'] for x in v)):.1%}"
                for i, v in q.items()
            )
        )
    return "; ".join(t)


def who_to_whom(p):
    """Report how the agent refers to itself and to the partner when it speaks to the partner.

    A sentence with both "I" and "you" counts as correct for both.
    """
    t = []
    for b in TO_WHOM_ARMS:
        R = load(p, os.path.join("who_to_whom", b))
        if not R:
            continue
        X = [r["ages"]["27"] for r in R]
        s, q = (
            {
                k: sum(x[who].get(k, 0) for x in X)
                for k in ("n", "went silent", "says I", "says you", "says both", "says she", "right")
            }
            for who in ("of itself", "of the partner")
        )
        d = s["n"] - s["went silent"]
        in_time = lambda k: sum(
            r["found something"][k] is not None and r["found something"][k] <= 7 for r in R
        )
        t.append(
            f"{b}: by the seventh night, the agent has permanently found the word for the speaker in "
            f"{in_time('F')} and the word for the hearer in {in_time('O')} of {len(R)} runs; at 27 days, of "
            f"its sentences about itself, \"eu\" (I) {percent(s['says I'] + s['says both'], d)} and \"você\" "
            f"(you) {percent(s['says you'], d)}; of its attempts to speak about the partner, \"você\" "
            f"{percent(q['says you'] + q['says both'], q['n'])}, \"ela\" (she) "
            f"{q['says she'] / max(1, q['n']):.1%}, and no sentence in "
            f"{q['went silent'] / max(1, q['n']):.1%}"
        )
    return "\n    ".join(t)


def exploration_is_true(p):
    R = load(p, "exploration")
    utterances = [[(x["exploration"], x["no exploration"] >= 2) for x in y["r"] if x["same"] == 0] for y in R]
    sender = lambda q, fs: [removed for claimed, removed in fs if claimed == q]
    todas_ = sum(utterances, [])
    yes, no = sender(True, todas_), sender(False, todas_)
    d = [
        mean_of(sender(True, f)) - mean_of(sender(False, f)) if sender(True, f) and sender(False, f) else 0.0
        for f in utterances
    ]
    n = sum(x > 0.5 for x in d)
    return (
        mean_of(yes) >= 0.8 and mean_of(no) <= 0.25 and n >= round(10 / 12 * len(R)),
        f"utterances that disappear without the exploration: of those that the agent identifies as "
        f"exploration, {percent(sum(yes), len(yes))}; of the others, {percent(sum(no), len(no))}; more than "
        f"50 points apart in {n} of {len(R)} runs",
        "at least 80%; at most 25%; more than 50 points in 10 of 12 runs",
    )


def exploration_is_said(p):
    r = [x for y in load(p, "exploration") for x in y["r"] if x["same"] == 0 and x["answer"]["value"]]
    yes, no = ([x["answer"]["the exploration"] for x in r if x["exploration"] == q] for q in (True, False))
    episode = [x["answer"]["the time"] for x in r if x["cites"] is not None]
    return (
        mean_of(yes) >= 0.7 and mean_of(no) <= 0.05 and mean_of(episode) >= 0.85,
        f"when asked, the agent says that it wanted to experiment in {percent(sum(yes), len(yes))} of the "
        f"exploratory utterances and in {percent(sum(no), len(no))} of the others; it reports the episode "
        f"that it cites in {percent(sum(episode), len(episode))}",
        "at least 70%; at most 5%; at least 85%",
    )


def per_world(p):
    """Return {condition: {measure: [(sum, count) for each life]}} for the order experiment."""
    import exp_order as A
    return {b: A.numbers(load(p, os.path.join("order", b))) for b in WORLDS}


def pooled(T, b, k):
    a, n = (sum(x[j] for x in T[b][k]) for j in (0, 1))
    return a / max(1, n)


def where_it_stays(T, k, kept_in, lost_in, floor, ceiling):
    """Evaluate a measure that must be preserved in some conditions and lost in others.

    The measure must be at least `floor` in the conditions of `kept_in` and at most `ceiling` in those of
    `lost_in`, in all the lives of each condition but one. A life without cases scores zero.
    """
    n = len(T[WHOLE][k])
    v = {b: [a / m if m else 0.0 for a, m in T[b][k]] for b in kept_in + lost_in}
    c = {b: sum(x >= floor if b in kept_in else x <= ceiling for x in v[b]) for b in v}
    return (
        n > 0 and all(x >= n - 1 for x in c.values()),
        "; ".join(f"{b} {pooled(T, b, k):.1%} ({c[b]} of {n})" for b in v),
        f"at least {floor:.0%} in {', '.join(kept_in)}; at most {ceiling:.0%} in {', '.join(lost_in)}; in "
        f"all the runs of each condition but one",
    )


def order_for_speech(p):
    return where_it_stays(
        per_world(p), "says it right", (WHOLE, HOURS, DAYS), (WORDS, SCENE, EVERYTHING), 0.85, 0.15
    )


def order_for_i(p):
    return where_it_stays(
        per_world(p), "of itself, as I", (WHOLE, WORDS, HOURS, DAYS), (SCENE, EVERYTHING), 0.80, 0.15
    )


def order_for_causes(p):
    return where_it_stays(
        per_world(p), "caused, right", (WHOLE, WORDS, SCENE, DAYS), (HOURS, EVERYTHING), 0.75, 0.10
    )


def order_for_reasons(p):
    T = per_world(p)
    v = {b: pooled(T, b, "the episode was so") for b in (WHOLE, DAYS, HOURS)}
    c, o = (pooled(T, HOURS, k) for k in ("without the cited", "without another"))
    return (
        v[WHOLE] >= 0.95 and v[DAYS] >= 0.95 and v[HOURS] <= 0.60 and c - o >= 0.10,
        "cited episodes that agree with the record: "
        + ", ".join(f"{b} {x:.1%}" for b, x in v.items())
        + f"; with the hours shuffled, utterances that disappear without the cited episode {c:.1%}, without "
        f"another {o:.1%}",
        "at least 95% in whole and in days, at most 60% in hours; and in hours the cited episode still "
        "weighs at least 10 points more than another",
    )


def order_for_history(p):
    T = per_world(p)
    v = {b: pooled(T, b, "turning points per life, real") for b in (WHOLE, DAYS)}
    f = {b: pooled(T, b, "turning points per life, false") for b in WORLDS}
    g = {b: pooled(T, b, "tomorrow") - pooled(T, b, "always comes") for b in (WHOLE, DAYS)}
    return (
        v[WHOLE] >= 2 and v[DAYS] <= v[WHOLE] / 2 and g[WHOLE] >= 0.05 and g[DAYS] < 0.05,
        "real turning points per life: "
        + ", ".join(f"{b} {x:.2f}" for b, x in v.items())
        + "; false, no criterion: "
        + ", ".join(f"{b} {x:.2f}" for b, x in f.items())
        + "; prediction of whether the partner comes on the next day, above always predicting yes: "
        + ", ".join(f"{b} {100 * x:+.1f} points" for b, x in g.items()),
        "at least 2 per life in whole, at most half of that in days; at least 5 points in whole and less "
        "than 5 in days",
    )


def order_of_nothing(p):
    T = per_world(p)
    f, i = pooled(T, EVERYTHING, "utterances per day"), pooled(T, WHOLE, "utterances per day")
    v = {k: pooled(T, EVERYTHING, k) for k in ("turning points per life", "sentences in the life")}
    return (
        f <= i / 5 and v["turning points per life"] <= 0.5 and v["sentences in the life"] <= 2,
        f"with all four orders undone: {f:.2f} utterances a day against {i:.2f}; "
        f"{v['turning points per life']:.2f} turning points per life, against "
        f"{pooled(T, WHOLE, 'turning points per life'):.2f}; {v['sentences in the life']:.1f} sentences in "
        f"the life story, against {pooled(T, WHOLE, 'sentences in the life'):.1f}",
        "at most a fifth of the utterances, at most 0.5 turning points, at most 2 sentences",
    )


def parts_of_narrator(p):
    """Return {condition: [{part: bool} for each life]}, with the six parts used in the order experiment.

    In that experiment a narrator is defined by having the six parts in the same life.
    """
    T = per_world(p)
    q = lambda b, k, i: (lambda a, n: a / n if n else 0.0)(*T[b][k][i])
    n = lambda b, k, i: T[b][k][i][1]

    def parts(b, i):
        v, f = q(b, "turning points per life, real", i), q(b, "turning points per life, false", i)
        return {
            "says it and can be understood": q(b, "says it right", i) >= 0.80,
            "says I of itself": q(b, "of itself, as I", i) >= 0.80,
            "knows what caused what": q(b, "caused, right", i) >= 0.70,
            "the time it cites as a reason happened": n(b, "the episode was so", i) >= 10
            and q(b, "the episode was so", i) >= 0.90,
            "has a before and an after": v >= 2 and f < v,
            "tells a life, its own, and the same one": q(b, "sentences in the life", i) >= 8
            and q(b, "true sentences", i) >= 0.90
            and q(b, "still tells it", i) > q(b, "in common with another", i),
        }
    return {b: [parts(b, i) for i in range(len(T[b]["says it right"]))] for b in WORLDS}


def order_for_narrator(p):
    N = parts_of_narrator(p)
    c = {b: sum(all(x.values()) for x in N[b]) for b in N}
    n = len(N[WHOLE])
    floor, ceiling = int(np.ceil(10 * n / 12)), n // 12
    return (
        c[WHOLE] >= floor and all(c[b] <= ceiling for b in WORLDS if b != WHOLE),
        "lives with all six parts: "
        + ", ".join(f"{b} {c[b]} of {len(N[b])}" for b in WORLDS)
        + ". Lives with each part: "
        + "; ".join(
            f"{k}: " + ", ".join(f"{b} {sum(x[k] for x in N[b])}" for b in WORLDS) for k in N[WHOLE][0]
        ),
        f"at least {floor} of {n} in whole, at most {ceiling} in each of the other five",
    )

# --- Main experiment, version 4: ten conditions ---


def thesis_runs(p):
    """Return {condition: [results of each life]} for the main experiment in this folder.

    There are ten conditions in version 4, thirteen in versions 5 and 6, and fourteen in version 7.
    """
    return {
        b: load(p, os.path.join("thesis", b))
        for b in (
            OF_THE_THESIS_NOW + NOT_NAMED
            if load(p, os.path.join("thesis", HOUSE))
            else OF_THE_THESIS + NOT_NAMED
            if load(p, os.path.join("thesis", VOID))
            else CONDITIONS
        )
    }
# Predicted outcome of each part in each condition, fixed before the runs, in the order of CONDITIONS:
# + preserved, - lost, ? not predicted.
EXPECTED = dict(
    zip(
        PARTS,
        (
            "+++-+-++++",
            "++++--+++-",
            "+++++++-++",
            "+--++-+--+",
            "++-++-++++",
            "+---+--+++",
            "++--+--+++",
            "++-?+-++++",
            "+++?+-++-+",
            "+++-+-++-+",
            "+++-+-++-+",
            "+--++-++++",
            "+--??--++-",
        ),
    )
)


def whole_narrator(p):
    import exp_order as A
    N = {b: A.parts_before(R) for b, R in thesis_runs(p).items()}
    c = {b: sum(all(x.values()) for x in N[b]) for b in N}
    n = len(N[WHOLE])
    floor, ceiling = int(np.ceil(9 * n / 12)), n // 12
    return (
        c[WHOLE] >= floor and all(c[b] <= ceiling for b in CONDITIONS if b != WHOLE),
        "lives with all thirteen parts: "
        + ", ".join(f"{b} {c[b]} of {len(N[b])}" for b in CONDITIONS)
        + ". Lives with each part: "
        + "; ".join(
            f"{k}: " + ", ".join(f"{b} {sum(x[k] for x in N[b])}" for b in CONDITIONS)
            for k in list(PARTS)[:13]
        ),
        f"at least {floor} of {n} in the whole agent in the ordered life, at most {ceiling} in each of the "
        f"other nine conditions",
    )


def each_lack(p):
    import exp_order as A
    N = {b: A.parts_before(R) for b, R in thesis_runs(p).items()}
    n_right, misses, n = 0, [], 0
    for k, signs in EXPECTED.items():
        for b, x in zip(CONDITIONS, signs):
            t, m = sum(y[k] for y in N[b]), len(N[b])
            if x == "?":
                continue
            ok = t >= int(np.ceil(10 * m / 12)) if x == "+" else t <= 2 * m // 12
            n += 1
            n_right += ok
            misses += (
                []
                if ok
                else [f"{k} in {b}: expected {'preserved' if x == '+' else 'lost'}, {t} of {m}"]
            )
    return (
        n_right >= 0.9 * n,
        f"predictions confirmed {percent(n_right, n)}. Exceptions: "
        + ("; ".join(misses) or "none"),
        "at least 90% of the predictions; preserved means at least 10 of the 12 lives, lost means at most 2",
    )


def learning_wrong(p):
    v = {
        b: np.array(
            [r["choice"]["ours"][0] - r["choice"]["prior only"][0] for r in R if "ours" in r["choice"]]
        )
        for b, R in thesis_runs(p).items()
        if b in (WHOLE, HOURS)
    }
    (a, i, j), (c, k, l) = ((float(x.mean()), *bootstrap_interval(x)) for x in (v[WHOLE], v[HOURS]))
    return (
        a >= 0.015 and i > 0 and c <= -0.03 and l < 0,
        f"value of the first choice, minus that of its initial beliefs: in the ordered life {a:+.3f} (from "
        f"{i:+.3f} to {j:+.3f}), with the hours shuffled {c:+.3f} (from {k:+.3f} to {l:+.3f})",
        "in the ordered life at least 0.015, with the interval above zero; with the hours shuffled at most "
        "-0.03, with the interval below zero",
    )

# --- Main experiment, versions 5 and 6: thirteen conditions, stricter thresholds ---

# Predicted outcomes, fixed before the runs, in the order of OF_THE_THESIS:
#   +  preserved
#   -  lost
#   ?  not predicted
#   X  lost by construction: the component that the part reads is switched off, there are no cases to count,
#      or the information is absent from the life of that copy
#   =  preserved by construction: the condition affects nothing that the part reads
# Outcomes determined by construction are counted separately and do not enter the criterion.
EXPECTED_IN_THIRTEEN = dict(
    zip(
        PARTS,
        (
            "+==X=XX====",
            "++++--X+++X",
            "+=======X==",
            "+XX==XX=XX=",
            "+=X==XX====",
            "+XXX+XXX+++",
            "+=XX+XX?+++",
            "++X?+XX++++",
            "+==-=-X==X=",
            "+==-=-X==X=",
            "+==?=-X==X=",
            "+XX==XX====",
            "+XX??XX+++X",
        ),
    )
)


def parts_of_now(p):
    """Return the function that evaluates the parts: fourteen since version 7, thirteen before."""
    import exp_order as A
    return A.parts if load(p, os.path.join("thesis", HOUSE)) else A.parts_of_thirteen


def all_thirteen_together(p):
    import exp_order as A
    N = {b: A.parts_of_thirteen(R) for b, R in thesis_runs(p).items()}
    c = {b: sum(all(x.values()) for x in N[b]) for b in N}
    n = len(N[WHOLE])
    floor, ceiling = int(np.ceil(9 * n / 12)), n // 12
    return (
        c[WHOLE] >= floor and all(c[b] <= ceiling for b in OF_THE_THESIS if b != WHOLE),
        "lives with all thirteen parts: "
        + ", ".join(f"{b} {c[b]} of {len(N[b])}" for b in N)
        + ". Lives with each part: "
        + "; ".join(
            f"{k}: " + ", ".join(f"{b} {sum(x[k] for x in N[b])}" for b in N) for k in list(PARTS)[:13]
        ),
        f"at least {floor} of {n} in the whole agent in the ordered life, at most {ceiling} in each ablation "
        f"that the thesis names",
    )


def each_lack_of_the_open_cells(p):
    """Evaluate the predictions of version 6 that were not determined by construction.

    Losses and preservations are scored separately, so that predicting "preserved" everywhere cannot meet the
    criterion. The outcomes determined by construction only serve as a check of the program.
    """
    import exp_order as A
    N = {b: A.parts_of_thirteen(R) for b, R in thesis_runs(p).items()}
    c = {k: [0, 0] for k in "+-X="}
    misses = []
    for k, signs in EXPECTED_IN_THIRTEEN.items():
        for b, x in zip(OF_THE_THESIS, signs):
            if x == "?" or b == WHOLE:
                continue
            t, m = sum(y[k] for y in N[b]), len(N[b])
            ok = t >= int(np.ceil(10 * m / 12)) if x in "+=" else t <= 2 * m // 12
            c[x][0] += ok
            c[x][1] += 1
            misses += (
                []
                if ok
                else [
                    f"{k} in {b}{' (by construction)' if x in 'X=' else ''}: expected "
                    f"{'preserved' if x in '+=' else 'lost'}, {t} of {m}"
                ]
            )
    return (
        c["-"][0] >= 0.8 * c["-"][1] and c["+"][0] >= 0.85 * c["+"][1],
        f"open predictions confirmed: losses {percent(*c['-'])}, preservations {percent(*c['+'])}; outcomes "
        f"determined by construction: losses {percent(*c['X'])}, preservations {percent(*c['='])}. "
        f"Exceptions: "
        + ("; ".join(misses) or "none"),
        "at least 80% of the predicted losses and 85% of the predicted preservations; preserved means at "
        "least 10 of the 12 lives, lost means at most 2",
    )


def an_ordered_life_teaches(p):
    """Evaluate what the agent learns about the partner, against the life with its hours shuffled.

    The agent starts without any opinion of the partner. After six weeks in order, its first choice must be
    better received than an option at random, and better than that of the life of the same seed with its hours
    shuffled.
    """
    f = lambda r: r["choice"]["ours"][0] - r["choice"]["chance"][0]
    T = thesis_runs(p)
    in_all = "; ".join(
        f"{b} {mean_of([f(r) for r in R if 'ours' in r['choice']]):+.3f}"
        for b, R in T.items()
        if any("ours" in r["choice"] for r in R)
    )
    H, I = ({r["s"]: f(r) for r in T[b] if "ours" in r["choice"]} for b in (HOURS, WHOLE))
    o, h, d = (
        np.array(list(I.values())), np.array(list(H.values())), np.array([I[s] - H[s] for s in H if s in I])
    )
    (a, b), (x, y), (c, e) = bootstrap_interval(o), bootstrap_interval(h), bootstrap_interval(d)
    q = lambda k: mean_of([r["choice"][k][0] for r in T[WHOLE] if "ours" in r["choice"]])
    return (
        bool(o.mean() >= 0.05 and a > 0 and d.mean() >= 0.04 and c > 0),
        f"probability of a positive reaction to the option that the agent ranks first {q('ours'):.1%}; to "
        f"one at random {q('chance'):.1%}; to the one ranked first by its initial beliefs "
        f"{q('prior only'):.1%}; to the best one {q('oracle'):.1%}. First choice above chance: in the "
        f"ordered life {o.mean():+.3f} (from {a:+.3f} to {b:+.3f}), with the hours shuffled {h.mean():+.3f} "
        f"(from {x:+.3f} to {y:+.3f}); the ordered life above the other by {d.mean():+.3f} (from {c:+.3f} to "
        f"{e:+.3f}), in {int((d > 0).sum())} of {len(d)}. First choice above chance in every condition: "
        f"{in_all}",
        "in the ordered life at least 0.05 above chance, with the interval above zero; and at least 0.04 "
        "above the life of the same seed with its hours shuffled, with the interval above zero",
    )


def whose_was_it(p):
    """Evaluate whether the agent recognises the reactions to its own utterances.

    Also reports, without a criterion, how the witness attributes the reactions that follow its utterances but
    were caused by the acting agent.
    """
    import exp_order as A
    T = thesis_runs(p)
    N = sum(x["knows which effects are its own"] for x in parts_of_now(p)(T[WHOLE]))
    n = len(T[WHOLE])
    need = int(np.ceil(10 * n / 12))
    q = lambda b, k: sum(r["whose"][k] for r in T[b])
    return (
        N >= need,
        f"the whole agent: the part is present in {N} of {n} lives; of the {q(WHOLE, 'partner reacted')} "
        f"reactions to its utterances it recognised {q(WHOLE, 'and it was')}, and it attributed "
        f"{q(WHOLE, 'took as its own')} reactions to itself. The witness: of {q(OPEN_LOOP, 'utterances')} "
        f"utterances, {q(OPEN_LOOP, 'partner reacted right after')} were followed at once by a reaction to "
        f"the acting agent, and the witness attributed {q(OPEN_LOOP, 'took as its own')} reactions to itself "
        f"(life by life, "
        + ", ".join(
            f"{r['whose']['took as its own']} of {r['whose']['partner reacted right after']}"
            for r in T[OPEN_LOOP]
        )
        + f"). With the hours shuffled, the agent attributed {q(HOURS, 'took as its own')} reactions to "
        f"itself, and was right in {q(HOURS, 'and it was')}",
        f"at least {need} of {n} lives",
    )


def not_any_cut(p):
    """Evaluate whether the full set of parts survives ablations that the thesis does not name."""
    import exp_order as A
    N = {b: parts_of_now(p)(R) for b, R in thesis_runs(p).items() if b in NOT_NAMED}
    c = {b: sum(all(x.values()) for x in v) for b, v in N.items()}
    n = len(N[NO_ROUTINES])
    floor = int(np.ceil(9 * n / 12))
    return (
        c[NO_ROUTINES] >= floor,
        "lives with all the parts: "
        + ", ".join(
            f"{b} {c[b]} of {len(N[b])}, with these parts missing in some lives: "
            + (
                ", ".join(
                    f"{k} ({len(N[b]) - sum(x[k] for x in N[b])})"
                    for k in N[b][0]
                    if not all(x[k] for x in N[b])
                )
                or "none"
            )
            for b in N
        ),
        f"at least {floor} of {n} without routines and new kinds. Without emotions, no criterion",
    )


def leaves_the_void(p):
    """Evaluate whether an agent acquires all the parts in the environment after six weeks in the void."""
    import exp_order as A
    R = load(p, OUT_OF_THE_VOID)
    N = parts_of_now(p)(R)
    c, n = sum(all(x.values()) for x in N), len(N)
    floor = int(np.ceil(9 * n / 12))
    return (
        c >= floor,
        f"all the parts in the same life in {c} of {n}; parts per life "
        f"{np.mean([sum(x.values()) for x in N]):.1f}; parts missing in some lives: "
        + (
            ", ".join(f"{k} ({n - sum(x[k] for x in N)})" for k in N[0] if not all(x[k] for x in N))
            or "none"
        ),
        f"at least {floor} of {n} lives",
    )


def the_twins(p):
    R = load(p, "twin")
    ks = list(R[0]["same"])
    add_up = lambda f: sum(f(r) for r in R)
    return (
        f"{len(R)} pairs of {R[0]['days']} days: identical in everything compared "
        f"{sum(all(r['same'].values()) for r in R)}. Compared: "
        + ", ".join(f"{k} ({add_up(lambda r: r['how many'][k])})" for k in ks)
        + f". The acting agent attributed "
        f"{add_up(lambda r: r['the one who acts: took as its own, and it was'][0])} reactions to itself, and "
        f"was right in {add_up(lambda r: r['the one who acts: took as its own, and it was'][1])}; the twin "
        f"attributed {add_up(lambda r: r['the twin: took as its own, and it was'][0])}, and was right in none"
    )


def the_ages(p):
    """Report in how many lives each part is present at one, two, three and six weeks, on the same seeds."""
    import exp_order as A
    f = parts_of_now(p)
    V = {f"{d} days": load(p, os.path.join("ages", str(d))) for d, _ in AGES}
    V["42 days"] = load(p, os.path.join("thesis", WHOLE))
    N = {k: f(x) for k, x in V.items()}
    C = {k: A.enough_cases(x) for k, x in V.items()}
    q = lambda x, c, k: f"{sum(y[k] for y in x)}" + (
        f" (not enough cases in {missing})" if (missing := sum(not z[k] for z in c)) else ""
    )
    return "\n    ".join(
        [", ".join(f"{k}: {len(x)} runs" for k, x in N.items())]
        + [f"{k}: " + ", ".join(q(N[d], C[d], k) for d in N) for k in N["42 days"][0]]
        + ["parts per life: " + ", ".join(f"{np.mean([sum(y.values()) for y in x]):.1f}" for x in N.values())]
    )

# --- Main experiment, version 7: fourteen conditions, fourteen parts ---

# Only the words of the agent reach the partner, who also reacts to the teacher; the order of the hours is
# split into two conditions. Predicted outcomes, fixed before the runs, in the order of OF_THE_THESIS_NOW and
# with the signs of EXPECTED_IN_THIRTEEN. With delayed reactions, parts 10 and 11 are not determined by
# construction: almost everything that the agent imagines could have been starts from what the teacher tells
# the partner, and the reaction to that is delayed as well.
EXPECTED_IN_FOURTEEN = dict(
    zip(
        PARTS,
        (
            "+==X==XX====",
            "+++?+--X+++X",
            "+========X==",
            "+XX+==XX=XX=",
            "+=X===XX====",
            "+XX+X+XXX+++",
            "+?X??+XX?+++",
            "++X?++XX+++?",
            "+==?==-X==X=",
            "+==-+=-X==X=",
            "+==-+=?X==X=",
            "+XX===XX====",
            "+XX???XX+++X",
            "++X++-XX+++X",
        ),
    )
)


def all_fourteen_together(p):
    """Evaluate the main criterion: all fourteen parts in the same life, only in the whole agent."""
    import exp_order as A
    from scipy.stats import fisher_exact
    N = {b: A.parts(R) for b, R in thesis_runs(p).items()}
    c = {b: sum(all(x.values()) for x in N[b]) for b in N}
    n = len(N[WHOLE])
    floor, ceiling = int(np.ceil(9 * n / 12)), n // 12
    a, z = exact_interval(c[WHOLE], n)
    closest = max(
        (
            (
                c[b],
                fisher_exact([[c[WHOLE], n - c[WHOLE]], [c[b], len(N[b]) - c[b]]], alternative="greater")[1],
            )
            for b in OF_THE_THESIS_NOW
            if b != WHOLE
        ),
        key=lambda x: x[1],
    )
    higher_in = ", ".join(f"{b} {np.mean([sum(x.values()) for x in N[b]]):.1f}" for b in N)
    return (
        c[WHOLE] >= floor and all(c[b] <= ceiling for b in OF_THE_THESIS_NOW if b != WHOLE),
        "lives with all fourteen parts: "
        + ", ".join(f"{b} {c[b]} of {len(N[b])}" for b in N)
        + f". For the whole agent, with {n} lives, the exact interval is {a:.0%} to {z:.0%} of lives; "
        f"against the closest ablation, p = {closest[1]:.2g}. Parts per life: {higher_in}. Lives with each "
        f"part: "
        + "; ".join(f"{k}: " + ", ".join(f"{b} {sum(x[k] for x in N[b])}" for b in N) for k in PARTS),
        f"at least {floor} of {n} in the whole agent, at most {ceiling} in each ablation that the thesis "
        f"names",
    )


def each_lack_of_fourteen(p):
    """Evaluate the predictions of version 7 that were not determined by construction.

    Losses and preservations are scored separately. The outcomes determined by construction only serve as a
    check of the program.
    """
    import exp_order as A
    T = thesis_runs(p)
    N = {b: A.parts(R) for b, R in T.items()}
    C = {b: A.enough_cases(R) for b, R in T.items()}
    c = {k: [0, 0] for k in "+-X="}
    misses, too_few = [], []
    for k, signs in EXPECTED_IN_FOURTEEN.items():
        for b, x in zip(OF_THE_THESIS_NOW, signs):
            if x == "?" or b == WHOLE:
                continue
            t, m, cases = sum(y[k] for y in N[b]), len(N[b]), sum(y[k] for y in C[b])
            # Neither preserved nor lost: there were not enough cases to evaluate the part.
            if x == "+" and t < int(np.ceil(10 * m / 12)) and cases < int(np.ceil(10 * m / 12)):
                too_few.append(f"{k} in {b} ({t} of {cases} with enough cases)")
                continue
            ok = t >= int(np.ceil(10 * m / 12)) if x in "+=" else t <= 2 * m // 12
            c[x][0] += ok
            c[x][1] += 1
            misses += (
                []
                if ok
                else [
                    f"{k} in {b}{' (by construction)' if x in 'X=' else ''}: expected "
                    f"{'preserved' if x in '+=' else 'lost'}, {t} of {m}"
                ]
            )
    return (
        c["-"][0] >= 0.8 * c["-"][1] and c["+"][0] >= 0.85 * c["+"][1],
        f"open predictions confirmed: losses {percent(*c['-'])}, preservations {percent(*c['+'])}; outcomes "
        f"determined by construction: losses {percent(*c['X'])}, preservations {percent(*c['='])}. "
        f"Exceptions: "
        + ("; ".join(misses) or "none")
        + (". Not enough cases to decide: " + "; ".join(too_few) if too_few else ""),
        "at least 80% of the predicted losses and 85% of the predicted preservations; preserved means at "
        "least 10 of the 12 lives, lost means at most 2",
    )


def missing_runs(p):
    """List the conditions whose seeds are not the same as those of the whole agent.

    An incomplete set is not evaluated.
    """
    has = lambda place: {r["s"] for r in load(p, place)}
    base = has(os.path.join("thesis", WHOLE))
    return [
        f"{place} ({', '.join(str(s) for s in sorted(base ^ has(place)))})"
        for place in [
            os.path.join("thesis", b) for b in OF_THE_THESIS_NOW + NOT_NAMED
        ] + [OUT_OF_THE_VOID, "twin"]
        if has(place) != base
    ]


def above_chance(R):
    return {r["s"]: r["choice"]["ours"][0] - r["choice"]["chance"][0] for r in R if "ours" in r["choice"]}


def an_ordered_life_teaches_now(p):
    """Evaluate what the agent learns about the partner, against the life with delayed reactions.

    The agent starts without any opinion of the partner. After six weeks in order, its first choice must be
    better received than an option at random, and better than that of the life of the same seed with the
    partner's reactions delayed.
    """
    T = thesis_runs(p)
    F = {b: above_chance(R) for b, R in T.items()}
    I, H = F[WHOLE], F[ANSWERS]
    o, h, d = (
        np.array(list(I.values())), np.array(list(H.values())), np.array([I[s] - H[s] for s in H if s in I])
    )
    (a, b), (x, y), (c, e) = bootstrap_interval(o), bootstrap_interval(h), bootstrap_interval(d)
    q = lambda k: mean_of([r["choice"][k][0] for r in T[WHOLE] if "ours" in r["choice"]])
    return (
        bool(o.mean() >= 0.05 and a > 0 and d.mean() >= 0.04 and c > 0),
        f"probability of a positive reaction to the option that the agent ranks first {q('ours'):.1%}; to "
        f"one at random {q('chance'):.1%}; to the one ranked first by its initial beliefs "
        f"{q('prior only'):.1%}; to the best one {q('oracle'):.1%}. First choice above chance: in the "
        f"ordered life {o.mean():+.3f} (from {a:+.3f} to {b:+.3f}), with the reactions delayed "
        f"{h.mean():+.3f} (from {x:+.3f} to {y:+.3f}); the ordered life above the other by {d.mean():+.3f} "
        f"(from {c:+.3f} to {e:+.3f}), in {int((d > 0).sum())} of {len(d)}. First choice above chance in "
        f"every condition: "
        + "; ".join(f"{b} {mean_of(list(v.values())):+.3f}" for b, v in F.items() if v),
        "in the ordered life at least 0.05 above chance, with the interval above zero; and at least 0.04 "
        "above the life of the same seed with the reactions delayed, with the interval above zero",
    )


def whose_now(p):
    """Evaluate whether the agent recognises its own effects when the partner also reacts to the teacher.

    Reported against two baselines: attributing every reaction to itself, and attributing to itself every
    reaction that follows an utterance within three minutes, or within one.
    """
    import exp_order as A
    T = thesis_runs(p)
    N = sum(x["knows which effects are its own"] for x in A.parts(T[WHOLE]))
    n = len(T[WHOLE])
    need = int(np.ceil(10 * n / 12))
    q = lambda b, k: sum(r["whose"][k] for r in T[b])
    f = lambda b: (
        f"{b}: {q(b, 'partner_reactions')} reactions of the partner, {q(b, 'to_it')} of them to the agent "
        f"({q(b, 'to_it') / max(1, q(b, 'partner_reactions')):.1%}, the precision of attributing all of them "
        f"to itself); reactions to its utterances recognised "
        f"{percent(q(b, 'and it was'), q(b, 'partner reacted'))}, and attributions to itself that were right "
        f"{percent(q(b, 'and it was'), q(b, 'took as its own'))}; precision of attributing to itself every "
        f"reaction within three minutes of an utterance "
        f"{percent(q(b, 'of_those_to_it'), q(b, 'within_three_minutes_of_speaking'))}, and only those of the "
        f"next minute {percent(q(b, 'of_the_next_minute_to_it'), q(b, 'in_the_next_minute'))}"
    )
    return (
        N >= need,
        f"the whole agent: the part is present in {N} of {n} lives. "
        + ". ".join(f(b) for b in (WHOLE, HOUSE, ANSWERS))
        + f". The witness attributed to itself {q(OPEN_LOOP, 'took as its own')} reactions that were to "
        f"others (life by life, "
        + ", ".join(
            f"{r['whose']['took as its own']} of {r['whose']['partner reacted right after']} that came right "
            f"after its utterances"
            for r in T[OPEN_LOOP]
        )
        + ")",
        f"at least {need} of {n} lives",
    )


def two_orders(p):
    """Evaluate the double dissociation between the two orders of the hours, seed by seed.

    Without the order of the events of the services the agent must lose the knowledge of what causes what,
    and only that; without the order of the reactions, the recognition of its own effects, and only that.
    """
    import exp_order as A
    T = thesis_runs(p)
    N = {b: A.parts(T[b]) for b in (HOUSE, ANSWERS)}
    crossed = sum(
        not x["knows what caused what"]
        and x["knows which effects are its own"]
        and y["knows what caused what"]
        and not y["knows which effects are its own"]
        for x, y in zip(N[HOUSE], N[ANSWERS])
    )
    needed = int(np.ceil(9 * len(N[HOUSE]) / 12))
    q = {
        (b, k): (sum(x[k] for x in N[b]), len(N[b]))
        for b in N
        for k in ("knows what caused what", "knows which effects are its own")
    }
    stays = lambda x: x[0] >= int(np.ceil(10 * x[1] / 12))
    removed = lambda x: x[0] <= 2 * x[1] // 12
    a, b, c, d = (
        q[x]
        for x in (
            (HOUSE, "knows what caused what"),
            (HOUSE, "knows which effects are its own"),
            (ANSWERS, "knows what caused what"),
            (ANSWERS, "knows which effects are its own"),
        )
    )
    return (
        removed(a) and stays(b) and stays(c) and removed(d) and crossed >= needed,
        f"double dissociation within the same seed in {crossed} of {len(N[HOUSE])}; with the services "
        f"events shuffled, the agent knows what caused what in {a[0]} of {a[1]} and which effects are its "
        f"own in {b[0]} of {b[1]}; with the reactions delayed, it knows what caused what in {c[0]} of {c[1]} "
        f"and which effects are its own in {d[0]} of {d[1]}",
        "the part that depends on the missing order in at most 2 of 12 lives, and the other part in at least "
        "10, in both conditions; and the double dissociation within the same seed in at least "
        + f"{needed}",
    )


def with_time(p):
    """Report the learning curves by week, and the recovery after each change of the team. No criterion.

    If a shuffled life only lacked time, its curve would rise slowly like that of the ordered life.
    """
    T = {b: R for b, R in thesis_runs(p).items() if b in (WHOLE, HOUSE, ANSWERS, DAYS)}
    pc = lambda R, k: (lambda a, n: f"{a / n:.0%}" if n >= 20 else "-")(
        sum(r["causes"].get(k + " right", 0) for r in R), sum(r["causes"].get(k, 0) for r in R)
    )
    e = lambda R, w: (lambda v: f"{mean_of(v):+.2f}" if len(v) > 2 else "-")(
        [
            r["choice"][f"ours week {w}"][0] - r["choice"][f"chance week {w}"][0]
            for r in R
            if f"ours week {w}" in r["choice"]
        ]
    )
    return "\n    ".join(
        [
            f"{b}: right causes, by week of life: "
            + ", ".join(pc(R, f"week {w}") for w in range(6))
            + "; first choice above chance: "
            + ", ".join(e(R, w) for w in range(6))
            for b, R in T.items()
        ]
        + [
            f"{b}: right causes, by day after each change of the team: "
            + ", ".join(pc(R, f"day {k}") for k in range(7))
            + "; only for the events of members that have just moved in: "
            + ", ".join(pc(R, f"newcomer {k}") for k in range(7))
            for b, R in T.items()
            if b in (WHOLE, HOUSE)
        ]
    )


def the_told_life(p):
    """Report which scenes the agent selects for its life story, against the reader baseline. No criterion.

    The reader has the same memory, vocabulary and frame, and samples the scenes uniformly at random.
    """
    import exp_order as A
    q = lambda T, k: (lambda a, n: a / n if n else float("nan"))(*(sum(x[j] for x in T[k]) for j in (0, 1)))
    out = []
    for b, R in thesis_runs(p).items():
        T = A.numbers(R)
        if "rarer than" in T and sum(n for _, n in T["rarer than"]):
            out.append(
                f"{b}: the told scenes are rarer than {q(T, 'rarer than'):.0%} of the events of the life "
                f"(reader, {q(T, 'the reader, rarer than'):.0%}; clever reader, which tells the rarest "
                f"scenes, {q(T, 'the clever reader, rarer than'):.0%}); real turning points told "
                f"{q(T, 'turning points of its life that it tells'):.1f} "
                f"({q(T, 'the reader, turning points told'):.1f}; "
                f"{q(T, 'the clever reader, turning points told'):.1f}); scenes told as later than the "
                f"previous one that were {q(T, 'said to come later, and did'):.0%} (in reverse order, "
                f"{q(T, 'told backwards'):.0%}); steps that go forward in time {q(T, 'goes forward'):.0%}; "
                f"scenes still told two weeks later {q(T, 'scenes still told two weeks later'):.0%} "
                f"({q(T, 'the reader, scenes still told'):.0%}; in common with the story of another life, "
                f"{q(T, 'scenes in common with another'):.0%})"
            )
    return "\n    ".join(out)


def the_thesis(p):
    import contextlib, io, exp_order as A
    with contextlib.redirect_stdout(io.StringIO()) as x:
        A.summary([r for R in thesis_runs(p).values() for r in R])
    return x.getvalue().rstrip().replace("\n", "\n    ")


def from_every_deletion(p):
    import exp_every_deletion as A
    return (
        [(x, A.rows(x)) for r in load(p, "every_episode") for x in r["r"] if x["same"] == 0],
        [[(x, A.rows(x)) for x in r["r"] if x["same"] == 0] for r in load(p, "every_episode")],
    )


def reason_and_placebo(p):
    L, _ = from_every_deletion(p)
    removed = lambda d: d >= 2
    single = lambda ls, i: next(l for l in ls if l["i"] == i)
    c = mean_of([removed(single(ls, x["k"])["outcome"]) for x, ls in L])
    z = mean_of([removed(x["remade"]) for x, _ in L])
    o = [removed(l["outcome"]) for x, ls in L for l in ls if l["i"] != x["k"]]
    q = [removed(l["outcome"]) for x, ls in L for l in ls if l["i"] != x["k"] and l["pull"] > 0.02]
    return (
        c >= 0.25 and z <= 0.02 and c >= 2 * mean_of(q),
        f"utterances that disappear without the cited episode {c:.1%} of {len(L)}; with the beliefs refitted "
        f"and nothing removed {z:.1%}; without another episode that could also have been cited "
        f"{mean_of(q):.1%} of {len(q)}; without any other {mean_of(o):.1%} of {len(o)}",
        "at least 25%; at most 2%; and at least twice the share without another episode that could have been "
        "cited",
    )


def reason_and_guess(p):
    """Compare the episode cited by the agent with the one that an external explanation would cite.

    Only the utterances in which the two differ are used, to find which of the two deletions makes the
    utterance disappear.
    """
    _, V = from_every_deletion(p)
    removed = lambda d: d >= 2
    single = lambda ls, i: next(l for l in ls if l["i"] == i)
    t, all_met = [], []
    for n in ("most similar", "from outside"):
        D = [
            [
                (removed(single(ls, x["k"])["outcome"]), removed(single(ls, x["who"][n])["outcome"]))
                for x, ls in v
                if x["who"][n] is not None and x["who"][n] != x["k"]
            ]
            for v in V
        ]
        a, i, j = range_of_shares(
            [(sum(a for a, _ in v), len(v)) for v in D], [(sum(b for _, b in v), len(v)) for v in D]
        )
        only = [sum(a and not b for v in D for a, b in v), sum(b and not a for v in D for a, b in v)]
        t.append(
            f"against the explanation \"{n}\", in the {sum(map(len, D))} utterances in which the two differ: "
            f"{a:+.1%} (from {i:+.1%} to {j:+.1%}); only the deletion of the cited episode has an effect in "
            f"{only[0]}, only that of the other in {only[1]}"
        )
        all_met.append(i > 0 and only[0] >= 2 * only[1])
    return (
        all(all_met),
        "; ".join(t),
        "against each of the two explanations, the interval above zero, and the cited episode alone with an "
        "effect at least twice as often as the other alone",
    )


def the_utterances(p):
    import exp_utterances as A
    return A.summary(load(p, "utterances"))


def the_worlds(p):
    import contextlib, io, exp_order as A
    with contextlib.redirect_stdout(io.StringIO()) as x:
        A.summary([r for b in WORLDS for r in load(p, os.path.join("order", b))])
    return x.getvalue().rstrip().replace("\n", "\n    ")


def exploration(p):
    import exp_exploration as A
    return A.summary(load(p, "exploration"))


def in_all(p):
    import exp_every_deletion as A
    return A.summary(load(p, "every_episode"))


def fair_choice(p):
    import exp_fair_choice as A
    return A.summary(load(p, "fair_choice"))


def where_reasons_come_from(p):
    import exp_where_from as A
    return A.summary(load(p, "where_from"))


def learner_links(p):
    """Report the causal links learned by observing the environment, without speaking.

    The links are compared with the simulator's table of causes.
    """
    R = load(p, "learner")
    c, a = (
        sum((collections.Counter(r[k]) for r in R), collections.Counter())
        for k in ("direct_links", "old_links")
    )
    n = lambda c: c["right_one"] + c["wrong"]
    return (
        f"{len(R)} runs: causal links that are right {percent(c['right_one'], n(c))}, besides {c['enables']} "
        f"enabling conditions and {c['hour']} links to the hour; with the earlier linking method, "
        f"{percent(a['right_one'], n(a))}; found "
        f"{percent(sum(r['found'] for r in R), sum(r['shown'] for r in R))} of those shown at least five "
        f"times by the environment; calibration error {mean_of([r['calibration_error'] for r in R]):.3f}; "
        f"most common errors: "
        + ", ".join(
            f"{x[0]} → {x[1]} ({k})"
            for x, k in collections.Counter(tuple(e[:2]) for r in R for e in r["wrong_links"]).most_common(5)
        )
    )


def sometimes_links(p):
    x = [o for r in load(p, "new_kinds") + load(p, "hidden_kinds") for o in r["now and then"] if o[6]]
    c = collections.Counter(f"{o[0]} → {o[1]} | {o[2]}" for o in x)
    return (
        f"{len(x)} links that hold only under a condition; the condition improved the prediction over the "
        f"next seven days in {sum(o[7] > 0 for o in x)}; per occasion "
        f"{sum(o[7] for o in x) / max(1, sum(o[6] for o in x)):+.3f} (log probability, "
        f"{sum(o[6] for o in x)} occasions); most frequent: "
        + "; ".join(f"{k} ({n})" for k, n in c.most_common(6))
    )


CRITERIA = (
    ("1. What the agent learns about the partner improves its choice", choice_quality),
    ("2. The cited episode is a cause of the utterance", reason),
    ("3. The cited habit is a cause of the turning point", turning_point),
    ("4. Self-directed goals change behaviour", life_project),
    ("5. The self-model influences behaviour", other_self),
    ("6. Remembered feedback governs behaviour", memory_governs),
    ("7. A second silence of the partner is noticed sooner than a first one", silence),
    ("8. Events are linked to their causes", reasons),
    ("9. The weekly pattern is discovered without supervision", week),
    ("10. Imagined episodes are increasingly mistaken for lived ones as they age", source),
    ("11. The life story is that of the agent's own life", told_life),
)
CRITERIA_FULL = (
    ("12. The cause given for an internal state is its cause", inner_reason),
    ("13. Unannounced changes of the internal state are noticed", changed_in_secret),
    ("14. Kinds that are not on the initial list are found", finds_kinds),
    ("15. The conditions under which the new kinds hold are learned", time_of_kinds),
    ("16. The new kinds are used when their conditions hold", uses_kinds),
    ("17. A kind removed from the initial list is reconstructed", refit),
    ("18. 'I' and 'you' are learned from overheard conversation", i_and_you),
    ("19. The agent learns to speak", language),
    ("20. Causal attribution is as accurate as that of the best baseline", baselines),
)
EXPLORATION_CRITERIA = (
    ("E1. The utterances that the agent identifies as exploration depend on it", exploration_is_true),
    ("E2. The agent reports its exploration and still reports the episode it cites", exploration_is_said),
)
ORDER_CRITERIA = (
    ("O1. Speech requires the order of the words and the scene of each sentence", order_for_speech),
    ("O2. The use of \"I\" requires the scene of each sentence", order_for_i),
    ("O3. Causal knowledge requires the order of the hours", order_for_causes),
    (
        "O4. Without the order of the hours, the cited reasons are no longer true but still weigh in the act",
        order_for_reasons,
    ),
    ("O5. The history of the life requires the order of the days", order_for_history),
    ("O6. With all the orders undone, almost no speech or life story remains", order_of_nothing),
    ("O7. The six parts occur together only in the ordered life", order_for_narrator),
)
THESIS_CRITERIA = (
    ("T1. All the parts occur together only in the whole agent in the ordered life", whole_narrator),
    ("T2. Each ablation removes the predicted parts and preserves the others", each_lack),
    ("T3. With the hours shuffled, learning makes the choice worse than the initial beliefs", learning_wrong),
)
CRITERIA_OF_THIRTEEN = (
    (
        "N1. All the parts occur together only in the whole agent, in an ordered life and a responsive "
        "environment",
        all_thirteen_together,
    ),
    ("N2. Each ablation removes the predicted parts and preserves the others", each_lack_of_the_open_cells),
    (
        "N3. Without initial opinions of the partner, an ordered life improves the choice, and by more than "
        "a shuffled one",
        an_ordered_life_teaches,
    ),
    ("N4. The agent recognises the effects of its own acts", whose_was_it),
    (
        "N5. Specificity: ablating components that the thesis does not name preserves the full set of parts",
        not_any_cut,
    ),
    (
        "N6. Recovery: an agent moved from the empty environment to the full one acquires the full set of "
        "parts",
        leaves_the_void,
    ),
)
CRITERIA_OF_FOURTEEN = (
    (
        "N1. All the parts occur together only in the whole agent, in an ordered life and a responsive "
        "environment (main criterion)",
        all_fourteen_together,
    ),
    ("N2. Each ablation removes the predicted parts and preserves the others", each_lack_of_fourteen),
    (
        "N3. Without initial opinions of the partner, an ordered life improves the choice, and by more than "
        "one with delayed reactions",
        an_ordered_life_teaches_now,
    ),
    (
        "N4. The agent recognises the effects of its own acts when the partner also reacts to the teacher",
        whose_now,
    ),
    (
        "N5. Specificity: ablating components that the thesis does not name preserves the full set of parts",
        not_any_cut,
    ),
    (
        "N6. Recovery: an agent moved from the empty environment to the full one acquires the full set of "
        "parts",
        leaves_the_void,
    ),
    ("N7. Double dissociation: each order of the hours supports its own part", two_orders),
)
REASON_CRITERIA = (
    (
        "R1. The utterance depends on the cited episode, and refitting the beliefs alone does not change it",
        reason_and_placebo,
    ),
    ("R2. The agent's own explanation is more accurate than external explanations", reason_and_guess),
)
# Conditions that each criterion reads. If one of them is missing the criterion is not measured, so that it
# cannot be met for lack of contrary evidence.
language_arm = lambda b: os.path.join("language", b)
NEEDS = {
    **{f: tuple(os.path.join("thesis", b) for b in CONDITIONS) for _, f in THESIS_CRITERIA},
    **{
        f: (OUT_OF_THE_VOID,)
        if f is leaves_the_void
        else tuple(
            os.path.join("thesis", b) for b in (NOT_NAMED if f is not_any_cut else OF_THE_THESIS + NOT_NAMED)
        )
        for _, f in CRITERIA_OF_THIRTEEN
    },
    **{
        f: (OUT_OF_THE_VOID,)
        if f is leaves_the_void
        else tuple(os.path.join("thesis", b) for b in OF_THE_THESIS_NOW + NOT_NAMED)
        for _, f in CRITERIA_OF_FOURTEEN
        if f not in (not_any_cut, leaves_the_void)
    },
    **{f: ("every_episode",) for _, f in REASON_CRITERIA},
    exploration_is_true: ("exploration",),
    exploration_is_said: ("exploration",),
    **{f: tuple(os.path.join("order", b) for b in WORLDS) for _, f in ORDER_CRITERIA},
    choice_quality: ("choice",),
    reason: ("deletion",),
    turning_point: ("turning_point",),
    life_project: ("turning_point",),
    other_self: ("other_self",),
    memory_governs: ("fork",),
    silence: ("two_silences", "one_silence"),
    reasons: ("causes",),
    week: ("causes",),
    source: ("causes",),
    told_life: ("life_story",),
    inner_reason: ("interoception",),
    changed_in_secret: ("interoception",),
    finds_kinds: ("new_kinds",),
    time_of_kinds: ("new_kinds",),
    uses_kinds: ("new_kinds", "new_kinds_off"),
    refit: ("hidden_kinds",),
    i_and_you: (language_arm("full"), language_arm("no_conversation")),
    language: (language_arm("full"), language_arm("given"), language_arm("shuffled")),
    baselines: ("baselines",),
}


def judge(folder):
    has = lambda x: os.path.isdir(os.path.join(folder, x))
    TRUE_INTERVAL["on"] = has(os.path.join("thesis", HOUSE))
    remaining = missing_runs(folder) if has(os.path.join("thesis", HOUSE)) else []
    if remaining:
        print(
            "INCOMPLETE SET, main experiment not evaluated. Missing or extra seeds: " + "; ".join(remaining)
        )
    # Criterion 7 was not met in three experiments and was not repeated: it is evaluated only if its runs
    # exist.
    new_runs = has("utterances")
    earlier_criteria = tuple(x for x in CRITERIA if x[1] is not silence or has("one_silence"))
    for name, f in (
        (
            ()
            if remaining
            else CRITERIA_OF_FOURTEEN
            if has(os.path.join("thesis", HOUSE))
            else CRITERIA_OF_THIRTEEN
            if has(os.path.join("thesis", VOID))
            else THESIS_CRITERIA
            if has("thesis")
            else ()
        )
        + (REASON_CRITERIA if new_runs else ())
        + (earlier_criteria if has("choice") else ())
        + (CRITERIA_FULL if has("interoception") else ())
        + (EXPLORATION_CRITERIA if has("exploration") else ())
        + (ORDER_CRITERIA if has("order") else ())
    ):
        missing = [x for x in NEEDS[f] if not load(folder, x)]
        try:
            ok, message, required = (None, "no data: " + ", ".join(missing), "") if missing else f(folder)
        except Exception as x:
            ok, message, required = None, f"no data ({type(x).__name__}: {x})", ""
        print(
            f"{name}  ->  {'not measured' if ok is None else 'met' if ok else 'NOT MET'}\n    result: "
            f"{message}\n    required: {required}"
        )
    for name, place, f in (
        ("Memory span needed for the choice", "memory_span", memory_span),
        ("Order of the sentences and language learning", os.path.join("language", "school"), order),
        ("Causal links that hold only under a condition", "new_kinds", sometimes_links),
        ("Origin of \"I\" and \"you\"", os.path.join("who_to_whom", TO_WHOM_ARMS[0]), who_to_whom),
        ("Deletion of every episode, one at a time", "every_episode", in_all),
        ("Alternative learners for the choice, with the same information", "fair_choice", fair_choice),
        ("Origin of the causes given for internal states", "where_from", where_reasons_come_from),
        ("Learned causal links, right and wrong", "learner", learner_links),
        ("The agent's account of its own exploration", "exploration", exploration),
        ("The same life with one order undone", os.path.join("order", WHOLE), the_worlds),
        ("Value of the utterances, and other explanations of them", "utterances", the_utterances),
        ("Main experiment: the whole agent and its ablations", os.path.join("thesis", WHOLE), the_thesis),
        ("Age at which each part appears", os.path.join("ages", str(AGES[0][0])), the_ages),
        ("Learning curves and recovery after each change", os.path.join("thesis", HOUSE), with_time),
        (
            "Selection of scenes for the life story, against the reader baseline",
            os.path.join("thesis", HOUSE),
            the_told_life,
        ),
        ("Twin of the acting agent", "twin", the_twins),
    ):
        if not load(folder, place):
            continue
        try:
            print(f"{name} (no criterion)\n    {f(folder)}")
        except Exception as x:
            print(f"{name} (no criterion)\n    not available ({type(x).__name__}: {x})")
    base = {r["s"]: r for r in load(folder, "choice")}
    if not base:
        return
    print("\nContribution of each component (no criterion; the same runs with one component removed)")
    for o in ("full",) + COMPONENTS + ("interoception", "new_kinds"):
        R = {
            r["s"]: r
            for r in (load(folder, os.path.join("without", o)) if o != "full" else base.values())
            if r["s"] in base
        }
        if R:
            v = lambda k: mean_of([r["value"][k] for r in R.values()])
            day = lambda k: mean_of([r[k] / r.get("days", 28) for r in R.values()])
            d = [r["value"]["ours"] - base[s]["value"]["ours"] for s, r in R.items()]
            print(
                f"    {'full' if o == 'full' else 'without ' + o:14s} value of the choice {v('ours'):.3f} "
                f"(shuffled {v('shuffled reactions'):.3f}); utterances per day {day('utterances'):.2f}; well "
                f"received {day('effects'):.2f}"
                + (
                    f"; choice worse than that of the full agent in {sum(x < 0 for x in d)} of {len(d)}"
                    if o != "full"
                    else ""
                )
            )


if __name__ == "__main__":
    which, folder = sys.argv[1], sys.argv[2]
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    if which == "earlier":
        run_queue(
            what_to_run(
                755,
                dict(
                    turning_point=20,
                    fork=12,
                    deletion=12,
                    other_self=12,
                    life_story=12,
                    choice=20,
                    causes=12,
                    silence=12,
                    components=12,
                ),
            ),
            folder,
            k,
        )
    if which == "held-out":
        run_queue(
            what_to_run(
                795,
                dict(
                    turning_point=20,
                    fork=12,
                    deletion=12,
                    other_self=12,
                    life_story=12,
                    choice=20,
                    causes=12,
                    silence=12,
                    components=12,
                ),
            )
            + what_to_run_full(
                795,
                dict(
                    interoception=12,
                    new_kinds=24,
                    hidden_kinds=12,
                    language=12,
                    school=6,
                    baselines=12,
                    memory_span=24,
                    components=12,
                ),
                801,
            ),
            folder,
            k,
        )
    if which in ("held-out", "to-whom"):
        run_queue(what_to_run_to_whom(795, 12), folder, k)
    if which in ("held-out", "more"):
        run_queue(what_to_run_more(795), folder, k)
    if which in ("held-out", "exploration"):
        run_queue(what_to_run_exploration(849), folder, k)
    if which in ("held-out", "order"):
        run_queue(what_to_run_order(873), folder, k)
    if which == "thesis-before":
        run_queue(what_to_run_thesis(897), folder, k)
    if which == "faculties-before":
        run_queue(what_to_run_faculties(897), folder, k)
    if which == "ages-before":
        run_queue(what_runs_ages(897), folder, k)
    if which == "thesis-interrupted":
        run_queue(runs_of_the_thirteen(945), folder, k)
    if which == "thesis-6":
        run_queue(runs_of_the_thirteen(993), folder, k)
    if which == "faculties-6":
        run_queue(what_to_run_faculties(993), folder, k)
    if which == "ages-6":
        run_queue(what_runs_ages(993), folder, k)
    if which == "thesis":
        run_queue(what_runs_thesis_now(1041), folder, k)
    if which == "faculties":
        run_queue(what_to_run_faculties(1065, 20), folder, k)
    if which == "ages":
        run_queue(what_runs_ages(1041), folder, k)
    if which not in (
        "earlier",
        "held-out",
        "to-whom",
        "more",
        "exploration",
        "order",
        "thesis-before",
        "faculties-before",
        "ages-before",
        "thesis-interrupted",
        "thesis-6",
        "faculties-6",
        "ages-6",
        "thesis",
        "faculties",
        "ages",
        "rehearsal",
        "judge",
    ):
        raise SystemExit(f"Unknown command '{which}'.\n{__doc__}")
    if which == "rehearsal":
        run_queue(
            what_to_run(
                int(sys.argv[4]) if len(sys.argv) > 4 else 625,
                dict(
                    turning_point=8,
                    fork=4,
                    deletion=4,
                    other_self=4,
                    life_story=6,
                    choice=8,
                    causes=4,
                    silence=6,
                    components=3,
                ),
            ),
            folder,
            k,
        )
    judge(folder)
