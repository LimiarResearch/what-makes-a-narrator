# What makes a narrator?

Code, recorded lives and study protocols for the paper **What Makes a Narrator? A Closed-Loop Agent That Tells Its Own Life and Acts Inside the Story It Makes Up**, by Gabriel Santos, Limiar Research.

- Paper: [`paper/paper.pdf`](paper/paper.pdf)
- Archive: [doi:10.5281/zenodo.25629926](https://doi.org/10.5281/zenodo.25629926) ([what it holds, and when you need it](#what-is-in-the-zenodo-archive))
- Repository: [github.com/LimiarResearch/what-makes-a-narrator](https://github.com/LimiarResearch/what-makes-a-narrator)
- Contact: gabriel@limiarresearch.com.br

## Overview

A narrator is always in the present, telling itself the story of what is happening to it. The paper asks what a system needs in order to be one. Its thesis is functionalist: a narrator is what a system becomes when it lives a history in order, acts on the world and
perceives what its acts caused, observes itself, and imagines what is not happening.

This repository contains a small agent built to test that thesis, the simulator in which it lives, and the experiments. The agent uses no language model and
no pretrained network. It starts without words, memories or opinions, lives 42 simulated days in one-minute steps, learns language, causes and the preferences of
its listener from experience, and generates the story of its own life.

![The environment and the agent](paper/figures/loop.svg)

The environment simulates the work of a small software team: eight *services* (code, tests, review, release, research, database, backup, mail), one *partner* (a
simulated person who listens to the agent and reacts) and a *teacher*, whose sentences the agent learns from.

**Method.** No life is graded. A life is copied at a given minute, the copies continue with a single difference, and their behaviour is compared (*branched
lives*). One copy differs only in the agent's random numbers, which gives the variation due to chance.

## Results

| Intervention | Outcome |
|---|---|
| The story that the agent makes up about its present is kept or dissolved, for three hours | When the helper of the story arrives, the agent makes its move, in that minute or the next five, in 21.5% of the cases, against 2.8% without the story |
| The helper of that story is replaced by an event drawn at random | The moment of action moves to the arrival of the new helper: 21.2%, against 7.6% without the replacement |
| The history is out of order from the first day, with sentences intact | 94.1% of its sentences are right and it says "I", but it gives the right cause of 3.6% of the events, against 86.1%, and in 7 of 12 lives it never generates a life story. It spends 38% of its waking time on what it makes up, against 15% |
| The words of each sentence are out of order as well | It does not learn to speak: 3.2% of its sentences are right |
| One order at a time is undone | Without the order of words, 2.7% of the sentences and 87.2% of the causes are right; without that of events, 96.3% and 3.7%; without that of days, it finds 0.3 real turning points in its life instead of 4.4 |
| Nobody hears the agent, which perceives the same life (*witness*) | 0.9 sentences per life story attribute an outcome to its own acts, against 2.9. Of the episodes told in this way, 0 of 24 happened, against 110 of 118 in the agent |
| Nothing of what it makes of its own life feeds back (*without autobiography*) | 22.2% of its utterances in the last two weeks are lies, against 11.3% |
| It keeps or loses a goal formed at the end of a phase of its life | In 49 of 54 cases its behaviour moves in the direction of the goal |
| One day of complaints about its usual manner of speaking | That manner is used 30% less over the next three days. Chance alone: 4% |
| Only its memory is changed: the last eight days now ended in complaints | 67% less |
| The reaction to a story: laugh, complaint or none | Ten minutes later, the answer to "how are you?" differs in 89% of the cases after a complaint, against 3% by chance. Three days later, 79% against 75% |
| The agent is replaced by a program with the appearance of a narrator (*chronicler*) | Neither the day of complaints nor the false memory changes its behaviour |

The agent learns to speak from what it hears. At 27 days, 95.6% of the sentences that it is asked for are right, and 97.4% of those that it has
never heard. It also makes words that nobody said to it, as children do: *mintei* for *menti* ("I lied"). There are 143 different ones in the 72 recorded lives of
the complete agent, and every life has some (exploratory analysis).

The conjunction of the four conditions is not demonstrated. The direction of several effects follows from hand-written rules, and what the experiments measure
is the size of the effects. Sections 7 and 8 of the paper discuss the limits and the closest related work.

## Installation

Python 3.12 or later, NumPy and SciPy. No GPU is needed.

```
pip install -r requirements.txt
```

Tested with Python 3.14.4 on Linux and 3.13.3 on Windows, with NumPy 2.5.5 and SciPy 1.18.1.

## Quick start

```
python demo.py
```

In two or three minutes this simulates three weeks of two paired lives: the complete agent, and a copy without senses turned inward. It prints the stream of
thought of each on the last morning, and the answers of each when asked who it is, what its life has been, and why it said the last thing it said.
`python demo.py open_loop` compares the agent with the witness. The agent hears and speaks Portuguese; a literal English version is printed under every sentence.

## Reproducing the results

**From the recorded lives.** Each command recomputes the numbers of one part of the paper.

```
python experiments/four_report.py results/four-comparisons numbers.json     Experiments 1 to 4
python experiments/audit_lies.py results/four-comparisons/raw numbers.json  truth of the lies and reports; adds to the same file
python experiments/autobiography_report.py results/autobiography results/four-comparisons     Experiment 5
python experiments/present_report.py results/present/story results/present/noticing results/present/knows present_numbers.json     Experiment 6
python experiments/order_report.py results/order-of-life/order results/order-of-life/telling order_numbers.json     Experiment 7
python experiments/counts_for_referees.py results referees_numbers.json     post hoc analyses
python experiments/word_forms.py recorded results recorded.json             words that nobody said to the agent: the list, with frequency, first occurrence and lives
python experiments/word_forms.py summary recorded.json results/word-forms/asked word_forms_numbers.json     their numbers in the paper
python paper/build_article.py results/four-comparisons/numbers.json results/four-comparisons results/held-out     the paper, from its source and the numbers stored there
```

**New simulations.** Set `OPENBLAS_NUM_THREADS=1` first: the matrices are small, and more threads only slow the program down.

```
python experiments/exp_four.py 1161 whole all                               one life of Experiments 1 to 4 with its branches (about fifteen minutes)
python experiments/exp_four.py 1161 chronicler all                          the control program in the same environment
python experiments/exp_autobiography.py 1209 no_autobiography telling       one life of Experiment 5 (about two minutes)
python experiments/exp_present.py 1257                                      one life of Experiment 6 with its branches (about five minutes where the system can fork, longer on Windows)
python experiments/exp_order.py 1305 history 42 16                          one life of Experiment 7 (about five minutes)
python experiments/word_forms.py asked 1065                                 one life of the language test, with the forms that it had not heard (about a minute)
```

The number is the seed of the environment. With the variable `RAW` set to a folder, a life also stores its raw record there. The condition `goals_of_another` needs
`DONORS=results/autobiography`, where the lives that provide the goals are.

**Determinism.** The same program on the same machine with the same seed reproduces the same life, to the last word. The recorded lives were run on Linux with
`PYTHONHASHSEED=0` by the original version of the program, written in Portuguese, and converted to English. This version reproduces most of them exactly, and not
all. In a separate test of the deposit, 25 lives from all seven experiments were run again: 21 were identical, two differed in a single sentence, and two
diverged (the story of environment 1269 and the witness of 1161). Of the 24 lives with a story in progress, 22 are reproduced word for word, one differs in a
sentence, and one diverges on day 12, when one version finds words for a thought and the other does not. Rounding may also change a choice between two machines. The
conclusions rest on many lives, and not on one.

## Repository structure

| Path | Content |
|---|---|
| `paper/` | The paper, its source, and the programs that build it |
| `docs/the_agent.md` | Complete description of the agent: equations, constants, and the list of what is hand-written |
| `protocols/` | Study protocols: conditions, seeds, measures, thresholds, predictions and amendments of every evaluation |
| `experiments/` | Programs that run and analyse the experiments |
| `results/` | Recorded lives and reports |

### The agent

| File | Content |
|---|---|
| `agent.py` | Main loop, minute by minute, without language |
| `narrator.py` | The same agent with language: hears, speaks, answers questions |
| `workspace.py` | Stream of thought: competition for the current thought, and transitions between thoughts |
| `memory.py` | Episodic memory: encoding, forgetting, retrieval, and source monitoring (lived or imagined) |
| `event_graph.py` | Causal learning from event timing |
| `threads.py`, `routines.py` | Open expectations; hourly and weekly regularities |
| `appraisal.py` | Valence and emotion of events; hand-set values |
| `interoception.py` | Senses turned inward: normal ranges of the internal variables, and detection of deviations |
| `imagination.py`, `long_story.py`, `story_shapes.py` | Composition of scenes that are not happening, and of fiction |
| `story_in_progress.py` | The story that the agent makes up about its present (Experiment 6 only) |
| `partner_model.py` | Model of the partner, refitted every night from remembered acts |
| `acting.py` | Decision to speak: topic, manner of speaking, and stored reason |
| `regimes.py` | Detection of lasting changes in the partner's behaviour |
| `nightly.py`, `time_scales.py`, `life_story.py` | Nightly consolidation: the story of the day, of a phase, and of the whole life |
| `language.py`, `telling.py`, `inner_speech.py` | Language learning from sentences in context; production; inner speech |
| `new_kinds.py` | Discovery of statement types that are on no predefined list, and of conditions on causal links |
| `body.py` | Facial expression and mirror. The paper draws no conclusion from the mirror |

### The environment and utilities

| File | Content |
|---|---|
| `world.py`, `workshop.py` | The simulator: services, partner and causal ground truth, which the agent never reads. The code calls the services *agents* |
| `teacher.py` | The simulated speaker, with a hand-written grammar |
| `gloss.py` | English glosses of the agent's Portuguese. Not used by the agent |
| `recorded_names.py` | Original symbol names, needed to reproduce the recorded lives draw by draw |
| `regression_checks.py` | Ten fast regression checks |
| `run_life.py`, `demo.py`, `demo_kinds.py` | One run without language; demonstrations |

### The experiments

| File | Content |
|---|---|
| `exp_four.py`, `four_report.py`, `four_figures.py`, `audit_lies.py` | Experiments 1 to 4: runs, analysis, Figures 1 and 2, truth of lies and reports |
| `exp_autobiography.py`, `autobiography_report.py` | Experiment 5: ablation of the autobiography |
| `exp_present.py`, `exp_noticing.py`, `exp_what_it_knows.py`, `present_report.py`, `present_figure.py` | Experiment 6: the story in progress, noticing of internal signals, causal beliefs, analysis, Figure 3 |
| `exp_order.py`, `exp_out_of_the_void.py`, `order_report.py`, `order_figure.py` | Experiment 7: orders undone, empty environment, analysis, Figure 4 |
| `chronicler.py`, `exp_chronicler_exam.py` | The control program, and its evaluation with the fourteen parts of version 7 |
| `counts_after_opening.py`, `counts_for_referees.py` | Post hoc analyses. The first reads the raw records of every condition, which are in the [Zenodo archive](#what-is-in-the-zenodo-archive) |
| `word_forms.py` | Exploratory analysis of the word forms that the agent produces without having heard them (Section 6.1) |
| `raw_record.py`, `a_few_minutes.py` | Raw record of a life; a readable excerpt of a life |
| `paper_numbers.py`, `run_all.py` and the other programs | Evaluations of the earlier versions of the agent, and the numbers that the paper takes from `results/held-out` (Section 6.1, the cited memory, the twin, Table 13) |

## Conditions, as named in the files

| Name | Definition |
|---|---|
| `whole` | Complete agent, life in order, environment that answers |
| `open_loop` | Witness: receives, minute by minute, what the acting agent receives, and nothing that it does reaches anybody |
| `words` | The words of every sentence heard are in random order |
| `scene` | The teacher's sentences do not describe what is in view |
| `house` | The events of the services leave a buffer of thirty at random, so that cause and effect may arrive in either order |
| `answers` | The partner's reactions arrive between 20 minutes and 5 hours late |
| `days` | Each day is whole, and the days are in random order |
| `hours` | `house` and `answers` together. Used in versions 3 to 6 only |
| `history` | `house`, `answers` and `days` together, with every sentence whole |
| `history_and_words` | `history` and `words` together |
| `everything` | All five orders undone. Called `full` in the records of the earlier set |
| `void` | 42 days in which nothing happens and nobody comes |
| `out_of_the_void` | 42 days in the void, followed by 42 days with the team |
| `outward_only` | No senses turned inward |
| `no_ideas` | No imagination |
| `no_story`, `no_autobiography` | No phases and no life story |
| `no_routines` | No routines, and no statement or thought types of its own |
| `no_feeling` | No emotions |
| `told_in_vain`, `loose_episodes`, `goals_of_another`, `until_day_28`, `no_goals` | The other versions of Experiment 5 (Table 10 of the paper) |
| `chronicler`, `chronicler_open_loop` | The control program, in the place of the agent and in that of the witness |
| `other luck` | Branch in which only the agent's random numbers differ (*chance only* in the paper) |

**Terms.** *Life* or *run*: one simulation of 42 days. *Branch* or *parallel life*: a copy of a life continued from one of its minutes. *Manner of speaking*: warning, report, fiction
(a story presented as a story) or lie (something made up, presented as a fact). *Episode*: one stored memory, with a strength that decays. *Weight*: number of times that positive or
negative feedback reached the agent for something it had said.

## What is in the Zenodo archive

[doi:10.5281/zenodo.25629926](https://doi.org/10.5281/zenodo.25629926) is a fixed copy of the version described in the paper. It stays as it is, whatever changes here. It holds three files:

| File | Size | Content |
|---|---|---|
| `what-makes-a-narrator-1.0.0.pdf` | 1 MB | The paper |
| `what-makes-a-narrator-1.0.0.zip` | 117 MB | This repository, as published with the paper |
| `raw-records-1.0.0.zip` | 594 MB | The complete record of 672 lives, minute by minute |

**You do not need it** to run the agent, to recompute the results of the seven experiments or to build the paper. All of that can be done from this repository. The one exception is the set of post hoc
counts shown below, which read the lives of the comparison copies.

**You need `raw-records-1.0.0.zip`** to look inside those lives without running them again: the witness, the shuffled lives, the agent without autobiography and the others. Each file is one life. It
holds what happened in the environment, with its true causes; what reached the agent, and when; the cause that the agent gave for each event; every thought; what it imagined and what it said; and the
story of its life that it told. This repository already has the records of the complete agent, 120 lives, in the `raw` folders of `results`.

To open a life and read the story that it told on its last day, in Portuguese:

```python
import gzip, json
life = json.load(gzip.open("raw-records-1.0.0/order-of-life/history_1305.json.gz", "rt", encoding="utf-8"))
print(life["legend"])  # what each field holds
print(". ".join(words for _, words in life["ages"][-1]["life"]))
```

To check against the records how many of the episodes that each condition puts down to its own acts did happen (110 of 118 in the agent, 0 of 24 in the witness; Table 8 of the paper):

```
python experiments/counts_after_opening.py acts raw-records-1.0.0/four-comparisons acts.json
```

## Data

File names are `<condition>_<seed>`. The raw records cover the lives of Experiments 1 to 5 and 7, and of the last evaluation of version 7. The output of each life of Experiment 6 is in
`results/present`. The twin, and the lives with seeds 1065 to 1111, have results and no raw record.

`results/held-out` holds the evaluation of version 7, the agent of the paper, and `results/version-2` to `results/version-6` those of the earlier versions. They were evaluated with a list of parts and a threshold for
each; `VERDICT.txt` states what was required and what was obtained, including what failed. Protocols are available from version 4 on. The protocols of versions 1 to 3 and the results of version 1 are not included.

## Study protocols

Hypotheses, measures, thresholds, predictions and refutation conditions were fixed before the results of the corresponding lives were inspected. They were not registered with a third party. See
[`protocols/README.md`](protocols/README.md) for the list and for the status of the texts.

## Citation

See [`CITATION.cff`](CITATION.cff).

## Licence

Code, `docs/` and recorded lives: MIT ([`LICENSE`](LICENSE)). Text and figures of the paper, and `protocols/`: CC BY 4.0 ([`LICENSE-CC-BY-4.0.md`](LICENSE-CC-BY-4.0.md)).
