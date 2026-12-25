# Evaluation protocol, version 6: an agent without an initial model of the partner

| | |
|---|---|
| Agent | Version 6 |
| Registered | 23 December 2026, 20:31 (UTC−3), before any run |
| Amended | Three times, always before any result was inspected (Section 10) |
| Seeds | Odd, 993 to 1039, not used before. 601 to 639 are development seeds and do not count as evidence |
| Results | `results/version-6/VERDICT.txt` |
| Working version | Commit `23bcf80` |

## 1 Motivation

**The previous evaluation was interrupted.** The protocol of `evaluation-v5-interrupted.md` had been running since 17:01, with 23 of its 561 runs finished. The agent of version 5 started with a hand-written guess about what the partner
likes. The author's criterion is that the closed loop and its parts should have the capacity to become a narrator, that a guess of this kind is a prior written by hand, and that the effect of removing it had to be measured first. The queue was
stopped for that. None of the 23 lives was inspected or evaluated. That evaluation can resume from where it stopped if necessary (Section 8).

**Criterion for what is given.** What belongs to an organism with a closed loop stays: perceiving, acting, predicting what comes back from an act, being surprised, learning, and reflexes. Content written by hand should be on its way out.

**Independent inventory.** A separate session, which did not know the code, listed what was written by hand before seeing the list made during development. The latter had eight items, and the independent one thirty-three. Two of its remarks changed the
design. The first replacement of the guess removed something and put nothing in its place, whereas in an organism not knowing attracts. And the replacement of the two ways of withdrawing was still hand-written content.

**Two errors in the claims of the paper**, found by the same inventory. At night, to set the criterion that separates lived from imagined episodes, the agent read the true origin of the day's memories, while the paper said that no label tells it. And
when a sentence of the agent was ambiguous, the partner was given the meaning that the agent had intended.

## 2 Changes in the agent

- **No initial model of the partner** (`partner_model.py`). Removed: the eight initial values of what pleases, the belief that one item in four pleases, what annoys, the parameters of listener fatigue (which were those of the partner's own program), and
  the assumption that speaking shortens a wait. All weights start at zero. Of fatigue, only what the agent perceives is left: how many times it has spoken today, how many of them about this, and how long ago.
- **Uncertainty attracts.** The remaining uncertainty about how the partner would receive an utterance in that manner enters the decision to speak, times two, and disappears with the answers. The random draw made every morning was removed. Acts made to
  observe the outcome have a motive of their own, reported as "I wanted to try it out", and cite no memory.
- **Learned answers in imagined scenes** (`imagination.py`). Before, the listener of a story in an imagined scene always laughed. Now the scene contains the answer that came most often when the agent spoke in that manner, weighted by its value. An agent
  that was never answered imagines no answer, and one that never perceived an arrival rehearses none.
- **Open-ended phases** (`regimes.py`). Before, there were two forms of withdrawal, with fixed chances for each answer. Now the agent compares recent answers with the usual ones, and with a model with no prior content, from every day on which life may have
  changed. The phase takes the name of the answer that became dominant. "Started talking to me again" is said only of a partner that had stopped.
- **Source of an internal state** (`interoception.py`). The rule that blamed whatever had moved the agent most in the last hour was removed, except for mood, which is the mean of its emotions. Longing points to the partner's departure only when the partner
  has left.
- **The two errors were repaired.** The criterion for lived episodes is set by what the agent itself takes today's memories to be (`episodic_memory.py`), and the partner interprets an ambiguous sentence by a rule of the listener's, without access to the
  intended meaning (`agent.py`).

With the four hand-written pieces put back, and the two repairs undone, the agent is identical to that of version 5 over nine days: events, acts, memories, partner model and life story. The ten regression checks hold with the final code: 87% of the causes are
right; of 72 answers of the partner it knows which utterance each was for; without the memory that it cites it would not make 10 of 20 utterances, and without another, none; in the third week its choice is worth 0.20, against 0.17 with the answers shuffled. One check
changed its question: it looked at the manner that the agent uses least, and now looks at the one it uses most, because the least used one may have no remembered act to change.

## 3 Conditions and parts

The thirteen conditions, the twin and `out_of_the_void` are those of `evaluation-v5-interrupted.md`, and so are the thirteen parts and their thresholds. In the table of expected outcomes one cell changed: whether the reason given by the witness happened was marked as
settled by construction, and is now not predicted, because an agent that takes a reaction to somebody else as its own remembers an episode that was not so (see N4). This leaves 30 open cells, 95 settled ones and 5 that are not predicted.

## 4 Criteria

N1, N2, N5 and N6 are those of `evaluation-v5-interrupted.md`. The third and the fourth change.

- **N3. With no initial model of the partner, an ordered life teaches it, and a disordered one does not.** Of the options available at each moment, from the third week on, the first choice of the agent pleases more often than one drawn at random, by 0.05 or more, with the 95%
  interval above zero. The ordered life is 0.04 or more above that of the same seed with the hours shuffled, with the interval above zero. In the two evaluations before, the comparison was with the initial guess, and the ordered life added little to it.
- **N4. The agent finds which effects are its own.** Part 6 in 10 of the 12 lives of the complete agent. The second half of the earlier criterion, which required that the witness take as answered at most 2% of its utterances, was removed because of the development runs. The acting
  agent and the witness wake to the same signals: in 22 days of life 603 they spoke in the same minute 11 times, where chance would give 0.2, almost always just after the partner had arrived or asked something. One of the two is answered, and the reaction falls right after the
  words of the other as well. In life 603 this happened with 16 of the 126 utterances of the witness, and it took all 16 as its own; in life 605, with 15 of 115, and it took none. This is analogous to superstitious conditioning: the inference that is right in the narrator is
  misled by the environment. No threshold is set where failure is already known to be possible, nor where it is impossible. The quantity is measured without a criterion: of the reactions that fall right after its utterances, how many the witness takes as its own, life by life.
  *Prediction:* almost all in some lives and none in the others, with fewer lives of the first kind.

**Ages**, without a criterion: the twelve lives of the complete agent at 7, 14 and 21 days.

## 5 Separate faculties

The criteria of `evaluation-v5-interrupted.md`, with the same thresholds, in 345 runs. Declared in advance:

- In criterion 1, the second half (0.02 above the initial choice) can no longer fail, because the agent starts with no knowledge of the partner. The first half counts, against shuffled answers.
- In 2, R1 and R2, only utterances that cite a memory enter. Six in ten utterances are made from curiosity, and cite none. The number left out is reported beside.
- The computation of which single memory was decisive now includes curiosity, which grows when a memory is removed. The one-step computation follows the full one (correlation 0.99 over 102 pairs of a development life).
- In `exp_every_deletion.py` one arm changed the morning draw, which no longer exists. The arm "no exploration" now removes the curiosity at that moment. Neither has a criterion.

*Development runs* (seeds 625 to 639). Met: 1 (0.070 above shuffled answers, in 8 of 8 lives); 2 (without the cited memory 34% of 143 utterances do not occur, without another 1.4%); 6 (the most used manner falls by 56% if remembered as negative, in 4 of 4 lives); 12 (92% against
32%); 13 (89% of 45, the twin none); 4 (12 goals, all 12 to the intended side); 5, 8, 9, 10; and 11, the life story, which versions 2 and 3 did not meet. R1 is at the limit: 24% of 72, where 25 is asked. R2 fails against the most similar episode: without the guess, the weight of an
episode in the partner model is almost only its similarity to the present; the cited episode and the most similar one are the same in 6 of every 10 utterances, and where they differ, its own is not missed more. Criterion 3 could not be measured: five changes of manner in eight lives,
where eight changes are asked. In addition, with the curiosity of that moment removed, the agent does not make 61% of the utterances that it attributes to another motive. Curiosity weighs more than the memory that it cites, and the agent does not report it.

## 6 Development runs of the conditions

Lives 601 to 639, which do not count.

- `whole`, eight lives (601 to 615): the thirteen in seven. The one that failed (607) said "you started talking to me again" after a phase of anger, and lost two parts for it; with the sentence repaired it has the thirteen. Its first choice is 0.12 above chance on average, and above it
  in all eight (0.07 to 0.18). Of 610 answers of the partner it knew of 609, and all 609 that it took as its own were. Six in ten utterances are made to observe the outcome.
- `hours`, four (603 to 609): eight, five, six and six parts. The choice is 0.02 above chance (−0.04 to +0.09). Pair by pair, the ordered life is −0.02, +0.15, +0.08 and +0.14 above. It took 62 reactions as its own, and 9 were.
- `open_loop`, two (603, 605): eleven and twelve. The attribution of the reactions addressed to the other agent is in N4. The life story contains, in both, no sentence in which something came of an act of its own; those of the complete agent contain 4 to 6.
- `out_of_the_void`, two (603, 607): eleven and thirteen. The first lacks the two parts about alternative pasts: it imagined 9 such scenes in four weeks, and the complete ones 23 to 179.
- `days`, two: eleven and eleven, without a before and after and without the life story. `no_feeling`, two: eleven and eleven, without the same two parts that 603 lacked out of the empty environment.
- One of each: `void` and `everything`, one part, noticing internal changes; `scene`, six; `words` and `no_ideas`, nine; `no_story`, ten; `outward_only`, eleven; `no_routines`, thirteen.

Against the table, 22 of the 23 cells expected to stay came out as expected, the 7 expected to go, and all the settled ones. The exception: without the story the agent hardly had any goals (two acts, where five are asked). These runs used the code before the sentence of 607 was repaired, and
before three final changes: a tie-break, a comment, and the computation of the reasons, which now includes curiosity. With the final code the values of the regression checks are the same, except for that computation.

## 7 Predictions

N1 is met, with 9 to 12 of the 12 in the complete agent and no ablation with more than one life; if it is not, the cause will be few alternative pasts, the part that varies most between lives. N2 is met. N3 is met: 0.09 to 0.15 above chance, and 0.05 to 0.12 above the life with the hours shuffled, with a wide
interval that may touch zero. N4 and N5 are met. N6 is the most doubtful: 7 to 11 of the 12. Ages: three to five parts at 7 days, seven to ten at 14, ten to twelve at 21. Of the faculties, 1, 2 and 6 are met; R1 may go either way; R2 is not met; 16 and 17 are not met; 3, 11, 14 and 15 are in doubt.

## 8 Release rule, and use of the result

This version is released if N1 is met and the loop stays closed, by the rule of the previous protocols: of the criteria that version 3 met, one counts as lost if it is not met and its value also falls outside the interval of that version; if one of the three of the loop (1, 2 and 6) is lost, or two of the others,
it is not released. In that case the interrupted evaluation is resumed from where it stopped, and the public version is that agent with its hand-written prior declared, if it passes. A criterion that is not met is reported as not met.

The use of the result is that of `evaluation-v5-interrupted.md`. In addition, if N3 is met, the paper states that what the agent knows of the partner came from its life; if it is not, it states that this was not observed.

*Outside the evaluation, without criteria:* each hand-written piece put back alone, on eight development seeds; and four long lives of twenty weeks, to observe what continues to grow after the sixth.

## 9 Reproduction

`python experiments/run_all.py thesis-6 folder`, then `ages-6` and `faculties-6`.

## 10 Amendments

**Amendment 1 (23 December 2026, 23:11), runs in progress, no result inspected.** The life of seed 995 with everything out of order stopped with an error near its end, when a copy of the agent was being asked about the others. With the words of the question out of order, the agent took it for "tell me more". The topic was a
story that it had finished, and the program looked in it for the time of day, which only a day has (`telling.py`). The agent now tells the whole story. The change is one line, and is reached only where the program used to stop: no life that ended normally passes there, so none changes. It applies to lives that start from
now on, and that of 995 is run again. The error was seen in the list of finished runs. The evaluation had also been suspended from 21:00 to 22:44, with 14 runs finished; the three that were in progress were started again.

**Amendment 2 (24 December 2026, 00:51), runs in progress, no result inspected: two machines.** The evaluation continues on a second machine as well (Linux, Python 3.14.4; the first is Windows, Python 3.13.3; numpy 2.5.5 and scipy 1.18.1 on both). The code is the same. Of two short lives run on both, one was equal in
every number, and the other differs in nine numbers, in the fifteenth digit. In a long life such a difference may eventually change a choice, so lives that are compared in pairs stay on the same machine. The split is by seed and was fixed before starting: on the first, the main evaluation and the ages of 993 to 1005; on
the second, those of 1007 to 1015 and all the faculties. If one machine finishes first it helps the other in the faculties only, where each life counts alone.

**Amendment 3 (24 December 2026, 02:28), runs ending, results closed.** An independent review, which had only the paper without its numbers, the code and the protocols, identified faults. This amendment changes how the evaluation is computed before the results are inspected. Faults of the agent and of the environment
cannot be repaired once the runs are done: they are reported, and call for another version.

*Exposure before this amendment, for the record.* At 02:24, while the progress was being checked, the last line of the log was from the evaluation program, and read "what its choice is worth 0.182 (exchanged 0.135); utterances per day 6.32". Nothing else was seen. It does not bear on any of the changes below.

1. *Part 2 becomes stricter.* Of the phases in which the partner changed, only those called "went silent" and "came back" were checked. The others ("got angry", "warmed up", "changed with me", "is as before") and those about the partner's presence were left out of the count. In the development runs, life 607 had two of them and
   passed for that reason. The only change of the partner that exists in this environment is the planted silence. Any phase of the partner with another name now counts as false unless it begins where that silence begins or, for "is as before", where it ends, by the count already used for the other two. Those about presence are
   evaluated by the share of days on which the partner came in the week before and the week after. The names and the days are recorded, so no life has to be run again.
2. *Ages.* Where a part asks for a minimum number of cases and the young life has not had them yet, the report says that there were no cases, and not that the part is absent.
3. *The first seed is 993.* The program that puts the numbers into the paper sorted the files by name, and "1001" came before "993". It now sorts by number.
4. *What this evaluation does not prove, met or not.* (a) Part 6 and N4: in an ordered life the partner reacts only to the agent, and an agent that attributed every reaction to itself would always be right. There the part can fail only by not noticing; the ablations are what puts it to the test. (b) N3: with the hours shuffled two
   orders are undone, that of the environment and that of the partner's answers, and the evaluation does not say which of them removes the learned preferences. (c) The partner receives from the agent, beside its words, the minute of the event and whether it was a warning or a report. (d) The lives of the faculties start on the
   twelve seeds of the main evaluation: they are measures of the same lives and not another confirmation.
