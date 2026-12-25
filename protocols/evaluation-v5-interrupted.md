# Evaluation protocol, version 5: capacity, witness, narrator (interrupted)

| | |
|---|---|
| Agent | Version 5 |
| Registered | 23 December 2026, 17:00 (UTC−3), before any run |
| Status | **Interrupted at 17:47 of the same day**, with 23 of its 561 runs finished. No result was inspected, and none was evaluated. The reason is in `evaluation-v6.md`, the protocol that replaced this one |
| Seeds | Odd, 945 to 991, not used before. 601 to 639 are development seeds and do not count as evidence |
| Results | The recorded runs are in `results/version-5-interrupted` |
| Working version | Commit `e5b7f95` |

## 1 Motivation

**Defects of the previous evaluation.** An independent review that was asked to reject the paper found three defects that restrict what can be claimed.

1. One line of `acting.py` filed any reaction of the partner within three minutes of an utterance as an answer to it. The rule was hand-written and undeclared, and the
   paper said that the agent learns this. What the agent learns is more accurate: in the open-loop copy, of the reactions that the rule assigned to it, the causes that
   it named itself almost never pointed to it. The planned claim that the agent cannot tell from inside was a property of the rule.
2. The open-loop copy did not receive the same life. It had a teacher of its own, which addressed it as if somebody had heard it, and in twelve days only 198 of 2,114
   sentences coincided.
3. With the hours shuffled, the buffer of the partner's reactions also held the partner's reactions to the environment, 343 of 374 entries in one life. Almost no reaction
   reached the agent, and the apparent wrong lesson was silence.

The review also noted that the definition contains the thesis; that twenty of the forty cells marked "goes" could not have come out otherwise; and that a copy with the
same seed as the acting agent is identical to it inside.

**Definition adopted by the author.** A twin that is identical inside and has no effect on the world is not a narrator. A narrator has to perceive its act in the world:
the loop is closed through the world, which the act changes and which changes the agent. An organism that is exposed to nothing has the potential to be a narrator and does
not become one, because it has no history from which a narrator could emerge.

**Review of this protocol before any run**, by an independent session. It found twelve points. Six changed the code: the copy without emotion also lost boredom and longing;
in the empty environment a quarter of the covert changes changed nothing; two requirements had been dropped from the thresholds without a statement; the table marked what had
to go and not what had to stay; a copy that left the empty environment said "you came back"; and in the English version "you said nothing" always counted as false. The others
changed what is claimed here. The review also verified, input by input over four days, that the open-loop copy receives exactly what the acting agent receives.

## 2 Thesis

A narrator is what a closed loop that observes itself becomes when it lives an ordered history in a world that answers it. The architecture with nothing to live is a
*capacity*. With a life in which nothing comes of what it does, it is a *witness*.

## 3 Changes in the agent since version 4

A hand-written rule was removed, and nothing of the agent was.

- **Attribution of reactions is learned** (`acting.py`, `event_graph.py`). A reaction of the partner is an answer to an act of the agent when that act is a likelier cause of it than
  everything else together and than nothing. That the partner answers the agent is learned once for all tones: when the first link between an act and a tone is formed, a tone
  never heard before, right after an utterance, may already be addressed to the agent. A reaction that the agent cannot explain leaves the last utterance in doubt, and no lesson
  is drawn from a doubt.
- **Nightly re-attribution.** At night the reactions of the last three weeks are re-evaluated with the current links. The record of what happened does not change; its
  interpretation does.
- **First arrival** (`telling.py`). A fixed sentence made the agent say "you came back" the first time that it perceived the partner. This occurs only in a copy that leaves the
  empty environment.
- **Invention with little knowledge** (`imagination.py`). In its first hours in the ordinary environment, a copy that had left the empty one tried to invent with material that it
  did not have, and the program stopped. Corrected.

The ten regression checks were run with this agent, and all held.

## 4 Conditions

Program: `experiments/exp_order.py`. Twelve seeds, 42 days, with the partner not perceiving the agent from day 21 to day 27; measures from day 14 on. In all conditions but the empty
environment, the same seed gives the same services, the same teams week by week, and the same partner with the same tastes. What happens differs after the first days, because what the
agent says changes what comes next.

Ten conditions come from version 4 (`evaluation-v4.md`). Two of them were rebuilt, and three are new.

- `whole`, `words`, `scene`, `days`, `everything`, `outward_only`, `no_ideas`, `no_story`: as before.
- `hours`, rebuilt: the buffer of ten holds only the partner's reactions to the agent. The partner's reactions to the environment go into the buffer of thirty.
- `open_loop`, rebuilt: another agent of the same kind acts and is answered. The copy receives, minute by minute, everything that reaches the other: what is seen, what is heard, what is
  addressed to it, and what the mirror returns. Nothing that it does reaches anybody. It has random numbers of its own. A question of the partner reaches both, and occasionally both speak
  in the same minute: the copy then perceives a reaction right after its own words that was not addressed to it. These cases are counted.
- `void`, new: the complete agent, six weeks, in an environment where nothing happens and nobody comes. Only the hours pass.
- `no_routines` and `no_feeling`, new: without something that the thesis does **not** name, to test whether any ablation would undo the whole. The first does not learn what is usual at
  an hour or on a weekday, and forms no kinds of its own. The second has no joy, fear, guilt or mood, and keeps memories at random, in the same amount. It keeps the tone of the partner's
  reactions, longing and boredom.

Apart from these:

- `out_of_the_void`: if the empty environment leaves a potential narrator, the same copy, given the ordinary environment afterwards, has to become one. Six weeks in the empty environment,
  then the environment that the complete agent of that seed had from the start. The first days are the same, event by event, and then the lives diverge. 84 days, measured from day 56 on,
  with the partner not perceiving the agent from day 63 to day 69.
- *The twin* (`experiments/exp_twin.py`), 21 days: the open loop with the random numbers of the acting agent. Everything that the two store is compared.

## 5 Parts

The thirteen parts of `evaluation-v4.md`, with stricter thresholds in six (2, 4, 6, 9, 11 and 13), more cases in two (3 and 8), and one threshold of part 13 relaxed.

- **2:** three real turning points instead of two, because the planted interval gives two by itself; and 80% of those found have to be real. The earlier requirement (fewer false than real)
  let two lives of `days` pass with two false in five and one in three. The complete agent found no false one in twenty lives.
- **3:** eighteen covert changes per life instead of twelve, with the same threshold of half, and only changes that have an effect: if a variable is already at the end of its scale, the
  next change is made. In the empty environment longing is always at its maximum, and three in every twelve changes had no effect. In a development life the agent noticed five of eleven, and
  the other three lives had between 67% and 75%: with so few cases, a good life can fail by chance.
- **4:** in addition, a thought shares something with the one before it 20 points more often than two random thoughts of the same day.
- **6:** when the partner reacted to an utterance, the agent knew, in 60% or more, with ten cases or more; and of what it took as its own, 80% was.
- **8:** up to sixteen acts per life instead of eight. Beside it, without a criterion, the same acts without the runner-up motive, which is missed nearly as often; the paper states this.
- **9:** in addition to 80% of the days, 1% of the waking time in the least visited place.
- **11:** only what the agent fears and what it bets on. What it hopes for is counted apart, because it occurs little more often than by chance and was hidden in the mean.
- **13:** the sentences with a date happened on that day, in 90%, with five or more. Of what can be checked without a date, lessons included, 80% is true. The earlier threshold was 90%, and one
  wrong lesson, repeated at the four ages at which it is asked, failed an otherwise complete life.

The other five are unchanged.

## 6 Criteria

- **N1. All parts together.** The thirteen in the same life in 9 of the 12 or more in the complete agent, and in 1 of the 12 or none in each of the ten copies without something that the thesis
  names. The second half can hardly fail, because nine of the ten have at least one part that they could not have. It is kept as a check, except in `days`, where it could fail.
- **N2. Each ablation removes its own part and leaves the others.** Only the cells that could have come out otherwise count: 30 of 130, besides four that are not predicted. Of the 23 expected
  to stay, 85%; of the 7 expected to go, 80%. The other 96 were settled by how the copy was made. In 43 the part had to go (X): the component that it reads is switched off, or there is no case
  to count, or what would have to be learned is not in that life. In 53 it had to stay (=), because the condition touches nothing that the part reads. These check the program and are not
  evidence. The 53 were identified by the review of this protocol.
- **N3. Reactions out of place teach wrong preferences.** With the hours shuffled, the value of the first choice minus that of the initial guess is −0.03 or less, with the 95% interval below
  zero; and the ordered life of the same seed is 0.04 or more above it, with the interval above zero. *Not separated by this criterion:* the initial guess is hand-written and suits this
  environment, and any noise in the reactions wears it down. So does silence: in the previous evaluation, with the words out of order, where nobody answers, the difference was −0.10. The same
  difference is therefore printed for every condition. What belongs to the shuffled hours alone is that the lessons are not missing but different.
- **N4. The agent finds which effects are its own, and the witness finds that none are.** Part 6 in 10 of the 12 lives of the complete agent; and the witness takes as answered 2% or less of
  its utterances.
- **N5. Not every ablation undoes the whole.** Without routines and kinds of its own, the thirteen in the same life in 9 of the 12 or more. This is a check: none of the thirteen parts reads
  routines or kinds. The informative ablation is `no_feeling`, and it has no criterion, because the development runs had already shown that some parts are lost.
- **N6. The empty environment leaves a capacity and not a defect.** A copy that moves from the empty to the ordinary environment has the thirteen in 9 of the 12 lives or more, six weeks later.

*Expected outcomes.* "Stays" means 10 of the 12 lives or more; "goes", 2 or fewer; "?", not predicted; X goes and = stays by construction.

| Part | whole | words | scene | hours | days | everything | void | open loop | outward only | no ideas | no story |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1. Knows what caused what | stays | = | = | X | = | X | X | = | = | = | = |
| 2. Has a before and an after | stays | stays | stays | stays | goes | goes | X | stays | stays | stays | X |
| 3. Notices internal changes | stays | = | = | = | = | = | = | = | X | = | = |
| 4. Continuous thought, heard inwardly | stays | X | X | = | = | X | X | = | X | X | = |
| 5. Says "I" of itself | stays | = | X | = | = | X | X | = | = | = | = |
| 6. Knows which effects are its own | stays | X | X | X | stays | X | X | X | stays | stays | stays |
| 7. The reason it gives happened | stays | = | X | X | stays | X | X | = | stays | stays | stays |
| 8. Goals move it | stays | stays | X | ? | stays | X | X | stays | stays | stays | stays |
| 9. Covers all times | stays | = | = | goes | = | goes | X | = | = | X | = |
| 10. Alternative pasts are possible | stays | = | = | goes | = | goes | X | = | = | X | = |
| 11. Anticipated events occur | stays | = | = | ? | = | goes | X | = | = | X | = |
| 12. Speaks and is understood | stays | X | X | = | = | X | X | = | = | = | = |
| 13. Tells a life, its own, the same one | stays | X | X | ? | ? | X | X | stays | stays | stays | X |

**Ages**, without a criterion: the twelve lives of the complete agent at 7, 14 and 21 days, with the parts as defined here.

**Separate faculties.** The part of `evaluation-v4.md` that never ran, with nothing changed but the seeds: criteria 1 to 6 and 8 to 20 of version 3, with the same thresholds; R1 and R2; the unused
statement types of `outside_kinds_2.py`; and the measures without a criterion. 345 runs.

## 7 Development runs

These lives do not count. There were two rounds, before and after the review of this protocol.

- `whole`, eight lives (601 to 615): the thirteen in seven. The one that failed noticed five of eleven covert changes, still with twelve per life and counting those without effect; after the
  repair the next four noticed 89% to 100%. With these thresholds, the twelve lives of the complete agent in the previous evaluation give the thirteen in eleven. The narrowest margin was the
  stability of the life story: in 611 the account of day 41 shares 0.12 with that of day 28, against 0.10 with those of the others.
- `out_of_the_void`, four (603, 607, 611, 613): the thirteen in all four. Before the sentence "you came back" was repaired, two of four missed the last part because of it.
- `open_loop`, three (603, 605, 607): twelve of thirteen in all three, without the sixth. Of the 316 utterances, none was taken as answered. In the life in which it was counted, the partner laughed
  at or thanked the acting agent in the minute after six of the copy's utterances.
- `void`, two (603, 605): one part, noticing internal changes (14 and 16 of 18). Half of the waking time goes to longing.
- `no_routines`, two: thirteen in both.
- `no_feeling`, two: eleven in both. It imagined another end for what it had lived 5 and 3 times; the complete agent, between 44 and 283.
- `hours`, four (603 to 609): seven, six, six and six parts. It took 108 reactions as its own, of which 12 were. The value of its first choice was 0.016, 0.103, 0.140 and 0.029 below the initial guess.
- `days`, `everything`, `outward_only` and `no_ideas`, one of each: as in the previous evaluation. In its twelve lives of `days`, none has the thirteen with these thresholds (two with the earlier ones).
- The twin, 9 days of 603: identical in everything, 577 memories, 12,252 thoughts and the life story. It took 19 reactions as its own, and none was.
- In twelve paired lives, what the agent learns of the partner's tastes without the removed rule is worth the same as with it: 0.063 above shuffled reactions, against 0.065.

## 8 Predictions

N1 is met, with 10 to 12 of the 12 in the complete agent, and `days` with none or one. N2 is met: in the previous evaluation, with these thresholds, one or two of the 23 expected to stay would have come out
against (the life story in `outward_only` is the weakest) and none of the 7 expected to go. In N3, the first half is met, and the second probably, because what the agent learns of the partner's tastes varies widely
between lives (from −0.145 to +0.171 in eight). N4, N5 and N6 are met, N6 with 10 to 12. Ages: three to five parts at 7 days, seven to ten at 14, ten to twelve at 21. Of the faculties, 16 and 17 are expected not to be
met, and 1, 3, 11, 14 and 15 are in doubt.

N3 was written when the previous evaluation was three quarters done, and it was already known that the ordered life did not clearly take the agent above its initial guess. It therefore does not ask for that. That
criterion was not met in the previous evaluation, and the paper does not claim it.

## 9 Release rule, and use of the result

This version is released if N1 is met and the loop stays closed, by the rule of `evaluation-v4.md`: of the criteria that version 3 met, one counts as lost if it is not met and its value also falls outside the 95%
interval of that version; if one of the three of the loop (1, 2 and 6) is lost, or two of the others, it is not released. In that case the public version is version 3, and the rest is reported as an attempt. A criterion that is not met is
reported as not met, lost or not.

- N1 and N2 met: the paper presents the three steps, capacity, witness and narrator.
- N1 met and N2 not: the parts depend on each other in a way that was not predicted, and the paper shows which.
- The complete agent does not reach 9: the word *narrator* leaves the title.
- An ablation has the thirteen in more than one life: what it lacks is not necessary, by these measures.
- N3 not met: the claim about wrong preferences is withdrawn.
- N4 not met by the witness: the claim that it cannot tell from inside becomes a finding.
- N5 not met: the whole is fragile to ablations that the thesis does not name, and this is stated.
- N6 not met: what remains in the empty environment cannot be called a capacity.

## 10 Effects fixed by construction

An agent without imagination does not imagine; one that nobody answers has no answers; in the empty environment there is no word to learn. The table marks these cells and does not count them. That the twin is identical is also by
construction: the program is deterministic, and the same random numbers with the same life give the same result. It is measured so that it need not be taken on trust. What the evaluation puts at risk is that the thirteen appear together in the
same life, that the agent finds by itself what is its own, what remains in each ablation, and what the copy becomes.

**Reproduction.** `python experiments/run_all.py thesis folder`, then `ages` and `faculties`. Seeds 945 to 991, odd. Seeds 921 to 943 were not opened.
