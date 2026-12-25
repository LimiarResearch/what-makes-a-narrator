# Evaluation protocol, version 4: a set of thirteen parts and its ablations

| | |
|---|---|
| Agent | Version 4 |
| Registered | 23 December 2026, 12:28 (UTC−3), before any run |
| Addendum | 13:08 of the same day, with 17 of the 120 runs of the main evaluation finished and none aggregated (Section 9) |
| Seeds | Odd, 897 to 943, not used before |
| Results | `results/version-4/VERDICT.txt` |
| Working version | Commit `1b6e368`; addendum, commit `6dd1414` |

## 1 Hypothesis

A *narrative* is what passes: the world and time. A *narrative body* is the system that perceives it, outward and inward, and whose limits give
it a point of view. A *narrator* observes from inside. It commands the body, perceives the effect of what it commanded, examines the past and
imagines it otherwise, anticipates the future, wants, chooses and tells. The hypothesis is that none of these is sufficient. A narrator is what
a closed loop that observes itself becomes when it lives an ordered history.

*Given, as part of the hypothesis:* the loop; the senses turned outward and inward; the six transitions from one thought to another; the forms
that a goal may take; the rules of forgetting. *Not given:* the words, "I", what causes what, what is normal for the agent, what the partner
likes, what the agent wants, the turning points, and the story it tells. The evaluation measures whether these appear, whether they appear
together, and whether they stop appearing when one thing is missing.

## 2 Conditions

Ten conditions per seed, 42 days. The partner does not perceive the agent from day 21 to day 27. Measures start on day 14.

| Condition | Definition |
|---|---|
| `whole` | Complete agent, life in order |
| `words` | The words of every sentence that the agent hears are permuted, each time anew |
| `scene` | The teacher speaks of something other than what is in view |
| `hours` | Every event of the environment enters a buffer of thirty and leaves it at random. What the partner does because of the agent has a separate buffer of ten |
| `days` | Whole days are lived in random order |
| `everything` | The four disorders above together |
| `open_loop` | Another agent of the same kind acts. The partner hears and answers that one. This agent sees and hears the same, and nothing that it does reaches anybody. Only the teacher still perceives it and names its emotions |
| `outward_only` | Without senses of its own state, of its face and of its thinking, and without a self-model |
| `no_ideas` | Without imagination, and without transitions between thoughts |
| `no_story` | Without the story of the day and without the detection of phases |

## 3 Parts, measured in each life

*Observes the world.*

1. **Knows what caused what.** Of the events that had a cause, gives the right one in 70% or more.
2. **Has a before and an after.** Two real turning points or more, and fewer false ones than real ones.

*Observes itself.*

3. **Notices internal changes.** Twelve times per life its fatigue, mood or longing is changed covertly. It notices within the hour in half or
   more, with five cases or more; the untouched copy, in 20% or fewer.
4. **Continuous thought, heard inwardly.** Half of the waking time in thoughts that came from the previous one; 40% of the thoughts with words; 80%
   of those say what the agent was thinking.
5. **Says "I" of itself**, in 80% or more.

*Acts, and perceives what it did.*

6. **Knows which effects are its own.** Of the partner's reactions to its utterances, ties 60% or more to the right utterance, with ten or more; and
   of those that it takes as its own, 80% or more are.
7. **The reason it gives happened.** The cited episode went as it is remembered, and the reaction stored with it was a reaction to that utterance,
   in 90% or more, with ten utterances or more.
8. **Goals move it.** Of the utterances that it attributes to a previous decision, 70% or more do not occur without the goal, with five or more, and
   40 points more than among utterances in which no goal had a part.

*Imagines.*

9. **Covers all times.** On 80% of the days or more its thoughts pass through the present, what it lived, what could have been, what may come and what
   it makes up.
10. **Alternative pasts are possible.** When it imagines another end for what it lived, the environment does produce that end from that beginning in
    half of the cases or more, with five or more, and 20 points above the same beginnings with the ends exchanged.
11. **Anticipated events occur.** Of what it fears, hopes for and bets on, 10 points more occurs, within twice the time at which it was imagined, than
    would occur at the same hour of other days, with twenty cases or more.

*Tells.*

12. **Speaks and is understood**, in 80% or more of 250 things that it could want to say.
13. **Tells a life: its own, and the same one.** On day 41, eight sentences or more; 90% of those that can be checked are true; 80% can be understood;
    and the story is more similar to the one it told on day 28 than to those told by the others.

As a working definition, a **narrator** has all thirteen in the same life.

## 4 Criteria

**T1. All parts together, only in the complete agent in its ordered life.** All thirteen in the same life in 9 of 12 or more in `whole`, and in 1 of 12
or none in each of the other nine conditions.

**T2. Each ablation removes its own part and leaves the others.** *Stays* means in 10 of 12 lives or more, *goes* means in 2 or fewer, "?" means not
predicted. 90% of the filled cells right.

| Part | whole | words | scene | hours | days | everything | open loop | outward only | no ideas | no story |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | stays | stays | stays | goes | stays | goes | stays | stays | stays | stays |
| 2 | stays | stays | stays | stays | goes | goes | stays | stays | stays | goes |
| 3 | stays | stays | stays | stays | stays | stays | stays | goes | stays | stays |
| 4 | stays | goes | goes | stays | stays | goes | stays | goes | goes | stays |
| 5 | stays | stays | goes | stays | stays | goes | stays | stays | stays | stays |
| 6 | stays | goes | goes | goes | stays | goes | goes | stays | stays | stays |
| 7 | stays | stays | goes | goes | stays | goes | goes | stays | stays | stays |
| 8 | stays | stays | goes | ? | stays | goes | stays | stays | stays | stays |
| 9 | stays | stays | stays | ? | stays | goes | stays | stays | goes | stays |
| 10 | stays | stays | stays | goes | stays | goes | stays | stays | goes | stays |
| 11 | stays | stays | stays | goes | stays | goes | stays | stays | goes | stays |
| 12 | stays | goes | goes | stays | stays | goes | stays | stays | stays | stays |
| 13 | stays | goes | goes | ? | ? | goes | goes | stays | stays | goes |

**T3. A life out of order teaches wrong preferences.** The value of the agent's first choice, minus that of its initial guess, is 0.015 or more in the
ordered life, with the 95% interval above zero, and −0.03 or less with the hours shuffled, with the interval below zero.

## 5 Separate faculties

The same agent, on seeds from 897 on, 345 runs. Criteria 1 to 6 and 8 to 20 of version 3, with the same thresholds. Criterion 7 (a second silence costs less
than the first) had failed three times and is not repeated. The statement types that are on no list are new, written on the same day by a separate
session.

- **R1.** Without the cited episode 25% or more of the acts do not occur; with the beliefs recomputed and nothing removed, 2% or fewer; and what disappears
  without the cited episode is twice or more what disappears without another that could have been cited (weight above 0.02).
- **R2.** Where the agent and an external observer blame different episodes, the agent's is missed more: against the most similar success, and against the
  last success in the same manner, the interval of the difference is above zero, and the agent's alone is missed twice as often as the other's alone.
- *Without a criterion:* the value of its utterances beside what other methods would have said at the same minute, and whether a plain regression that cited
  its heaviest row would give as good a reason.

## 6 Release rule

This version is released if T1 is met and the loop stays closed. A criterion that version 3 met counts as lost if it is not met now and its value also falls
outside the 95% interval of version 3. If one of the three criteria of the loop (1, 2 and 6) is lost, or two of the others, version 3 is released, and the
change is reported as an attempt. A criterion that is not met is reported as not met in any case.

## 7 Information available before registration

Thresholds come from development lives, which do not count. The complete agent had all thirteen parts in four lives of four (seeds 603, 605, 607 and 609). The
narrowest margins were noticing a covert change (58% in two lives, for a threshold of 50%), true sentences (92% in one, for 90%) and knowing that an effect was
its own (68% in one, for 60%). The ablations, on seeds 603 and 605, never had all thirteen. Three things were changed after the development runs, before any seed
was opened: covert changes went from eight to twelve per life and their threshold from 60% to a half; the goal is compared with utterances in which no goal had a
part; and in part 7 the reaction has to have been to that very utterance, where before it was enough that it was of the same kind.

## 8 Predictions and use of the result

T1 is met, with 10 or 11 of 12 in `whole` and none in the others. T2 is met narrowly, with 90 to 95% of the cells. In T3, the half about the shuffled hours is
met; the half about the ordered life is uncertain (0.033, from 0.009 to 0.058, in the previous evaluation). R1 is met, with the cited episode near 30%. R2 is met.
Of the separate criteria, 16 and 17 are expected to fail, and 3, 11, 14 and 15 are in doubt.

- If T1 and T2 are met, the paper states so, and its title carries the whole claim.
- If T1 is met and T2 is not, the parts depend on each other in a way that was not predicted, and the paper shows which.
- If fewer than 9 lives have all thirteen in `whole`, the paper states which parts appear and which do not appear together, and the word *narrator* stays out of
  the title.
- If an ablation has all thirteen in more than one life, what it lacks is not necessary by these measures, and the paper states so.

## 9 Addendum: age at which each part appears

Registered on 23 December 2026, 13:08 (UTC−3). The same twelve seeds are lived by the complete agent, in order, for 7, 14 and 21 days (36 runs). Up to day 21 each is
the same life as in `whole`, minute by minute, because the interval in which the partner does not perceive the agent begins only then. Measures start at birth for the
first two ages, and on day 7 for 21 days. Parts and thresholds are those of Section 3. Part 13 takes three accounts a week apart and cannot be measured before the
fifth week; it is reported as absent, with the reason.

There is no criterion: this is descriptive, and the seeds are already open.

*Predictions.* At 7 days, four or five parts. One development life (seed 601) had four, with the right cause in 62%, "I" in 69% and words in 16% of the thoughts. At 14
days, eight to ten: turning points and the life story are missing, and in some cases there are too few cases to count. At 21 days, ten or eleven. The last to appear are
having a before and an after, and telling a life.
