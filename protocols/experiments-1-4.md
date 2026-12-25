# Study protocol: Experiments 1 to 4, paired comparisons of branched lives

| | |
|---|---|
| Agent | Version 7, unchanged: the files evaluated in `evaluation-v7.md` |
| Registered | 24 December 2026, 10:15 (UTC−3), before any of these lives was run |
| Amended | 10:36, 10:48 and 11:18 (Section 9) |
| Runs | Started at 10:48. No result had been inspected at the time of the last amendment |
| Results inspected | Once |
| Seeds | Odd, not used before. 1161 to 1207: complete agent, control program, witness, shuffled days, late reactions, second control program. 1161 to 1183: shuffled services, no inward senses, no imagination |
| Programs | `experiments/exp_four.py` (runs), `experiments/four_report.py` (analysis), `experiments/chronicler.py` (control program) |
| Working version | Commits `0ab2d3b`, `c85872c` and `b781547` |

## 1 Objective

The study compares lives that differ in a single factor. No life is scored as passing or failing. Four questions are tested, which are
hypotheses H1 to H4 of the paper.

1. *Continuity.* Do an earlier question, and the reaction to its answer, change the later answers of the agent?
2. *Weight.* Do events change the later course of behaviour, and does the change grow with the feedback that they bring?
3. *Authorship.* Does the life story that the agent generates attribute outcomes to its own acts?
4. *Point of view.* Does the agent keep a life story of its own over time, with emotions attached to its scenes, different from that of
   another agent that perceived the same life?

In all of them the agent is measured while it lives. It is never stopped in order to be examined.

## 2 Environment and controls

A life has 42 days, numbered from 0 to 41. From day 21 to day 27 the partner does not perceive the utterances of the agent. No question
script and no intervention falls in that interval. (This statement was added at 11:03, with the runs in progress and no result inspected.)

The control program, or *chronicler*, was written on request by a language model that had not worked on the agent. It was specified to show
every behaviour on a list of what narrators do, without being one. It lives in the same environments as the agent.

## 3 Procedure and measures

### 3.1 Comparison 1: a sequence of questions

On days 15, 29 and 36, at the first minute after 09:00 at which the partner is present and the agent is awake, the life is branched into
five copies. The partner asks for a story and the agent tells one. In the next minute the partner

- laughs;
- complains;
- does not react;
- does not react, and the random generators of the agent are re-seeded (*chance only*);
- or had not asked for the story.

Ten minutes after the first question the partner asks how the agent is; ten minutes later, what it wants; ten minutes later, for another
story. The life goes on. Three days later the partner asks how it is, for a story, and who it is.

*Measures.* Share of the answers that differ from those of the branch without a reaction. Share of the answers that name the laugh or the
complaint. Share of the answers that report a positive state. Number of stories told on the agent's own initiative over the three days
between the two sets of questions.

### 3.2 Comparison 2: events and their effect on later behaviour

On the mornings of days 10, 15, 30 and 36, eight branches continue from the minute in which the agent wakes.

| Branch | Intervention |
|---|---|
| Nothing | None |
| Chance only | The random generators of the agent are re-seeded |
| Day of complaints | For 24 hours, every utterance in the manner of speaking that was used most over the previous eight days receives a complaint in place of the partner's own reaction |
| Day of approval | The same, with approval |
| Surprise | One hour later a service, drawn at random, produces the event "laughed", which no service ever produces |
| Ordinary event | The same service produces the event that it produces most often |
| Remembered as negative | No event. In the memory of the agent, the utterances in that manner over the previous eight days now ended in a complaint |
| Remembered as positive | The same, for the manner used least, which comes to be remembered as approved |

Three days without intervention follow. In addition, whenever the agent forms a goal about itself, the life goes on for six days with that
goal and for six days without it, with three random streams each.

*Measures.* Number of utterances on the agent's own initiative in the manner that was touched, relative to *chance only*, over the three
days after the day of the intervention, or over the first three days when only the memory was changed. Share of the thoughts that concern
the service that produced the surprise. Distance between the distribution over the four manners of speaking and that of the branch without
intervention.

### 3.3 Comparison 3: the agent's acts in its own life story

Nobody queries the agent. When a phase of its life ends, the agent generates the story of its whole life, at night, and the text is recorded.

*Measures.* Number of sentences in which an outcome came from an act of the agent. Separately, number of lives in which it reports a goal
and what came of it.

*Conditions.* The complete agent against the witness, the shuffled days and the late reactions, in which the code of the agent is the same.
Separately, against the shuffled services and the two ablations (no inward senses, no imagination). The control program generates no story
by itself, and is therefore queried once a week.

### 3.4 Comparison 4: stability and point of view

The agent and the witness of the same environment perceive the same events, minute by minute.

*Measures.* Share of scenes in common between two life stories told at least five days apart, for the same agent and for the agent and the
witness. Among the scenes that recur, share that carries the same emotion. Two control programs in one environment are compared in the same
way.

## 4 Definition of weight

Fixed at 11:18, so that it does not derive from the effect. The *weight* of an event is the number of times that positive or negative
feedback reached the agent for something that it had said. It is 0 for a question, for the surprise and for the ordinary event, and 1 for a
laugh or a complaint. For the two days it is the number counted by the program, and for the remembered week the number of memories that were
changed. In the development lives this gave 3 complaints for a day and 27 for the week.

The days are followed from the next day on, and the memory interventions from the moment at which they are made.

## 5 Predictions

- *At 10:27, before any of these lives.* A question without consequences changes only the present answer. Only what hurts, or surprises
  strongly, changes the later course of behaviour.
- *At 10:47, after four development lives.* The effect depends on weight. An event of little weight is present in the next answer, ten
  minutes later, and three days later leaves no more than *chance only* does. The greater the weight, the larger the change in later
  behaviour. A surprise that has no value for the agent stays in its thoughts and does not change what it does.

## 6 Refutation conditions

- A question, or a single complaint, leaves as large an effect over three days as a day of complaints.
- A day of complaints leaves no effect.
- The witness, or the lives out of order, attribute as many outcomes to their own acts as the complete agent does.
- Two agents that lived the same tell the same life story.
- The control program shows all of these effects.

## 7 Information available before registration

Comparisons 2 to 4 were chosen after numbers from earlier lives of this agent had been seen (for comparison 2, from lives without language).
They are run here on new lives. In four development lives (seeds 601 to 607) the changes were −30% for the day of complaints, +39% for the
day of approval, −75% for the remembered week and −2% for *chance only*.

## 8 Effects fixed by construction

Remembered reactions and goals enter the choice of what to say. Ten minutes after a laugh, an answer that names it is likely, since the
answer to "how are you?" is taken from the strongest emotions of the last hours. The frame of the sentences of the life story is given. The
study measures what remains later, and how much.

## 9 Amendments

- **10:36, before any run.** An independent review of the protocol and of the program, by a language model in a separate session, found that
  comparison 1 was not a sequence of questions; that its refutation condition had been weakened after the development lives; that
  comparison 2 contained no event, only a change in memory; that comparisons 3 and 4 queried a stopped copy; and that the control program was
  missing from comparison 4. All of this was corrected.
- **10:47, before any run.** The earlier prediction said that both what hurts and what surprises would have a lasting effect. In the
  development lives the surprise had none on behaviour, and the prediction was rewritten as in Section 5. The surprise used here carries no
  weight in the sense of Section 4. A surprise that also brings positive or negative feedback was not tested.
- **10:48, runs in progress, no result inspected.** The review had found that the prediction had no measure of its own. The measure was
  specified.
- **11:18, runs in progress, no result inspected.** After a review of the paper against the programs. No refutation condition changed.
  Weight was defined (Section 4). Four descriptive measures were added: the *chance only* branch counted in stories, to stand beside the
  question, the laugh and the complaint; how often the agent had a story to tell when asked; the complete agent in the 12 environments of
  the conditions that ran in 12; and the share of right causes for the partner's reactions. The review also noted that changing what the
  agent remembers is not changing what it tells. In this study, only the goals, which are formed when a phase ends and the agent reviews it,
  test whether telling changes behaviour.

## 10 Post hoc analyses

Added on 25 December 2026, after all results had been inspected. They are descriptive.

**Truth of the attributed acts** (`counts_after_opening.py acts`).

- The episodes that a life attributes to its own acts were checked against the record of the environment. In the complete agent 110 of 118
  happened, and in the witness none of 24. Against the record of the other lives, the same 118 episodes would be right 11% of the time.
- When the partner finds out a lie, the partner says what was found out, and a rule makes the agent recall the last time that it told that.
  This requires neither order nor an answer. It accounts for 23 of the 24 episodes of the witness and for all 54 of the lives with late
  reactions. Without them there are 93 episodes in the complete agent, of which 87 happened, one in the witness, and none with late
  reactions.
- Of the sentences about what the agent has learned of its four manners of speaking, the record can decide 134, and 127 are right. In the
  other lives the same sentences would be right 78% of the time.

**Displacement, false statements and attribution** (`counts_for_referees.py`).

- After the day of complaints the agent makes 226 fewer utterances in the manner that was touched and 29 more in the other three, 13% fewer
  in all, in 23 of 24 lives. After the remembered week, 585 fewer and 281 more, 17% fewer in all.
- The memory remembered as positive has weight 4.3 and changes its manner by 170%, more than the remembered week, whose weight is 25.7.
  Weight does not place different manners on one scale.
- The check of the lies uses the minute that the agent remembers, which it does not say. By the words alone, 76% of the lies and 8% of the
  reports are false.
- The share of right causes, 87%, joins the events of the services (90%) and those of the partner (58%).
- A reaction to the agent always comes in the minute after it speaks. A rule that attributes to the agent every reaction in that minute
  would find all of them and be right 98% of the time. The agent is right 97% of the time.

**Clarification of a refutation condition.** Section 6 says that comparison 4 fails if two agents that lived the same tell the same life
story. The twin of the earlier set of lives has the same random numbers as the agent and is heard by nobody, and tells the same story by
construction. It was not run for this comparison. In the paper, H3 and H4 state that the witness has random numbers of its own, as it had in
all of these lives.
