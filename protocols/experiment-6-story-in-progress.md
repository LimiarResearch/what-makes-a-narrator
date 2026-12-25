# Study protocol: Experiment 6, the story in progress and the noticing of internal signals

| | |
|---|---|
| Agent | Version 7. The component under test, `story_in_progress.py`, is added to it; the rest is unchanged |
| Registered | 24 December 2026, 14:12 (UTC−3), before any of these lives was run |
| Amended | 14:24, before any new life; 14:37, with 13 of the 24 lives of part A finished and no result inspected (Section 8) |
| Results inspected | Part A once, at 14:40. Part B once, at 14:46 |
| Seeds | Odd, 1257 to 1303: 24 new environments, 42 days each |
| Programs | `experiments/exp_present.py` (part A), `experiments/exp_noticing.py` (part B), `experiments/exp_what_it_knows.py` (causal beliefs beside part A), `experiments/present_report.py` (analysis) |
| Working version | Commits `bbb93ef`, `bc3d414` and `c215f94` |

## 1 Objective

To test two properties that the thesis attributes to a narrator and that earlier experiments only assumed: it operates in the present, and
its own activity is also an event that it perceives. Both are measured on the scale of minutes. Part A tests hypothesis H6 of the paper.

## 2 Part A: the story in progress

When the agent notices that an internal variable is out of its normal range, or when it is bored, it makes up a story for what it is living.
The story has four roles: the outcome that it wants, a *helper*, an *opponent*, and the agent's own *move*. The helper is taken from the last
three times that the wanted outcome occurred, without consulting the learned causes, and may be unrelated to it. The move is taken from what
the agent remembers having done. While the story lasts, it has a place in the workspace, events with a role in it are not ignored, and the
move enters the choice of utterance, with a larger weight in the twenty minutes after the helper arrives.

**Branches.** From day 10 to day 40, for half of the stories, the life is branched at the minute after the story is formed, and each branch
runs for three hours:

- *with*: the story continues;
- *without*: the story is dissolved at that minute, the memory of having imagined it stays, and no other is formed in the three hours;
- *swapped helper*: the story continues, with the helper (A) replaced by B, an event drawn at random from those of the last three days that
  has no role in the story yet and can recur;
- *chance only*: with the story, and with the random generators of the agent re-seeded.

Only stories with a helper and a move enter the counts, and only the minutes in which both the original and the altered story last. A story
that ends in its first minute counts zero minutes.

**Primary measure 1.** Share of the arrivals of A after which the agent speaks in the manner of its move within the next five minutes: *with*
minus *without*. *Prediction:* positive. *Refutation:* the 95% interval contains zero, or the difference has the opposite sign.

**Primary measure 2.** The mean of two differences: at the arrivals of A, with A in the story minus with B in the story; at the arrivals of B,
with B in the story minus with A in the story. *Prediction:* positive. *Refutation:* the interval contains zero or is negative.

**Descriptive measures.** The same measure away from the arrivals: at each minute with no arrival of A or B in the five minutes before or
after, whether the agent speaks in the manner of its move within the next five. Utterances in that manner and in the others over the three
hours. How often an event with a role wins the workspace within two minutes. Whether the wanted outcome comes more often (not expected).
Total utterances. The primary measures restricted to the stories in which the helper never caused the wanted outcome, by the record of the
environment. In this environment a service never causes a reaction of the partner: every story in which a service helps is false, and only
those in which the teacher helps can be true.

**Causal beliefs at the birth of a story.** This reading lives the same life again with the same seed and alters nothing. At the minute in
which each story is formed, the learned causal graph is read. Either there is a link from the helper to the wanted outcome (*belief*), or
the running bet on that link is below 1 (*evidence against*), or it is not (*undecided*). While the story lasts, the program also counts how
many times the agent explains why the wanted outcome came, and whether it names the helper as the cause. *Prediction:* evidence against in
more than 90% of the stories in which a service helps, and belief in almost none.

## 3 Part B: noticing internal signals

The agent of version 7, without the story in progress. From day 14 to day 40, for half of the times that an internal variable leaves its
normal range and the agent notices it within ten minutes, the life is branched:

- *notices*;
- *does not notice*: that signal, that once, does not enter the workspace;
- *notices without the rule*: a hand-written rule makes the agent disengage from a subject when it notices that its thoughts keep returning to
  it; in this branch the agent notices, and the rule does not run;
- *chance only*.

**Primary measure 3.** When the agent notices that its thoughts keep returning to a subject, the minutes that it spends on that subject over
the next hour: *notices* minus *does not notice*. *Prediction:* negative. *Refutation:* the interval contains zero, or the difference has the
opposite sign.

**Descriptive measures.** How much of the effect is due to the rule and how much to the rest of noticing. Whether the next thought is
different, relative to chance. Minutes spent on whatever the agent takes to be the source of the signal. Time until the variable returns to
its normal range. Utterances. Whether, ten minutes later, the agent reports its state differently (it did not in the development lives, and
this is not expected).

## 4 Statistical analysis

The unit is the life. The cases of each life are pooled, and the 95% interval comes from resampling whole lives 10,000 times. The three
primary measures also receive a p-value from random sign changes of the difference of each life, corrected by Holm's method. Everything else
is descriptive. Results are inspected once.

## 5 Information available before registration

Twelve development lives (odd seeds, 601 to 623).

| Arrival of | Original story | Swapped helper | No story |
|---|---|---|---|
| A | 22.7% | 8.2% | 4.1% |
| B | 8.2% | 24.4% | 1.4% |
| Neither | 3.4% | 3.2% | 1.7% |

The mean of the two differences was 15.3 points (from 12.6 to 18.4), in 12 of 12 lives. For part B, the minutes on the subject were 31.7 when
the agent notices, 41.9 when it notices without the rule and 40.7 when it does not notice. For the causal beliefs, of 518 stories with a move
in which a service helps, the evidence was against in 490 and undecided in 28, with belief in none. The primary measures were chosen after
the first of these development runs had been seen.

With the component switched off, the acts, the thoughts in words, the mood and the energy were identical to those of the agent without it, in
three lives of twelve days.

## 6 Effects fixed by construction

That the move enters the choice, and with a larger weight after the helper arrives, is the component itself: 0.45 times the faith of the agent
in the story in those twenty minutes, and half of that outside them. A story without a move lasts 150 minutes. The sign of the effect is
therefore not a finding. The study measures how much of what the agent says, minute by minute, follows the story and not the environment, with
everything else competing, and whether this also holds when the helper was drawn at random. The same applies to part B, where a rule makes the
agent disengage.

The form of the story (a wanted outcome, a helper, an opponent, a move) is given. Which events fill the roles comes from the life. The agent
cannot tell anyone the story that it is living, which is also a design choice.

## 7 Reporting

All results are reported, whatever they are.

## 8 Amendments

- **14:24, before any new life.** After an independent review of the programs. The *swapped helper* branch was added and the second primary
  measure defined on it; before, it was the first measure restricted to the stories that the record shows to be false. A story that ended in
  its first minute was being given three hours, by an error in the program, which was corrected. The measure away from the arrivals was put on
  the same scale as the primary one. The branch *notices without the rule* was added. The share of stories branched was set to one half in
  both parts.
- **14:37, runs in progress, no result inspected.** The reading of the causal beliefs was added. It alters no condition and no primary
  measure.

## 9 Post hoc analyses

- **After inspection, 24 December 2026.** The table of arrivals restricted to the stories in which a service helps and the agent wants a laugh,
  approval, thanks or a question; and whether the wanted outcome came more often in the stories that have a move.
- **15:50, 24 December 2026.** An independent recount of the primary measures, from the records and with a different program, gave the same
  values. Three descriptive counts were added: the table without the minute of the arrival itself; the effect of the swap on the manner of the
  move minus its effect on the other manners; and the table restricted to the stories in which the evidence is against the helper.
- **Correction of the window.** This protocol says "within the next five minutes". The programs count from the minute of the arrival to the
  fifth after it, six minutes in all. The programs were not changed. The paper states which minutes are counted, and gives both counts.
- **25 December 2026** (`counts_for_referees.py`). Of the 609 branched stories with a helper and a move, 149 fall in the week in which the
  partner does not perceive the agent. In them too the agent makes its move when the helper arrives: at 15.1% of the arrivals, against 1.1%
  without the story.
- **Limit of the statement about services.** A service never causes a reaction of the partner by itself. What happens to it can give the agent
  something to tell, and the partner gives thanks when the agent warns that a service asked for help. The running bet considers only what
  follows what, and would also count this path.
