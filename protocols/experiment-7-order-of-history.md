# Study protocol: Experiment 7, the order of the history

| | |
|---|---|
| Agent | Version 7, unchanged |
| Registered | 25 December 2026, 10:02 (UTC−3), before any of the new lives was run |
| Amended | 10:06, before any run; 10:45, for the confirmation (Section 7) |
| Runs | Started at 10:10. All 84 lives had finished before any result was inspected |
| Results inspected | Main study once, at 10:41. Confirmation once, at 11:04 |
| Seeds | Odd. Main study: 1305 to 1327. Confirmation: 1329 to 1351 |
| Programs | `experiments/exp_order.py`, `experiments/exp_four.py`, `experiments/exp_out_of_the_void.py` (runs), `experiments/order_report.py` (analysis). Report: `results/order-of-life/REPORT.txt` |
| Working version | Commits `266dec9`, `6de4719` and `74f6099` |

## 1 Objective

To measure what the agent loses when its whole history is out of order and language is left whole (hypothesis H7 of the paper). Earlier
evaluations undid one order at a time. Two conditions had not been run with version 7: the whole history out of order with every sentence
whole, and the same with the words of each sentence out of order as well.

*Expected outcome, stated by the author.* In the first condition, an agent that speaks and confuses what happened, because it did not learn it
in order. In the second, an agent that cannot speak.

## 2 Conditions

Twelve new environments. The program of the orders gains two conditions, which only combine those that it already had:

- *history*: the events of the services, the reactions of the partner and the days out of order; each sentence whole, with its scene;
- *history_and_words*: the same, and the words of each sentence out of order.

**Part A** (`exp_order.py seed condition 42 16`): `whole`, `history`, `history_and_words`.

**Part B** (`exp_four.py seed condition telling`): the same three, in which nobody queries the agent and the life story that it generates by
itself is read; and `out_of_the_void` (`exp_out_of_the_void.py seed`), six weeks in which nothing happens, followed by the six weeks of the
ordinary environment.

## 3 Measures and analysis

Each condition is compared with the life in order of the same environment. No life passes or fails. The estimate is the mean of the twelve
differences, with a 95% interval from Student's t, together with the number of environments in which the sign is the same.

**Primary measures**, `history` against `whole`. The interval decides; p-values corrected by Holm's method are reported beside it.

1. Of the events that had a cause, the share for which the agent gives the right one.
2. The number of times that the agent generates its life story, which happens whenever it detects that a phase has ended.
3. In that life story, the number of sentences in which an outcome came from an act of the agent. A life without a life story counts as zero.
   The value among the lives that have one is reported beside it.

**Descriptive measures.** Share of sentences said right, and with the right words in any order. Use of "I" for itself. Share of its
utterances that the partner understands. Reactions that were addressed to it and that it attributes to itself. Links told, and how many were
true. Share of true sentences in the life story. Real and false turning points, read at the end. Right causes by week. The full text of the
life story.

## 4 Predictions

- `history`: the agent goes on speaking (the partner understands it at most 10 points less than in the life in order) and saying "I" (90% or
  more). The three primary measures fall: fewer than 10% of the causes, fewer life stories, fewer sentences from its own acts. Of the
  reactions addressed to it, it attributes almost none to itself. Its life story links unrelated events more often than in the life in order.
- `history_and_words`: the same, and it no longer speaks: less than 10% of the sentences right, with the right words in about 60%.
- `out_of_the_void`: the agent generates its life story, with about as many sentences from its own acts as the agent that lived in the ordinary
  environment from the start. If the whole interval of the difference lies within one sentence on either side, it is said to recover; if not,
  the estimate and the interval are reported.

**Refutation.** The interval of one of the three primary measures contains zero, or language falls with the history shuffled and the sentences
whole.

## 5 Information available before registration

With one order undone at a time, two of the three primary measures had already fallen: the causes with the services shuffled (87% against 4%),
and the life story with the days shuffled (half of the lives never generate it). The direction of the three is expected, and follows in good
part from what undoing the order means. The new element is the life in which all of this occurs together with language whole.

## 6 Effects fixed by construction, and cautions

- An agent that receives cause and effect in exchanged order cannot give the right cause, and one that is answered hours later does not receive
  the answer in the next minute. The construction does not decide what remains: whether it still speaks, whether it still says "I", what it
  tells of itself, and with what errors.
- The teacher goes on helping. It states the true cause of an event when that cause has already arrived, and tells the day again in order. The
  history reaches the agent undone, but in the presence of a speaker that knows it.
- The second and third primary measures are nearly the same fact. Both depend on the detection of the end of a phase, whose threshold is
  hand-set, and which rarely triggers with the days shuffled.
- Not generating a life story is not the same as not being able to. The life story given on request is therefore reported in full beside it.
- The second primary measure was chosen after a development life (seed 603) in which it was already zero.

The last three cautions come from an independent review, and were recorded before any result was inspected.

## 7 Amendment 2, 10:45: confirmation in twelve new environments

Three observations were made after the results had been inspected, and are therefore exploratory in the first twelve environments. To test them,
`whole` and `history` are run again in twelve new environments, with the same call as in part A. Neither the agent nor the conditions change.
Three measures, `history` against `whole`, with Holm's correction. The 95% interval decides.

1. **Scenes in common with the life stories of other environments.** For each pair of lives from different environments in the same condition:
   the scenes that one tells at one age and the other two weeks earlier, intersection over union. This is the count *scenes in common with
   another* of `experiments/exp_order.py`, which already existed as the null for the stability of the life story. The estimate is the mean over
   pairs in one condition minus that in the other. Since each life enters many pairs, the interval is a jackknife that leaves out one
   environment at a time, with 11 degrees of freedom. *Prediction:* larger with the history shuffled. First observed: 43.6% against 14.1%.
2. **Share of the waking time spent on what the agent makes up** (inventing and dreaming). *Prediction:* larger. First observed: 39.3% against
   15.4%.
3. **Of the causes that the agent gives when an event occurs, the share that is right.** *Prediction:* smaller. This is the measure of
   confusion: the agent gives almost no causes, and those that it gives are wrong more often. First observed: 68.0% against 89.8%.

If the interval of a measure contains zero or has the opposite sign, that observation stays exploratory, and the paper states that it was not
confirmed. The new lives are not pooled with the first ones; both sets are reported.

**Artefact excluded.** At the end of a shuffled life the agent often reports disappointment, and at the end of a life in order that it misses
the partner. The last day of the life in order is always a Sunday, on which nobody comes, and that of the shuffled life is any day. In the same
way, its first memory is always the arrival of the partner, because no event of the services leaves the bag before it is full.

## 8 Outcome of the confirmation

All three measures were confirmed. The understanding of the partner, which had not differed detectably in the first environments, fell by 6.6
points, still below the 10 that had been fixed.

## 9 Post hoc analyses

Made on 25 December 2026, after all results had been inspected. They are descriptive, and most come from an independent review that was asked to
try to reject the paper and that recomputed the main counts from the files with the same values.

- **Causes that arrive before their effects.** With the history shuffled, the cause had arrived first in 57% of the events with a cause, by a
  median of one hour instead of five minutes. The share of right causes could therefore have been higher than it was.
- **A rule that the paper had not stated.** When nothing holds its attention, the agent bets on the outcome of a wait or makes something up. The
  direction of the second measure of the confirmation follows from this rule. Its size does not.
- **What the scenes in common are** (`order_report.py confirm`). In the environments of the confirmation, two scenes make up 94% of the scenes in
  common of the shuffled lives: "I finished my story", in 37 of 48 accounts, and "you left, but you have not arrived", in 34 of 48 and in none of
  the lives in order. Without them 0.6 scenes remain per account, against 5.1 in order, and the accounts are less alike than in order (4% against
  14%). An earlier version of the paper had read the scenes in common as the loss of what set a story apart from others. That reading was wrong
  and was withdrawn.
- **Truth of the links told** (`counts_after_opening.py links`). The first count (`told links that were so`, in `order_report.py`) comes from a
  check with a known error: `exp_life_story.py` takes for false every "I told you this and you found out everything". Recounted from the raw
  records, the true links are 537 of 582 in order and 100 of 105 with the history shuffled, and in the confirmation 515 of 532 and 107 of 112.
  There are no more errors, and far fewer links. With the history shuffled, 99 of the 105 and 99 of the 112 are the discovery of a lie, which the
  partner announces.
- **What the agent says of the partner** (`counts_for_referees.py`). Asked who it is on the last day, the agent with its history shuffled also says
  "you do not like stories" in 24 of 24 lives, and in 11 of them the partner is among those who like stories most. In the life in order it says so
  in 9 lives, and in none of those 11.
- Also counted: the number of bets and of wrong causes; the links in the told life alone, since the first count also included what the agent says
  of the others; and the accounts out of the void without those of the first four days.
