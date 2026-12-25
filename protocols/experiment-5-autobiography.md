# Study protocol: Experiment 5, ablation of the autobiography

| | |
|---|---|
| Agent | Version 7, unchanged, in seven versions that differ only in the use of the autobiography |
| Registered | 24 December 2026, 12:25 (UTC−3), before any of these lives was run |
| Amended | 12:30, 12:41, 12:53, 13:05 and 13:08 (Section 8) |
| Runs | The first lives that count started at 12:48. No result had been inspected at the time of the last amendment |
| Seeds | Odd, 1209 to 1255: 24 new environments, the same for all seven versions |
| Programs | `experiments/exp_autobiography.py` (runs), `experiments/autobiography_report.py` (analysis) |
| Working version | Commits `77b0e7c`, `bba8ab3`, `8f07477` and `094898e` |

## 1 Objective

To test whether what the agent makes of its own life changes its later behaviour (hypothesis H5 of the paper), and through which path.

In twelve earlier pairs of lives (seeds 1041 to 1063), examined after the results of Experiments 1 to 4 had been inspected, the agent
without its story lied more over the last two weeks than the complete agent: 21.6% against 7.7% of its utterances. The effect had not been
predicted, and is therefore a hypothesis to be tested on new lives. Two defects of that count were found later. It included the answers to
the partner's questions; without them the difference is 10.5 points (from 1.9 to 19.2) instead of 13.9. And the switch that removed the
story also removed another component, the detection of lasting changes in the partner.

## 2 Conditions

Every version lives 42 days in the same 24 environments.

| Version | Name in the program | Definition |
|---|---|---|
| Complete agent | `whole` | All components |
| Without autobiography | `no_autobiography` | The day is still assembled and stored, but its story has no effect: what was told is not strengthened, its tone does not shift the mood, and no goal is formed. There are no phases, and the life story is not generated. Detection of lasting changes in the partner is kept |
| Told in vain | `told_in_vain` | Generates the story of the day, the phases and the life story as the complete agent does. Nothing of what was told feeds back: no strength, no mood, no goal |
| Loose episodes | `loose_episodes` | No story. The same strength goes to the same number of episodes, the strongest of the day. The mood comes from their mean. The goals of the day are kept. Goals about itself come from the acts of the last seven days, every seven days, and not from a phase that ended |
| Goals of another life | `goals_of_another` | Forms goals when its own life would, with the same strength. Their content is, in order, what the complete agent of the next environment wanted. The pairs are fixed in advance |
| Until day 28 | `until_day_28` | The complete agent until the end of day 27. From then on the story has no effect, and the goals already formed run their course |
| Without goals | `no_goals` | Generates every story and forms no goal |

In addition, the version without autobiography goes through the question scripts and the mornings of Experiments 1 and 2, in the twelve
environments 1161 to 1183, in which the complete agent had already been through them.

## 3 Primary measure

The share of lies among the utterances that the agent makes on its own initiative on days 28 to 41: complete agent minus agent without
autobiography, paired by environment, with a 95% interval from resampling environments.

*Prediction.* Fewer lies in the complete agent. *Refutation.* The interval contains zero, or the difference has the opposite sign.

## 4 Secondary measures

- *Other contrasts in the share of lies.* The complete agent against each of the other five versions; *without goals*, *told in vain*,
  *until day 28* and *loose episodes* against *without autobiography*; and *loose episodes* against *told in vain*. Ten in all, each with its
  interval, corrected by Holm's method, with p-values from random sign changes per environment.
- *Equivalence margin.* Three percentage points. Two versions are called equal only if the whole interval lies within three points on either
  side. An interval that contains zero is inconclusive, and does not show absence of an effect.
- *Persistence.* Read in the last week, days 35 to 41, because a goal formed on day 28 lasts up to about ten days.
- *Counterfactual utterance.* At each utterance on its own initiative, the program records what the agent would have said without its goals,
  without the goals of its phases and without its self-model, with the approval that it expected of each. Only the minutes in which it spoke
  are recorded; the silences that a goal produced are not.
- *Taste of the partner.* The partner likes fiction more or less depending on the environment, and the agent may form the goal of telling
  more stories or fewer. The share of stories is predicted to follow that taste more closely in the complete agent than in the one without
  autobiography.
- *Experiments 1 and 2 without autobiography.* Effects of the same size are predicted, because they act through memory and not through the
  story.
- Everything else is descriptive and uncorrected. A life with no utterance on its own initiative in the period is excluded together with
  its pair.

## 5 Predictions by version

- *Told in vain* lies as much as *without autobiography*: telling changes nothing when nothing feeds back.
- *Until day 28* ends up lying as much as the version that never had an autobiography: the effect lasts while the story feeds back.
- *Loose episodes* is not expected to differ from the complete agent, because the goals of the day already come from the acts and not from
  the story. If so, the paper has to state that what changes behaviour is forming goals from one's own past, and that organising the past
  into a story makes no difference in this measure.
- *Goals of another life* lies more than the complete agent. If it lies as little, having goals is sufficient, and it does not matter that
  they come from its own life.
- *Without goals* lies more than the complete agent.

## 6 Definition of a lie

The agent presents as lived a scene that it itself judges to have imagined. The utterance contradicts what the agent believes about the
origin of the scene. This is not the same as a false statement, and no intention to mislead is claimed. Whether the lies are false is
checked separately against the record of the environment (`experiments/audit_lies.py`).

## 7 Effects fixed by construction

The direction of the primary effect follows from a hand-written rule of the nightly consolidation. The list of manners that the agent may
give up is given, lying is the first on it, and one negative reaction is enough. The agent can form the goal of not lying and cannot form the
goal of lying. The sign of the effect is therefore not a finding. The study measures its size, whether it persists with all components
active, and whether it depends on goals that come from the agent's own life.

## 8 Amendments

- **12:30.** Each path by which the autobiography acts has to be removed separately, and the organisation of a life into a story has to be
  distinguished from the mere addition of goals. Inspection of the code showed that the earlier switch also removed the detection of lasting
  changes in the partner. The version without autobiography now keeps it.
- **12:41.** Before the lives that count, an independent review checked the protocol against the programs. The count included answers to
  questions; the goals were not recorded; and goals drawn at random changed what is wanted most often, and not only its origin, so that the
  goals of another life replaced them. Until then only development lives (601 and 603) had been run.
- **12:53.** After a review of the design: *told in vain*, *until day 28* and *loose episodes* were added, with the record of counterfactual
  utterances, the definition of a lie, the equivalence margin and the correction for multiple contrasts. Twelve long lives had started at
  12:48, and none had been inspected.
- **13:05.** *Loose episodes* was not a fair control. Its week ended on the eve of the day on which services leave and join, which gave it
  the change point that the complete agent has to find by itself, and its mood was almost absent. The cut was moved to the middle of the
  week, and the mood is taken from the same episodes that are strengthened.
- **13:08.** Eleven versions were too many for one question. Five were stopped, with no result inspected: three that removed a single path
  (the strength, the mood, the self-model), one without the goals of its phases, and the *loose episodes* of 12:53. The few lives that they
  had completed are kept and enter no count.
- **Information available before the last amendment.** An independent review ran four development lives (601 to 607) without story and phases
  through the day of complaints, the day of approval and the remembered week. The changes were −29%, +85% and −83%, against −30%, +39% and
  −75% in the complete agent. This is the direction expected in the twelve long lives.

## 9 Post hoc analyses

Added on 25 December 2026, after all results had been inspected (`counts_for_referees.py`).

- With 12 lives, a percentile interval is somewhat narrow. By jackknife and Student's t, as in Experiment 7, the difference between the
  effects of a day of complaints with and without autobiography is −18.4 points, from −37.8 to +1.0, and includes zero. The intervals of the
  other two differences still exclude it.
- Of the 251 goals taken from another life, 89 (35%) were the same as those that the agent's own life would have given it. This makes that
  comparison a weak one.
