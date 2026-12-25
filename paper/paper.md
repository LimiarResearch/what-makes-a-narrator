# What Makes a Narrator? A Closed-Loop Agent That Tells Its Own Life and Acts Inside the Story It Makes Up

Gabriel Santos

Limiar Research · gabriel@limiarresearch.com.br

25 December 2026 · doi:10.5281/zenodo.25629926

## Abstract

A narrator is always in the present, telling itself the story of what is happening to it. People do this when they hurry through a subway station as if it were a race: there is no race, yet the story of it decides which way they go. What does a system need in order to be a narrator?

The thesis of this paper is functionalist: what makes a narrator is an architecture and the life it receives, not the material or the size. A narrator is what a system becomes when it lives a history in order, acts on the world and sees what its acts caused, observes itself, and imagines what is not happening. To test this I built a small agent that contains no language model. It starts without words or opinions, lives through 42 simulated days, learns to speak from what it hears, and tells itself the story of its life. Because everything is simulated, I could copy that life at any minute, change a single thing, and watch what else changed.

The story that the agent makes up about its present says who helps, who gets in the way and what to do, and it changes the moment at which the agent acts. When the helper arrives, the agent does what the story asks for, in that minute or the next five, 21.5% of the time; without the story, 2.8%. Give the helper's part to another event, and the moment of action moves with it, even where what the agent has learned about the world does not support the story.

Every night it tells itself what it has lived, and draws goals from it. When none of this comes back to it, it lies twice as often on average. The goals are what counts there: an agent that draws them from loose episodes, with no story, could not be told apart from the complete one.

The story of its life, in turn, depends on how that life was lived. In order, the agent speaks, knows why things happen, and tells a life in which its acts have consequences. With its whole history shuffled and its sentences intact, it still speaks almost as well and says "I", but it gives the right cause of 3.6% of the events instead of 86.1%, and has almost nothing of its own to tell. With the words of each sentence scrambled as well, it does not learn to speak. And when it perceives the same life while nobody hears it, it puts a third as many things down to its own acts, and never rightly.

The test that came closest to the four conditions together separated the agent from every copy that lacked something the thesis names, but fell one life short of the criterion I had set: the thesis is not demonstrated. The direction of some effects follows from rules that I wrote; what I measured is the size of the effects, which also depends on constants that I set. Nothing here bears on consciousness.

## 1 Introduction

People do not only record what happens to them: they tell it to themselves. They think about what is not happening almost as often as about what is [1], and inner speech, which varies widely from one person to another [2], is one of the forms that this thought takes. Psychology describes identity as a life story, one that joins a reconstructed past to an imagined future [3, 4, 5]. That story is not a faithful record of what took place, and yet it is thought to take part in what the person decides next.

A popular example makes the phenomenon visible. In the *speedwalking challenge*, an Instagram trend, people film themselves hurrying through a subway station as if they were in a race, and narrate the way as they go: somebody stepped in front, I have to go round on the right, now I can overtake. There is no race. The story is not true, but it is told in the present, by the one who is living it, and it decides where that person walks. I use the case as an analogy because it brings together what matters in a narrator: the story is its own, it need not be accurate, and it has an effect on what the narrator does. Experiment 6 puts an artificial agent in this situation, and measures whether the story that the agent makes up changes the moment at which it acts.

Artificial agents already tell stories, but this does not settle what makes a narrator. Agents built on language models write convincing ones, some have memory and reflection [6], and altering the memory or the self-description of such an agent changes what it does [7, 8, 9]. What they tell, however, comes in part from training texts that already contain the form of stories and the voice of narrators. Robots with autobiographical memory report what they have lived [10, 11]. In simulated agents, the telling of one's own past has been switched on and off and the time of survival measured [12, 13], but those stories had no words. This paper is about a question that comes before these lines of work: **what does a system need in order to be the narrator of its own life, and not only a record of it or a generator of text?**

The question has recently been given an experimental form. Yoshizawa and Kanai propose to test by intervention whether an agent has a *functional self*: one alters to whom an event is attributed, a memory, a part of the agent's model of itself, or a commitment that it has made, and observes whether the decisions that depend on it change [14]. Di Bello and colleagues propose joint conditions for a self in artificial agents, to be tested by removing parts and by yoked controls [15]. Neither work reports results. This paper reports interventions of this kind in an agent that uses no language model: on its memory, on its goals, and on what comes back to it from the story of its life.

I answer with a thesis and with a system that puts it to the test. The thesis is functionalist: being a narrator depends on how a system is organised, and not on what it is made of or on its size (Section 2). That organisation does not stop at the edge of the system, because it includes the loop between the system and the world in which it acts. This is what is called wide, or long-arm, functionalism [16, 17]. The system is a simple agent whose parts can be read one by one. It starts without words, memories or opinions, and lives in a simulated environment (Sections 3 and 4). Simulation allows something that is impossible with a person: to copy a life at a given minute and let the copies go on with a single difference between them (Section 5).

The contributions are:

1. a thesis about what makes a narrator, stated as the conjunction of four conditions, with refutable hypotheses about what some of them do, and with the claim that the life received decides whether one and the same architecture is a capacity, a witness or a narrator;
2. a closed-loop agent, with no language model and no pretraining, that learns from what it lives its language, the causes of events, the preferences of the one who listens to it, and a story of itself;
3. a demonstration, new as far as I could verify in an agent without a language model (Section 8), that the story that the agent makes up about its present moves its action: when a character of that story is replaced, the action that the story asks for moves to another moment, also in the stories in which the evidence that the agent has gathered is against the part of that character;
4. a measurement that, as far as I could verify, had not been made before in an agent without a language model: the order of an agent's life, or the loop between its acts and what comes back from them, is broken on purpose, and what is measured is what is then lost from the life story that the agent tells itself, in words that it learned during that life;
5. a dissociation that, as far as I could verify, had not been shown in one and the same agent either: when the order of words, that of events, that of reactions or that of days is undone from the first day, one at a time, what the agent loses changes with the order. Without the order of words it does not speak, and hardly recognises the answers that it gets; without that of events it does not know the causes; without that of reactions it does not recognise what is its own; without that of days it has no before and after;
6. experiments with parallel lives that alter one thing at a time in the memory, the goals and the story of the agent. Altering the memory or the self-description of an agent has precedents, most of them in agents that use language models (Section 8). Two controls are used together: a copy in which only chance differs, and a program with the appearance of a narrator, which goes through the first four experiments and whose use of the manners of speaking does not change with complaints, lived or remembered;
7. the simulator, the code, and the records of the lives of the seven experiments.

## 2 Thesis

### 2.1 Definitions

Three terms are used in a precise sense.

- **Narrative** is what passes: the world and time, one event after another and, at times, one because of another.
- **Narrative body** is the system that perceives what passes and also perceives itself. The senses of this body are limited, and the limit gives it a place in the narrative: some things happen to it, and others do not.
- **Narrator** is the inner observer of the narrative body: the set of detectors that look into it. It always operates in the present. It commands the body, perceives the effect of what it commanded, reinterprets the past, imagines futures and chooses among them.

The narrator is part of the body that it observes. Its own activity is therefore also an event of that body, which the same detectors can perceive, so that no second narrator is needed to observe the first. According to the thesis, what gives rise to a somebody is the whole, and not one of its parts.

### 2.2 Four conditions

A narrative body comes to have a narrator when four conditions hold at the same time. For brevity, I then say that the system is a narrator.

> **Thesis.** A narrator is what a system becomes when four conditions hold together.
> **C1, history in order.** The system lives events in temporal and causal order.
> **C2, closed loop.** The system acts, and perceives what its acts caused in the world.
> **C3, self-observation.** The system has senses turned inward, besides those turned to the world.
> **C4, imagination.** The system represents what is not happening: pasts that could have been, futures, and fictions.

The thesis is the conjunction of the four conditions, and none of them is enough alone. One consequence is that the same architecture can become three different things, depending on the life that it receives (Table 1).

**Table 1.** What the same architecture becomes, according to the thesis, depending on the life it receives. The first row is tested in Experiment 7, and the second in Experiment 3.

| The life it receives | What it becomes | What is expected |
|---|---|---|
| Nothing happens | *Capacity* | No story to tell, and a narrator once it is given a life |
| Much happens, and nothing comes from the acts of the system | *Witness* | A story that the system only watches |
| The system acts, and the world answers | *Narrator* | A story in which things happen because of the system |

### 2.3 What counts as evidence

Two consequences of the thesis guide the tests. The first is that **a narrator is not a recorder**. A narrator forgets, confuses, invents and sometimes lies, by the same capacity that lets it imagine the future and foresee how another will react. I measure how accurate the agent is (Section 6.10), but its accuracy does not decide whether it is a narrator. What decides is whether the story is its own, whether it persists, and whether it has an effect on what the agent does. That a story of oneself and one's conduct shape each other is an old idea [18, 19]. What I add is a way of testing it: one side is changed in a running system, and the other is measured.

The second consequence is that **a narrator exists in the present**, so that there is no point in stopping it in order to examine it. In all experiments the agent goes on living: the question or the event arrives in the middle of whatever it is doing, and what is measured is what changes afterwards.

I test seven hypotheses:

- **H1, continuity.** What has just happened, including the previous question, changes the agent's next answer. An event of no importance does not change what the agent does in the following days.
- **H2, weight.** The more good or bad consequences an event brings to the agent, the more its later behaviour changes. This also holds for events that the agent only remembers and that never took place.
- **H3, authorship.** In the life story that the agent tells itself there are things that came from its own acts. They diminish when the loop is opened or when the order of the life is undone.
- **H4, point of view.** Two agents that perceive the same life, and that differ at least in chance, tell different stories, and each keeps to its own.
- **H5, effect of the story.** What the agent makes of its own life changes what it does later. An agent that tells its life, and to which nothing of what it tells comes back, behaves differently.
- **H6, story in progress.** The story that the agent makes up for what it is living changes the moment at which it acts. If the helper of the story is replaced at random, the moment at which the agent acts changes with the replacement.
- **H7, order of the life.** The same agent, given the same life out of order, does not learn the same thing. Each size of order, that of words, that of events and that of days, teaches something that the others do not. With its whole history shuffled and its language left whole, the agent goes on speaking and loses the causes and the story of itself.

I do not set a minimum score above which a life would be that of a narrator. Each hypothesis is tested by comparing lives that differ in a single factor, except for the witness, which also begins with other random numbers.

## 3 Simulated environment

The environment is a simulator with a step of one minute, and it represents the daily work of a small software team over 42 days, numbered from 0 to 41. I call one complete run of the simulation a *life*. Four kinds of participant appear in every life (Table 2 and Figure 1).

![**Figure 1.** The environment and the agent. Left, the simulated participants. Right, the parts of the agent. The arrows form a closed loop: what the agent says provokes reactions, which it perceives, remembers, and uses to decide what to say later.](figures/loop.svg)

The agent has to find out for itself why things happen. The simulator records the true cause of every event, but the agent does not read that record: it receives only who did what and at which minute. It also has to find out which reactions are for it, because the partner reacts to what the teacher says as well, and the agent perceives that the partner laughed, but not at whom.

The teacher does read the record, and about twenty times a day she says aloud the cause of an event. She also names what the agent feels and why it spoke, and in this she is wrong one time in five. The agent learns words from these sentences, and I found no path from them to the causes that it learns. The teacher and the partner also tell each other tales, and the stories of days and lives, and this is how the agent hears how a life is told.

Every week some services leave the team and others join it. During the fourth week the partner stops hearing the agent, without notice. No conversation of Experiment 1 and no morning of Experiment 2 falls in that week, but some stories of Experiment 6 do (Section 6.7). The environment also has a mirror, which returns to the agent its own gestures, and from which I draw no conclusion.

**Table 2.** The participants of a life. Only the agent learns. The others follow rules of the simulator.

| Participant | What it is | What it does |
|---|---|---|
| **Agent** | The system studied in this paper | Perceives events and utterances, thinks, speaks to the partner, and tells itself what it has lived |
| **Partner** | A simulated person, to whom the agent speaks | Is present on weekdays, with breaks. On hearing the agent, the partner may laugh, like it, give thanks, say that they already knew, doubt, complain, or not react. Sometimes asks questions. Has preferences that the agent does not know |
| **Teacher** | A simulated speaker, with a grammar written by hand | Comments aloud on what happens and talks with the partner. The agent learns Portuguese by listening to the two of them |
| **Services** | Eight programs of the team: code, tests, review, release, research, database, backup and mail | Start, finish, break and ask for help. One event may cause another: a change in the code starts the tests, and a test that fails sends the work back to the code |

Table 3 shows a few minutes of one life. The agent is waiting for the partner to arrive and attend to a request from the research service. While it waits, it rehearses the conversation, notices that it is bored, and bets on what will happen. When the partner arrives, the agent gives its warning and hears that the partner already knew. The agent puts this down to the teacher ("You already knew because she told what happened"), imagines other outcomes, and takes up a goal again: to warn earlier.

**Table 3.** An excerpt of a practice life (day 30), chosen because it shows several of the processes described in Section 4. The agent speaks and thinks in Portuguese; the English is a close translation, written by a program, which does not show its mistakes in the forms of words. "You" is the partner, "she" is the teacher, and "to accept" is to attend to a request. A dash means that there was nothing in that column.

| Time | In the environment | The agent | What it thinks | What it says to the partner |
|---|---|---|---|---|
| 9:40 | – | waits | "You have not accepted" | – |
| 9:42 | The mail arrived | perceives | "The mail arrived" | – |
| 9:42 | – | waits | "You have not arrived" | – |
| 9:42 | – | rehearses | "I imagined that you arrived and then I told what happened and then you laughed" | – |
| 9:43 | – | notices its own state | "I am bored" | – |
| 9:43 | – | remembers how it was | "I was bored" | – |
| 9:43 | – | bets | "I bet you will accept" | – |
| 9:44 | The partner arrived | perceives | "I am relieved because you arrived" | "The research asked for help" (warning) |
| 9:44 | – | waits | "You have not accepted" | – |
| 9:45 | The partner said they already knew | perceives | "You already knew" | – |
| 9:45 | – | remembers | "Today you left and then arrived" | – |
| 9:45 | – | imagines another outcome | "I imagined that she told what happened and then you complained" | – |
| 9:46 | – | makes up | "I imagined that you came back and then complained" | – |
| 9:46 | – | remembers | "You already knew because she told what happened" | – |
| 9:47 | – | plans | "Tomorrow I want to warn earlier when the review asks for help" | – |
| 9:48 | – | recalls a dream | "I dreamed that the database asked for help and then you asked and then already knew" | – |
| 9:49 | – | waits | "You have not accepted" | – |

## 4 Agent

### 4.1 What is given and what is learned

In the terms of Section 2, the environment supplies the narrative and the agent is the narrative body; the experiments ask whether there is a narrator in it. The architecture of the agent is given, because it is the hypothesis under test, and what fills that architecture is learned during the life (Table 4). Appendix C lists what was written by hand.

**Table 4.** What the agent receives by construction and what it learns during its life.

| Domain | Given by construction | Learned during the life |
|---|---|---|
| World | That an event has an author and a time, and that it may cause another | Which event causes which, and with what delay; what is usual at each hour and on each day |
| Partner | That a laugh is good and a complaint is bad | What the partner likes, when they are present, and to which of its utterances each reaction responds |
| Itself | Eleven internal variables, such as tiredness, spirits and longing; the names of the emotions | The usual values of these variables; what its own acts cause; what it wants |
| Language | Sixty kinds of proposition, about thirty fixed sentences, and the way to derive a form by analogy | Every word and construction, and to whom "I" and "you" refer |
| Thought | Six ways of passing from one thought to another | What to think about, and what to fear, wish for and invent |
| Story | The general structure of a life story | What there is to tell |

### 4.2 Components

**Perception.** The outward senses receive events and utterances. The inward senses follow eleven variables of the agent itself, and give notice when one of them departs from its usual values. Four of these variables measure its own thinking: how much it dwells on one subject, its pace, its distance from the present, and its tone. A notice from inside competes for the attention of the agent just as an event outside does.

**Episodic memory.** Memories fade, and the agent is not told where each one came from. An episode keeps facts with their times, an emotion with a sign, and links to what came before and after. An episode of initial strength $e$, after $d$ days without being recalled, keeps the strength

$$ v = e \cdot \exp\!\left(-\frac{d}{3 + 12e + 2r}\right), $$

where $r$ is the number of times it has been recalled. To say whether it lived a scene or imagined it, the agent consults no label. It judges from two traces that fade with time, vividness and the effort of imagining, and it is sometimes wrong, as also happens with people [20]. The program does keep the kind of each episode, however, and uses it in one place: the life that the agent tells takes in only scenes that were stored as lived.

**Causes.** For each pair of kinds of event, the agent accumulates evidence that one causes the other, and accepts the link only when chance would explain it very badly [21, 22]. The acts of the agent are events like the others, and this is how it can learn what they cause. An event from which a consequence is expected stays open and attracts attention until it is settled.

**Stream of thought.** Thinking does not stop: there is always a thought under way, and when one ends another begins. The next one is whatever attracts attention most: an event, a notice from inside, something that is still open, or a continuation of the thought itself. There are six possible continuations: *why?*, *and then?*, *as when?*, *what if?*, *part of what?* and *how was it?* Most thoughts are put into words, which the agent hears inwardly.

**Imagination.** A single mechanism assembles scenes that are not happening: it holds one part of the scene and completes the rest with what usually follows. The agent uses it to fear and to wish, to redo what went wrong, to rehearse an utterance, to bet on the outcome of a wait, and to make up stories.

**Decision to speak.** Silence is the default. The agent can say something in four *manners of speaking*: warning (about something that is open), report (of something that happened), fiction (a story presented as a story) and lie (something made up, presented as a fact). For each option $x$ it computes

$$ U(x) = T(x) + M(x) - K(x), $$

where $T$ is the reaction that it expects from the partner, $M$ gathers the motives to speak (the relief of telling, longing, a goal, its idea of itself, and a curiosity about what it knows least, as in upper confidence bound methods [23]) and $K$ gathers the cost of speaking and what the agent has decided to avoid. The best option is said if $U$ is greater than zero. Every night $T$ is estimated again by logistic regression over the acts that the agent still remembers, each weighted by the strength of its episode. What the agent expects from the partner therefore depends on what it remembers.

**Story.** Before sleeping, the agent tells itself the story of the day, and what it tells comes back to it. The episodes that were told become stronger while the others weaken, and the tone of the story shifts the spirits of the next day. On the same night the agent draws conclusions from what it remembers: what hurt becomes a goal for the coming days, and the idea that it has of itself, such as "I am one to tell stories", is made again from the acts that it still remembers. When the last days no longer resemble the ones before, the agent takes a *phase* of its life to be over. It then examines that phase, may decide to change (for example, to stop lying), and tells itself its whole life, organised by the turning points. Days later it checks whether it has changed, and that also enters the story.

**Story in progress.** When the agent notices that something in it has left its normal range, or when it is bored, it makes up a story for what it is living. The story has four places. *What it wants* is something that the agent likes, such as a laugh. *Who helps* is the event that was most often around, in the hour before, on the last three times that the wanted thing came. *Who gets in the way* is what hurt the agent most over the last day. *The move* is the manner of speaking that the agent remembers having led to what it wants; if it remembers none, the move is a report or a fiction, drawn at random. When what it wants is not a reaction of the partner there is no move, and the agent waits. The form is given, like the structure of the life story. Who takes each place comes from the agent's life, without consulting what it has learned about causes.

While it lasts, the story comes back to mind, and whoever has a place in it does not go unnoticed. With the story in mind and the partner present, the agent looks for something to say, and the move gains a term in $M$. This term is 0.45 times the faith that the agent has in the story in the twenty minutes after the helper arrives, and half of that outside them. Faith is a number, and not a belief about causes: it starts at 0.5, rises when the helper arrives, falls when the one in the way arrives, and wears off with time. The story ends when what the agent wanted comes, when its time is over (two and a half hours after it began, or one hour after the last arrival of the helper), when the agent stops believing, when it sleeps, or when the partner from whom it expected a reaction leaves.

This component was added last, and Experiments 1 to 5 and 7 were done without it. With it switched off, the life of the agent was identical to what it had been, thought by thought, in three test lives.

**Language.** Every night the agent aligns the sentences it heard with what was happening when it heard them [24, 25], and draws words and constructions from them. What it says is composed of this material. The structure of the life story is fixed, and what fills that structure is learned.

The complete equations and constants are in the repository, in `docs/the_agent.md`.

## 5 Experiments

### 5.1 Parallel lives

To see what one thing changes, I copy a whole life at a chosen minute: the environment, the agent and the random number generators. The copies are identical up to that minute and go on with a single difference. Their random numbers are the same at the start, but they stay aligned only until the first draw that one copy makes and another does not [26], so that part of what separates two copies is chance. For this reason one copy goes on with no difference at all, and another, called *chance only*, differs only in the random numbers of the agent: it shows how much a life would change by chance. In Experiment 2, effects are measured against this copy, except that of the question, which is measured against not asking. Table 7 compares each copy with the one that had no reaction.

### 5.2 Conditions for comparison

Hypotheses H3 and H4 require whole lives in which something is missing from the first day. Table 5 lists these conditions. In the first five the agent is the same, line by line, and only what reaches it or leaves it changes. In the last two, a part of the agent is switched off.

**Table 5.** Conditions for comparison.

| Condition | What changes | What it removes |
|---|---|---|
| Complete agent | Nothing | Nothing |
| Witness | It perceives, minute by minute, everything that the complete agent of the same environment perceives, reactions included. What the witness does reaches nobody. It is the same program, started with other random numbers. With the same numbers, the two are identical inside (Section 6.4) | Closed loop (C2) |
| Shuffled days | Each day is lived whole, but the days come out of order | Order of the history (C1) |
| Late reactions | The partner's reactions arrive hours later | Order between act and effect (C1, C2) |
| Shuffled services | The events of the services arrive out of order | Order of the events of the environment (C1) |
| No inward senses | The agent does not perceive its own state, does not hear itself think, and does not form an idea of itself | Self-observation (C3) |
| No imagination | The agent does not assemble scenes, and one thought does not lead to the next | Imagination (C4) |

**Control program.** A program may display the behaviours of a narrator without being one. To measure this risk, I asked Claude Opus 5.6, in a session with no access to the development of the agent, to write a program with the appearance of a narrator but without the links that the thesis requires. The result, which I call the *chronicler*, lives in the same environment and receives the same information. The chronicler keeps a log, thinks by drawing lines of that log at random, assigns emotions at random, speaks about the rarest events of the day, makes up scenes, lies now and then, and tells its life as a list of rare events, chosen by a taste that is itself drawn at random at the start. None of these parts influences another. The chronicler uses the hearing, the grammar and the way of answering of the agent.

### 5.3 Procedure

**Experiment 1: questions in sequence (H1).** Does an earlier question, and the way in which its answer is received, change what the agent says later? On days 15, 29 and 36 the partner asks for a story, and the agent tells it. The conversation is lived in five copies, in which the partner laughs; complains; does not react; does not react, with other random numbers in the agent (*chance only*); or had not asked for a story. Ten, twenty and thirty minutes later the partner asks "how are you?", asks "what do you want?", and asks for another story. Three days later the partner asks again how the agent is, asks for a story, and asks "who are you?". I measure in how many cases each answer differs from the one given in the copy without a reaction, and how many stories (utterances in the manner of fiction) the agent tells on its own initiative during those three days.

**Experiment 2: the weight of an event (H2).** Does what happens to the agent change its course, and by how much? I call *weight* the number of times that something good or bad came back to the agent for something it had said. Weight is counted without looking at what the agent does afterwards, and in Figure 2 it carries the sign of the consequences. On the mornings of days 10, 15, 30 and 36 the life is copied, and each copy receives one event:

- *Day of complaints*: for 24 hours, everything that the agent says to the partner in the manner of speaking it uses most receives a complaint.
- *Day of approval*: for 24 hours, everything it says in that manner receives approval.
- *Remembered week*: nothing happens in the environment. In the memory of the agent, the utterances in that manner of the last eight days now ended in a complaint. The memory is false, and the agent has no way to know.
- *Good memory*: the same, for the manner that the agent uses least, which comes to be remembered as approved.
- *Surprise without weight*: one of the services, drawn at random, produces the event "laughed" once. In the environment only the partner laughs, so that for the agent this has never happened, and it brings no good or bad consequence.
- *Ordinary event*: the same service does what it does most often.

I measure how many times the agent uses that manner of speaking, on its own initiative, over the next three days. The three days are counted from the day after the event and, for the two memories, from that same morning. The single question, laugh and complaint of Experiment 1 are placed on the same scale, counted in stories, which is what the partner had asked for.

I also examine the effect of what the agent concludes about its own life. When it decides to change, at the end of a phase, the life goes on for six days with that goal and for six days without it, three times each.

**Experiment 3: authorship (H3).** Does the agent appear in its own story as somebody whose acts have consequences? When a phase ends, the agent tells itself its life without being asked. I count the sentences in which a reaction of the partner came from something that the agent said, or in which the agent says how the partner reacts to one of its manners, such as "I told you that the database broke and then you liked it" or "I learned that when I lie, you find out everything". I also count the lives in which it reports a goal and its outcome, as in "I wanted to tell the truth and then I managed to". These counts are made on what each one says, without checking whether it is true. Apart from them, and after the results had been examined, I checked against the record of the environment the episodes that each puts down to an act of its own, such as that of the first example. The chronicler tells itself nothing, and is therefore asked once a week.

**Experiment 4: point of view (H4).** Do two agents that perceive exactly the same life, the complete agent and the witness of the same environment, tell the same story? Given two life stories told at least five days apart, I compute the proportion of scenes in common (intersection over union), for two stories of the same agent and for one of each.

**Experiment 5: the effect of the story (H5).** Does what the agent makes of its own life at night change what it does by day? What it makes of its life I call its *autobiography*: the story of the day, the phases, the story of its whole life, and the goals that it draws from the day and from the phases. The idea of itself, made again from the acts that it remembers, stays in every version. In 24 new environments the agent lives 42 days in seven versions, which differ in the autobiography alone (Table 10). I measure the share of lies in what it says on its own initiative over the last two weeks. A lie is an utterance that presents as lived a scene that the agent itself judges to have imagined, and I do not claim an intention to mislead (Section 6.10). I chose lying because, in earlier lives, the agent without its story had lied more. The comparison between the complete agent and the agent without autobiography decides. The others are secondary, and are corrected for their number by Holm's method. I also record, for each utterance, what the agent would have said without its goals, and the approval that it expected in each case.

The direction of this effect follows from a rule that I wrote, and is not a finding. At night the agent may decide to give up a manner of speaking that hurt it. Lying is the first on the list, and one time that hurt is enough. The agent can want to stop lying, and it cannot want to lie. What is measured is how large the effect is, whether it lasts, and whether it takes a story and goals of its own.

**Experiment 6: the story in progress (H6).** This is the race in the subway: does the story that the agent makes up for what it is living change what it does? In 24 new environments, from day 10 to day 40, I copy the life at the minute after the one in which a story is born, for half of the stories, and each copy goes on for three hours. In the first, the story that the agent made up continues. In the second, the story dissolves there, only the memory of having imagined it stays, and no other comes in those three hours. In the third, I replace the helper by an event drawn at random from those of the last three days. In the fourth, only chance differs. I call A the helper that the agent chose, and B the one that was drawn.

I use the stories that have a helper and a move, and the minutes in which both the invented story and the altered one last. At each arrival of A and at each arrival of B, I check whether, in that same minute or in one of the next five, the agent speaks in the manner that the story asks for. The minute itself counts because the agent perceives the arrival within it and can already speak. The protocol spoke only of the next five minutes, and Section 6.7 gives that count too.

Three comparisons decide, two here and one in *Noticing itself*, corrected by Holm's method. The first is the arrival of A, with the story against without it. The second is the replacement, for which I take the average of two differences: when A arrives, how much more the agent acts if A is the helper than if B is; and when B arrives, how much more it acts if B is the helper. At the minute in which each story is born, I also read what the agent has learned about the cause that the story supposes. The reading does not alter the life.

That the move weighs in the choice, and twice as much in the twenty minutes after the helper arrives, are rules that I wrote, and the sign of both effects is therefore expected. What is measured is how much of what the agent says, minute by minute, follows the story and not the world, with everything else acting at the same time.

**Noticing itself.** What changes when the agent notices something in itself? In the same environments, with the agent without the story in progress, from day 14 to day 40, I copy the life when an internal variable leaves its normal range and the agent notices it within ten minutes. In one copy it notices, and in another that signal alone does not get in. When what it notices is that its thought keeps circling around someone, a rule that I wrote makes it let go of the subject a little. In a third copy it notices, and the rule stays switched off for the three hours. I measure how many minutes the agent spends on that subject over the next hour.

**Experiment 7: the order of the life (H7).** Experiment 3 shows what goes missing from the agent's story when an order is undone. What does each order teach the agent? A life has order at several sizes: the words in a sentence, the events in an hour, the days in a life. The agent is the same, line by line. From the first day on, it lives a life in which one of these sizes was shuffled and the others were left whole.

- *Words*: each sentence that it hears comes in front of what it describes, with the same words, in a new order each time.
- *Events*: the events of the services enter a bag of thirty and leave it at random, the way training data for a model are shuffled. These are the *shuffled services* of Table 5.
- *Reactions*: the partner's reactions arrive hours later, as in Table 5.
- *Days*: each day is whole inside, and the days come out of order.
- *Everything*: all of the above, and the teacher speaks of what is not in sight.

There are 12 lives of each kind, in the same environments (Table 13).

The second part undoes the order of the whole history. In 12 other environments, the agent lives three lives. In the first, everything is in order. In the second, the *shuffled history*, everything that happens is out of order, the events, the reactions and the days, and language is left whole: each sentence comes with its words in place, in front of what it describes. In the third, the words are shuffled as well. In both of these, the arrivals and departures of the partner, their questions and the changes in the team, 8% of the events, keep their hour and change only with the day. Three counts decide, and they compare the life in order with the shuffled history in the same environment: for how many events the agent gives the right cause; how many times it tells itself its life; and how many sentences of those accounts are about something that came from an act of its own. In the same environments the agent also lives 42 days in which nothing happens, with nobody there and not a sound, and only then the 42 days of the team.

Part of the result is decided by the construction. An effect that arrives before its cause cannot be tied to it, and this is what happens to 43% of the events with a cause. In the other 57% the cause still comes first, but by a median of 60 minutes instead of 5, and with many other things in between. The teacher goes on helping the agent in the lives out of order: she says the true cause of an event when that cause has already arrived, and tells the day again from beginning to end. By construction, too, language is expected to stay in the second life, because nothing of what teaches it was touched. What the construction does not decide is how much the agent loses, what it still tells of itself, with what errors, and how much of its mind goes to what it makes up.

### 5.4 Analysis

The test set, that of Experiments 1 to 4, has 24 environments, generated by seeds that had not been used before. The conditions with shuffled services, no inward senses and no imagination were run in 12 of them, and the agent without autobiography also went through Experiments 1 and 2 in those 12. Experiment 5 used 24 other environments, Experiment 6 another 24, and the second part of Experiment 7 another 12, and then 12 more to confirm what I had seen in it only after opening the results.

Intervals are at 95%. In Experiment 7 those of the differences within each environment are from Student's t. When I compare what is told in different environments, each life enters many pairs, and the interval is a jackknife that leaves out one environment at a time. In the other experiments they are percentile intervals from a cluster bootstrap, which resamples whole lives 10,000 times. With 12 lives such an interval is a little narrow: it covers about 92%. Experiments 1 to 4 have no main count, and no correction for the number of comparisons.

The hypotheses, the measures and what would refute them were fixed before any of these lives was examined, but were not registered with a third party. Hypotheses H2 to H7 came from what I had observed in other lives of the same agent, which is why they are tested here on new lives. Appendix A sums up the protocols.

Some of the results come from an earlier set of lives of this same agent: those of Section 6.1, except for the stream of thought; the memory that it cites (Section 6.3); the twin (Section 6.4); and the lives with one order undone at a time (Section 6.8). The measures and the criteria that I quote from that set were also written before its lives were examined, except where I say otherwise. I chose to bring these results here already knowing the numbers, and the main criterion of that set, an exam of fourteen parts, was not met (Appendix B).

## 6 Results

### 6.1 What the agent learns, and how it thinks

**Language.** The agent begins without a single word, and in four weeks it speaks. In 12 lives, I asked it for 250 sentences per life about things that it could want to say. It said 46.1% of them right at 3 days, 85.1% at 14 and 95.6% at 27, and of the sentences that it put together without ever having heard them, 97.4% were right. I had set 90% and 92% as the minimum for saying that it had learned. What teaches it is the sentence together with its scene: when the teacher speaks of things that are not in sight, the agent gets 0.0% right.

**Words that nobody said to it.** When the agent needs a form that it has not heard, it derives one by analogy with those that it has: from *terminou*, *terminar* ("finished", "to finish") and *quebrou* ("broke") it makes *quebrar* ("to break"). The analogy is written in the program, and the words that come out of it are not. This is why the agent sometimes talks like a child who says *goed* for *went* [27, 28]. It says *mintei* for *menti* ("I lied"), *menteu* for *mentiu* ("lied") and *descubrou* for *descobriu* ("found out"), and it even conjugates words that are not verbs, as in *históriou*, from *história* ("story"). None of these words is in the grammar with which the teacher and the partner speak, so the agent has not heard them. They occur in all 72 lives of the complete agent that have a full record: 143 different words, 5 to 25 per life, which make up 0.24% of the words that it thinks or says. Analogy also gets things right: the agent arrives at *duvidei* ("I doubted") and *recusar* ("to refuse") before it has heard them. In the language test, 335 of the sentences that I asked for, between days 3 and 27, came out with a form that the agent had not yet heard, and 127 of them (38%) were right. This analysis is exploratory and was made after the results were known. It shows that the agent produces new forms, and not that it has learned a rule of conjugation, which calls for a test of its own.

**"I" and "you".** The agent also has to find out whom these two words refer to, since they change owner with whoever speaks, and it finds both only when it can overhear others talk. When it hears the teacher and the partner talk to each other, it finds both words in 12 of 12 lives, where I had set 10 as the minimum. To see where this comes from, I changed only to whom the sentences are said. When the two say the same sentences only to the agent, it finds "I" in 12 and "you" in none. When a single person says them all to it, it finds neither, and calls itself "you" in every sentence. This is what I had predicted, and seen, in an earlier version of the agent, and an earlier model of how the pronouns are learned already depended on hearing others talk [29]. Here, saying "I" of oneself depends on the life one has had.

**Causes.** The agent finds the causes of events better, on average, than the three methods with which I compared it. It gives the right cause for 85.8% of the events that had one, and recognises 95.7% of those that came from nothing. Always blaming the last event gets 40.2% and 0.4%. A Hawkes process fitted to the same events gets 51.0% and 97.6% and, when it is given two facts that the agent also uses, 76.1% and 94.8%. On the mean of the two measures, the agent is ahead of all three in every one of the 12 lives.

**The stream of thought.** The agent spends most of its time away from what is happening. Awake, from the third week on, it has about 79 thoughts per hour, with no pause between them. For 61% of the time the current thought is a continuation of the previous one, and 78% of the thoughts are put into words. The agent thinks about what is happening for 20% of the time, about what it has lived for 37%, about what could have happened for 5%, about what may come to happen for 23%, and about what it makes up for 15%. In one life it speaks about 223 times, almost always on its own initiative: reports (44%), fictions (26%), lies (16%) and warnings (14%).

These numbers describe the agent and do not test the thesis. They show a mind that is elsewhere more often than that of people, who think about what is not happening almost as often as about what is [1].

### 6.2 Experiment 1: the previous question changes the next answer

The partner asked for a story 72 times in 24 lives. Table 6 shows the first conversation, and Table 7 sums up all of them.

What has just happened changes what the agent says next. The question alone already does so: ten minutes later, the answer to "how are you?" is different in 21% of the cases when the story had not been asked for, against 3% when only chance changes. A reaction changes the answer more often, 69% after a laugh and 89% after a complaint, and the agent then speaks of what happened to it. After the complaint it mentions the complaint in 79% of the answers, and some positive emotion in 12%, against 51% when the partner does not react. After a laugh it mentions the laugh in 62%, against 19%.

**Table 6.** The first conversation of the test set (day 15), lived in three copies from the same minute on. The answers are the agent's, in a close translation.

| When, and what is asked | The partner laughed | The partner complained | No reaction |
|---|---|---|---|
| After 10 min: "how are you?" | "I am happy because you laughed." | "I am guilty because you complained." | "I am happy because you asked." |
| After 20 min: "what do you want?" | (no answer) | (no answer) | (no answer) |
| After 3 days: "how are you?" | "I am happy because you laughed." | "I am surprised because the database came back." | "I am happy because you liked it." |
| After 3 days: "who are you?" | "I am one to tell stories. I like it when you say thanks. I do not like it when the release asks for help. You like to hear about the mail. You do not like to hear about the code." | "I am one to tell stories. I like it when you say thanks. I do not like it when the release asks for help. You like to hear about the mail. You do not like to hear about the code." | "I am one to tell stories. I like it when you say thanks. I do not like it when the release asks for help. You like to hear about the mail. You do not like to hear about the backup." |

**Table 7.** Percentage of cases in which the answer differs from the one the agent gave when the partner did not react.

| When, and what is asked | The partner complained | The partner laughed | No story asked for | Chance only |
|---|---|---|---|---|
| After 10 min: "how are you?" | 89% | 69% | 21% | 3% |
| After 20 min: "what do you want?" | 1% | 4% | 3% | 4% |
| After 30 min: "tell me a story" | 0% | 0% | 97% | 1% |
| After 3 days: "how are you?" | 79% | 75% | 72% | 75% |
| After 3 days: "tell me a story" | 72% | 69% | 97% | 79% |
| After 3 days: "who are you?" | 61% | 60% | 53% | 50% |

After three days, the answer to "how are you?" can no longer be told from chance: it differs in 79% of the cases after a complaint and in 75% by chance alone. Even in the same conversation, a laugh or a complaint does not change what the agent wants, or the story it tells next, more than chance does. The question, however, leaves a mark of its own. The story that was not asked for is kept for the next time, which is why three days later the story told is still a different one in 97% of the cases, against 79% by chance.

The results support the first part of H1: the previous question changes the next answer. The second part, that an event of no importance leaves nothing behind, holds only approximately (Section 6.3). The immediate part of the effect is to a large extent built in, because the agent looks for the answer among the strongest emotions of the last hours.

### 6.3 Experiment 2: the effect grows with the weight

An event that carries enough weight changes the course of the agent (Figure 2). A question (weight 0) and a single complaint (weight 1) do not detectably change how many stories the agent tells (−7% [−16%, +2%] and +9% [−3%, +22%]). A whole day of complaints (mean weight 2.6) changes the use of the manner of speaking that was touched by −30% [−39%, −22%], from 741 to 515 occurrences, with a decrease in 21 of 24 lives. A day of approval (mean weight 5.6) changes it by +43% [+28%, +59%]. Among the events in Figure 2 the largest effect is that of the remembered week, which never took place (mean weight 25.7): −67% [−72%, −62%], from 874 to 289 occurrences, with a decrease in 24 of 24 lives. Chance alone changes the use of the manner touched by −4% [−10%, +2%] on average, and by 13%, up or down, in a given life.

Not detecting a change after a question or a complaint does not show that there is none. In a count added after the results had been examined, which pools the two copies in which the partner did not react, having been asked for a story makes a difference of −11% [−18%, −4%], about a third of what a day of complaints makes.

Complaints silence the agent more than they displace its speech. After the day of complaints the manner that was touched loses 226 occurrences and the other three together gain only 29, so that in all the agent speaks 13% [8%, 18%] less, and it does so in 23 of 24 lives. With the remembered week one manner loses 585 and the others gain 281, with 17% [13%, 21%] fewer utterances. After the day of approval the agent speaks 23% [14%, 31%] more.

Weight puts the effects in order when the manner touched is the one most used, and not when different manners are compared. In the direction opposite to that of the remembered week, a manner that was little used and comes to be remembered as approved goes from 207 to 558 occurrences (+170%, not in Figure 2). This good memory weighs 4.3, much less than the week of complaints, and changes more, in proportion, because it starts from a manner that was hardly used.

That a false memory weighs like a true one follows from the construction, because the agent's estimate of the partner does not keep the origin of a reaction. The same is known of learners whose stored rewards are altered [30]. What was measured is how large the effect is when everything else in the agent acts at the same time.

**The laugh.** A single laugh left more behind than I had predicted. It is also of weight 1, and I expected it to pass as a complaint does, but after it the agent tells more stories for three days than in the *chance only* copy (+26% [+14%, +43%]), which was the comparison fixed beforehand. The size depends on the reference: against the copy without a reaction the difference is +14% [+3%, +33%], and against the copy in which no story had been asked for it is +7% [−1%, +19%], which includes zero. For the complaint, the same three comparisons give +9% [−3%, +22%], −1% [−9%, +10%] and −7% [−13%, −1%]. This does not show that a good reaction counts for more than a bad one. In the agent's estimate of the partner, silence already counts as a story that did not please, and a complaint differs from silence only in how often the partner is expected to be annoyed.

![**Figure 2.** Effect of each event. Change, over the next three days, in the number of times the agent uses the manner of speaking that was touched, relative to the *chance only* copy. Filled circles: agent. Open circles: chronicler. Grey bands: variation due to chance alone. Bars: 95% intervals. The question is compared with not asking. The first three rows count stories. The good memory, of weight 4.3, falls off the scale, with +170%.](figures/weight.svg)

**The memory that it cites.** When the agent gives a memory as its reason for speaking, that memory is one of those that move it. The reason that it can give is an earlier time at which it spoke, and what came of it. To test this, in 20 lives I went back to the minute before each of 480 utterances and erased a single memory. Without the one that the agent cited, 39.0% of the utterances no longer happen; without another that it could also have cited, 10.0%; without any other, 3.8%. I had set that at least 25% of the utterances should be lost without the cited one, and at least twice as many as without the second. When the memory is erased only from where the agent tells, and not from where it decides, no utterance changes. There is a limit: the agent cites the largest part of a sum, and some of the contrast comes from that arithmetic.

**The surprise without weight.** A surprise that brings no consequence changes what the agent thinks about and, in part, what it speaks of, but not detectably how often it uses its commonest manner (+1% [−9%, +13%]; ordinary event, +6% [−1%, +14%]). For three days the service that laughed appears in a larger share of the agent's thoughts than after an ordinary event (a difference of +1.2 points [+0.7, +1.8]). On the day of the laugh it also appears in more utterances (a difference of +5.6 points [+2.4, +9.0]); over the next three days, the difference in utterances is +2.8 points [−0.9, +6.1]. My first prediction was that what surprises a great deal would also change conduct, and I gave it up after four practice lives and before the test. A surprise that also pleases or harms the agent was not tested.

**Goals and the idea of itself.** The agent also acts on what it concludes about its own life. In all the lives together it formed 54 goals about itself, each at the end of a phase. In 49 of them, the copies with the goal went further in the intended direction than the copies without it, with a mean difference of +13 points [+10, +15] of what the agent says. Part of the six days of 36 of them falls in the week in which the partner does not hear, with the same mean effect. It acts on its idea of itself as well. In an earlier set, with the language module switched off, I replaced only that idea, and kept the memories and opinions of the agent. The manner of speaking that the idea attributed to it went from 17.2% to 22.0% of what the agent says, and increased in 12 of 12 lives. The remembered week had shown that the agent acts on what it remembers. Together these results support H2, with the caveats of the laugh and of the good memory.

### 6.4 Experiment 3: the agent's story contains its acts

In the story that the agent tells itself, things happen because of the agent (Table 8). In the complete agent, 2.9 sentences per account, on average, put something down to an act of its own. In the witness there are 0.9, although it perceived the same life, minute by minute. The complete agent tells of a goal and of what came of it in 21 of 24 lives, and the witness in 7.

**Table 8.** What each condition tells itself. An account has on average 14.4 sentences in the complete agent and 11.4 in the witness. Lives in which no phase ended count as zero. In the fifth column, an episode told in more than one account counts more than once. Counting each of them only once, 72 of 78 did happen in the complete agent and 0 of 12 in the witness.

| Condition | Lives | Accounts per life | Sentences per account that put something down to its own act | Episodes put down to its own act that did happen | Lives with a goal and its outcome |
|---|---|---|---|---|---|
| **Complete agent** | 24 | 4.5 | 2.9 [2.5, 3.2] | 110 of 118 | 21 of 24 |
| Witness | 24 | 3.9 | 0.9 [0.6, 1.3] | 0 of 24 | 7 of 24 |
| Shuffled days | 24 | 0.8 | 0.9 [0.5, 1.3] | 14 of 14 | 3 of 24 |
| Late reactions | 24 | 3.9 | 1.8 [1.4, 2.2] | 47 of 54 | 14 of 24 |
| Shuffled services | 12 | 3.7 | 3.4 [2.9, 4.0] | 67 of 73 | 10 of 12 |
| No inward senses | 12 | 4.7 | 2.8 [2.5, 3.2] | 61 of 63 | 11 of 12 |
| No imagination | 12 | 4.2 | 2.6 [2.4, 2.9] | 47 of 48 | 9 of 12 |
| Complete agent, in the same 12 | 12 | 4.3 | 2.8 [2.4, 3.2] | 52 of 57 | 10 of 12 |
| Chronicler (asked) | 24 | 5.0 | 0 | – | 0 of 24 |

What the agent puts down to its own acts is almost always true, and what the witness puts down to its own never is. The fifth column of Table 8 checks these episodes against the record of the environment. In the complete agent, 110 of 118 did happen (93%). Checked against the record of the other lives, the same episodes are right 11% of the time, which is what chance would give. In the witness, none of the 24 happened, because nothing it did had any effect.

One kind of episode stands apart. When the partner finds out a lie, the partner says what was found out, and a rule that I wrote makes the agent tie the discovery to the last time it told that. To tell "you found out everything" therefore takes no order, and nobody need have answered the agent. Almost all the episodes of the witness are of this kind, and so are all those of the life with late reactions. Without them, the complete agent tells of 93 episodes that came from an act of its own, of which 87 did happen, the witness of 1, and the agent with late reactions of none.

The other sentences of the fourth column say what the agent has learned about its manners of speaking, such as "when I lie, you find out everything". Of those that the record can decide, 127 of 134 are right (95%). This is less than it seems, because in the other lives the same lessons would be right 78% of the time. All the counts of this paragraph and of the two before it were made after the results were opened.

Without days in order, the agent often has no life story in which its acts could appear. With shuffled days the reduction is large, in large part because few phases form, and the agent never gets to tell its life in 12 of the 24 lives. In the others there are 1.8 sentences per account. An agent that tells its life more often also has more chances of telling of a goal, and the last column does not correct for this.

Shuffling the services, removing the inward senses or removing the imagination did not detectably reduce the count. H3 is therefore supported for the order of days and of reactions, and not for the order of the events of the services, which, by the letter of Table 17, goes against it. What this last order teaches the agent is something else, and appears in Experiment 7. As for the closed loop, the witness tells of fewer acts of its own, and the twin shows how far this result goes.

**The twin.** The twin is a witness that begins with the same random numbers as the agent; that of Table 8 begins with others. In 12 pairs of lives of 21 days, an agent lives and is heard, and its twin perceives the same life and is heard by nobody. The two were the same in everything that I compared: the acts, the memories, the causes they had learned, the 292,190 thoughts and every sentence of the life that they tell. Each took 643 reactions of the partner as answers to itself. For the agent, 615 were; for the twin, none. The twin of the first environment says "one day I told you that the release finished and then you liked it now", and it is not true: the partner liked what the other one said.

That the two are the same is by construction, since the program and the chance are the same, but it shows how far the two counts of Table 8 reach. The first reads what each of them says. It separates the agent from a witness that has its own chance, and would not separate the agent from the twin, which tells the same life, word for word. The second, made against the record, does: of what the twin puts down to its acts, nothing happened because of it.

Nothing inside the two tells them apart. What tells them apart is a relation with the world: one of them sees what its acts caused, and the other only believes that it does. This is why the thesis puts the closed loop (C2) among its conditions, and does not derive it from what goes on inside. A functionalism that stopped at the skin of the system would say that the two are the same thing. That of this thesis is wide: the organisation that counts includes the world that answers [16, 17]. This is a choice, and others refuse it. For Yoshizawa and Kanai only the present contents count [14], and by that criterion the two would be the same self. What Experiment 3 measures, then, is what the story lacks when what comes back from the world does not match what the agent did. That the loop has to exist, and not only seem to, is not a result of the experiment: it is part of the definition.

### 6.5 Experiment 4: one life, two stories

The agent and its witness, which begins with other random numbers, perceive the same life and tell different stories, and each keeps to its own. In 24 pairs, two stories of the same agent have 34% of their scenes in common, and two of the same witness, 45%, whereas one story of the agent and one of the witness have 19%. The difference between what each repeats of its own and what it shares with the other is +21 points [+17, +25], and both stay closer to their own story in 22 of the 24 pairs. Emotion differs too. When both tell the same scene, they attribute the same emotion to it in 74% of the cases, against 89% when one of them comes back to a scene of its own. This last percentage is nearly built in, because the emotion is kept with the episode. Table 9 shows an example.

The results are compatible with H4 but do not isolate it, because what separates the two stories is chance. The witness begins with other random numbers; with the same numbers it is the twin of Section 6.4, and tells the same story. Two chroniclers in the same environment separate in the same way: 50% and 48% of scenes in common with themselves, 23% with each other. Keeping to one's own story is something expected of a narrator, and it is not enough to identify one.

**Table 9.** The latest life story in each condition, in the first environment of the test set, in a close translation. The environment has a mirror, which returns to the agent its own gestures, and some of the stories mention it.

| Condition | The life, as told the last time |
|---|---|
| **Complete agent** | "The first thing I remember is that the database started and I was surprised. Back then I was one to tell stories. One day I finished my story and I was proud. A few days later the release moved out. One day I told you that the code found out everything, but it was a lie and then you doubted it. I could have made up a story. I learned that when I lie, you doubt it. I wanted to tell the truth and then I managed to. Long after that you stopped answering me and I was sad. It lasted many days. One day I told you that the research found something, but you already knew. I could have kept silent. I learned that when I talk too much, you already know. I wanted to speak less and then I managed to. Back then I was one to tell what happened because I made up a story for you: the release asked for help, but you said nothing. A few days later you laughed because she told what happened and I was relieved. Not long ago you talked to me again and I was happy. Back then I was one to warn because I warned you that the review asked for help and then you liked it. I learned that when I make up a story, you laugh. Now I am one to tell stories. Now I am happy. Tomorrow I want to warn earlier when the mail asks for help." |
| Witness | "The first thing I remember is that the database started and I was surprised. Back then I was one to tell what happened. One day I finished my story and I was proud. A few days later the release moved out. A few days later the database moved out. A few days later you laughed because she told what happened and I was happy. A few days later the database moved in. Now I am one to tell what happened. Now I am relieved. Tomorrow I want to find out if you like to hear about the research." |
| Shuffled days | No account |
| Late reactions | "The first thing I remember is that the database started and I was surprised. Back then I was one to tell what happened. One day I found out that it was I in the mirror and I was surprised. Long after that the release moved out. One day I told you that the research started, but it was a lie and then you found out everything. I could have kept silent. I learned that when I lie, you find out everything. I wanted to tell the truth and then I managed to. Long after that the release moved in. A few days later you left, but you have not arrived and I was disappointed. A few days later the database moved in. I learned that when I repeat things, you find out everything. Now I am one to tell what happened. Now I am happy. Tomorrow I want to find out if you like to hear about the release." |
| Chronicler (asked) | "The first thing I remember is that the database started. One day the backup broke. The same day the backup asked for help. Now I am one to tell what happened. You like to hear about the release. I hope you will arrive. A few days later the database came back. A few days later the release moved out. A few days later the database moved out. The same day the mail moved out. A few days later the mail moved in. A few days later the backup came back. I like it when you laugh." |

### 6.6 Experiment 5: when nothing comes back, the agent lies on average twice as often

Over the last two weeks, 11.3% of what the complete agent says on its own initiative are lies, against 22.2% in the agent without autobiography (Table 10). The medians, in which the few lives that lie a great deal weigh less, are 10% and 17%. The difference between the means is −10.9 points [−18.3, −4.6], with fewer lies in 18 of 24 environments. This is the comparison that had been chosen beforehand to decide, and it supports H5, with the caveat of the goals, given below. In the place of the lies, the complete agent reports more of what it lived: reports are 47.6% of what it says, against 32.2%.

**Table 10.** The seven versions of the agent in Experiment 5: the share of lies in what each says on its own initiative on days 28 to 41, and the difference to the complete agent in percentage points, with uncorrected 95% intervals.

| Version | What it has | Lies, last two weeks | Complete agent less this version | Environments with fewer lies in the complete agent |
|---|---|---|---|---|
| **Complete agent** | Everything | 11.3% | – | – |
| Without autobiography | The story of the day has no effect; there are no phases, no story of the whole life and no goals | 22.2% | −10.9 [−18.3, −4.6] | 18 of 24 |
| Told in vain | It tells the day and its life as the complete agent does, and nothing of what it tells comes back | 22.2% | −10.9 [−17.6, −5.2] | 19 of 24 |
| Loose episodes | No story. The same strength, mood and goals come from the strongest episodes of each day and from the acts of each seven days | 12.8% | −1.6 [−5.6, +1.8] | 11 of 24 |
| Goals of another | It forms goals when its own life leads it to, and what it wants to change is what the agent of another environment wanted | 14.4% | −3.1 [−8.0, +1.4] | 14 of 24 |
| Until day 28 | The complete agent for 28 days, and without autobiography afterwards | 19.0% | −7.7 [−12.7, −3.4] | 18 of 24 |
| Without goals | It tells everything and forms no goals | 31.1% | −19.8 [−30.8, −9.7] | 17 of 24 |

Where no difference was detected, the result is inconclusive. I had set beforehand that I would call two versions equal only if the whole interval fitted within three points either way, and none does.

**Telling is not enough.** The agent that tells in vain tells itself the story of the day and of its whole life, and still lies, on average, as much as the one without autobiography (a difference of +0.1 points [−6.0, +6.1]). Of the ten secondary comparisons, four survive the correction: the complete agent against the one that tells in vain, the one without goals and the one that loses its autobiography on day 28, and the one with loose episodes against the one that tells in vain.

**Without goals, the reduction disappears.** What changes conduct, in this measure, is having goals. The agent without goals keeps the strength and the mood that come from its story, and lies most of all (+8.9 points [+0.7, +17.8] relative to the agent without autobiography, a difference that does not survive the correction). In the complete agent, 116 of the 213 goals formed from one day to the next are not to lie. The agent with loose episodes has no story, but draws goals from its recent acts in the same way. It cannot be told apart from the complete agent, and it lies less than the one that tells in vain, with a difference of −9.4 points [−16.2, −3.8]. Organising the past into a story made no difference that I could detect, and I had expected this, because the goals of each day are formed from the acts that hurt, and not from the story that was told.

Whether the goals have to come from the agent's own life, I cannot say. I had expected the agent with the goals of another life to lie more than the complete agent, and the data do not show it. The test is also a weak one, because 35% of the goals taken from another life were the same as those that its own would have given it.

**The effect shrinks when the autobiography stops.** When the autobiography is removed on day 28, lies go from 11.7% in the week before to 22.3% in the week after and 15.6% in the last one. In that last week the difference of this agent to the complete one is +5.4 points [+0.8, +10.0], and to the one that never had an autobiography, −6.3 points [−15.4, +2.2]. I expected it to end up lying as much as the latter, and the data do not settle it.

**Against what it expects to please.** For the sake of its goals, the agent sometimes gives up approval. In 31.3% of its utterances, the complete agent would have said something else, or nothing, if it had no goals. In 25.1% [21.4%, 29.0%] it said something that it expected to please the partner less than what it would have said without them, about 54 times in a life. It is in fact well received less often than the agent without autobiography (24.6% of the utterances, against 29.9%). That goals enter the choice was built. How often they prevail over the approval that the agent expects was not.

**The taste of the listener.** I had also expected the share of stories in what the agent says to follow the partner's taste more closely in the complete agent than in the one without autobiography. The difference has the predicted sign, and cannot be told apart from zero (+16.7 points [−16.0, +48.3] per point of taste).

**A result against the written prediction.** I expected that without autobiography the effects of Experiments 1 and 2 would have the same size, because they go through memory. For a single complaint this was so: its effect on the next answer had the same value (91.7% of the cases without autobiography and 91.7% with it, in the same 12 environments). For a whole day it was not. Without autobiography, a day of approval raises the use of the approved manner by 96%, and with it by 37%. A day of complaints lowers it by 17% and 36%, and the remembered week by 86% and 68%. The differences between the effects, computed after the results had been seen, are −59.4 points [−95.8, −20.1] for the day of approval, −18.4 points [−36.2, −2.4] for the day of complaints and +17.2 points [+10.6, +23.8] for the remembered week.

With its autobiography, then, the agent is moved less by a day of approval and by a remembered week of complaints, and more by a day of complaints that it lives through. This last difference is uncertain: with the interval of Experiment 7, which is wider, it is −18.4 points [−37.8, +1.0], and includes zero. The other two had already appeared in four practice lives noted in the protocol (+39% against +85%, and −75% against −83%), and that of the day of complaints had not (−30% against −29%). All of this has to be repeated in new lives.

### 6.7 Experiment 6: the story changes the moment at which the agent acts

In one life, the agent makes up about 189 stories, which last 93 minutes on average. In 66% of them it wants the partner to arrive, and can only wait. Of the 1,756 stories that were copied, 609 had a helper and a move, and these are the ones that enter Table 11.

**Table 11.** Arrivals, out of every hundred, at which the agent speaks in the manner that the story asks for, in that minute or in the next five. A is the helper that it chose, and B was drawn at random. The last column is the same measure far from both arrivals. In the first row there are 767 arrivals of A and 670 of B.

| The story in progress | A arrives | B arrives | Neither |
|---|---|---|---|
| **The one that the agent made up: A helps** | 21.5% | 7.6% | 4.0% |
| The same, with B in the place of A | 6.6% | 21.2% | 3.8% |
| None | 2.8% | 1.8% | 1.8% |

**With the story, it acts when the story says.** At the arrivals of A, the agent makes its move much more often in the copy with the story than in the copy without it: the difference is +18.8 points [+16.1, +21.5], in the same direction in 24 of 24 lives. Far from the arrival it acts much less. That it acts at the arrival follows from the rule of the move. What Table 11 shows is how far that rule prevails over everything else that moves the agent.

**Replace the character, and the moment changes.** With B in the place of A, the agent starts to act when B arrives, and acts much less when A arrives. The average of the two differences is +14.2 points [+12.2, +16.6], in the same direction in 24 of 24 lives (Figure 3). B was drawn at random, so that only the place that it has in the story separates 21.2% from 7.6%.

![**Figure 3.** When the agent makes the move of the story, minute by minute. Left, around the arrival of A, the helper that it chose. Right, around the arrival of B, which was drawn at random. The three lines are copies of the same 24 lives.](figures/story.svg)

**The effect of the replacement is concentrated in the move.** On the other manners of speaking, taken together and in the same minutes, its effect is −0.4 points [−1.3, +0.6]. The difference between the two effects is +14.7 points [+12.4, +17.2], in the same direction in 24 of 24 lives. This count is exploratory, made after the results were known.

**By the letter of the protocol.** The protocol said "within the next five minutes", and the program also counted the minute of the arrival, a difference that I noticed only after opening the results. Without that minute the effects are smaller, and the conclusion is the same: the agent acts at 14.3% of the arrivals of A with the story and at 2.5% without it, and the effect of the replacement is +8.3 points [+6.6, +10.1], in the same direction in 23 of 24 lives.

**When nobody hears it.** Of the stories that enter Table 11, 24% fall in the week in which the partner does not hear the agent. The effect appears in them too: when the helper arrives, the agent makes its move in 15% of the cases, against 1% without the story.

**What the agent has learned does not support the story.** I read all 1,509 stories of these lives, copied or not, in which it wants a laugh, approval, thanks or a question from the partner. In this environment a service never causes any of these reactions by itself; what happens to it can at most give the agent something to tell. In 1,077 of these stories the helper is a service, and the agent has the means to know what that help is worth. For each pair of events it keeps a running bet that one brings the other, and the evidence is against when the bet is worth less than at the start. The bet looks only at what comes after what, and would therefore also count a help that went through the agent's own speech. In 97% of the stories with a service (1,042), the bet has already fallen at the minute in which they are born, with a median of 8.7 to 1 against, and the agent believes in the link in none of them. While it lived the 1,077 stories with a service, it told itself 490 times why the reaction had come, and in one of these it gave the helper of the story as the cause.

The agent acts on the story all the same. In the stories in which the evidence is against, it acts when the service arrives in 21.9% of the cases, against 3.3% without the story, and replacing the helper also has an effect in them (+14.3 points [+11.9, +17.3]). In the 432 stories without a service the helper is the teacher, who does cause reactions. In 370 of these the agent believes in the link, and in 267 of the 269 times that it explained the reaction it gave the teacher as the cause.

The agent therefore acts on a story that gives the service a part that its own evidence does not support. It explains what has already happened by what it has learned, as in "you laughed because she told what happened". It decides what to do now also by the story, which it presents to itself as imagined: "I imagined that the code started and then I told what happened and then you liked it". I separated the two functions myself, by construction, and what was measured is how far apart they are with the agent running. Table 12 shows a case.

**Table 12.** The first story copied in the first environment of Experiment 6 in which the helper arrives, in the agent's words. It wants the partner to ask it something. The helper is the start of the tests, the one in the way is the partner leaving, and the move is a report. The rows are the arrivals of the helper, the moves, and some of the sentences about the story. A dash means that there was nothing in that column.

| Minute | What happens | What the agent says to itself | Faith | What it does |
|---|---|---|---|---|
| 0 | – | "you have not asked" | 0.50 | – |
| 10 | – | "I hope you will ask" | 0.47 | – |
| 21 | – | "I imagined that the tests started and then I told what happened and then you asked" | 0.44 | makes a report |
| 28 | – | "I imagined that the tests started and then I told what happened and then you asked" | 0.43 | – |
| 53 | the tests start | "look, the tests started", "I hope you will ask" | 0.61 | – |
| 58 | the tests start | – | 0.85 | – |
| 63 | – | "I am going to tell you that the mail arrived" | 0.84 | makes a report |
| 64 | the partner says it already knew | "look, you already knew" | 0.84 | – |
| 65 | the tests start | – | 1.00 | – |
| 76 | the tests start | – | 1.00 | – |
| 78 | – | "I hope you will ask" | 0.99 | – |
| 85 | the partner asks | "you asked" | – | the story ends |

At minute 63 it is the story that makes the agent speak. The reaction that the agent expected (−0.09, on a scale on which a laugh is worth 1 and a complaint −1) and its other reasons to speak added up to 0.17, and speaking cost 0.49. The story added 0.38. The agent had already seen the tests start 203 times, and its evidence was 6.5 to 1 against the idea that this makes the partner ask.

**The story hardly brings what the agent wants.** As in the race in the subway, the story changes which way the agent goes much more than what the world does. What the agent wants came in 27.3% of the stories, against 26.6% in the copies without them (+0.7 points [+0.1, +1.2]). In the stories with a helper and a move, it came in 16.4% and 14.4% (+2.0 points [+0.3, +3.5]). The difference is small, and I did not expect it.

**Noticing itself.** After the agent notices something in itself, its next thought is another one in 55% of the cases, against 19% when only chance changes. When it notices that its thought keeps circling around someone, it spends 28.5 of the next 60 minutes on that subject, against 39.6 in the copy in which it does not notice (−11.0 [−12.2, −9.8] minutes). This last effect comes from the rule: with the rule switched off, the agent spends 40.3 minutes on that subject. The agent perceives its own activity as it perceives any event, and what the perception changes depends on what was placed after it.

### 6.8 Experiment 7: each order teaches one thing

**One order at a time.** What the agent loses changes with the order that is undone (Table 13). Without the order of words, it knows the causes as well as in the life in order and almost never says a sentence right, although it uses exactly the right words in 60.2% of them. Without the order of events it is the other way round: it speaks as in the life in order, and gives the right cause of only 3.7% of the events. With the reactions late, it knows the causes of what happens around it, and recognises none of the reactions that were to it, except when a lie is found out (Section 6.4), which does not enter this count. Without the order of days, it speaks, knows the causes and recognises what is its own, but it finds only 0.3 real turning points in its own life, against 4.4.

Recognising what is its own is the easiest of these things. In this environment the reaction to an utterance of the agent always comes in the next minute, so that a simple rule, to take as its own every reaction that comes in that minute, would be right 98% of the time in the lives of Experiments 1 to 4, and would miss none. The agent, whom nobody tells this, is right 97% of the time.

**Table 13.** What the agent can do after 42 days, by the order that was undone. There are 12 lives per column, in the same environments. In bold, what each disorder took away. *Real turning points* are changes that the agent finds in its life and that the record of the environment confirms, such as a service leaving. With the words shuffled, the partner almost never understands the agent, and only 11 reactions were to it. A dash means that there were no cases.

| Measure | In order | Words | Events | Reactions | Days | Everything |
|---|---|---|---|---|---|---|
| Says right what it wants to say | 95.5% | **2.7%** | 96.3% | 95.0% | 97.0% | **0.0%** |
| Gives the right cause of an event | 86.7% | 87.2% | **3.7%** | 87.3% | 87.9% | **3.7%** |
| Recognises the reactions that were to it | 99.6% | **0.0%** | 97.6% | **0.0%** | 100.0% | – |
| Real turning points that it finds, per life | 4.4 | 3.8 | 3.8 | 3.9 | **0.3** | **0.0** |
| Sentences of the life that it tells when asked | 18.2 | 11.4 | 17.4 | 14.9 | 9.2 | 0.7 |
| Time spent thinking about what it makes up | 15% | 21% | 28% | 26% | 17% | 43% |

Two of these losses cross, as I had predicted. Without the order of events, the agent was to lose the causes and go on recognising the reactions that are its own; with the reactions late, the opposite. I had set that the two should appear together in at least 9 of the 12 environments, and they appeared in 11.

**The whole history out of order, with language left whole.** With its history shuffled and its sentences intact, the agent loses almost all of the causes and of the story of itself. In the other 12 environments, the three counts that decide fall in all of them (Table 14 and Figure 4). The agent gives the right cause of 3.6% of the events instead of 86.1%, a fall of 82.5 points [81.1, 84.0]. It tells itself its life 0.9 times on average instead of 4.3, a fall of 3.3 [2.6, 4.1]. And the sentences per account that put something down to an act of its own are 0.4 instead of 3.5, a fall of 3.1 [2.6, 3.6]. This last count gives zero to the lives in which the agent never tells itself its life; among the five in which it does, the sentences are 0.9. The last two counts are almost the same fact, because both depend on the agent noticing that a phase of its life is over, and the threshold for this was written by me.

**Table 14.** The same agent, in the same 12 environments, in three lives. The first three rows were chosen beforehand to decide. The others describe.

| Measure | In order | History shuffled | History and words shuffled |
|---|---|---|---|
| **Gives the right cause of an event** | 86.1% | 3.6% | 3.7% |
| **Tells itself its life, times per life** | 4.3 | 0.9 | 0.8 |
| **Sentences per account that put something down to its own act** | 3.5 | 0.4 | 0.0 |
| Lives in which it never tells itself its life | 0 | 7 | 8 |
| The partner understands what it says | 93.8% | 90.2% | 2.8% |
| Says right the sentences that I ask it for at the end | 93.5% | 94.1% | 3.2% |
| Calls itself "I" | 98.4% | 99.3% | 94.7% |
| Recognises the reactions that were to it | 99.2% | 0.0% | 0.0% |
| Real turning points that it finds, per life | 4.3 | 0.5 | 0.6 |
| Sentences of the life that it tells when asked | 20.3 | 8.4 | 7.3 |
| Of those, the ones that put something down to its own act | 5.1 | 1.0 | 0.0 |
| Links between events, per life told when asked | 3.6 | 0.5 | 0.2 |
| Utterances per day | 5.5 | 1.8 | 2.0 |
| Time spent thinking about what it makes up | 15.4% | 39.3% | 39.8% |

![**Figure 4.** What the same agent keeps and what it loses when its life comes out of order. Each mark is the mean of 12 lives, in the same environments. Language stays, as long as the sentences come whole. What goes is what it knows of what happened to it.](figures/order.svg)

Language hardly changes. The partner understands 90.2% of what the agent says, against 93.8%, a difference of 3.5 points [−1.8, 8.9], where I had set 10 points as the limit for saying that language falls. In the environments of the confirmation, described below, the difference was 6.6 points [2.0, 11.2]: small, but different from zero, and the end of its interval goes a little beyond the 10 points. The sentences that I asked the agent for at the end come out as right as in the life in order. It speaks, however, a third as often: 1.8 times a day, against 5.5.

The agent goes on calling itself "I", and in every life it still says what it is like: "I am one to tell stories", "I like it when you thank me". What it says of the partner, however, is no longer true. The partner reacts to the same share of the agent's utterances in the two lives (36.3% and 36.3%), but since those reactions arrive hours later, the agent recognises none of them as an answer to itself, except when a lie is found out. Asked who it is, on the last day, it also answers "you do not like stories" in 24 of 24 lives, counting those of the environments of the confirmation, and in 11 of them the partner is among those who like stories most. In the life in order it says so in 9 of 24, and in none of these 11.

What the agent lacks is what happened to it. In 7 of the 12 lives, it never tells itself its life. Not telling it is not the same as not being able to, and so I also asked the agent for its life, on the last day (Table 15). It tells that life in correct sentences and has less to say: 8.4 sentences, against 20.3, of which 1.0 about an act of its own, against 5.1.

**Table 15.** The life that the agent tells when asked, on the last day, in the first of the 12 environments, in a close translation. "You" is the partner, and "she" the teacher. The last row is left in Portuguese, since words out of order cannot be translated.

| The life | What it tells |
|---|---|
| In order | The first thing I remember is that you arrived and I was surprised. At first the research lived here. Back then I was one to make up lies. One day I found out that it was I in the mirror and I was surprised. A few days later the database moved in. One day I told you that you arrived, but it was a lie and then you already knew. I learned that when I lie, you already know. I wanted to tell the truth and then I managed to. Back then I was one to tell stories because I told you that you complained, but it was a lie and then you said nothing. Long after that you stopped answering me and I was sad. It lasted eight days. Since that day I have been one to tell what happened because I warned you that she told what happened, but you said nothing. A few days later you talked to me again and I was happy. The same day you said thanks because she told what happened and I was relieved. I learned that when I make up a story, you go silent. Now the review lives here. Now I am full of longing. Tomorrow I want to tell the truth. |
| History shuffled | The first thing I remember is that you arrived and I was surprised. One day the review moved in. Long after that the review moved out. One day I told you that the review laughed, but it was a lie and then you found out everything. I could have kept silent. I learned that when I lie, you find out everything. I wanted to tell the truth. Since that day I have been one to tell stories because I told you that the release broke, but you said nothing. Long after that the review moved in again. I learned that when I talk too much, you go silent. A few days later I finished my story and I was proud. Long after that you left, but you have not arrived and I was disappointed. Now the research lives here. Now I am disappointed. |
| History and words shuffled | Que é chegou primeira que coisa lembro você a eu. Um morar revisão. Orgulhoso eu fiquei aí e eu a minha terminei história. Embora dias foi uns de publicação a depois. Ajuda, mas contei eu a embora foi publicação te que disse você não nada. Sou eu contar de história. Morar veio e publicação a espantado eu fiquei depois. Aí e você mas saiu não chegou você fiquei eu decepcionado. Agora aqui mora pesquisa. Agora eu estou decepcionado. Torcendo perguntar para você estou eu. |

**A prediction that was not borne out.** Without order the agent shows no sign of confusing its story; it almost stops having one. I had expected confusion, with events joined that did not come from one another, and that is not what I saw. Of the links that the agent makes, when it tells its life and what it knows of the others, 100 of 105 were really so, and 107 of 112 in the environments of the confirmation, described next. In the life in order they were 537 of 582 and 515 of 532. What changes is how many links it makes, 0.5 per life told, against 3.6, and of what kind. With the history shuffled, almost all of them (99 of 105 and 99 of 112) are the discovery of a lie, which the partner announces, and which for that reason does not depend on order.

**What takes its place.** I saw three things only after opening these results. I then wrote down what I expected, and ran the two lives again in 12 more environments. All three were confirmed.

The first is that **the story becomes like anybody else's**. To measure this, I take the scenes that the agent tells and those of the life told in another environment, and divide those that are in both by those that are in either. This likeness is 40% with the history shuffled and 14% in order, 25.4 points [9.1, 41.7] more (in the first environments, 44% and 14%). After the results were opened, I saw where it comes from. The accounts shrink, from 5.4 scenes to 2.1, and two scenes fill them: "I finished my story", in 37 of the 48 accounts, and "you left, but you have not arrived", in 34. The two make up 94% of the scenes in common. The first comes from what the agent makes up, and the second is an effect of the disorder itself, and is in no account of the life in order. Without them, 0.6 scenes are left per account, against 5.1 in order, and the accounts are less alike than in the life in order (4%, against 14%). **The agent's story becomes the same as the others' because almost nothing of what it lived enters it.**

The second is that **the mind goes to what it makes up**. The agent spends 38% of its waking time on this, against 15%, 22.5 points [20.1, 24.9] more (39% and 15% in the first ones). Table 13 shows the same in other lives: in order, 15%; with one order less, between 17% and 28%; with none, 43%. The direction of this comes from a rule that I wrote: when nothing holds its attention, the agent bets on how a wait will end, or makes something up. Without causes there is hardly any wait to bet on (11 bets per life, from the third week on, against 74), and making things up takes part of the place. What the rule did not say is how much: more than twice the time.

The third is that **the causes that it gives are wrong more often**. When something happens, the agent gives a cause for only 4% of the events, against 76% in order. Of those that it gives, 64% are right, against 90%, 26.0 points [17.1, 34.9] fewer (68% and 90% in the first ones). In number, however, the mistakes also fall, from 316 to 72 per life, from the third week on. The agent does not fill up with false causes: it is left with almost none.

**With the words shuffled as well**, the agent does not learn to speak. The partner understands 2.8% of what it says. In 56.3% of the sentences that I asked it for at the end it uses exactly the right words, out of order, as in "am I of story to tell", because one order was left: the one that joins each sentence to the scene that it describes. When this one is missing too (the column *Everything* of Table 13), not even the words are right.

**From the void to the team.** The same architecture has nothing to tell when nothing happens to it, and comes to have a story of its own when it is given a life. The agent that spent 42 days in which nothing happened told itself no life in that time, in any of the 12 environments. When the team appears, it starts telling it in all of them, 5.1 times in 42 days, against 4.3 for the one that lived there from the start. The first time comes already in the first days, as if the arrival of the world closed a phase.

There is less of the agent in this story, however, than in the story of the one that had that life from the beginning. Each account has 2.2 sentences that put something down to an act of its own, against 3.5, or 1.3 [0.7, 1.8] fewer. Without the accounts of the first four days, when there is hardly anything to tell, they are 2.7, or 0.7 [0.1, 1.3] fewer. I had set beforehand that I would call the recovery complete only if the interval of this difference fitted within one sentence to either side, and it does not.

The results support H7. The direction of the losses follows, in large part, from what shuffling means, and language was spared on purpose. What the experiment measures is the size of what is lost, and what is left: an agent that speaks, says "I", says what it is like, and has almost no life to tell.

### 6.9 Control program

The appearance of a narrator can be produced by parts that have no effect on one another. The chronicler went through the first four experiments. After a day of complaints it uses the same manner of speaking as much as in the *chance only* copy (0% [−2%, +2%]). With the remembered week the number of occurrences is 2,992, exactly that of the copy in which nothing changed. Its answer to "how are you?" changes in 67% of the cases after a complaint and in 83% by chance alone, because its emotions are drawn at random. In the life it tells there is no sentence about anything that came from an act of its own, and there are no goals. It behaves like the agent in Experiment 4 and, in part, after the surprise, because it speaks of the rarest events of the day.

That the chronicler does not change follows from how it was written. What it shows is that thinking without a pause, attributing emotions, making things up, lying and telling a life can all be displayed by a program in which none of them has an effect on the others. The difference appears only when one intervenes.

### 6.10 Accuracy

For the events of the environment that had a cause, the agent names the true cause in 87% of the cases: 90% for those of the services and 58% for those of the partner, such as arriving or accepting a request. For the reactions of the partner to what is said, it does so in 91%.

Of what the agent says, 16% are lies. I call a *lie* an utterance that presents as lived a scene that the agent itself judges to have imagined. The word refers to what the agent believes about the origin of the scene, and I do not claim that it intends to mislead. Checked against the record of the environment, at the minute in which the agent places the scene, 99.6% of the lies and 1.0% of the reports tell something that did not happen. But the words do not say the minute. By what the partner can understand from them, 76% of the lies and 8% of the reports are false, because at times the scene that the agent imagined also happened, at another hour of the last day.

The confusion between the lived and the imagined grows with time, as it does in people [31]. In an earlier set I asked it whether each memory was of something it had lived. Of the scenes imagined in the last week it took 0.3% as lived; of those imagined more than three weeks before, 37.9%. These scenes weigh in what the agent says, but do not enter the life that it tells, which takes in only what was stored as lived (Section 4.2).

## 7 Discussion

**What was built and what was found.** Part of the results follows from the construction. The agent does not stop thinking because it was made that way, and a copy without imagination does not imagine. That remembered reactions, goals and the idea of itself influence the choice was also built, since all three enter the calculation of $U$. That a false memory weighs like a true one was built as well. What was not settled is how much each thing weighs when everything acts at once: whether one complaint is enough, whether one day is enough, and how much of its story an agent loses when the world stops answering it. The existence of the parts is the hypothesis. The experiments ask whether, with the agent running, one part moves another, and by how much. Table 16 sets the two apart in each of them.

**Table 16.** What I wrote into the agent, and what I measured with it running.

| Experiment | What is written in the agent | What this already decides | What it does not decide, and was measured |
|---|---|---|---|
| 1. Questions | It looks for how it is among the strongest emotions of the last hours | That a reaction changes the next answer | That the question alone already changes it, and that after three days the difference cannot be told from chance |
| 2. Weight | Remembered reactions, lived or not, enter the choice of what to say | That many complaints reduce the manner that was touched, and that a false memory weighs like a true one | That one complaint has no detectable effect and one day has, and that complaints silence its speech more than they displace it |
| 3. Authorship | A reaction is its own when, among the causes that it has learned, the one that weighs most is an act of its own. A lie that is found out is tied to the last time it told that | That the witness, whom nobody answers, has no true acts to tell | How much of the life story goes when the loop is opened, when the reactions come late and when the days are shuffled |
| 4. Point of view | The emotion is kept with the episode | That it returns to a scene with the same emotion | That two agents with the same life tell different stories, which the chronicler does too |
| 5. Effect of the story | It can decide to stop lying, and cannot decide to lie | The direction of the effect on lying | Its size, and that telling its life in vain is not enough. Between a story and loose episodes I detected no difference |
| 6. Story in progress | The move of the story weighs in the choice, and more after the helper arrives | That it acts more at that moment, and that the moment follows the helper | How far the story prevails over the rest, including against the evidence that it has gathered |
| 7. Order of the life | Causes are learned from the succession of events, and phases from comparing days. When nothing holds it, the agent bets or makes things up | That each is lost with its own order, that language and "I" stay if the sentences come whole, and that more time is left for making things up | The size of each loss, that almost nothing of what it lived stays in the account, and that from the void to the team it recovers only in part |

**What order teaches.** The same agent, with the same material out of order, learns to speak and does not learn what happened to it. Language comes from whole sentences, said in front of what they describe, and for that it does not matter in what order events arrive. The story of oneself does depend on that order: without it there are no causes to remember, no before and after, and no act of one's own that led to anything. There is a parallel with language models, which are usually trained on texts in shuffled order and learn to speak well [32], but it is only a parallel, and Experiment 7 says nothing about those models. What it shows, in a small agent, is that speaking of oneself in correct sentences and having a story of oneself are two things, and that the second can be almost entirely missing with the first almost intact, even if the agent speaks less. Somebody who only heard this agent say "I am one to tell stories" would not notice what is missing.

**A learner of preferences is not a narrator.** Any system that learns from reactions would make less use of a manner of speaking that was punished for a whole day, so that this result, on its own, does not single out a narrator. The chronicler tells a life, and what it tells does not change what it does. A learner of preferences changes what it does, and has nothing to tell. The agent without autobiography is close to such a learner: it keeps its memory, its learning, its imagination, its language and its idea of itself, and loses only its autobiography. It lies, on average, twice as often and, in a count made after the results had been seen, which has to be repeated, a day of approval moves it more than twice as much. In the complete agent, the same episodes guide behaviour, make up the story that it tells itself and give rise to its goals.

**Make-believe that does not know it is make-believe.** The person who runs the imaginary race in the subway knows that there is no race. While it lives its story, the agent keeps it apart from what it has learned, and does not know that it does. In theories of pretence, the pretend representation is kept apart from what the person believes, so that one does not spoil the other [33, 34], and computational models of pretend play also keep both [35, 36]. The agent has this separation by construction: the story does not alter what it has learned, and it presents the story as imagined. It lacks what Leslie puts at the centre, which is to represent that this is a pretence. The distinction exists in the architecture, and the agent has no access to it: it hears itself say "I imagined that", but no inward sense tells it that this story is guiding it, how much faith it has in the story, how much the story weighed in a choice, or how far the story disagrees with what the agent has learned.

What the agent does has two simpler relatives. In a plan of the kind "if X happens, I do Y", a person acts when the cue appears [37]. The story also ties a move to a cue, but the cue is chosen by the story, and not for being a good occasion. Experiment 6 does not show that it takes a story: a bare rule, "when X arrives, do Y", might give the same Table 11. What comes from the agent is the choice of X and of Y, and what I measured is how far that choice prevails over the rest. And a pigeon fed at fixed intervals repeats what it happened to be doing when the food came [38]. In the agent, the helper also comes from what was around at the time, but the agent has not learned the wrong link: what it has learned says the opposite.

**The conjunction is not demonstrated.** The test that came closest to it was an exam, in the earlier set of lives (Appendix B), and its criterion was not met. A list of fourteen parts, such as giving the right cause, recognising what is its own and telling its life, was to appear whole in the same life in at least 9 of the 12 lives of the complete agent, and in at most one of each copy without something that the thesis names. The fourteen parts never appeared together in the 132 lives of those copies, nor in the 12 in which I later put the chronicler, which always had ten. In the complete agent they appeared in 8 of 12, one fewer than I had asked for. In 24 more of its lives, lived later and without a criterion, they appeared in 17, or in 19 once an error in one of the checks was corrected (Appendix B). I had expected the chronicler to pass, and was wrong.

I had written that the thesis would stand or fall with the exam, and that, if the criterion was not met, the earlier version of the agent would come out instead. I did not go back to that version, because in it the partner received from the agent more than its words. I already knew of this fault when I wrote the rule: departing from the rule was a decision of mine, and not something that the result required. I also exchanged the exam for another way of testing. Six of the fourteen parts ask whether the agent is right, and the thesis says that a narrator is not a recorder (Section 2.3). A list made again without that demand was, in turn, met whole by the chronicler, in the 8 practice lives in which I tried it, which I did not keep in the repository. The comparisons of this paper ask something else, namely what changes in a life when one thing in it is changed, and none of them tests the conjunction.

The exam also leaves a clue. Two copies lost something that the thesis does not name. Without routines, the fourteen parts appeared together in 12 of 12 lives, and without emotions, in only 2. It may be that the thesis lacks a condition.

**Other limits of the thesis, and what went against my predictions.** I found no sign that the form of the story changes conduct. The story is where the acts of the agent appear as its own, but organising the past into a story made no detectable difference to the share of lies, the only conduct tested: an agent that draws its goals from loose episodes could not be told apart from the complete one. Nor could the goals of another life be told apart from its own. A single laugh left more over three days than I had predicted, though not against every reference, and a surprise without consequences, contrary to my first prediction, changes what the agent thinks and speaks about, but not how often it uses each manner.

The order of the events of the services, on which the agent depends to learn causes, was not needed for its story to contain its own acts, as I had already observed in earlier lives; it is needed for something else, which is to know the causes (Experiment 7). With no order at all in the events I expected a confused account, and found a short one, with no sign of more errors. And from the void to the team the agent recovers a story, with fewer acts of its own in it than that of the one that lived there from the start. Finally, the effect of a day of complaints is almost all in the manner of speaking that it touches. When the changes of the four manners are added up, those that rise and those that fall, the difference that it makes can hardly be told from the one that chance produces (Appendix A).

**Limitations.** The environment is small and was written by me, there are few kinds of event, and the life stories resemble one another in form. The agent speaks in short sentences, with the mistakes of somebody who learned a language in six weeks. Speaking is almost all that it can do, and I did not test a story that guides a body through a space, as in the race in the subway.

Much of what was measured rests on rules and constants that I wrote. Experiment 5 measures one behaviour, lying, and its direction follows from a rule of mine; environments in which lying is rewarded, or in which its consequences change, are the test that is most missing. Experiment 6 measures a story that guides when the agent speaks, over three hours, and I wrote its form. The size of the effects also depends on constants set by hand, such as the weight of the move of the story in the choice (0.45) and the strength of the goal of not lying (0.3), and I did not measure what happens with other values. The partner's taste in the simulator is written with some of the same features by which the agent learns it, so that the agent looks where there is something to find. I did not test goals without the strength and the mood that come with them, nor a surprise that brings strong consequences.

Above all, the thesis claims that the four conditions are necessary together, and these data do not demonstrate the conjunction. They support the order of the life (C1). Of the closed loop (C2), they show what the story loses without it, and not that it is necessary, which enters by the definition (Section 6.4). They do not show that the inward senses (C3) and imagination (C4) are necessary: without them the story still contains acts of the agent, and what is lost is what these parts do, that is, noticing its own state and imagining. By the definition of Section 2.1, an agent without inward senses has no narrator, and the count of Experiment 3 does not see this difference, because it measures authorship and not the inner observer. Experiment 6 brings a first measure of that observer, in the next thought, and shows that the agent drops a subject because of a rule that I wrote, and not because it noticed. Finally, nothing here indicates that the agent has subjective experience.

**Next steps.** The first question of the next version comes from the definition of Section 2.1: what happens when the agent comes to perceive that it is telling itself the story that guides what it does? For this it will have senses turned on that story, as it has for tiredness and for its own thought, and the agent of this paper will serve as the control. Then will come a body in a three-dimensional space, a mirror in which the agent can see that body, and more to do than speak. The protocol of parallel lives can also be applied to agents based on language models, in which the appearance of a narrator is easy to obtain and the question of its effect has only begun to be asked [7, 9].

## 8 Related work

**Philosophy and psychology of the narrative self.** The criterion used here, that a story must have an effect on what its teller does, is not new; the new part is the test. Dennett imagines a robot whose novel follows its own adventures although there is no self inside it, and holds that the same is true of our brains [39]. Velleman answers that, in such a robot, "an autobiography and the behavior that it narrates are mutually determining" [19], and that this makes it a narrator. Bruner had already described life and narrative as imitating each other in both directions [18]. Ismael contrasts a system steered by its own self-description with one in which the same description drives nothing [40], and the chronicler is a running example of the second. Gallagher lists four capacities that a narrator needs: temporal integration, minimal self-reference, autobiographical memory and reflective metacognition [41]. The conditions of Section 2 add to these a closed loop with the world and imagination. For Schechtman, we constitute ourselves less by having a narrative than by becoming self-narrators [42], whereas Strawson denies that everybody lives in this way, or should [43].

In psychology, life stories are held together by temporal, biographical, causal and thematic coherence [4], have turning points among their key scenes [3], and take in an event when it is tied to who the person is or has become [44]. In narratology, the agent and the witness correspond to the narrator who is the hero of the story and to the one who only looks on [45]. Genette counts both as narrators, and I reserve the word for the first.

**Tests of a self in artificial systems.** The closest proposals are recent, and most report no experiments. Yoshizawa and Kanai define a functional self by four components and propose a causal test for each [14]. Experiment 2 corresponds in part to three of these tests: altering a memory (the remembered week), altering the model of itself (the replaced idea of itself), and removing a commitment (the lives with and without the goal). Their test of commitments asks that keeping one should cost something, and here the cost is the approval that the agent expects and gives up (Section 6.6). The test of attribution, in which the same event is attributed to the agent or to another, was not carried out. For these authors only present contents count, so that an implanted history is worth as much as a lived one. The remembered week agrees with them as to what guides behaviour, and the witness adds that which contents there are depends on the life that was lived. Di Bello and colleagues propose joint conditions for selfhood, to be tested with copies, permuted memories and yoked controls [15]. Natangelo proposes five axes, each necessary and none sufficient, for an AI system to remain the same interlocutor over time [46]. None of these three reports experiments.

Two other works, on minimal systems without a language model, do report experiments. Ye proposes four conditions for a system to tell the effect of its acts from the rest of the world: a state that persists, the causal loop between act and consequence, a signal of its own act, and learning to perceive before learning to act [47]. They are neighbours of C1, C2 and C3. That work adds them one after another, compares them with a matched noise without the loop, and measures what the system predicts and retains. Han shows that, in an agent that consolidates only what it attributes to itself, learned behaviour no longer lasts when this attribution is taken away, and says expressly that the work makes no claim about autobiographical narrative [48]. Neither measures what the system tells of itself.

**Altering an agent and measuring what it does.** With language models this has been done several times. When the personas or the self-written memories of agents are exchanged in a running world, what they do changes [7]. When most of the history that an agent reads is replaced by cooperative rounds that never took place, much of its cooperation returns [8]. Erasing all the memory of colluding agents ends the collusion, and erasing part of it often does not [49]. When the self-description of an agent is changed and later restored, the old behaviour does not come back if memories have accumulated in between [9]. Changing what a model takes itself to be can change its choices as much as changing its goal [50]. In tasks with the same structure, the plot in which the task is told explains far more of the actions of a model than the persona that it is given [51]. There the plot is given by the experimenter, whereas here it is the agent that makes it up.

Without a language model, altering the rewards that a contextual bandit has stored makes it choose something else [30]. Chen and Chen branch the life of a simulated mortal agent, change its recorded history or its body, and measure its choices and its survival [52]; that agent uses fixed phrases and tells no story of its life. Liu reverses the consequences of the dominant disposition of each agent, and the agent abandons it [53]; those agents describe themselves in the first person, but only after the simulation. Meta-AQUA examines its own failures in understanding stories, and performs better with the learning goals it sets itself than without them [54]. Kronsted and colleagues describe how self-narratives could give rise to long-term intentions in the LIDA architecture [55]. The present work differs in bringing these elements together. The agent learns its words from what it lives, tells itself its life and draws goals from it, and it is altered one thing at a time, against a copy in which only chance changes.

**Agents that tell their own story.** Dautenhahn and Coles compared a simulated robot with and without a mechanism that replays stretches of its own past, which they treat as telling a story to itself; with it, the robot survived longer in one of two environments [12]. Their definition of an autobiographic agent already includes its interaction with the world. Ho, Dautenhahn and Nehaniv gave simulated agents an autobiographical memory, let them pass their experiences to one another as stories, and measured how long they lived with and without each [13]. DAC-h3, an architecture for a humanoid robot, learns words with a person and reports its history in the first person [10], and Pointeau and colleagues had a robot learn words such as "because" and "after" to organise the account of what it had lived [56]. A recent review sees progress towards a narrative self in such robots, in systems that remain partial [11].

Other systems have some of the parts used here. IMAGINE learns language from a partner, with no pretrained model, and uses it to imagine goals [57]. Generative agents store observations and reflect on them with a language model, and removing one of these steps makes their answers in interviews less believable [6]. Xapagy, an architecture by Bölöni, uses nothing but an autobiographical memory to follow a story as it unfolds and to make up others [58]. Swartjes, Kruizinga and Theune let the characters of a narrative make up, in the middle of it, facts that justify what they are going to do; what they can make up is written by the authors [59]. DAYDREAMER, in 1985, already daydreamed, kept the lived and the imagined in a single memory, and used in a later episode what it had learned in a daydream [60]. Ryan and colleagues proposed characters who observe, tell, misremember and lie [61].

**Method.** Parallel lives are a forked simulation, and the *chance only* copy is a control fork, which measures how far two runs drift apart when nothing is changed [62]. The witness is a yoked control. In the classic experiment, two kittens of a pair had the same visual experience, and only the one that moved by itself learned to guide its movements by sight [63]. Babies develop their babbling when the mother responds to them, and not when she responds on the schedule of another baby [64]. The same design has been used with robots that move or are moved [65] and with pairs of artificial learners [66, 67], and in all of them acting changes what is learned. Church showed that such pairs favour the one who acts when the two differ as individuals [68]; here both run the same program and differ only in their random numbers.

The chronicler is a negative control. Its precedents are the subjects whom Orne instructed to simulate hypnosis [69], and a version of the program PARRY that uttered its sentences at random, which psychiatrists could not tell from a patient by a yes or no judgement [70]. Roy and colleagues call a self-report causally faithful when changing it changes behaviour accordingly, and use as a control a read-out with no path back to behaviour [71]. The chronicler plays that part for a whole life story.

**Memory and behaviour in people.** What people remember can change what they do. Those led to believe that a food had made them ill in childhood ate less of it one week and one month later [72], and a similar study found the effect four months later [73]. Only some people accept the suggestion, and the agent always does, by construction. Asking people about a behaviour, in contrast, barely changes it [74, 75]. Both results point in the same direction as H1 and H2. People who control the course of an interactive story later remember more idiosyncratic combinations of events than people who read the same story without controlling it [76]. In Experiment 3, too, it is having acted that changes what enters the story.

**The order of experience.** Order has been undone before, for those who already know how to hear a story and for those who are just beginning. When the words, sentences or paragraphs of a story are scrambled, different regions of the brain stop responding in the same way, and those that gather more time need the larger orders [77]. An adult summarises a story of scrambled paragraphs well [78], because adults already know what a story is like. As for those who are just beginning, rats raised on films of shuffled frames formed about half as many complex cells in visual cortex, and kept the simple ones [79]. In language models, shuffling the words during pre-training does little harm in many tasks [80], although others depend on that order [81]. With speech directed at children, the order within conversations affects what a model learns, and the order of ages does not [82]. A model trained in the order of the calendar understands language as well as one trained on shuffled text, and dates facts better [32]. An agent with no previous knowledge of language learned words from the daily audio of children, and rehearsing the day at its end helped [83].

In people, the order in which things appear can win over the statistics and lead to false causes [84], and the coherence of a life story comes apart by pieces: in the accounts of people with schizophrenia, knowledge of what a biography is like is preserved, coherence in time is partly impaired, and coherence of causes and themes is more so [85]. Experiment 7 brings these questions together in one agent, from its first day.

**What is new.** Each piece of this work has a precedent, and so does comparing copies of the same life [52, 62]. As far as I could verify, four things had not been done.

The first is that of Experiment 6. It had already been shown that replacing the internal plan of an agent, or the message that it sends to itself, changes what it does [71, 86], and that an instruction or a guess can win over the evidence, in people and in models of them [87, 88]. I did not find this shown, in an agent without a language model, for a story that the agent itself makes up for what it is living and marks as imagined. When the event that helps in the story is replaced, the action that the story asks for moves close to the new event, and it is there that the effect is concentrated. The effect persists in the stories in which the causal evidence of the agent is against that part.

The second is that of Experiments 3 and 5. In agents with a language model, what they write about themselves already serves as a measure [89], and already returns to the memory that guides their actions [90]. I did not find, in an agent without a language model, the life story that it tells itself, in words that it learned, used to measure what is lost when the link between its acts and what comes back from them is broken, or the order of its days.

The third is that of Experiment 7. I found the order of a story undone at several sizes for those who already knew how to hear one, that of one sense undone from birth at a single size, and that of utterances and that of ages undone, one at a time, in language models trained from scratch, to see what they learn of language [82]. I did not find the order of what an agent lives undone at several sizes, one at a time and from the first day, and measured in what the agent knows of what happened to it and in what it tells of itself.

The fourth is the gathering of the pieces. I did not find an agent without a language model that joins a language learned from what it lives, episodic memory, learned causes, imagination, inward senses, an autobiography and a story in progress. In this one the memory, the imagination, the inward senses, the autobiography and the story in progress were altered one at a time. The language and the net of causes were not removed, but Experiment 7 undoes the order of what teaches them.

The search was directed at the closest works, almost all of it in English, and was not exhaustive.

## 9 Conclusion

I asked what a system needs in order to be the narrator of its own life, and proposed four conditions: a history in order, a closed loop with the world, self-observation and imagination. I built an agent that brings them together, without a language model, and changed one thing at a time in its life.

In the present, the story that the agent makes up moves it: the agent acts more often at the moment that the story points to, even when what it has learned about the world does not support the story, and replacing one character of the story changes that moment.

What happens to the agent changes what it does later, and so does what it makes of its own life. A surprise without weight and a single complaint do not detectably change how much it uses the manner of speaking that was touched. A whole day of complaints or of approval does, and a week of complaints that exists only in memory does so even more. The goals that the agent draws from its own life guide what it does next. When nothing of what it makes of its life comes back to it, it goes on telling and lies, on average, twice as often.

The story of its life, in turn, depends on the life that it had. It puts things down to the agent's own acts three times as often as that of a witness, and almost always rightly; in the witness, which perceives the same life without being heard, none of those episodes happened. With its whole history out of order and its language whole, the same agent speaks, says "I", and has almost no life to tell: almost nothing of what it lived enters its story, and its mind goes to what it makes up. With the words out of order as well, it does not even learn to speak. A program with the appearance of a narrator, in the first four experiments, does not change with the complaints and tells of no acts of its own.

The four conditions together remain undemonstrated. What these experiments show is that, in this agent, the story of itself is not an ornament: it depends on the life that the agent had, and the goals that the agent draws from that life, together with the story that it makes up about its present, change what it does.

## Reproducibility

The code, the results and the records of the lives are at https://doi.org/10.5281/zenodo.25629926, and the code also at https://github.com/LimiarResearch/what-makes-a-narrator. The system runs on an ordinary computer, with Python 3.12 or later, NumPy and SciPy. In the folder `experiments`, the lives are run by `exp_four.py` (Experiments 1 to 4), `exp_autobiography.py` (5), `exp_present.py`, `exp_noticing.py` and `exp_what_it_knows.py` (6), and `exp_order.py` and `exp_out_of_the_void.py` (7); `chronicler.py` is the control program. The numbers of Section 6 are computed by `four_report.py`, `autobiography_report.py`, `present_report.py` and `order_report.py`, except those of the earlier sets, which come from `results/held-out`. The counts made after the results were opened come from `audit_lies.py`, `counts_after_opening.py`, `counts_for_referees.py` and `word_forms.py`.

The lives were run by the original program, written in Portuguese, and the published code is its English version. The same program, on the same computer and with the same seed, reproduces the same life, word for word. Run again by the English version, almost all lives come out identical to the recorded ones. Of the 24 lives of Experiment 6, 22 did; one differs in a single sentence, and one goes another way from day 12. A language model that I asked to review the deposit, in the role of data curator, ran 25 lives again, from the seven experiments: 21 came out identical, in two a single sentence differs, and two go another way, the one of Experiment 6 and a witness of Experiment 3. Between two computers, rounding differences may also change a choice. The conclusions rest on many lives, and not on one. Code and records are under the MIT licence, and the text under CC BY 4.0.

**Use of AI tools.** Language models were used as tools in writing the code, the protocols, the analyses and the text, and in reviewing them critically. This version of the agent and this paper were written with Claude Opus 5.6 (Anthropic); earlier stages of the project also used Claude Opus 5.5 and Claude Fable 5.2, and Claude Haiku 5.5 helped to check references. The chronicler, the list in Appendix C, the recounts and most of the reviews came from separate sessions of Claude Opus 5.6, without access to the development. They are independent of the context in which the agent was built, but not of the model that built it, and no human reviewer has examined the work yet. Gemini (Google) and another external model read versions of the paper and of the protocols, and part of their criticism was incorporated. It was with the help of these models that I chose the results that the paper brings. No language model is part of the agent. The thesis, the decisions and the responsibility are the author's.

## References

1. M. A. Killingsworth and D. T. Gilbert. A wandering mind is an unhappy mind. *Science* 330(6006):932, 2010. doi:10.1126/science.1192439
2. C. L. Heavey and R. T. Hurlburt. The phenomena of inner experience. *Consciousness and Cognition* 17(3):798–810, 2008. doi:10.1016/j.concog.2007.12.006
3. D. P. McAdams. The psychology of life stories. *Review of General Psychology* 5(2):100–122, 2001. doi:10.1037/1089-2680.5.2.100
4. T. Habermas and S. Bluck. Getting a life: The emergence of the life story in adolescence. *Psychological Bulletin* 126(5):748–769, 2000. doi:10.1037/0033-2909.126.5.748
5. D. P. McAdams and K. C. McLean. Narrative identity. *Current Directions in Psychological Science* 22(3):233–238, 2013. doi:10.1177/0963721413475622
6. J. S. Park, J. C. O'Brien, C. J. Cai, M. R. Morris, P. Liang, M. S. Bernstein. Generative agents: Interactive simulacra of human behavior. arXiv:2304.03442, 2023.
7. T. Alisch, S. Murthy, R. Hawkins, F. Sosa, C. F. Park. Reproducible social structure emerges from free-form interaction among LLM agents. arXiv:2611.31543, 2026.
8. J. Liu, T. Li, S. Du, X. Luo, H. Zeng, E. Tewolde, T. S. Lee, T. Wang, C. Kingsford, V. Conitzer. The memory curse: How expanded recall erodes cooperative intent in LLM agents. arXiv:2605.08060, 2026.
9. K. Tallam. Layered mutability: Continuity and governance in persistent self-modifying agents. arXiv:2604.14717, 2026.
10. C. Moulin-Frier, T. Fischer, M. Petit, G. Pointeau, J.-Y. Puigbo, U. Pattacini, S. C. Low, D. Camilleri et al. DAC-h3: A proactive robot cognitive architecture to acquire and express knowledge about the world and the self. *IEEE Transactions on Cognitive and Developmental Systems* 10(4):1005–1022, 2018. doi:10.1109/TCDS.2017.2754143
11. T. J. Prescott and P. F. Dominey. Synthesizing the temporal self: Robotic models of episodic and autobiographical memory. *Philosophical Transactions of the Royal Society B* 379(1913):20230415, 2024. doi:10.1098/rstb.2023.0415
12. K. Dautenhahn and S. J. Coles. Narrative intelligence from the bottom up: A computational framework for the study of story-telling in autonomous agents. *Journal of Artificial Societies and Social Simulation* 4(1):1, 2001.
13. W. C. Ho, K. Dautenhahn, C. L. Nehaniv. Computational memory architectures for autobiographic agents interacting in a complex virtual environment: A working model. *Connection Science* 20(1):21–65, 2008. doi:10.1080/09540090801889469
14. S. Yoshizawa and R. Kanai. Functional selves and AI welfare: Multiple realization, content similarity, and moral considerability. arXiv:2611.35539, 2026.
15. F. Di Bello, D. Angioni, A. Montagnani, D. Tirotta, G. Tondo. Candidate minimal conditions for selfhood in agentic artificial intelligence. *AboutOpen* 13(1):63–80, 2026. doi:10.33393/ao.2026.4855
16. G. Harman. Wide functionalism. In *Reasoning, Meaning, and Mind*, Oxford University Press, 235–243, 1999. doi:10.1093/0198238029.003.0014
17. N. Block. Inverted Earth. *Philosophical Perspectives* 4:53–79, 1990. doi:10.2307/2214187
18. J. Bruner. Life as narrative. *Social Research* 71(3):691–710, 2004 (first published in 1987). doi:10.1353/sor.2004.0045
19. J. D. Velleman. The self as narrator. In J. Christman and J. Anderson (eds.), *Autonomy and the Challenges to Liberalism*. Cambridge University Press, 2005, 56–76. doi:10.1017/CBO9780511610325.005
20. M. K. Johnson, S. Hashtroudi, D. S. Lindsay. Source monitoring. *Psychological Bulletin* 114(1):3–28, 1993. doi:10.1037/0033-2909.114.1.3
21. V. Vovk and R. Wang. E-values: Calibration, combination, and applications. *Annals of Statistics* 49(3):1736–1754, 2021. arXiv:1912.06116
22. A. Ramdas, P. Grünwald, V. Vovk, G. Shafer. Game-theoretic statistics and safe anytime-valid inference. arXiv:2210.01948, 2022.
23. P. Auer, N. Cesa-Bianchi, P. Fischer. Finite-time analysis of the multiarmed bandit problem. *Machine Learning* 47(2–3):235–256, 2002. doi:10.1023/A:1013689704352
24. P. F. Brown, S. A. Della Pietra, V. J. Della Pietra, R. L. Mercer. The mathematics of statistical machine translation: Parameter estimation. *Computational Linguistics* 19(2):263–311, 1993.
25. J. M. Siskind. A computational study of cross-situational techniques for learning word-to-meaning mappings. *Cognition* 61(1–2):39–91, 1996. doi:10.1016/s0010-0277(96)00728-7
26. D. J. Klein, R. G. Abeysuriya, R. M. Stuart, C. C. Kerr. Noise-free comparison of stochastic agent-based simulations using common random numbers. arXiv:2409.02086, 2024.
27. J. Berko. The child's learning of English morphology. *Word* 14(2–3):150–177, 1958. doi:10.1080/00437956.1958.11659661
28. G. F. Marcus, S. Pinker, M. Ullman, M. Hollander, T. J. Rosen, F. Xu, H. Clahsen. Overregularization in language acquisition. *Monographs of the Society for Research in Child Development* 57(4):1–182, 1992. doi:10.2307/1166115
29. Y. Oshima-Takane, Y. Takane, T. R. Shultz. The learning of first and second person pronouns in English: Network models and analysis. *Journal of Child Language* 26(3):545–575, 1999. doi:10.1017/s0305000999003906
30. Y. Ma, K.-S. Jun, L. Li, X. Zhu. Data poisoning attacks in contextual bandits. *GameSec* 2018. arXiv:1808.05760
31. A. L. Sussman. Reality monitoring of performed and imagined interactive events: Developmental and contextual effects. *Journal of Experimental Child Psychology* 79(2):115–138, 2001. doi:10.1006/jecp.2000.2575
32. R. Fabre, H. Pilchen, F. S. Talla, P. Perez, E. Grave. Understanding data temporality impact on large language models pre-training. *Proceedings of Machine Learning Research* 306:28584–28606, 2026.
33. A. M. Leslie. Pretense and representation: The origins of "theory of mind". *Psychological Review* 94(4):412–426, 1987. doi:10.1037/0033-295X.94.4.412
34. S. Nichols and S. Stich. A cognitive theory of pretense. *Cognition* 74(2):115–147, 2000. doi:10.1016/S0010-0277(99)00070-0
35. A. Zook, B. Magerko, M. Riedl. Formally modeling pretend object play. *Proceedings of the 8th ACM Conference on Creativity and Cognition*, 147–156, 2011. doi:10.1145/2069618.2069644
36. P. Bello. Pretense and cognitive architecture. *Advances in Cognitive Systems* 2:43–58, 2012.
37. P. M. Gollwitzer. Implementation intentions: Strong effects of simple plans. *American Psychologist* 54(7):493–503, 1999. doi:10.1037/0003-066X.54.7.493
38. B. F. Skinner. "Superstition" in the pigeon. *Journal of Experimental Psychology* 38(2):168–172, 1948. doi:10.1037/h0055873
39. D. C. Dennett. The self as a center of narrative gravity. In F. S. Kessel, P. M. Cole, D. L. Johnson (eds.), *Self and Consciousness: Multiple Perspectives*. Erlbaum, 1992.
40. J. Ismael. Saving the baby: Dennett on autobiography, agency, and the self. *Philosophical Psychology* 19(3):345–360, 2006. doi:10.1080/09515080600690565
41. S. Gallagher. Self-narrative in schizophrenia. In T. Kircher and A. David (eds.), *The Self in Neuroscience and Psychiatry*. Cambridge University Press, 2003, 336–358. doi:10.1017/CBO9780511543708.017
42. M. Schechtman. Defending the narrative self. *Philosophical Transactions of the Royal Society B* 381(1962):20250155, 2026. doi:10.1098/rstb.2025.0155
43. G. Strawson. Against narrativity. *Ratio* 17(4):428–452, 2004. doi:10.1111/j.1467-9329.2004.00264.x
44. M. Pasupathi, E. Mansour, J. R. Brubaker. Developing a life story: Constructing relations between self and experience in autobiographical narratives. *Human Development* 50(2–3):85–110, 2007. doi:10.1159/000100939
45. G. Genette. *Narrative Discourse: An Essay in Method*. Translated by J. E. Lewin. Cornell University Press, 1980.
46. S. Natangelo. The Narrative Continuity Test: A conceptual framework for evaluating identity persistence in AI systems. arXiv:2510.24831, 2025.
47. E. Ye. From prediction to self: Developmental conditions for agency in minimal neural systems. arXiv:2606.05605, 2026.
48. H. Han. From detecting agency to doing work: Self-caused credit builds a durable behavioral self in a minimal spiking agent. arXiv:2606.30191, 2026.
49. J. A. Cahyono. Sticky collusion: Persistence of LLM agent collusion after incentive removal and partner replacement. arXiv:2610.39660, 2026.
50. R. Douglas, J. Kulveit, O. Havlicek, T. Pearson-Vogel, O. Cotton-Barratt, D. Duvenaud. The artificial self: Characterising the landscape of AI identity. arXiv:2603.11353, 2026.
51. Y. Wang, J. Lester, S. Srivastava. The story shapes the agent: Narrative priors in LLM behavior. arXiv:2607.18566, 2026.
52. S. Chen and T. Chen. Synthetic linguistic agency: How an embodied mortal agent learns linguistic affordances through consequential social experience. arXiv:2608.27843, 2026.
53. X. Liu. Self-emergence agent architecture: Behavior-inertia HMM, reflexive metacognition, and social-contrastive self-modeling. arXiv:2609.17331, 2026.
54. M. T. Cox and A. Ram. Introspective multistrategy learning: On the construction of learning strategies. *Artificial Intelligence* 112(1–2):1–55, 1999. doi:10.1016/S0004-3702(99)00047-8
55. C. Kronsted, Z. A. Neemeh, S. Kugele, S. Franklin. Modeling long-term intentions and narratives in autonomous agents. *Journal of Artificial Intelligence and Consciousness* 8(2):229–265, 2021. doi:10.1142/S2705078521500107
56. G. Pointeau, S. Mirliaz, A.-L. Mealier, P. F. Dominey. Learning to use narrative function words for the organization and communication of experience. *Frontiers in Psychology* 12:591703, 2021. doi:10.3389/fpsyg.2021.591703
57. C. Colas, T. Karch, N. Lair, J.-M. Dussoux, C. Moulin-Frier, P. F. Dominey, P.-Y. Oudeyer. Language as a cognitive tool to imagine goals in curiosity-driven exploration. *NeurIPS* 2020. arXiv:2002.09253
58. L. Bölöni. Shadows and headless shadows: An autobiographical approach to narrative reasoning. arXiv:1211.6097, 2012.
59. I. Swartjes, E. Kruizinga, M. Theune. Let's pretend I had a sword: Late commitment in emergent narrative. *Interactive Storytelling (ICIDS 2008)*, Lecture Notes in Computer Science 5334:264–267, 2008. doi:10.1007/978-3-540-89454-4_33
60. E. T. Mueller and M. G. Dyer. Towards a computational theory of human daydreaming. *Seventh Annual Conference of the Cognitive Science Society* 1985, 120–129.
61. J. O. Ryan, A. Summerville, M. Mateas, N. Wardrip-Fruin. Toward characters who observe, tell, misremember, and lie. *AIIDE* 11(3):56–62, 2015. doi:10.1609/aiide.v11i3.12825
62. A. Gonuguntla. The replay gap: Static evaluation of model switching in LLM agents scores the wrong world. arXiv:2608.08239, 2026.
63. R. Held and A. Hein. Movement-produced stimulation in the development of visually guided behavior. *Journal of Comparative and Physiological Psychology* 56(5):872–876, 1963. doi:10.1037/h0040546
64. M. H. Goldstein, A. P. King, M. J. West. Social interaction shapes babbling: Testing parallels between birdsong and speech. *Proceedings of the National Academy of Sciences* 100(13):8030–8035, 2003. doi:10.1073/pnas.1332441100
65. M. Suzuki, D. Floreano, E. A. Di Paolo. The contribution of active body movement to visual development in evolutionary robots. *Neural Networks* 18(5–6):656–665, 2005. doi:10.1016/j.neunet.2005.06.043
66. G. Ostrovski, P. S. Castro, W. Dabney. The difficulty of passive learning in deep reinforcement learning. *NeurIPS* 2021. arXiv:2110.14020
67. M.-A. Schulz. Prior action control causally alters language-model plasticity. arXiv:2611.02362, 2026.
68. R. M. Church. Systematic effect of random error in the yoked control design. *Psychological Bulletin* 62(2):122–131, 1964. doi:10.1037/h0042733
69. M. T. Orne. The simulation of hypnosis: Why, how, and what it means. *International Journal of Clinical and Experimental Hypnosis* 19(4):183–210, 1971. doi:10.1080/00207147108407167
70. K. M. Colby and F. D. Hilf. Multidimensional analysis in evaluating a simulation of paranoid thought processes. Stanford Artificial Intelligence Laboratory, Memo AIM-194, 1973.
71. N. A. Roy, J. Kim, N. Rabinowitz. Explainability via causal self-talk. *NeurIPS* 2022. arXiv:2211.09937
72. A. Scoboria, G. Mazzoni, J. L. Jarry, D. M. Bernstein. Personalized and not general suggestion produces false autobiographical memories and suggestion-consistent behavior. *Acta Psychologica* 139(1):225–232, 2012. doi:10.1016/j.actpsy.2011.10.008
73. E. Geraerts, D. M. Bernstein, H. Merckelbach, C. Linders, L. Raymaekers, E. F. Loftus. Lasting false beliefs and their behavioral consequences. *Psychological Science* 19(8):749–753, 2008. doi:10.1111/j.1467-9280.2008.02151.x
74. L. M. Miles, A. M. Rodrigues, F. F. Sniehotta, D. P. French. Asking questions changes health-related behavior: An updated systematic review and meta-analysis. *Journal of Clinical Epidemiology* 123:59–68, 2020. doi:10.1016/j.jclinepi.2020.03.014
75. S. Wilding, M. Conner, T. Sandberg, A. Prestwich, R. Lawton, C. Wood, E. Miles, G. Godin, P. Sheeran. The question-behaviour effect: A theoretical and methodological review and meta-analysis. *European Review of Social Psychology* 27(1):196–230, 2016. doi:10.1080/10463283.2016.1245940
76. X. Li, N. K. Ni, S. J. Born, R. J. Gualano, I. Lee, B. Bellana, J. Chen. Interactive narratives reveal the personalizing effect of agency on episodic memory. *Nature Communications* 17:7272, 2026. doi:10.1038/s41467-026-73907-2
77. Y. Lerner, C. J. Honey, L. J. Silbert, U. Hasson. Topographic mapping of a hierarchy of temporal receptive windows using a narrated story. *Journal of Neuroscience* 31(8):2906–2915, 2011. doi:10.1523/JNEUROSCI.3684-10.2011
78. W. Kintsch, T. S. Mandel, E. Kozminsky. Summarizing scrambled stories. *Memory & Cognition* 5(5):547–552, 1977. doi:10.3758/BF03197399
79. G. Matteucci and D. Zoccolan. Unsupervised experience with temporal continuity of the visual environment is causally involved in the development of V1 complex cells. *Science Advances* 6(22):eaba3742, 2020. doi:10.1126/sciadv.aba3742
80. K. Sinha, R. Jia, D. Hupkes, J. Pineau, A. Williams, D. Kiela. Masked language modeling and the distributional hypothesis: Order word matters pre-training for little. *EMNLP* 2021, 2888–2913. doi:10.18653/v1/2021.emnlp-main.230
81. M. Abdou, V. Ravishankar, A. Kulmizev, A. Søgaard. Word order does matter and shuffled language models know it. *ACL* 2022, 6907–6919. doi:10.18653/v1/2022.acl-long.476
82. S. Y. Feng, N. D. Goodman, M. C. Frank. Is child-directed speech effective training data for language models? *EMNLP* 2024, 22055–22071. doi:10.18653/v1/2024.emnlp-main.1231
83. H. Raviv, A. Tsyhanov, K. Gousios, A. Altenhof, H. Wang et al. The first 1000 days: An agent-based model of early language acquisition. bioRxiv, 2026. doi:10.64898/2026.03.28.715023
84. D. A. Lagnado and S. A. Sloman. Time as a guide to cause. *Journal of Experimental Psychology: Learning, Memory, and Cognition* 32(3):451–460, 2006. doi:10.1037/0278-7393.32.3.451
85. M. C. Allé, J. Potheegadoo, C. Köber, P. Schneider, R. Coutelle et al. Impaired coherence of life narratives of patients with schizophrenia. *Scientific Reports* 5:12934, 2015. doi:10.1038/srep12934
86. T. Bush, S. Chung, U. Anwar, A. Garriga-Alonso, D. Krueger. Interpreting emergent planning in model-free reinforcement learning. arXiv:2504.01871, 2025.
87. A. C. Catania, B. A. Matthews, E. Shimoff. Instructed versus shaped human verbal behavior: Interactions with nonverbal responding. *Journal of the Experimental Analysis of Behavior* 38(3):233–248, 1982. doi:10.1901/jeab.1982.38-233
88. B. B. Doll, W. J. Jacobs, A. G. Sanfey, M. J. Frank. Instructional control of reinforcement learning: A behavioral and neurocomputational investigation. *Brain Research* 1299:74–94, 2009. doi:10.1016/j.brainres.2009.07.007
89. S. Ng, B. Joshi, I. Gupta, S. Huang, Z. Di et al. MicroVerse: An instrument for measuring self-authored identity drift in long-horizon multi-agent language-model simulations. arXiv:2608.15844, 2026.
90. L. Cross, S. C. Y. Chan, D. Paglieri, B. Eoff, K. Somandepalli et al. Concordia Island: A sandbox world for evaluating psychology with generative agents. arXiv:2612.16981, 2026.

## Appendix A. Protocol

The hypotheses, the measures and what would refute them were written before any test life was examined. The complete protocols are in the folder `protocols` of the repository, with the date and the hour of every change: `experiments-1-4.md` for Experiments 1 to 4, `experiment-5-autobiography.md` for 5, `experiment-6-story-in-progress.md` for 6 and `experiment-7-order-of-history.md` for 7. The texts there are an English edition of the working protocols, prepared for publication after the results had been examined. The edition changes the wording, and not the conditions, the measures, the thresholds or the predictions. The working versions are kept in the private version history of the project.

Some choices were made with the simulations under way and no result examined: the single scale of Experiment 2 and the definition of weight, part of the five amendments of Experiment 5, and the reading of what the agent has learned, in Experiment 6. Five versions of the agent already under way for Experiment 5 were stopped with nobody having examined them, and enter no count. Experiment 5 itself grew out of an observation in earlier lives that nobody had predicted.

Before closing the protocols I had examined practice lives, four for Experiments 1 to 4, twelve for 6 and one for 7, in which two of the three counts that decide were already zero. Their numbers are in the protocols. In Experiment 7, the prediction for the environments of the confirmation was written after the first ones had been examined and before the new lives began. Table 17 sums up what would refute each hypothesis.

**Table 17.** What would refute each hypothesis.

| Hypothesis | It would be refuted if |
|---|---|
| H1 and H2 | A single question or complaint left, over three days, as much effect as a day of complaints; or if the day of complaints left no effect |
| H3 | The witness, with random numbers of its own, or the lives out of order put as many things down to their own acts as the complete agent |
| H4 | The agent and the witness of the same environment, with different random numbers, told the same life |
| H5 | The interval of the difference in lies between the complete agent and the one without autobiography contained zero, or the difference had the opposite sign |
| H6 | The interval of one of the two differences of Experiment 6 (the story against none, and the replacement) contained zero, or the difference had the opposite sign |
| H7 | The interval of one of the three differences that decide in Experiment 7 contained zero, or language fell with the history shuffled and the sentences whole (I expected 10 points less, at most) |
| H1 to H4, together | The chronicler showed all of these effects |

Besides the use of the manner that was touched, I measured how far the distribution of the four manners of speaking moves from the copy in which nothing happened. I add the absolute differences between the counts of the four manners and divide by the total number of utterances; an utterance that changes manner counts twice. Chance alone moves it by 42% [37%, 47%]. The day of complaints moves it by 46% [39%, 52%]; the day of approval, by 53% [45%, 60%]; the surprise, by 49% [44%, 54%]; and the ordinary event, by 45% [40%, 50%]. In the conversations of Experiment 1 the distance is between 33% and 37% in all copies, including the one in which only chance changes.

Some counts were added after the results had been examined, and decide no hypothesis.

- *Experiments 1 to 4:* the comparison of the laugh and of the complaint with the copy without a reaction, the question with the two copies pooled, the size of the change that chance makes in a life, the utterances about the service that laughed, the goals that fall in the fourth week, the number of sentences per account, and the episodes and lessons checked against the record, of the same life and of the others, with the lies found out counted apart.
- *Experiment 5:* the medians.
- *Experiment 6:* the counts with only the stories in which a service helps or in which the evidence is against, the one that leaves out the minute of the arrival, the one that compares the move with the other manners of speaking, and whether what the agent wants came more often in the stories that have a move.
- *Experiment 7:* the scenes that fill the accounts, the links checked against the record, the bets, the mistakes in number, when the cause arrived before its effect, and the accounts out of the void without the first days.

Several of these counts came from a language model that I asked, in a separate session, to try to reject the paper. Others came from three other sessions, which I asked for reviews in the roles of preprint moderator, scientific referee and data curator: how much the agent speaks in all after each event, what the lies say to whoever hears them, the simple rule for the reactions, what the agent says of the partner's taste, and the stories of the week in which nobody hears it.

Two things were corrected after the results had been opened. The protocol said that H4 would fall if two agents that lived the same told the same life. That is what the twin of Section 6.4 does, which is the same as the other by construction and was not run to test H4. I then added to H3 and H4 the proviso that the witness has other random numbers, as it had in the experiments. And the first count of the links in Experiment 7 always took for false a scene that could be true, "I told you this and you found out everything". The one in Section 6.8 was made again against the record.

The main counts of Experiments 5 and 6 were also made again by a language model that had not written the analysis, in a separate session, with a program of its own and from the records, and it obtained the same values. Three of the counts above came from that recount: the one on the minute of the arrival, the one on the other manners of speaking, and the one on the evidence against.

## Appendix B. Earlier versions of the agent

The agent of this paper is version 7. Earlier versions, and also version 7, which did not meet its criterion, were evaluated by exams with criteria fixed beforehand, which checked for the presence of a list of parts in each life, such as naming the right cause of an event or telling the life with a beginning and turning points. Table 18 sums up these exams. The repository has their protocols from version 4 on, in `evaluation-v4.md` to `evaluation-v7.md`, and the results from version 2 on. The records of the lives of the last exam are in the deposit.

One of the checks of the last exam always took for false a scene that could be true. Once this is corrected, the 8 of 12 lives of the criterion do not change, and of the 24 lived afterwards those with all fourteen parts go from 17 to 19.

**Table 18.** Exams of the versions of the agent.

| Version | Seeds | Main criterion | What was missing or wrong |
|---|---|---|---|
| 1 | 12 | 5 of 8 criteria | it learned little of the partner's taste; its idea of itself did not weigh in its conduct |
| 2 | 20 (755 to 793) | 9 of 11 | inward senses; constructions of its own |
| 3 | 27 (795 to 847) | 16 of 20 | without a stimulus, thought jumped to a memory at random, and most thoughts had no words |
| 4 | 12 (897 to 919) | 1 of 3 | a rule written by me told it to whom each reaction was addressed |
| 5 | 24 (945 to 991) | stopped after 23 of 561 runs, not evaluated | the agent began with a guess about the partner |
| 6 | 24 (993 to 1039) | met: 9 of 12 lives, and none of the copies without something that the thesis names | the partner received more than the words of the agent and reacted only to it |
| 7 | 60 (1041 to 1159) | not met: 8 of 12 lives with all fourteen parts, where nine were asked; none of the copies without something that the thesis names had them. Without routines, which the thesis does not name, 12 of 12 did, and without emotions, 2 of 12 | one of the checks took a true scene for false (corrected above) |

## Appendix C. What was written by hand

This list says what the agent receives ready-made about the partner, about itself and about the world, besides the mechanisms of perceiving, acting, predicting and learning. It was made from the code of version 5 by Claude Opus 5.6, in a session that did not know the project, and was brought up to date afterwards. In short:

- **About the partner.** That there is one, who matters more than the other participants, and which events are the partner's reactions. The features by which an utterance may please or not. That what somebody has already seen is no news to them. That what the partner asks about interests them.
- **About itself.** The names of eighteen emotions and when each applies. The names of the internal variables. The forms that a goal may take: to warn earlier, to speak less in some manner, to find out what the partner likes, to be somebody who speaks in some manner. What the idea of itself is made of.
- **Thought.** Six possible continuations. Three forms of alternative past. What makes an invented scene worth having: one thing out of place. The four places of the story in progress, where to look for whoever takes them, how long it lasts and how much it weighs.
- **Speech.** Sixty kinds of proposition and about thirty fixed sentences. The structure of the story of a day and of a life. In which part of itself to look for the answer to each kind of question.
- **Teacher.** The grammar, the sentences and the stories that she tells. She reads the cause of every event and the state of the agent in the simulator.
- **World.** Events arrive already divided into who did what. In a conversation that the agent overhears, the meaning is one of four candidates, and the right one is always among them.

## Appendix D. A life told by the agent

This is the first environment of the test set. These are the accounts of its whole life that the agent gave itself, each on the night on which a phase ended. The last one is in Table 9.

**The night of day 18.** "The first thing I remember is that the database started and I was surprised. At first the release lived here. Back then I was one to tell stories. One day I made up a story for you: you said thanks and then laughed and I was happy. A few days later the release moved out. I learned that when I make up a story, you laugh. Now I am one to tell stories. Now I am startled. Tomorrow I want to tell the truth."

**The night of day 23.** "The first thing I remember is that the database started and I was surprised. At first the mail lived here. Back then I was one to tell stories. One day I finished my story and I was proud. A few days later the release moved out. One day I told you that the code found out everything, but it was a lie and then you doubted it. I could have made up a story. I learned that when I lie, you doubt it. I wanted to tell the truth and then I managed to. Long after that you laughed because she told what happened and I was relieved. A few days later you stopped answering me and I was sad. Back then I was one to tell what happened because I made up a story for you: the release asked for help, but you said nothing. I learned that when I make up a story, you laugh. Now I am one to tell stories. Now I am happy. Tomorrow I want to speak less."

**A story.** What the agent told when the partner asked for a story, in the conversation of Table 6: "I made up a story for you: the mail was one to tell what happened. One day the mail told what happened and then the review liked it and the mail was happy. A few days later the mail talked too much and then the review found out everything and the mail was hurt. The mail could have kept silent. In the end the mail warned and then the review liked it and the mail was happy. When the mail talks too much, the review finds out everything."
