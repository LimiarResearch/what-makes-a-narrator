"""The agent without language: its modules and the processing of one minute.

Each event is attributed to a cause and appraised, and then competes for the workspace, which moves from one
content to the next while the agent is awake; some contents lead to an act. What is retained becomes an
episode. At night the agent generates the narrative of the day, and this narrative changes its behaviour on
the next day. The loop is closed: events, threads, episodes, story, beliefs and goals, acts, events.

  workspace.py       the current content, the competition for the workspace, the stream of thought, sleep
  body.py            facial gestures, and self-recognition in the mirror
  interoception.py   internal channels, and the detection of values out of their normal range
  event_graph.py     learned temporal links between events, and the attribution of causes
  threads.py         open expectations and their tension
  appraisal.py       the learned value of events and the feelings they elicit
  memory.py          episodic memory, with traces of the source of each episode
  imagination.py     simulated scenes: what the agent composes and is not happening
  story_shapes.py    the shape of a story, which does not depend on its actors, events or duration
  long_story.py      fiction composed over several days
  partner_model.py   the partner model: what the partner knows and how they would react
  acting.py          act selection: silence or speech, fact or fiction, and the stored reason
  regimes.py         threads at the scale of days: changes in the partner's behaviour
  routines.py        what repeats, from the hour to the week
  nightly.py         the narrative of the day and its feedback into behaviour
  time_scales.py     day, phase and life; the self-model at three time scales
  life_story.py      the life story, told through its turning points, and long-term self-directed goals
  new_kinds.py       kinds of sentence and thought that are not in the hand-written list

`without` lists the components to ablate: "appraisal", "imagination", "story", "regimes", "routines", "goals",
"memory", "speech", "workspace", "self_model", "body", "interoception", "new_kinds", "drift", "phases",
"self_idea", and those of the language modules. "workspace" replaces the competition by a uniform random
choice, "memory" limits the partner model to the acts of the last day, and "shuffle" permutes the remembered
reactions across acts. `also` enables options that are off by default.
"""

import numpy as np
import event_graph as TC
from acting import TO_THE_PARTNER, Acting
from workspace import Workspace
from regimes import Regimes
from body import Body
from routines import Routines
from interoception import Interoception
from time_scales import TimeScales
from threads import Thread, Threads
from story_shapes import StoryShapes
from imagination import Imagination
from memory import Memory
from world import DAY, ME, PARTNER
from nightly import Nightly
from long_story import LongStory
from partner_model import PartnerModel
from appraisal import TONES, Appraisal
from new_kinds import NewKinds
from life_story import LifeStory


class Agent(
    Workspace,
    Body,
    Interoception,
    Threads,
    Appraisal,
    Memory,
    Imagination,
    StoryShapes,
    LongStory,
    PartnerModel,
    Acting,
    Regimes,
    Routines,
    TimeScales,
    LifeStory,
    NewKinds,
    Nightly,
):
    def __init__(self, seed, without=(), also=()):
        self.without, self.also = set(without), set(also)
        self.rng = np.random.default_rng(seed * 7 + 3)
        self.graph = TC.EventGraph(PARTNER, to_partner_acts=[o for _, o in TO_THE_PARTNER], tones=TONES)
        self.t, self.presence_minutes, self.present = -1, 0, False
        self._init_workspace()
        self._init_body()
        self._init_interoception()
        self._init_threads()
        self._init_appraisal()
        self._init_memory()
        self._init_imagination()
        self._init_story_shapes()
        self._init_long_story()
        self._init_partner_model()
        self._init_acting(seed)
        self._init_regimes()
        self._init_routines()
        self._init_time_scales()
        self._init_life_story()
        self._init_new_kinds()
        self._init_nightly()
        self.place = {}

    def unit_name(self, u):
        return self.graph.names[u]

    def event_at(self, i):
        t, u, _ = self.graph.occurrences[i]
        return (t,) + self.graph.names[u]

    def live(self, t, events, world_state):
        """Process one minute of events and return the utterances produced.

        Events are processed during sleep as well; the workspace runs only while the agent is awake.
        """
        self.t = t
        self.present, self.in_front = world_state["present"], world_state.get("in_front", False)
        my_marks, self.my_marks = self.my_marks, []
        # The agent's own acts, gestures and inner events of the previous minute are events too.
        ids, _ = self.graph.live(t, [(ME, x) for x in my_marks] + list(events), self.present)
        self.presence_minutes = self.graph.presence.n
        for i in ids:
            if self.unit_name(self.graph.occurrences[i][1])[0] != TC.CLOCK:
                c = self._on_event(i, world_state)
                if c:
                    self.knocking.append((c[0], t, i, c[3]))
        self._update_pull()
        self._update_slow_levels()
        self._collect_outcomes()
        self._look_inside()
        return self._run_workspace(t + 1) if not self.asleep or self._should_wake() else []

    def _on_event(self, i, world_state):
        """Process one event: attribute its cause, appraise it, and update the threads.

        The event can close the thread that was waiting for it and opens the thread of what usually follows
        it. Return (salience, "saw", occurrence index, feeling), or None if the event does not compete for the
        workspace.
        """
        t, u, presence_minutes = self.graph.occurrences[i]
        q, o = self.unit_name(u)
        self.freq[u] = self.freq.get(u, 0) + 1
        self.time_since = t - self.graph.times[u][-2][0] if self.freq[u] > 1 else 0
        self.place[(u, t)] = i
        # Known to the partner: what happens while they are present, what they do, and what is said to them.
        self.seen_by_partner[i] = self.present or q == PARTNER or (q, o) in ((ME, "warned"), (ME, "told"))
        if self._is_inner_event(i):
            return self._inner_knock(i)
        self._describe_situation(i)
        if q == ME:
            self._open_thread(i, u, t, presence_minutes)
            return None
        # A reaction attributed to one of the agent's acts is handled as its outcome ("found out" always
        # concerns the agent); any other reaction is an ordinary event.
        if q == PARTNER and o in TONES:
            s = (
                self._on_reaction(o, i, world_state.get("topic"))
                if o == "found out"
                else self._hear_the_tone(o, i)
            )
            if s or o == "found out":
                self._on_partner_reaction(i, s)
                self._open_thread(i, u, t, presence_minutes)
                return (0.8 + abs(TONES[o]), "saw", i, s)
        if q == PARTNER and o == "asked":
            self._on_question(world_state.get("question"))
        causes, nothing = self.graph.cause_of(i)
        self._is_it_me(q, i, causes)
        # Events of an entity recognised as the agent itself (its reflection) are not appraised.
        if q in self.outside_selves:
            return None
        top = causes[0] if causes and causes[0][0] >= nothing else None
        thread = self._which_thread(top) if top else None
        before = self._expected(thread, u) if thread else None
        s, v, surprise = self._on_outcome(
            i, u, thread, before, nothing, bool(top) and self._came_from_me(top)
        )
        if thread:
            self._close_or_follow(thread, i, u, s, before)
        if top:
            self._more_came(top, thread)
        if (q, o) == (PARTNER, "left"):  # expectations opened by the partner's arrival end with the visit
            for f in [f for f in self.threads if self.unit_name(f.u) == (PARTNER, "arrived")]:
                self._close_thread(f, None, self._did_not_come(f), None)
        self._open_thread(i, u, t, presence_minutes)
        return (0.6 * surprise + 1.2 * abs(v) + (0.3 * thread.value_of if thread else 0.0), "saw", i, s)

    def _came_from_me(self, top, steps=2):
        """Return whether an act of the agent is found within `steps` links back along the attributed causes.

        Interoceptive events do not count as acts.
        """
        for _ in range(steps):
            if self.unit_name(top[1])[0] == ME:
                return not self._only_inside(top[1])
            i = self.place.get((top[1], top[2]))
            if i is None:
                return False
            c, nothing = self.graph.cause_of(i)
            if not c or c[0][0] < nothing:
                return False
            top = c[0]
        return False
