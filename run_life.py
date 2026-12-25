"""Simulate a life without language: the environment and the agent, stepped minute by minute."""

import world as M, agent as S


def one_minute(m, e):
    """Advance the environment and the agent by one minute.

    The utterances of the agent (as events, without words) and its gestures are passed back to the
    environment.
    """
    ac, world_state = m.live()
    for f in e.live(m.t, ac, world_state):
        m.say([x[1:] for x in f["topic"]], f["fiction_told"], f["felt"], "told" if f["tale"] else "warned")
    m.body_moved(e.gestures)
    e.gestures = []


def simulate_life(
    seed, days, control=None, deaf_phases=None, without=(), intervene=None, agent_class=None, mirror="mine"
):
    """Simulate `days` days and return (world, agent).

    `intervene(t, world, agent)`, if given, is called before each minute, for experimental interventions.
    `agent_class` is an agent instance that replaces the default `Agent(seed, without)`. `control`,
    `deaf_phases` and `mirror` are passed to `World`.
    """
    m = M.World(seed, control, deaf_phases, mirror)
    e = agent_class or S.Agent(seed, without)
    for t in range(days * M.DAY):
        if intervene:
            intervene(t, m, e)
        one_minute(m, e)
    return m, e
