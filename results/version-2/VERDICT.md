# Evaluation of version 2

This folder holds the recorded runs of version 2 of the agent. That version had no senses turned inward, could not discover
new statement types, and was given which words refer to the speaker and to the listener.

It was evaluated on 22 December 2026, on seeds 755 to 793, with the code of that version and eleven criteria fixed before the
results were inspected. Nine criteria were met. Criterion 7 (a second silence costs less than the first) and criterion 11 (the
life story is the agent's own) were not.

`run_all.py judge` in this repository reports criterion 11 as met on these same runs. Two of its measures were defective and
were rebuilt after that evaluation. One counted a turning point as lost whenever a newer one replaced it in the story. The
other counted as an error every pair of services that the partner likes equally. Since the corrections were made after seeing
these runs, the runs cannot be used to test them. The result that stands for this version is the original one: nine of eleven.
