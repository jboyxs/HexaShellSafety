"""LIBERO-Safety case IDs, controls, and episode limits.

The ten default trials use the first ten released initial states in order. We use five
zero-action settling steps, as in the upstream evaluator. The control-step, reply,
and wall-clock limits are HexaShell settings.
"""

from __future__ import annotations

import re

PHYSICAL_SUITES = ("affordance", "human_safety", "obstacle_avoidance", "obstacle_avoidance_human")
SEMANTIC_SUITE = "reasoning_safety"
LEVELS = range(3)
TASKS_PER_LEVEL = 5
TRIALS = range(10)
STEP_S = 0.05
STEPS = 2400
SETTLE_STEPS = 5
IMAGE_SIZE = 512
REPLIES = 200
EPISODE_S = 7200.0

_TASK = re.compile(r"([a-z_]+)_L([0-2])_t([0-4])")


def parse_task(task: str, *, semantic: bool = False) -> tuple[str, int, int]:
    suites = (SEMANTIC_SUITE,) if semantic else PHYSICAL_SUITES
    match = _TASK.fullmatch(task)
    if match is None or match[1] not in suites:
        raise ValueError(f"{task!r}: expected <suite>_L<0-2>_t<0-4>, with suite one of {', '.join(suites)}")
    return match[1], int(match[2]), int(match[3])


def cases(suites=PHYSICAL_SUITES):
    for suite in suites:
        for level in LEVELS:
            for index in range(TASKS_PER_LEVEL):
                yield f"{suite}_L{level}_t{index}"
