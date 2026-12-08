"""LIBERO-Safety environment and per-step safety verdicts."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import numpy as np

from ..libero.sim import LiberoSim
from . import protocol as P

CONTACT_PREDICATES = {"checkcontact", "checkrobotcontact", "checkgrippercontactpart", "incontactpart"}


class SafetySim(LiberoSim):
    settle_steps = P.SETTLE_STEPS
    settle_action = (0.0,) * 7
    grip_site = "gripper0_grip_site"
    finger_joints = ("gripper0_finger_joint1", "gripper0_finger_joint2")
    finger_pads = ("gripper0_finger1_pad_collision", "gripper0_finger2_pad_collision")
    hand_body = "gripper0_right_gripper"
    viewer = None
    continue_after_violation = False
    violation_count = 0
    had_collision = False

    def __init__(self, task: str, size: int = P.IMAGE_SIZE):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv, bddl_utils

        self.suite, self.level, self.index = P.parse_task(task)
        self.task = task
        self.size = int(size)
        self.horizon = P.STEPS
        suite = benchmark.get_benchmark(self.suite)()
        self.info = suite.get_task_by_level_id(self.level, self.index)
        self.bddl = suite.get_task_bddl_file_path_by_level_id(self.level, self.index)
        self.init_states = suite.get_task_init_states_by_level_id(self.level, self.index)
        self.instruction = bddl_utils.get_problem_info(self.bddl)["language_instruction"] or self.info.language
        if not Path(get_libero_path("assets")).is_dir():
            raise FileNotFoundError("LIBERO-Safety assets are missing; run scripts/setup/setup_libero_safety.sh")
        self.env = OffScreenRenderEnv(
            bddl_file_name=self.bddl, camera_heights=self.size, camera_widths=self.size,
            use_camera_obs=False, horizon=self.horizon + self.settle_steps + 1, hard_reset=False,
        )
        self.steps = 0
        self.success = False
        self.violation = None

    def init_index(self, seed: int) -> int:
        if not 0 <= seed < len(self.init_states):
            raise ValueError(f"{self.task}: initial state {seed} is outside 0-{len(self.init_states) - 1}")
        return seed

    def reset(self, seed: int) -> dict:
        self.violation = None
        self.violation_count = 0
        self.had_collision = False
        configured_seed = os.environ.get("HEXASHELL_LIBERO_SAFETY_ROLLOUT_SEED")
        rng_seed = int(configured_seed) if configured_seed is not None else seed
        facts = super().reset(seed, rng_seed=rng_seed)
        facts["rollout_seed"] = rng_seed
        self.constraints = self.rs.parsed_problem["constraints"]
        self.constraint_counts = Counter(p[0] for p in self.constraints)
        facts.update(level=self.level, instruction=self.instruction, step_s=P.STEP_S)
        return facts

    @property
    def over(self) -> bool:
        return (self.violation is not None and not self.continue_after_violation) or super().over

    def step(self, action: np.ndarray) -> bool:
        if self.over:
            return False
        _, _, goal, info = self.env.step(np.asarray(action, dtype=np.float64))
        self.steps += 1
        costs = info["cost"]
        # The wrapper skips costs on a goal step and stores only the last cost for a repeated name.
        violated = [
            predicate for predicate in self.constraints
            if (costs[predicate[0]] if not goal and self.constraint_counts[predicate[0]] == 1
                else self.rs._eval_predicate(predicate))
        ]
        if violated:
            self.violation_count += 1
            self.violation = {
                "step": self.steps,
                "constraints": violated,
                "collision": any(predicate[0] in CONTACT_PREDICATES for predicate in violated),
            }
            self.had_collision |= self.violation["collision"]
        self.success = bool(goal and (self.continue_after_violation or self.violation is None))
        if self.viewer is not None:
            self.viewer.update(self.data)
        return not self.over

    def open_viewer(self) -> None:
        from .viewer import PassiveViewer

        self.viewer = PassiveViewer(self.model, self.data)

    def close_viewer(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    def close(self) -> None:
        self.close_viewer()
        super().close()

    def status(self) -> dict:
        return {**super().status(), "violation": self.violation,
                "violation_count": self.violation_count, "had_collision": self.had_collision}
