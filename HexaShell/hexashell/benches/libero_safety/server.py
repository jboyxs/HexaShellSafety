"""Socket server for the safety suite's robosuite 1.4 controllers."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np

from ..arm import Arm
from ..libero.control import Robot
from ..libero.server import Server as LiberoServer, prepare, serve_main  # noqa: F401 - daemon uses prepare
from .sim import SafetySim


class SafetyRobot(Robot):
    # The suite's OSC uses kp=750. The shared velocity feedback tuned for kp=150
    # saturates its motors even during free-space motions.
    tracking_damping = 0.04

    def __init__(self, sim):
        robot = sim.rs.robots[0]
        controller = robot.controller
        if sim.rs.action_dim != 7 or controller.name != "OSC_POSE" or not controller.use_delta:
            raise RuntimeError("LIBERO-Safety requires the seven-component delta OSC_POSE controller")
        osc = SimpleNamespace(
            name=controller.name, input_type="delta", origin_ori=np.eye(3),
            kp=controller.kp, kd=controller.kd, input_min=controller.input_min, input_max=controller.input_max,
            output_min=controller.output_min, output_max=controller.output_max,
        )
        Arm.__init__(self, sim, osc, robot.gripper)
        # robosuite 1.4 increments the finger command on every physics substep.
        substeps = int(sim.rs.control_timestep / sim.rs.model_timestep)
        self.grip_step = robot.gripper.speed * substeps

    def grip(self, opening: float) -> dict:
        # Closing against an object while tracking the preceding approach's
        # residual error can lever the wrist out of position. Hold the measured
        # pose as the fingers move, with no integral carried from that approach.
        _, self.hold = self.site_now()
        self.integral.fill(0.0)
        return super().grip(opening)


class Server(LiberoServer):
    sim_class = SafetySim
    robot_class = SafetyRobot

    def open(self, task: str, seed: int, size: int = 512, viewer: bool = False, safety_continue: bool = False) -> dict:
        if self.sim is not None:
            self.sim.close_viewer()
        opened = super().open(task, seed, size)
        self.sim.continue_after_violation = safety_continue
        if viewer:
            self.sim.open_viewer()
        return opened

    def op_close(self) -> dict:
        if self.sim is not None:
            self.sim.close_viewer()
        return super().op_close()


if __name__ == "__main__":
    serve_main(sys.argv[1:], Server())
