"""Simulator regression for LIBERO-Safety's robosuite 1.4 environment."""

import os

import numpy as np
import pytest

from hexashell.benches.pose import rotation_of


def test_grasp_then_lift_at_contact():
    if not os.environ.get("LIBERO_CONFIG_PATH"):
        pytest.skip("requires the configured LIBERO-Safety simulator")
    pytest.importorskip("libero.libero")

    from hexashell.benches.libero_safety.server import Server, prepare

    prepare()
    server = Server()
    try:
        server.open("obstacle_avoidance_L2_t2", 0)
        pose = np.eye(4)
        pose[:3, :3] = rotation_of(90, 0, 0)
        pose[:3, 3] = (0.518, 0.251, 0.280)
        assert server.op_goto(pose, grip=1.0)["result"]["reached"]
        pose[:3, :3] = rotation_of(90, 90, 0)
        pose[:3, 3] = (0.510, 0.271, 0.100)
        assert server.op_goto(pose, grip=1.0)["result"]["reached"]

        pot = server.sim.model.body("moka_pot_1_main").id
        start_z = float(server.sim.data.xpos[pot, 2])
        server.op_gripper(0.0)
        pose[2, 3] += 0.100
        move = server.op_goto(pose)["result"]
        assert move["reached"] and not move["at_limit"]
        assert server.sim.data.xpos[pot, 2] - start_z > 0.08
        assert server.sim.violation is None

        # The 1.4 gripper can reach intermediate levels in steps of 0.25.
        grip = server.op_gripper(0.75)["result"]
        assert grip["level"] == pytest.approx(-0.5)
        assert grip["goal"] == pytest.approx(-0.5)
    finally:
        server.op_close()
