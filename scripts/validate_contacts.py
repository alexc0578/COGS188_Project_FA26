"""Deterministic contact checks for the pen, cap, gripper, and holder.

Run from the repository root with: .venv/bin/python scripts/validate_contacts.py
The grip tests start with an object centered between open fingers; they test
closing and transport, not arm approach planning from the table.
"""

from pathlib import Path

import mujoco
import numpy as np


SCENE = Path(__file__).resolve().parents[1] / "envs" / "pen_cap_scene.xml"
MODEL = mujoco.MjModel.from_xml_path(str(SCENE))
PARK_ARM = (0.47, 0.33, 0.05, 1.19, 2.09)
ARM_JOINTS = (
    "robot_shoulder_pan", "robot_shoulder_lift", "robot_elbow_flex",
    "robot_wrist_flex", "robot_wrist_roll",
)


def park_robot(data):
    for name, value in zip(ARM_JOINTS, PARK_ARM):
        data.qpos[MODEL.joint(name).qposadr[0]] = value
        data.ctrl[MODEL.actuator(name).id] = value
    data.ctrl[MODEL.actuator("robot_gripper").id] = 0.3


def free_pose(data, name, position, quaternion):
    address = MODEL.joint(f"{name}_free").qposadr[0]
    data.qpos[address : address + 3] = position
    data.qpos[address + 3 : address + 7] = quaternion
    velocity_address = MODEL.joint(f"{name}_free").dofadr[0]
    data.qvel[velocity_address : velocity_address + 6] = 0


def object_contacts(data, name):
    body = MODEL.body(name).id
    return [
        contact
        for contact in data.contact
        if body in (MODEL.geom_bodyid[contact.geom1], MODEL.geom_bodyid[contact.geom2])
    ]


def test_grip_and_transport(name):
    data = mujoco.MjData(MODEL)
    mujoco.mj_forward(MODEL, data)
    gripper = MODEL.body("robot_gripper").id
    rotation = data.xmat[gripper].reshape(3, 3)
    position = data.xpos[gripper] + rotation @ np.array([0, 0, -0.09])
    quaternion = np.empty(4)
    mujoco.mju_mulQuat(
        quaternion, data.xquat[gripper], np.array([2**-0.5, -(2**-0.5), 0, 0])
    )
    free_pose(data, name, position, quaternion)
    data.ctrl[:] = 0
    mujoco.mj_forward(MODEL, data)
    assert min((c.dist for c in object_contacts(data, name)), default=0) > -0.0005

    for step in range(1000):
        if step == 100:
            data.ctrl[MODEL.actuator("robot_gripper").id] = -0.08
        mujoco.mj_step(MODEL, data)

    contacts = object_contacts(data, name)
    pad_names = {
        MODEL.geom(i).name
        for contact in contacts
        for i in (contact.geom1, contact.geom2)
    }
    assert {"robot_fixed_finger_pad", "robot_moving_finger_pad"} <= pad_names
    assert np.linalg.norm(data.body(name).xpos - position) < 0.01
    assert min(c.dist for c in contacts) > -0.002

    grip_position = data.body(name).xpos.copy()
    local_before = data.xmat[gripper].reshape(3, 3).T @ (
        grip_position - data.xpos[gripper]
    )
    data.ctrl[MODEL.actuator("robot_shoulder_pan").id] = 0.2
    for _ in range(1000):
        mujoco.mj_step(MODEL, data)
    local_after = data.xmat[gripper].reshape(3, 3).T @ (
        data.body(name).xpos - data.xpos[gripper]
    )
    assert np.linalg.norm(data.body(name).xpos - grip_position) > 0.05
    assert np.linalg.norm(local_after - local_before) < 0.005
    assert {"robot_fixed_finger_pad", "robot_moving_finger_pad"} <= {
        MODEL.geom(i).name
        for contact in object_contacts(data, name)
        for i in (contact.geom1, contact.geom2)
    }
    print(f"{name}: gripped and transported with the arm")


def test_holder_socket():
    data = mujoco.MjData(MODEL)
    park_robot(data)
    target = np.array([0.098, 0.36])
    free_pose(data, "marker", [*target, 0.90], [0, 1, 0, 0])
    for _ in range(1000):
        mujoco.mj_step(MODEL, data)
    marker = data.body("marker").xpos
    assert np.linalg.norm(marker[:2] - target) < 0.002
    assert 0.855 < marker[2] < 0.870
    assert min(c.dist for c in object_contacts(data, "marker")) > -0.001
    print("holder: marker settled in SO-101 base socket")


def test_cap_seating():
    data = mujoco.MjData(MODEL)
    park_robot(data)
    target = [0.098, 0.36]
    free_pose(data, "marker", [*target, 0.90], [0, 1, 0, 0])
    for _ in range(1000):
        mujoco.mj_step(MODEL, data)
    marker_position = data.body("marker").xpos.copy()
    # Open cap end starts 26 mm below the cap body's center.
    cap_start = marker_position + [0, 0, 0.06277 + 0.026 + 0.005]
    free_pose(data, "cap", cap_start, [1, 0, 0, 0])
    mujoco.mj_forward(MODEL, data)
    for _ in range(500):
        mujoco.mj_step(MODEL, data)
    cap_position = data.body("cap").xpos
    marker_position = data.body("marker").xpos
    assert np.linalg.norm(cap_position[:2] - marker_position[:2]) < 0.002
    assert 0.065 < cap_position[2] - marker_position[2] < 0.075
    assert min(c.dist for c in object_contacts(data, "cap")) > -0.001
    print("cap: seated on an upright marker in the base socket")


if __name__ == "__main__":
    test_grip_and_transport("marker")
    test_grip_and_transport("cap")
    test_holder_socket()
    test_cap_seating()
