"""Pick the staged marker, place it in a holder hole, then cap it with IK.

Headless: .venv/bin/python scripts/pick_and_place.py
Animated on macOS: .venv/bin/mjpython scripts/pick_and_place.py --view
The default destination is the central hole at grid index (2, 2).
"""

import argparse
from pathlib import Path
import time

import mujoco
import numpy as np


SCENE = Path(__file__).resolve().parents[1] / "envs" / "pen_cap_scene.xml"
ARM_JOINTS = (
    "robot_shoulder_pan",
    "robot_shoulder_lift",
    "robot_elbow_flex",
    "robot_wrist_flex",
    "robot_wrist_roll",
)
GRIP_CLOSED = -0.13
CAP_GRIP = -0.14
GRIP_OPEN = 0.30
MARKER_DOWN = np.array([0.0, 0.0, -1.0])  # Marker +Z points down; tip points up.
CAP_UP = np.array([0.0, 0.0, 1.0])  # The cap opening faces down.
PICK_ROTATION = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


class PickAndPlace:
    def __init__(self, viewer=None):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.viewer = viewer
        self.gripper = self.model.body("robot_gripper").id
        self.marker = self.model.body("marker").id
        self.qadr = np.array([self.model.joint(name).qposadr[0] for name in ARM_JOINTS])
        self.dadr = np.array([self.model.joint(name).dofadr[0] for name in ARM_JOINTS])
        self.actuators = np.array([self.model.actuator(name).id for name in ARM_JOINTS])
        self.grip_actuator = self.model.actuator("robot_gripper").id
        self.limits = np.array([self.model.joint(name).range for name in ARM_JOINTS])

    def pose(self, name):
        body = self.data.body(name)
        return body.xpos.copy(), body.xmat.reshape(3, 3).copy()

    def grip_transform(self, name):
        gripper = self.data.body("robot_gripper")
        held = self.data.body(name)
        rotation = gripper.xmat.reshape(3, 3)
        local_position = rotation.T @ (held.xpos - gripper.xpos)
        local_axis = rotation.T @ held.xmat.reshape(3, 3)[:, 2]
        return local_position, local_axis

    def solve_gripper(self, target, rotation, seed):
        """Damped Jacobian IK for the five arm joints and a gripper pose."""
        trial = mujoco.MjData(self.model)
        trial.qpos[self.qadr] = seed
        for _ in range(300):
            mujoco.mj_forward(self.model, trial)
            current = trial.xmat[self.gripper].reshape(3, 3)
            angular = 0.5 * sum(
                (np.cross(current[:, i], rotation[:, i]) for i in range(3)),
                np.zeros(3),
            )
            error = np.r_[target - trial.xpos[self.gripper], 0.08 * angular]
            if np.linalg.norm(error) < 1e-5:
                break
            jac_pos = np.zeros((3, self.model.nv))
            jac_rot = np.zeros((3, self.model.nv))
            mujoco.mj_jacBody(self.model, trial, jac_pos, jac_rot, self.gripper)
            jacobian = np.vstack((jac_pos[:, self.dadr], 0.08 * jac_rot[:, self.dadr]))
            change = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + 1e-4 * np.eye(6), error
            )
            trial.qpos[self.qadr] = np.clip(
                trial.qpos[self.qadr] + 0.5 * change,
                self.limits[:, 0] + 0.01,
                self.limits[:, 1] - 0.01,
            )
        mujoco.mj_forward(self.model, trial)
        actual = trial.xmat[self.gripper].reshape(3, 3)
        angle = np.arccos(np.clip((np.trace(rotation.T @ actual) - 1) / 2, -1, 1))
        error = np.linalg.norm(target - trial.xpos[self.gripper]) + 0.08 * angle
        if error > 0.007:
            raise RuntimeError(f"Gripper IK missed its target by {error:.3f} m equivalent")
        return trial.qpos[self.qadr].copy()

    def solve_held(self, name, target, axis_goal, seed):
        """Place a held object while allowing rotation around its own axis."""
        local_position, local_axis = self.grip_transform(name)
        trial = mujoco.MjData(self.model)
        trial.qpos[self.qadr] = seed
        for _ in range(500):
            mujoco.mj_forward(self.model, trial)
            rotation = trial.xmat[self.gripper].reshape(3, 3)
            offset = rotation @ local_position
            held_position = trial.xpos[self.gripper] + offset
            held_axis = rotation @ local_axis
            pos_error = target - held_position
            axis_error = np.cross(held_axis, axis_goal)
            if np.linalg.norm(pos_error) < 1e-4 and np.linalg.norm(axis_error) < 0.003:
                break
            jac_pos = np.zeros((3, self.model.nv))
            jac_rot = np.zeros((3, self.model.nv))
            mujoco.mj_jacBody(self.model, trial, jac_pos, jac_rot, self.gripper)
            jac_held = jac_pos[:, self.dadr] - np.cross(
                offset, jac_rot[:, self.dadr].T
            ).T
            projection = np.eye(3) - np.outer(held_axis, held_axis)
            jacobian = np.vstack(
                (jac_held, 0.1 * projection @ jac_rot[:, self.dadr])
            )
            error = np.r_[pos_error, 0.1 * axis_error]
            change = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + 1e-5 * np.eye(6), error
            )
            trial.qpos[self.qadr] = np.clip(
                trial.qpos[self.qadr] + 0.3 * change,
                self.limits[:, 0] + 0.001,
                self.limits[:, 1] - 0.001,
            )
        mujoco.mj_forward(self.model, trial)
        rotation = trial.xmat[self.gripper].reshape(3, 3)
        actual_position = trial.xpos[self.gripper] + rotation @ local_position
        actual_axis = rotation @ local_axis
        position_error = np.linalg.norm(target - actual_position)
        angle_error = np.arccos(np.clip(actual_axis @ axis_goal, -1, 1))
        if position_error > 0.003 or angle_error > 0.03:
            raise RuntimeError(
                f"{name} IK missed target: {position_error:.3f} m, "
                f"{np.degrees(angle_error):.1f} degrees"
            )
        return trial.qpos[self.qadr].copy()

    def step(self, count):
        for index in range(count):
            mujoco.mj_step(self.model, self.data)
            if self.viewer is not None and index % 10 == 0:
                if not self.viewer.is_running():
                    raise RuntimeError("Viewer closed before the sequence finished")
                self.viewer.sync()
                time.sleep(10 * self.model.opt.timestep)

    def move(self, name, target, seconds, grip, tracked="marker"):
        count = round(seconds / self.model.opt.timestep)
        start = self.data.ctrl[self.actuators].copy()
        grip_start = self.data.ctrl[self.grip_actuator]
        for index in range(count):
            phase = (index + 1) / count
            blend = phase * phase * (3 - 2 * phase)
            self.data.ctrl[self.actuators] = start + blend * (target - start)
            self.data.ctrl[self.grip_actuator] = grip_start + blend * (grip - grip_start)
            mujoco.mj_step(self.model, self.data)
            if self.viewer is not None and index % 10 == 0:
                if not self.viewer.is_running():
                    raise RuntimeError("Viewer closed before the sequence finished")
                self.viewer.sync()
                time.sleep(10 * self.model.opt.timestep)
        position, rotation = self.pose(tracked)
        print(f"{name:>12}: {tracked} {np.round(position, 4)}, axis {np.round(rotation[:, 2], 3)}")

    def pad_contacts(self, name):
        pads = set()
        body_id = self.model.body(name).id
        for contact in self.data.contact:
            if body_id in (
                self.model.geom_bodyid[contact.geom1],
                self.model.geom_bodyid[contact.geom2],
            ):
                pads.update((self.model.geom(contact.geom1).name, self.model.geom(contact.geom2).name))
        return {"robot_fixed_finger_pad", "robot_moving_finger_pad"} <= pads

    def cap_marker(self):
        """Grasp the cap from the side, lift it, and seat it on the marker tip."""
        # This side approach puts the finger normals nearly horizontal. A
        # straight overhead grip leaves the cap too low to clear the holder.
        q_side = np.array([-0.610, 0.062, 1.405, -1.114, -1.520])
        trial = mujoco.MjData(self.model)
        trial.qpos[self.qadr] = q_side
        mujoco.mj_forward(self.model, trial)
        side_rotation = trial.xmat[self.gripper].reshape(3, 3).copy()
        side_position = trial.xpos[self.gripper].copy()
        q_pre = self.solve_gripper(
            side_position + [0, 0, 0.05], side_rotation, q_side
        )

        self.move("cap approach", q_pre, 3.0, GRIP_OPEN, "cap")
        self.move("cap descend", q_side, 2.0, GRIP_OPEN, "cap")
        self.move("cap grip", q_side, 1.0, CAP_GRIP, "cap")
        if not self.pad_contacts("cap"):
            raise RuntimeError("Cap was not grasped by both fingertips")

        cap_position, _ = self.pose("cap")
        q_lift = self.solve_held(
            "cap", np.array([*cap_position[:2], 0.90]), CAP_UP,
            np.array([-0.581, -0.820, 0.650, 0.714, -1.431]),
        )
        self.move("cap lift", q_lift, 3.0, CAP_GRIP, "cap")
        if self.data.body("cap").xpos[2] < 0.88 or not self.pad_contacts("cap"):
            raise RuntimeError("Cap slipped during lift")

        marker_position, _ = self.pose("marker")
        q_above = self.solve_held(
            "cap", np.array([*marker_position[:2], 0.92]), CAP_UP,
            np.array([-0.217, -0.337, 0.301, 0.406, -1.454]),
        )
        self.move("cap transfer", q_above, 4.0, CAP_GRIP, "cap")
        if self.data.body("cap").xpos[2] < 0.89 or not self.pad_contacts("cap"):
            raise RuntimeError("Cap slipped during transfer")

        marker_position, _ = self.pose("marker")
        q_align = self.solve_held(
            "cap", np.array([*marker_position[:2], 0.915]), CAP_UP,
            self.data.qpos[self.qadr],
        )
        self.move("cap align", q_align, 1.5, CAP_GRIP, "cap")
        for height in (0.900, 0.890, 0.883):
            marker_position, _ = self.pose("marker")
            q_lower = self.solve_held(
                "cap", np.array([*marker_position[:2], height]), CAP_UP,
                self.data.qpos[self.qadr],
            )
            self.move("cap lower", q_lower, 1.5, CAP_GRIP, "cap")

        self.move("cap release", self.data.qpos[self.qadr].copy(), 1.0, GRIP_OPEN, "cap")
        self.move("cap retract", q_align, 2.0, GRIP_OPEN, "cap")
        self.step(1000)
        cap_position, cap_rotation = self.pose("cap")
        marker_position, marker_rotation = self.pose("marker")
        cap_contacts_marker = any(
            {self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]}
            == {self.model.body("cap").id, self.marker}
            for c in self.data.contact
        )
        if not (
            np.linalg.norm(cap_position[:2] - marker_position[:2]) < 0.002
            and 0.065 < cap_position[2] - marker_position[2] < 0.075
            and cap_rotation[:, 2] @ CAP_UP > 0.995
            and marker_rotation[:, 2] @ MARKER_DOWN > 0.99
            and cap_contacts_marker
        ):
            raise RuntimeError(
                f"Cap did not remain seated: cap {cap_position}, marker {marker_position}"
            )
        print("Success: cap seated on marker in the holder")

    def run(self, hole_x=2, hole_y=2, marker_only=False):
        hole = np.array([0.07 + 0.014 * hole_x, 0.036 + 0.014 * hole_y])
        self.data.ctrl[:] = 0
        self.data.ctrl[self.grip_actuator] = GRIP_OPEN
        self.step(300)
        initial, _ = self.pose("marker")

        pick = np.array([initial[0], initial[1], initial[2] + 0.10219])
        q_pick = self.solve_gripper(
            pick, PICK_ROTATION, np.array([0.47, 0.33, 0.05, 1.19, 2.09])
        )
        q_above_pick = self.solve_gripper(
            pick + [0, 0, 0.07], PICK_ROTATION, q_pick
        )
        self.move("approach", q_above_pick, 3.0, GRIP_OPEN)
        self.move("descend", q_pick, 2.0, GRIP_OPEN)
        self.move("grip", q_pick, 1.0, GRIP_CLOSED)
        self.move("lift", q_above_pick, 2.0, GRIP_CLOSED)
        if self.data.body("marker").xpos[2] < initial[2] + 0.06 or not self.pad_contacts("marker"):
            raise RuntimeError("Marker was not lifted in both fingertips")

        turn_position = np.array([initial[0] + 0.005, initial[1], 0.92])
        q_turn = self.solve_held(
            "marker", turn_position, MARKER_DOWN,
            np.array([0.474, -1.339, 1.369, -0.027, -1.524]),
        )
        self.move("turn up", q_turn, 4.0, GRIP_CLOSED)
        q_above_hole = self.solve_held(
            "marker", np.array([*hole, 0.92]), MARKER_DOWN,
            np.array([-0.216, -0.357, 0.788, -0.380, -1.518]),
        )
        self.move("transfer", q_above_hole, 4.0, GRIP_CLOSED)
        if self.data.body("marker").xpos[2] < 0.88 or not self.pad_contacts("marker"):
            raise RuntimeError("Marker slipped during transfer")

        q_align = self.solve_held(
            "marker", np.array([*hole, 0.915]), MARKER_DOWN, self.data.qpos[self.qadr]
        )
        self.move("align", q_align, 1.5, GRIP_CLOSED)
        position, rotation = self.pose("marker")
        if np.linalg.norm(position[:2] - hole) > 0.003 or rotation[:, 2] @ MARKER_DOWN < 0.99:
            raise RuntimeError("Marker is not aligned over the hole")

        seated = False
        for height in (0.902, 0.892, 0.882, 0.872, 0.862, 0.852, 0.842, 0.832, 0.822, 0.815):
            q_insert = self.solve_held(
                "marker", np.array([*hole, height]), MARKER_DOWN, self.data.qpos[self.qadr]
            )
            self.move("insert", q_insert, 1.5, GRIP_CLOSED)
            position, rotation = self.pose("marker")
            if position[2] < 0.83 and np.linalg.norm(position[:2] - hole) < 0.002:
                seated = True
                break
            if np.linalg.norm(position[:2] - hole) > 0.005:
                raise RuntimeError("Marker moved outside the selected hole")
        if not seated:
            raise RuntimeError("Marker did not seat in the holder")

        self.move("release", self.data.qpos[self.qadr].copy(), 1.0, GRIP_OPEN)
        self.step(500)
        self.move("retract", q_above_hole, 2.0, GRIP_OPEN)
        position, rotation = self.pose("marker")
        if not (
            np.linalg.norm(position[:2] - hole) < 0.002
            and 0.813 < position[2] < 0.816
            and rotation[:, 2] @ MARKER_DOWN > 0.99
        ):
            raise RuntimeError(f"Marker did not remain in the hole: {position}")
        print(f"Success: marker seated in holder hole ({hole_x}, {hole_y})")
        if not marker_only:
            self.cap_marker()
        if self.viewer is not None:
            print("Close the viewer window when finished inspecting the result.")
            while self.viewer.is_running():
                self.viewer.sync()
                time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true", help="show the animated MuJoCo viewer")
    parser.add_argument("--hole-x", type=int, choices=range(6), default=2)
    parser.add_argument("--hole-y", type=int, choices=range(5), default=2)
    parser.add_argument("--marker-only", action="store_true", help="stop after placing the marker")
    args = parser.parse_args()
    task = PickAndPlace()
    if args.view:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(task.model, task.data) as viewer:
            task.viewer = viewer
            task.run(args.hole_x, args.hole_y, args.marker_only)
    else:
        task.run(args.hole_x, args.hole_y, args.marker_only)


if __name__ == "__main__":
    main()
