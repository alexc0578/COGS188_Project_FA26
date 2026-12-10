"""Pick the staged marker, place it in the SO-101 base socket, then cap it with IK.

Headless: .venv/bin/python scripts/ik_task.py
Animated on macOS: .venv/bin/mjpython scripts/ik_task.py --view
Targets are read from the current scene, including the rotated holder.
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
CAP_GRIP = -0.13
GRIP_OPEN = 0.30
MARKER_DOWN = np.array([0.0, 0.0, -1.0])  # Marker +Z points down; tip points up.
CAP_UP = np.array([0.0, 0.0, 1.0])  # The cap opening faces down.
# Image up follows the table's +Y direction, including when looking down.
# The equivalent 180-degree grasp puts the wrist camera on the inverted side.
PICK_ROTATION = np.eye(3)
CAMERA_UP_MIN = 0.15


class PickAndPlace:
    def __init__(self, viewer=None):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.viewer = viewer
        self.gripper = self.model.body("robot_gripper").id
        self.marker = self.model.body("marker").id
        self.camera = self.model.camera("robot_wrist_camera").id
        self._camera_trial = mujoco.MjData(self.model)
        self.qadr = np.array([self.model.joint(name).qposadr[0] for name in ARM_JOINTS])
        self.dadr = np.array([self.model.joint(name).dofadr[0] for name in ARM_JOINTS])
        self.actuators = np.array([self.model.actuator(name).id for name in ARM_JOINTS])
        self.grip_actuator = self.model.actuator("robot_gripper").id
        self.limits = np.array([self.model.joint(name).range for name in ARM_JOINTS])
        mujoco.mj_forward(self.model, self.data)
        # Begin low and behind the objects rather than settling from the tall
        # zero-joint pose. Keep the fingertips clear of the tabletop.
        mount = self.data.body("robot_mount").xpos.copy()
        rest = self._solve_gripper(
            mount + [0, 0.16, 0.14], PICK_ROTATION,
            np.array([0, -0.6, 0.8, 1.35, -1.5]),
        )
        self.data.qpos[self.qadr] = rest
        self.data.ctrl[self.actuators] = rest
        grip_address = self.model.joint("robot_gripper").qposadr[0]
        self.data.qpos[grip_address] = GRIP_OPEN
        self.data.ctrl[self.grip_actuator] = GRIP_OPEN
        mujoco.mj_forward(self.model, self.data)
        self.check_camera("starting pose")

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

    def camera_upright(self, data):
        """Positive table +Y stays toward the top of the wrist-camera image."""
        return float(data.cam_xmat[self.camera].reshape(3, 3)[1, 1])

    def check_camera(self, stage):
        score = self.camera_upright(self.data)
        if score < CAMERA_UP_MIN:
            raise RuntimeError(f"{stage}: wrist camera inverted or sideways (up={score:.3f})")

    def check_path(self, target, stage):
        """Check intermediate commanded poses before executing joint interpolation."""
        start = self.data.ctrl[self.actuators].copy()
        trial = self._camera_trial
        # At most one degree between checks, with a minimum of 32 intervals.
        count = max(32, int(np.ceil(np.max(np.abs(target - start)) / np.deg2rad(1))))
        for phase in np.linspace(0, 1, count + 1):
            trial.qpos[self.qadr] = start + phase * (target - start)
            mujoco.mj_forward(self.model, trial)
            if self.camera_upright(trial) < CAMERA_UP_MIN:
                raise RuntimeError(f"{stage}: no upright-camera joint path to target")

    def _choose_solution(self, solve, seed, stage):
        """Prefer the preceding branch; retry nearby branches if IK or camera checks fail."""
        seeds = [np.array(seed, copy=True), self.data.qpos[self.qadr].copy()]
        for roll in (-1.5, -0.8):
            candidate = seeds[0].copy()
            candidate[-1] = roll
            seeds.append(candidate)
        errors = []
        for candidate in seeds:
            try:
                result = solve(candidate)
                self.check_path(result, stage)
                return result
            except RuntimeError as error:
                errors.append(str(error))
        raise RuntimeError(f"{stage}: no reachable upright-camera solution; {errors[-1]}")

    def solve_gripper(self, target, rotation, seed):
        # Parallel fingers admit two symmetric grasp orientations. Keep the
        # camera-side solution and use the other only if its entire path is upright.
        errors = []
        for orientation in (rotation, rotation @ np.diag([-1., -1., 1.])):
            try:
                return self._choose_solution(
                    lambda q: self._solve_gripper(target, orientation, q), seed, "gripper IK"
                )
            except RuntimeError as error:
                errors.append(str(error))
        raise RuntimeError("; ".join(errors))

    def _solve_gripper(self, target, rotation, seed):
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
        return self._choose_solution(
            lambda q: self._solve_held(name, target, axis_goal, q), seed, f"{name} IK"
        )

    def _solve_held(self, name, target, axis_goal, seed):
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
                trial.qpos[self.qadr] + np.clip(0.3 * change, -0.15, 0.15),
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
            self.check_camera("settling")
            if self.viewer is not None and index % 10 == 0:
                if not self.viewer.is_running():
                    raise RuntimeError("Viewer closed before the sequence finished")
                self.viewer.sync()
                time.sleep(10 * self.model.opt.timestep)

    def move(self, name, target, seconds, grip, tracked="marker"):
        self.check_path(target, name)
        count = round(seconds / self.model.opt.timestep)
        start = self.data.ctrl[self.actuators].copy()
        grip_start = self.data.ctrl[self.grip_actuator]
        for index in range(count):
            phase = (index + 1) / count
            blend = phase * phase * (3 - 2 * phase)
            self.data.ctrl[self.actuators] = start + blend * (target - start)
            self.data.ctrl[self.grip_actuator] = grip_start + blend * (grip - grip_start)
            mujoco.mj_step(self.model, self.data)
            self.check_camera(name)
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
        """Grasp the horizontal cap from above, lift it, and seat it on the marker tip."""
        current_position, current_rotation = self.pose("robot_gripper")
        q_clear = self.solve_gripper(
            current_position + [0, 0, 0.08], current_rotation,
            self.data.qpos[self.qadr].copy(),
        )
        self.move("clear marker", q_clear, 2.0, GRIP_OPEN)
        cap_position, _ = self.pose("cap")
        grip_position = cap_position + np.array([0, 0, 0.095])
        q_grip = self.solve_gripper(
            grip_position, PICK_ROTATION, self.data.qpos[self.qadr].copy()
        )
        q_pre = self.solve_gripper(
            grip_position + [0, 0, 0.07], PICK_ROTATION, q_grip
        )
        self.move("cap approach", q_pre, 3.0, GRIP_OPEN, "cap")
        self.move("cap descend", q_grip, 2.0, GRIP_OPEN, "cap")
        self.move("cap grip", q_grip, 1.0, CAP_GRIP, "cap")
        if not self.pad_contacts("cap"):
            raise RuntimeError("Cap was not grasped by both fingertips")
        self.move("cap lift", q_pre, 3.0, CAP_GRIP, "cap")
        if self.data.body("cap").xpos[2] < 0.81 or not self.pad_contacts("cap"):
            raise RuntimeError("Cap slipped during lift")
        cap_position, _ = self.pose("cap")
        q_turn = self.solve_held(
            "cap", np.array([*cap_position[:2], 0.93]), CAP_UP,
            self.data.qpos[self.qadr].copy(),
        )
        self.move("cap turn", q_turn, 3.0, CAP_GRIP, "cap")

        marker_position, _ = self.pose("marker")
        q_above = self.solve_held(
            "cap", np.array([*marker_position[:2], marker_position[2] + 0.105]), CAP_UP,
            self.data.qpos[self.qadr],
        )
        self.move("cap transfer", q_above, 4.0, CAP_GRIP, "cap")
        if self.data.body("cap").xpos[2] < marker_position[2] + 0.09 or not self.pad_contacts("cap"):
            raise RuntimeError("Cap slipped during transfer")

        marker_position, _ = self.pose("marker")
        q_align = self.solve_held(
            "cap", np.array([*marker_position[:2], marker_position[2] + 0.100]), CAP_UP,
            self.data.qpos[self.qadr],
        )
        self.move("cap align", q_align, 1.5, CAP_GRIP, "cap")
        for offset in (0.086, 0.078, 0.070):
            marker_position, _ = self.pose("marker")
            q_lower = self.solve_held(
                "cap", np.array([*marker_position[:2], marker_position[2] + offset]), CAP_UP,
                self.data.qpos[self.qadr],
            )
            self.move("cap lower", q_lower, 1.5, CAP_GRIP, "cap")

        self.move("cap release", self.data.qpos[self.qadr].copy(), 1.0, GRIP_OPEN, "cap")
        self.move("cap retract", q_align, 2.0, GRIP_OPEN, "cap")
        self.step(1000)
        cap_position, cap_rotation = self.pose("cap")
        marker_position, marker_rotation = self.pose("marker")
        marker_up = -marker_rotation[:, 2]
        relative = cap_position - marker_position
        seated_depth = float(relative @ marker_up)
        lateral_offset = np.linalg.norm(relative - seated_depth * marker_up)
        cap_contacts_marker = any(
            {self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]}
            == {self.model.body("cap").id, self.marker}
            for c in self.data.contact
        )
        if not (
            lateral_offset < 0.002
            and 0.065 < seated_depth < 0.075
            and cap_rotation[:, 2] @ marker_up > 0.995
            and marker_rotation[:, 2] @ MARKER_DOWN > 0.99
            and cap_contacts_marker
        ):
            raise RuntimeError(
                f"Cap did not remain seated: cap {cap_position}, marker {marker_position}"
            )
        print("Success: cap seated on marker in the SO-101 base")

    def run(self, marker_only=False):
        mujoco.mj_forward(self.model, self.data)
        holder_position, holder_rotation = self.pose("holder")
        hole = (holder_position + holder_rotation @ np.array([-0.00625, 0, 0]))[:2]
        self.data.ctrl[self.actuators] = self.data.qpos[self.qadr]
        self.data.ctrl[self.grip_actuator] = GRIP_OPEN
        self.step(300)
        initial, _ = self.pose("marker")

        pick = np.array([initial[0], initial[1], initial[2] + 0.10219])
        q_pick = self.solve_gripper(
            pick, PICK_ROTATION, np.array([0.20, 0.33, 0.05, 1.19, -1.32])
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
            self.data.qpos[self.qadr].copy(),
        )
        self.move("turn up", q_turn, 4.0, GRIP_CLOSED)
        q_above_hole = self.solve_held(
            "marker", np.array([*hole, 0.92]), MARKER_DOWN,
            self.data.qpos[self.qadr].copy(),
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
        for height in (0.902, 0.892, 0.882, 0.872, 0.862):
            q_insert = self.solve_held(
                "marker", np.array([*hole, height]), MARKER_DOWN, self.data.qpos[self.qadr]
            )
            self.move("insert", q_insert, 1.5, GRIP_CLOSED)
            position, rotation = self.pose("marker")
            if position[2] < 0.89 and np.linalg.norm(position[:2] - hole) < 0.002:
                seated = True
                break
            if np.linalg.norm(position[:2] - hole) > 0.005:
                raise RuntimeError("Marker moved outside the selected hole")
        if not seated:
            raise RuntimeError("Marker did not seat in the holder")

        self.move("release", self.data.qpos[self.qadr].copy(), 1.0, GRIP_OPEN)
        self.step(500)
        self.move("retract", q_above_hole, 2.0, GRIP_OPEN)
        self.step(2500)
        position, rotation = self.pose("marker")
        if not (
            np.linalg.norm(position[:2] - hole) < 0.002
            and 0.855 < position[2] < 0.870
            and rotation[:, 2] @ MARKER_DOWN > 0.99
        ):
            raise RuntimeError(f"Marker did not remain in the hole: {position}")
        print("Success: marker seated in SO-101 base socket")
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
    parser.add_argument("--marker-only", action="store_true", help="stop after placing the marker")
    args = parser.parse_args()
    task = PickAndPlace()
    if args.view:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(task.model, task.data) as viewer:
            task.viewer = viewer
            task.run(args.marker_only)
    else:
        task.run(args.marker_only)


if __name__ == "__main__":
    main()
