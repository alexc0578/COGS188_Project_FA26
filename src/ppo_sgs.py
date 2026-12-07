"""Train or evaluate PPO + subgoal-guided shaping (SGS) for capping a marker.

Episodes can begin with the marker on the table or upright in the holder.
Tabletop starts add pickup and holder-placement stages before cap placement.

The environment exposes only a 61-float state vector and six bounded joint
targets.  No IK, scripted motions, or privileged future state are used by the
policy.  SGS supplies phase-local targets and a potential-based dense signal so
PPO gets useful learning feedback before the rare final placement succeeds.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import asdict, dataclass, replace
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal, NamedTuple

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

try:
    import torch
    from torch import Tensor, nn
    from torch.distributions import Normal
except ModuleNotFoundError:  # Keep --check-scene useful before installing torch.
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]
    nn = None  # type: ignore[assignment]
    Normal = Any  # type: ignore[misc,assignment]


ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "envs" / "pen_cap_scene.xml"
OUTPUT_DIR = ROOT / "outputs" / "ppo_sgs"
ACTUATOR_NAMES = (
    "robot_shoulder_pan",
    "robot_shoulder_lift",
    "robot_elbow_flex",
    "robot_wrist_flex",
    "robot_wrist_roll",
    "robot_gripper",
)
EE_SITE_NAME = "robot_gripperframe"
CAP_BODY_NAME = "cap"
MARKER_BODY_NAME = "marker"
PAD_GEOM_NAMES = ("robot_fixed_finger_pad", "robot_moving_finger_pad")

# World-coordinate constants measured from the scene and the reference script.
# The cap's mouth is approximately 26 mm along local -Z, while the marker tip
# is approximately 59 mm along local -Z.  The body centres are 70 mm apart
# when the cap is seated in scripts/pick_and_place.py.
CAP_MOUTH_OFFSET = 0.026
MARKER_TIP_OFFSET = 0.059
SEATED_CAP_CENTER_OFFSET = 0.070
MARKER_HOLE_POSITION = np.array([0.098, 0.064, 0.8145], dtype=np.float64)
MARKER_DOWN_QUAT = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
UP = np.array([0.0, 0.0, 1.0])
MARKER_HOLE_HOVER = np.array([*MARKER_HOLE_POSITION[:2], 0.92])
MARKER_RELEASE_POSITION = np.array([*MARKER_HOLE_POSITION[:2], 0.829])
MarkerStart = Literal["mixed", "holder", "table"]

OBS_DIM = 61
ACTION_DIM = len(ACTUATOR_NAMES)
OBSERVATION_VERSION = 1


class Phase(IntEnum):
    """SGS stages for placing the marker and cap."""

    APPROACH_CAP = 0
    GRASP_CAP = 1
    ALIGN_WITH_MARKER = 2
    INSERT_CAP = 3
    APPROACH_MARKER = 4
    GRASP_MARKER = 5
    ALIGN_MARKER_WITH_HOLDER = 6
    INSERT_MARKER = 7


CAP_PHASE_COUNT = int(Phase.APPROACH_MARKER)


@dataclass(frozen=True)
class AssignmentConfig:
    """All simulation, PPO, and SGS settings saved inside each checkpoint."""

    seed: int = 7
    control_dt: float = 0.04
    episode_steps: int = 300
    rollout_steps: int = 4_096
    updates: int = 500
    epochs_per_update: int = 10
    minibatch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.002
    learning_rate: float = 3e-4
    max_grad_norm: float = 0.5
    target_kl: float = 0.03

    # SGS geometry.  These are deliberately conservative starting points and
    # belong in an experiment log if changed.
    grasp_distance: float = 0.025
    align_distance: float = 0.012
    insert_distance: float = 0.010
    success_distance: float = 0.008
    success_alignment_cos: float = 0.95
    success_hold_steps: int = 5
    cap_xy_jitter: float = 0.004
    marker_start: MarkerStart = "mixed"
    marker_xy_jitter: float = 0.010
    marker_placement_steps: int = 300


@dataclass(frozen=True)
class Subgoal:
    """The phase-local controlled-point target used by SGS.

    In approach/grasp phases, ``target_position`` refers to the gripper frame.
    In align/insert phases it refers to the centre of the object being placed.
    """

    phase: Phase
    target_position: np.ndarray
    target_axis: np.ndarray
    gripper_closed: bool


class RolloutBatch(NamedTuple):
    """A flattened, on-policy batch. ``dones`` means true terminal only."""

    observations: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    values: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray


def require_torch() -> None:
    """Raise a clear install error only when a neural-network command is used."""

    if torch is None:
        raise RuntimeError("Training requires PyTorch. Run `uv sync` first.")


def unit(vector: np.ndarray, *, eps: float = 1e-8) -> np.ndarray:
    """Return a safe unit vector, including for degenerate contact geometry."""

    norm = float(np.linalg.norm(vector))
    return np.zeros_like(vector) if norm < eps else vector / norm


def rotation_6d(rotation: np.ndarray) -> np.ndarray:
    """First two world-frame columns of a rotation matrix (continuous 6D pose)."""

    return np.concatenate((rotation[:, 0], rotation[:, 1]))


class PenCapEnv(gym.Env[np.ndarray, np.ndarray]):
    """Gymnasium environment for learning to place and cap a marker.

    An action is six normalized values in ``[-1, 1]``.  MuJoCo position
    actuators convert them to their XML ``ctrlrange`` values; low gripper
    control closes this scene's fingers and high control opens them.

    The 61-element observation is intentionally state based rather than image
    based: six joint positions, six joint velocities, gripper/cap/marker poses
    and velocities, two task-relative vectors, and four SGS phase features.
    The active slot is +1 for cap stages and -1 for marker stages. World
    distances are divided by 0.35 m and velocities by fixed physical scales,
    so a network sees roughly order-one features without looking at future data.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 25}

    def __init__(self, config: AssignmentConfig, render_mode: str | None = None):
        super().__init__()
        if config.marker_start not in ("mixed", "holder", "table"):
            raise ValueError(f"Unknown marker start: {config.marker_start!r}")
        self.config = config
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self._renderer: mujoco.Renderer | None = None
        self._viewer: Any | None = None
        self._elapsed_steps = 0
        self._success_steps = 0
        self._episode_return = 0.0
        self._episode_phase_counts = np.zeros(len(Phase), dtype=np.int64)
        self.marker_start: Literal["holder", "table"] = "holder"
        self.episode_step_limit = config.episode_steps
        self.last_rollout_metrics: dict[str, list[float]] = {
            "returns": [], "lengths": [], "successes": []
        }
        self.phase = Phase.APPROACH_CAP

        self._actuator_ids = np.asarray(
            [self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in ACTUATOR_NAMES]
        )
        self._joint_ids = self.model.actuator_trnid[self._actuator_ids, 0].copy()
        self._joint_qpos_adrs = self.model.jnt_qposadr[self._joint_ids].copy()
        self._joint_dof_adrs = self.model.jnt_dofadr[self._joint_ids].copy()
        self._ee_site_id = self._id(mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)
        self._cap_body_id = self._id(mujoco.mjtObj.mjOBJ_BODY, CAP_BODY_NAME)
        self._marker_body_id = self._id(mujoco.mjtObj.mjOBJ_BODY, MARKER_BODY_NAME)
        self._cap_qpos_adr = int(self.model.jnt_qposadr[self.model.joint("cap_free").id])
        self._marker_qpos_adr = int(
            self.model.jnt_qposadr[self.model.joint("marker_free").id]
        )
        self._cap_dof_adr = int(self.model.jnt_dofadr[self.model.joint("cap_free").id])
        self._marker_dof_adr = int(
            self.model.jnt_dofadr[self.model.joint("marker_free").id]
        )
        self._pad_geom_ids = {
            self._id(mujoco.mjtObj.mjOBJ_GEOM, name) for name in PAD_GEOM_NAMES
        }
        self._ctrl_low = self.model.actuator_ctrlrange[self._actuator_ids, 0].copy()
        self._ctrl_high = self.model.actuator_ctrlrange[self._actuator_ids, 1].copy()
        self._n_substeps = max(1, round(config.control_dt / self.model.opt.timestep))

        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

    def _id(self, object_type: mujoco.mjtObj, name: str) -> int:
        object_id = mujoco.mj_name2id(self.model, object_type, name)
        if object_id < 0:
            raise ValueError(f"Required MuJoCo name not found: {name!r}")
        return object_id

    def _body_pose_and_velocity(self, body_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World position, quaternion, and spatial velocity (angular, linear)."""

        velocity = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 0
        )
        return self.data.xpos[body_id].copy(), self.data.xquat[body_id].copy(), velocity

    def _rotation(self, body_id: int) -> np.ndarray:
        return self.data.xmat[body_id].reshape(3, 3).copy()

    def _cap_axis(self) -> np.ndarray:
        return unit(self._rotation(self._cap_body_id)[:, 2])

    def _marker_axis(self) -> np.ndarray:
        return unit(self._rotation(self._marker_body_id)[:, 2])

    def _cap_mouth_position(self) -> np.ndarray:
        return self.data.xpos[self._cap_body_id] - CAP_MOUTH_OFFSET * self._cap_axis()

    def _marker_tip_position(self) -> np.ndarray:
        return self.data.xpos[self._marker_body_id] - MARKER_TIP_OFFSET * self._marker_axis()

    def _seated_cap_position(self) -> np.ndarray:
        # Marker local +Z points downward when correctly seated, so local -Z
        # points upward.  This works even if small reset orientation noise is added.
        return self.data.xpos[self._marker_body_id] - SEATED_CAP_CENTER_OFFSET * self._marker_axis()

    def _observation(self) -> np.ndarray:
        """Build the documented, finite 61-D policy state without raw offsets."""

        position_scale = 0.35
        linear_velocity_scale = 2.0
        angular_velocity_scale = 12.0
        joint_scales = np.maximum(np.maximum(np.abs(self._ctrl_low), np.abs(self._ctrl_high)), 0.1)
        joint_positions = self.data.qpos[self._joint_qpos_adrs] / joint_scales
        joint_velocities = self.data.qvel[self._joint_dof_adrs] / 8.0
        ee_position = self.data.site_xpos[self._ee_site_id].copy()
        ee_rotation = self.data.site_xmat[self._ee_site_id].reshape(3, 3).copy()
        cap_position, _, cap_velocity = self._body_pose_and_velocity(self._cap_body_id)
        marker_position, _, marker_velocity = self._body_pose_and_velocity(self._marker_body_id)
        # MuJoCo returns angular then linear; observation documents linear then angular.
        cap_velocity = np.r_[cap_velocity[3:] / linear_velocity_scale, cap_velocity[:3] / angular_velocity_scale]
        marker_velocity = np.r_[
            marker_velocity[3:] / linear_velocity_scale,
            marker_velocity[:3] / angular_velocity_scale,
        ]
        phase = np.zeros(CAP_PHASE_COUNT, dtype=np.float64)
        phase[int(self.phase) % CAP_PHASE_COUNT] = (
            -1.0 if self.phase >= Phase.APPROACH_MARKER else 1.0
        )
        observation = np.concatenate(
            (
                joint_positions,
                joint_velocities,
                ee_position / position_scale,
                rotation_6d(ee_rotation),
                cap_position / position_scale,
                rotation_6d(self._rotation(self._cap_body_id)),
                cap_velocity,
                marker_position / position_scale,
                rotation_6d(self._rotation(self._marker_body_id)),
                marker_velocity,
                (cap_position - ee_position) / position_scale,
                (self._marker_tip_position() - self._cap_mouth_position()) / position_scale,
                phase,
            )
        ).astype(np.float32)
        if observation.shape != (OBS_DIM,) or not np.isfinite(observation).all():
            raise RuntimeError(f"Invalid observation: shape={observation.shape}, finite={np.isfinite(observation).all()}")
        return observation

    def _set_normalized_action(self, action: np.ndarray) -> None:
        """Map policy actions from ``[-1, 1]`` into XML position-control limits."""

        clipped = np.clip(action, -1.0, 1.0)
        controls = self._ctrl_low + 0.5 * (clipped + 1.0) * (self._ctrl_high - self._ctrl_low)
        self.data.ctrl[self._actuator_ids] = controls

    def _set_free_body(self, qpos_adr: int, dof_adr: int, position: np.ndarray, quat: np.ndarray) -> None:
        self.data.qpos[qpos_adr : qpos_adr + 3] = position
        self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = quat
        self.data.qvel[dof_adr : dof_adr + 6] = 0.0

    def _randomize_reset(self) -> None:
        """Stage the unassembled objects for the selected starting pose."""

        cap_position = np.array([0.005, 0.130, 0.776], dtype=np.float64)
        cap_position[:2] += self.np_random.uniform(
            -self.config.cap_xy_jitter, self.config.cap_xy_jitter, size=2
        )
        yaw = float(self.np_random.uniform(-0.15, 0.15))
        cap_quat = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        self._set_free_body(self._cap_qpos_adr, self._cap_dof_adr, cap_position, cap_quat)
        if self.marker_start == "holder":
            self._set_free_body(
                self._marker_qpos_adr,
                self._marker_dof_adr,
                MARKER_HOLE_POSITION,
                MARKER_DOWN_QUAT,
            )
        else:
            # mj_resetData restores the scene's horizontal tabletop marker.
            start_xy = slice(self._marker_qpos_adr, self._marker_qpos_adr + 2)
            self.data.qpos[start_xy] += self.np_random.uniform(
                -self.config.marker_xy_jitter, self.config.marker_xy_jitter, size=2
            )
        # Prevent a large initial position-servo impulse.  The gripper starts open.
        self.data.ctrl[self._actuator_ids] = self.data.qpos[self._joint_qpos_adrs]
        self.data.ctrl[self._actuator_ids[-1]] = self._ctrl_high[-1]
        mujoco.mj_forward(self.model, self.data)

    def _contacting_pads(self, body_id: int) -> set[int]:
        contacted_pads: set[int] = set()
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            bodies = {
                int(self.model.geom_bodyid[contact.geom1]),
                int(self.model.geom_bodyid[contact.geom2]),
            }
            if body_id not in bodies:
                continue
            contacted_pads.update({contact.geom1, contact.geom2}.intersection(self._pad_geom_ids))
        return contacted_pads

    def _cap_is_grasped(self) -> bool:
        return self._contacting_pads(self._cap_body_id) == self._pad_geom_ids

    def _cap_touches_marker(self) -> bool:
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            bodies = {
                int(self.model.geom_bodyid[contact.geom1]),
                int(self.model.geom_bodyid[contact.geom2]),
            }
            if bodies == {self._cap_body_id, self._marker_body_id}:
                return True
        return False

    def _marker_is_seated(self) -> bool:
        offset = self.data.xpos[self._marker_body_id] - MARKER_HOLE_POSITION
        return bool(
            np.linalg.norm(offset[:2]) < 0.005
            and abs(offset[2]) < 0.005
            and self._marker_axis() @ (-UP) > 0.98
        )

    def _choose_marker_subgoal(self) -> Subgoal | None:
        marker_position = self.data.xpos[self._marker_body_id]
        marker_axis = self._marker_axis()
        # The gripper site sits just above and to the side of the barrel
        # during the top-down pickup in the reference demonstration.
        pickup = marker_position + 0.004 * UP - 0.008 * unit(np.cross(UP, marker_axis))
        hover = pickup + 0.040 * UP
        if self.phase == Phase.APPROACH_MARKER:
            ee_position = self.data.site_xpos[self._ee_site_id]
            if np.linalg.norm(ee_position - hover) >= self.config.grasp_distance:
                return Subgoal(self.phase, hover, marker_axis, False)
            self.phase = Phase.GRASP_MARKER
        if self.phase == Phase.GRASP_MARKER:
            if self._contacting_pads(self._marker_body_id) != self._pad_geom_ids:
                return Subgoal(self.phase, pickup, marker_axis, True)
            self.phase = Phase.ALIGN_MARKER_WITH_HOLDER
        if self.phase == Phase.ALIGN_MARKER_WITH_HOLDER:
            aligned = marker_axis @ (-UP) > 0.99
            if not aligned or np.linalg.norm(marker_position - MARKER_HOLE_HOVER) >= self.config.align_distance:
                return Subgoal(self.phase, MARKER_HOLE_HOVER, -UP, True)
            self.phase = Phase.INSERT_MARKER
        if self._marker_is_seated() and not self._contacting_pads(self._marker_body_id):
            self.phase = Phase.APPROACH_CAP
            return None
        # Once the barrel is inside the hole, release it to settle onto the floor.
        offset = marker_position - MARKER_HOLE_POSITION
        ready_to_release = (
            np.linalg.norm(offset[:2]) < 0.003
            and -0.005 < offset[2] < 0.016
            and marker_axis @ (-UP) > 0.99
        )
        return Subgoal(self.phase, MARKER_RELEASE_POSITION, -UP, not ready_to_release)

    def choose_subgoal(self) -> Subgoal:
        """Advance the SGS stages using current simulation state."""

        if self.phase >= Phase.APPROACH_MARKER:
            marker_subgoal = self._choose_marker_subgoal()
            if marker_subgoal is not None:
                return marker_subgoal

        ee_position = self.data.site_xpos[self._ee_site_id]
        cap_position = self.data.xpos[self._cap_body_id]
        marker_position = self.data.xpos[self._marker_body_id]
        cap_axis = self._cap_axis()
        marker_axis = self._marker_axis()
        desired_cap = self._seated_cap_position()
        horizontal_error = float(np.linalg.norm((cap_position - marker_position)[:2]))
        cap_is_upright = float(cap_axis @ (-marker_axis)) > 0.92

        hover_position = cap_position + cap_axis * 0.040
        if self.phase == Phase.APPROACH_CAP and np.linalg.norm(ee_position - hover_position) < self.config.grasp_distance:
            self.phase = Phase.GRASP_CAP
        if self.phase == Phase.GRASP_CAP and self._cap_is_grasped():
            self.phase = Phase.ALIGN_WITH_MARKER
        if self.phase == Phase.ALIGN_WITH_MARKER:
            sufficiently_high = cap_position[2] > desired_cap[2] + CAP_MOUTH_OFFSET
            if horizontal_error < self.config.align_distance and cap_is_upright and sufficiently_high:
                self.phase = Phase.INSERT_CAP

        if self.phase == Phase.APPROACH_CAP:
            # Hover 4 cm above the cap's closed end before descending.
            return Subgoal(self.phase, hover_position, cap_axis, False)
        if self.phase == Phase.GRASP_CAP:
            return Subgoal(self.phase, cap_position, cap_axis, True)
        if self.phase == Phase.ALIGN_WITH_MARKER:
            transfer_target = desired_cap + np.array([0.0, 0.0, 0.060])
            return Subgoal(self.phase, transfer_target, -marker_axis, True)
        return Subgoal(self.phase, desired_cap, -marker_axis, True)

    def _geometrically_seated(self) -> bool:
        cap_position = self.data.xpos[self._cap_body_id]
        marker_position = self.data.xpos[self._marker_body_id]
        relative = cap_position - marker_position
        cap_axis = self._cap_axis()
        marker_axis = self._marker_axis()
        vertical_offset = float(relative @ (-marker_axis))
        lateral = relative - vertical_offset * (-marker_axis)
        return bool(
            self._marker_is_seated()
            and np.linalg.norm(lateral) < self.config.success_distance
            and abs(vertical_offset - SEATED_CAP_CENTER_OFFSET) < 0.012
            and cap_axis @ (-marker_axis) > self.config.success_alignment_cos
            and self._cap_touches_marker()
        )

    def _is_success(self) -> bool:
        """Declare success only after a released cap remains seated for 0.2 s."""

        return self._success_steps >= self.config.success_hold_steps

    def _potential(self, subgoal: Subgoal) -> float:
        """Phase-local potential. Larger values mean closer to that phase target."""

        phase = subgoal.phase
        if phase in (Phase.APPROACH_CAP, Phase.GRASP_CAP, Phase.APPROACH_MARKER, Phase.GRASP_MARKER):
            point = self.data.site_xpos[self._ee_site_id]
            distance = np.linalg.norm(point - subgoal.target_position)
            alignment = 0.0
            if phase in (Phase.APPROACH_MARKER, Phase.GRASP_MARKER):
                rotation = self.data.site_xmat[self._ee_site_id].reshape(3, 3)
                alignment = 0.15 * (
                    rotation[:, 0] @ (-UP) + abs(rotation[:, 1] @ subgoal.target_axis)
                )
            return float(-distance / 0.10 + alignment)
        placing_marker = phase >= Phase.APPROACH_MARKER
        body_id = self._marker_body_id if placing_marker else self._cap_body_id
        axis = self._marker_axis() if placing_marker else self._cap_axis()
        distance = np.linalg.norm(self.data.xpos[body_id] - subgoal.target_position)
        alignment = float(np.clip(axis @ subgoal.target_axis, -1.0, 1.0))
        pads = self._contacting_pads(body_id)
        grasp = float(pads == self._pad_geom_ids) if subgoal.gripper_closed else float(not pads)
        return float(-distance / 0.12 + 0.25 * alignment + 0.10 * grasp)

    def _object_dropped(self) -> bool:
        return bool(min(self.data.xpos[self._cap_body_id, 2], self.data.xpos[self._marker_body_id, 2]) < 0.705)

    def compute_reward(
        self, previous_potential: float | None, subgoal: Subgoal
    ) -> tuple[float, float, dict[str, float]]:
        """Potential-based SGS reward plus sparse task success and safety terms."""

        potential = self._potential(subgoal)
        # A transition changes the target.  Its reward should not be dominated
        # by comparing two unlike potentials, so begin shaping afresh there.
        shaping = 0.0 if previous_potential is None else self.config.gamma * potential - previous_potential
        success_bonus = 20.0 if self._is_success() else 0.0
        failure_penalty = -2.0 if self._object_dropped() else 0.0
        reward = shaping + success_bonus + failure_penalty
        return float(reward), potential, {
            "reward_shaping": float(shaping),
            "reward_success": success_bonus,
            "reward_failure": failure_penalty,
            "potential": potential,
            "cap_grasped": float(self._cap_is_grasped()),
            "cap_seated": float(self._geometrically_seated()),
        }

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._elapsed_steps = 0
        self._success_steps = 0
        self._episode_return = 0.0
        self._episode_phase_counts.fill(0)
        marker_start = self.config.marker_start
        if marker_start == "mixed":
            marker_start = "table" if self.np_random.random() < 0.5 else "holder"
        self.marker_start = marker_start
        self.episode_step_limit = self.config.episode_steps
        if self.marker_start == "table":
            self.phase = Phase.APPROACH_MARKER
            self.episode_step_limit += self.config.marker_placement_steps
        else:
            self.phase = Phase.APPROACH_CAP
        mujoco.mj_resetData(self.model, self.data)
        self._randomize_reset()
        observation = self._observation()
        curriculum = "marker_on_table" if self.marker_start == "table" else "marker_preseated"
        return observation, {"phase": self.phase.name, "curriculum": curriculum, "marker_start": self.marker_start}

    def step(
        self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (ACTION_DIM,):
            raise ValueError(f"Expected action shape {(ACTION_DIM,)}, got {action.shape}.")
        if not np.isfinite(action).all():
            raise ValueError("Action contains NaN or infinity.")

        old_subgoal = self.choose_subgoal()
        old_phase = self.phase
        old_potential = self._potential(old_subgoal)
        self._set_normalized_action(action)
        for _ in range(self._n_substeps):
            mujoco.mj_step(self.model, self.data)
        self._elapsed_steps += 1
        subgoal = self.choose_subgoal()
        if self._geometrically_seated() and not self._cap_is_grasped():
            self._success_steps += 1
        else:
            self._success_steps = 0
        previous = old_potential if old_phase == self.phase else None
        reward, _, components = self.compute_reward(previous, subgoal)
        action_penalty = -0.001 * float(np.square(np.clip(action, -1.0, 1.0)).mean())
        reward += action_penalty
        components["reward_action"] = action_penalty
        components["success_hold_steps"] = float(self._success_steps)
        components["phase_index"] = float(int(self.phase))

        terminated = self._is_success() or self._object_dropped()
        truncated = self._elapsed_steps >= self.episode_step_limit
        self._episode_return += reward
        self._episode_phase_counts[int(self.phase)] += 1
        if terminated or truncated:
            self.last_rollout_metrics["returns"].append(self._episode_return)
            self.last_rollout_metrics["lengths"].append(float(self._elapsed_steps))
            self.last_rollout_metrics["successes"].append(float(self._is_success()))
        if self.render_mode == "human":
            self.render()
        info: dict[str, Any] = {
            "phase": self.phase.name,
            "is_success": self._is_success(),
            "phase_steps": self._episode_phase_counts.copy(),
            **components,
        }
        return self._observation(), float(reward), bool(terminated), bool(truncated), info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data, camera="overhead")
            return self._renderer.render()
        if self.render_mode == "human":
            import mujoco.viewer

            if self._viewer is None:
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None


class ActorCritic(nn.Module if nn is not None else object):
    """Two-head Gaussian actor-critic with tanh-bounded actions for PPO."""

    def __init__(self, observation_dim: int = OBS_DIM, action_dim: int = ACTION_DIM):
        require_torch()
        super().__init__()
        assert nn is not None
        self.actor = nn.Sequential(
            nn.Linear(observation_dim, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, action_dim)
        )
        self.critic = nn.Sequential(
            nn.Linear(observation_dim, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1)
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(layer: Any) -> None:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
            nn.init.constant_(layer.bias, 0.0)

    def distribution(self, observations: Tensor) -> Normal:
        mean = self.actor(observations)
        return Normal(mean, self.log_std.exp().expand_as(mean))

    def action_and_value(
        self, observations: Tensor, actions: Tensor | None = None, deterministic: bool = False
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        distribution = self.distribution(observations)
        if actions is None:
            raw_actions = distribution.mean if deterministic else distribution.rsample()
            actions = torch.tanh(raw_actions)
        else:
            bounded = torch.clamp(actions, -0.999999, 0.999999)
            raw_actions = 0.5 * (torch.log1p(bounded) - torch.log1p(-bounded))
        log_prob = (distribution.log_prob(raw_actions) - torch.log(1 - actions.square() + 1e-6)).sum(-1)
        entropy = distribution.entropy().sum(-1)
        value = self.critic(observations).squeeze(-1)
        return actions, log_prob, entropy, value


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute reverse-time GAE for one uninterrupted episode fragment.

    ``dones`` denotes only true terminal states.  At a time limit, callers pass
    the critic's value for the final observation as ``last_value``; this keeps
    timeout truncation bootstrapped instead of treating it as a task failure.
    """

    advantages = np.zeros_like(rewards, dtype=np.float32)
    next_value = float(last_value)
    gae = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        nonterminal = 1.0 - float(dones[index])
        delta = float(rewards[index]) + gamma * next_value * nonterminal - float(values[index])
        gae = delta + gamma * gae_lambda * nonterminal * gae
        advantages[index] = gae
        next_value = float(values[index])
    return advantages, advantages + values


def ppo_update(
    policy: ActorCritic, optimizer: Any, batch: RolloutBatch, config: AssignmentConfig
) -> dict[str, float]:
    """Run shuffled clipped-PPO epochs and return diagnostic loss statistics."""

    require_torch()
    device = next(policy.parameters()).device
    observations = torch.as_tensor(batch.observations, dtype=torch.float32, device=device)
    actions = torch.as_tensor(batch.actions, dtype=torch.float32, device=device)
    old_log_probs = torch.as_tensor(batch.log_probs, dtype=torch.float32, device=device)
    returns = torch.as_tensor(batch.returns, dtype=torch.float32, device=device)
    advantages = torch.as_tensor(batch.advantages, dtype=torch.float32, device=device)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    logs: dict[str, list[float]] = {key: [] for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")}
    count = len(batch.observations)
    for _ in range(config.epochs_per_update):
        indices = torch.randperm(count, device=device)
        stop_early = False
        for start in range(0, count, config.minibatch_size):
            mb = indices[start : start + config.minibatch_size]
            _, new_log_probs, entropy, values = policy.action_and_value(observations[mb], actions[mb])
            ratio = torch.exp(new_log_probs - old_log_probs[mb])
            unclipped = ratio * advantages[mb]
            clipped = torch.clamp(ratio, 1 - config.clip_ratio, 1 + config.clip_ratio) * advantages[mb]
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = 0.5 * (returns[mb] - values).square().mean()
            entropy_bonus = entropy.mean()
            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy_bonus
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PPO loss; inspect reward scales and observations.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimizer.step()
            approx_kl = (old_log_probs[mb] - new_log_probs).mean().item()
            logs["policy_loss"].append(policy_loss.item())
            logs["value_loss"].append(value_loss.item())
            logs["entropy"].append(entropy_bonus.item())
            logs["approx_kl"].append(approx_kl)
            logs["clip_fraction"].append(((ratio - 1.0).abs() > config.clip_ratio).float().mean().item())
            if approx_kl > config.target_kl:
                stop_early = True
                break
        if stop_early:
            break
    return {key: float(np.mean(values)) for key, values in logs.items()}


def _value_of(policy: ActorCritic, observation: np.ndarray) -> float:
    with torch.no_grad():
        tensor = torch.as_tensor(observation[None], dtype=torch.float32, device=next(policy.parameters()).device)
        return float(policy.action_and_value(tensor, deterministic=True)[3].item())


def collect_rollout(env: PenCapEnv, policy: ActorCritic, config: AssignmentConfig) -> RolloutBatch:
    """Collect exactly ``rollout_steps`` transitions and correctly segment GAE."""

    require_torch()
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    log_probs: list[float] = []
    rewards: list[float] = []
    dones: list[bool] = []
    values: list[float] = []
    advantages = np.zeros(config.rollout_steps, dtype=np.float32)
    returns = np.zeros(config.rollout_steps, dtype=np.float32)
    # Preserve an unfinished episode across PPO updates.  This avoids resetting
    # to the same seeded cap pose at the start of every collection call.
    observation = getattr(env, "_rollout_observation", None)
    if observation is None:
        observation, _ = env.reset(seed=config.seed)
    segment_start = 0
    for step in range(config.rollout_steps):
        with torch.no_grad():
            tensor = torch.as_tensor(observation[None], dtype=torch.float32, device=next(policy.parameters()).device)
            action_tensor, log_prob_tensor, _, value_tensor = policy.action_and_value(tensor)
        action = action_tensor.squeeze(0).cpu().numpy().astype(np.float32)
        next_observation, reward, terminated, truncated, _ = env.step(action)
        observations.append(observation)
        actions.append(action)
        log_probs.append(float(log_prob_tensor.item()))
        rewards.append(reward)
        dones.append(terminated)
        values.append(float(value_tensor.item()))
        observation = next_observation
        if terminated or truncated:
            final_value = 0.0 if terminated else _value_of(policy, observation)
            segment_adv, segment_ret = compute_gae(
                np.asarray(rewards[segment_start:], dtype=np.float32),
                np.asarray(values[segment_start:], dtype=np.float32),
                np.asarray(dones[segment_start:], dtype=np.bool_),
                final_value,
                config.gamma,
                config.gae_lambda,
            )
            advantages[segment_start : step + 1] = segment_adv
            returns[segment_start : step + 1] = segment_ret
            segment_start = step + 1
            observation, _ = env.reset()
    if segment_start < config.rollout_steps:
        segment_adv, segment_ret = compute_gae(
            np.asarray(rewards[segment_start:], dtype=np.float32),
            np.asarray(values[segment_start:], dtype=np.float32),
            np.asarray(dones[segment_start:], dtype=np.bool_),
            _value_of(policy, observation),
            config.gamma,
            config.gae_lambda,
        )
        advantages[segment_start:] = segment_adv
        returns[segment_start:] = segment_ret
    env._rollout_observation = observation
    return RolloutBatch(
        np.asarray(observations, dtype=np.float32),
        np.asarray(actions, dtype=np.float32),
        np.asarray(log_probs, dtype=np.float32),
        np.asarray(rewards, dtype=np.float32),
        np.asarray(dones, dtype=np.bool_),
        np.asarray(values, dtype=np.float32),
        advantages,
        returns,
    )


def _save_checkpoint(policy: ActorCritic, optimizer: Any, config: AssignmentConfig, update: int) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = OUTPUT_DIR / "latest.pt"
    torch.save(
        {"model": policy.state_dict(), "optimizer": optimizer.state_dict(), "config": asdict(config), "update": update, "observation_version": OBSERVATION_VERSION},
        checkpoint,
    )
    if update % 25 == 0:
        torch.save(torch.load(checkpoint, weights_only=False), OUTPUT_DIR / f"update_{update:04d}.pt")
    return checkpoint


def train(config: AssignmentConfig) -> None:
    """Train PPO headlessly; checkpoints and a CSV learning curve go to outputs/."""

    require_torch()
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    env = PenCapEnv(config)
    policy = ActorCritic()
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate, eps=1e-5)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = OUTPUT_DIR / "metrics.csv"
    with metrics_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["update", "steps", "mean_return", "mean_length", "success_rate", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "seconds"])
        writer.writeheader()
        for update in range(1, config.updates + 1):
            start = time.perf_counter()
            batch = collect_rollout(env, policy, config)
            losses = ppo_update(policy, optimizer, batch, config)
            episode_metrics = env.last_rollout_metrics
            row: dict[str, float | int] = {
                "update": update,
                "steps": update * config.rollout_steps,
                "mean_return": float(np.mean(episode_metrics["returns"])) if episode_metrics["returns"] else float("nan"),
                "mean_length": float(np.mean(episode_metrics["lengths"])) if episode_metrics["lengths"] else float("nan"),
                "success_rate": float(np.mean(episode_metrics["successes"])) if episode_metrics["successes"] else float("nan"),
                "seconds": time.perf_counter() - start,
                **losses,
            }
            writer.writerow(row)
            stream.flush()
            print("update {update:04d} | steps {steps:>8} | return {mean_return:7.3f} | success {success_rate:5.1%} | kl {approx_kl:.4f}".format(**row))
            env.last_rollout_metrics = {"returns": [], "lengths": [], "successes": []}
            if update == 1 or update % 25 == 0 or update == config.updates:
                print(f"  checkpoint: {_save_checkpoint(policy, optimizer, config, update)}")
    env.close()


def evaluate(
    checkpoint: Path, episodes: int, view: bool = False, marker_start: MarkerStart | None = None
) -> None:
    """Run deterministic (mean-action) episodes and report actual task success."""

    require_torch()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved.get("observation_version") != OBSERVATION_VERSION:
        raise ValueError("Checkpoint uses a different observation layout.")
    # Checkpoints written before marker starts were configurable trained in the holder.
    settings = {"marker_start": "holder", **saved["config"]}
    if marker_start is not None:
        settings["marker_start"] = marker_start
    config = AssignmentConfig(**settings)
    env = PenCapEnv(config, render_mode="human" if view else None)
    policy = ActorCritic()
    policy.load_state_dict(saved["model"])
    policy.eval()
    successes = 0
    episode_returns: list[float] = []
    for episode in range(episodes):
        observation, reset_info = env.reset(seed=config.seed + 10_000 + episode)
        total_reward = 0.0
        for _ in range(env.episode_step_limit):
            with torch.no_grad():
                tensor = torch.as_tensor(observation[None], dtype=torch.float32)
                action = policy.action_and_value(tensor, deterministic=True)[0].squeeze(0).numpy()
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                successes += int(info["is_success"])
                break
        episode_returns.append(total_reward)
        print(
            f"episode {episode + 1:02d}: marker_start={reset_info['marker_start']}, "
            f"return={total_reward:.3f}, success={info['is_success']}, final_phase={info['phase']}"
        )
    print(f"Deterministic success rate: {successes}/{episodes} = {successes / episodes:.1%}; mean return={np.mean(episode_returns):.3f}")
    env.close()


def check_scene(marker_start: MarkerStart = "mixed") -> None:
    """Read-only preflight check that does not require PyTorch."""

    config = AssignmentConfig(marker_start=marker_start)
    env = PenCapEnv(config)
    model = env.model
    actuator_names = [model.actuator(i).name for i in range(model.nu)]
    body_names = [model.body(i).name for i in range(model.nbody)]
    site_names = [model.site(i).name for i in range(model.nsite)]
    missing = set(ACTUATOR_NAMES).difference(actuator_names)
    missing.update({CAP_BODY_NAME, MARKER_BODY_NAME}.difference(body_names))
    missing.update({EE_SITE_NAME}.difference(site_names))
    if missing:
        raise RuntimeError(f"Scene is missing required names: {sorted(missing)}")
    print(f"Scene: {SCENE_PATH.relative_to(ROOT)}")
    print(f"nq={model.nq}, nv={model.nv}, nu={model.nu}")
    print("Actuators:", ", ".join(actuator_names))
    print("ctrlrange:\n", model.actuator_ctrlrange)
    _, info = env.reset(seed=config.seed)
    print(f"Scene preflight passed. Marker start: {info['marker_start']} (mode: {marker_start}).")
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check-scene", action="store_true", help="validate MuJoCo names and controls")
    parser.add_argument("--train", action="store_true", help="train PPO and save outputs/ppo_sgs/latest.pt")
    parser.add_argument("--evaluate", type=Path, metavar="CHECKPOINT", help="evaluate a saved checkpoint")
    parser.add_argument("--view", action="store_true", help="show the MuJoCo viewer during --evaluate")
    parser.add_argument("--episodes", type=int, default=20, help="deterministic evaluation episodes")
    parser.add_argument("--updates", type=int, help="override the number of training updates")
    parser.add_argument("--rollout-steps", type=int, help="override transitions per PPO update")
    parser.add_argument("--seed", type=int, help="override random seed")
    parser.add_argument(
        "--marker-start",
        choices=("mixed", "holder", "table"),
        help="marker reset mode: mixed for new training, checkpoint setting for evaluation",
    )
    args = parser.parse_args()
    requested = sum((args.check_scene, args.train, args.evaluate is not None))
    if requested != 1:
        parser.error("choose exactly one of --check-scene, --train, or --evaluate")
    if args.check_scene:
        check_scene(args.marker_start or "mixed")
    elif args.train:
        config = AssignmentConfig(marker_start=args.marker_start or "mixed")
        if args.updates is not None:
            config = replace(config, updates=args.updates)
        if args.rollout_steps is not None:
            config = replace(config, rollout_steps=args.rollout_steps)
        if args.seed is not None:
            config = replace(config, seed=args.seed)
        train(config)
    else:
        evaluate(args.evaluate, args.episodes, args.view, args.marker_start)


if __name__ == "__main__":
    main()
