"""Train or evaluate vanilla PPO for capping a marker (baseline without SGS).

This is the baseline PPO implementation for comparison with PPO+SGS.
The environment and task are identical, but the reward uses a single
global distance+alignment signal instead of phase-local subgoal potentials.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import asdict, dataclass, replace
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
except ModuleNotFoundError:
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]
    nn = None  # type: ignore[assignment]
    Normal = Any  # type: ignore[misc,assignment]


ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "envs" / "pen_cap_scene.xml"
OUTPUT_DIR = ROOT / "outputs" / "ppo"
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

CAP_MOUTH_OFFSET = 0.026
MARKER_TIP_OFFSET = 0.059
SEATED_CAP_CENTER_OFFSET = 0.070
MARKER_HOLE_POSITION = np.array([0.098, 0.064, 0.8145], dtype=np.float64)
MARKER_DOWN_QUAT = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
UP = np.array([0.0, 0.0, 1.0])
MarkerStart = Literal["mixed", "holder", "table"]

OBS_DIM = 57
ACTION_DIM = len(ACTUATOR_NAMES)


@dataclass(frozen=True)
class PPOConfig:
    """All simulation and PPO settings saved inside each checkpoint."""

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

    success_distance: float = 0.008
    success_alignment_cos: float = 0.95
    success_hold_steps: int = 5
    cap_xy_jitter: float = 0.004
    marker_start: MarkerStart = "mixed"
    marker_xy_jitter: float = 0.010
    marker_placement_steps: int = 300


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
    if torch is None:
        raise RuntimeError("Training requires PyTorch. Run `uv sync` first.")


def unit(vector: np.ndarray, *, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return np.zeros_like(vector) if norm < eps else vector / norm


def rotation_6d(rotation: np.ndarray) -> np.ndarray:
    return np.concatenate((rotation[:, 0], rotation[:, 1]))


# ---------------------------------------------------------------------------
# Environment — same physics as ppo_sgs.PenCapEnv, no SGS phase features
# ---------------------------------------------------------------------------

class PenCapEnv(gym.Env[np.ndarray, np.ndarray]):
    """Gymnasium wrapper for the marker-capping task with a vanilla dense reward.

    Identical physics, actuators, and reset logic to the PPO+SGS environment.
    The 57-element observation drops the four SGS phase-indicator features.
    The reward is a single potential combining end-effector-to-cap distance,
    cap-to-goal distance, and cap/marker axis alignment — no phase curriculum.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 25}

    def __init__(self, config: PPOConfig, render_mode: str | None = None):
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
        self.marker_start: Literal["holder", "table"] = "holder"
        self.episode_step_limit = config.episode_steps
        self.last_rollout_metrics: dict[str, list[float]] = {
            "returns": [], "lengths": [], "successes": [],
        }

        self._actuator_ids = np.asarray(
            [self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ACTUATOR_NAMES]
        )
        self._joint_ids = self.model.actuator_trnid[self._actuator_ids, 0].copy()
        self._joint_qpos_adrs = self.model.jnt_qposadr[self._joint_ids].copy()
        self._joint_dof_adrs = self.model.jnt_dofadr[self._joint_ids].copy()
        self._ee_site_id = self._id(mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)
        self._cap_body_id = self._id(mujoco.mjtObj.mjOBJ_BODY, CAP_BODY_NAME)
        self._marker_body_id = self._id(mujoco.mjtObj.mjOBJ_BODY, MARKER_BODY_NAME)
        self._cap_qpos_adr = int(
            self.model.jnt_qposadr[self.model.joint("cap_free").id]
        )
        self._marker_qpos_adr = int(
            self.model.jnt_qposadr[self.model.joint("marker_free").id]
        )
        self._cap_dof_adr = int(
            self.model.jnt_dofadr[self.model.joint("cap_free").id]
        )
        self._marker_dof_adr = int(
            self.model.jnt_dofadr[self.model.joint("marker_free").id]
        )
        self._pad_geom_ids = {
            self._id(mujoco.mjtObj.mjOBJ_GEOM, n) for n in PAD_GEOM_NAMES
        }
        self._ctrl_low = self.model.actuator_ctrlrange[self._actuator_ids, 0].copy()
        self._ctrl_high = self.model.actuator_ctrlrange[self._actuator_ids, 1].copy()
        self._n_substeps = max(1, round(config.control_dt / self.model.opt.timestep))

        self.action_space = spaces.Box(
            -1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

    # -- helpers (identical to ppo_sgs) ------------------------------------

    def _id(self, object_type: mujoco.mjtObj, name: str) -> int:
        oid = mujoco.mj_name2id(self.model, object_type, name)
        if oid < 0:
            raise ValueError(f"Required MuJoCo name not found: {name!r}")
        return oid

    def _body_pose_and_velocity(
        self, body_id: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        velocity = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 0
        )
        return (
            self.data.xpos[body_id].copy(),
            self.data.xquat[body_id].copy(),
            velocity,
        )

    def _rotation(self, body_id: int) -> np.ndarray:
        return self.data.xmat[body_id].reshape(3, 3).copy()

    def _cap_axis(self) -> np.ndarray:
        return unit(self._rotation(self._cap_body_id)[:, 2])

    def _marker_axis(self) -> np.ndarray:
        return unit(self._rotation(self._marker_body_id)[:, 2])

    def _cap_mouth_position(self) -> np.ndarray:
        return self.data.xpos[self._cap_body_id] - CAP_MOUTH_OFFSET * self._cap_axis()

    def _marker_tip_position(self) -> np.ndarray:
        return (
            self.data.xpos[self._marker_body_id]
            - MARKER_TIP_OFFSET * self._marker_axis()
        )

    def _seated_cap_position(self) -> np.ndarray:
        return (
            self.data.xpos[self._marker_body_id]
            - SEATED_CAP_CENTER_OFFSET * self._marker_axis()
        )

    # -- observation (same as SGS minus the 4 phase features) --------------

    def _observation(self) -> np.ndarray:
        position_scale = 0.35
        linear_velocity_scale = 2.0
        angular_velocity_scale = 12.0
        joint_scales = np.maximum(
            np.maximum(np.abs(self._ctrl_low), np.abs(self._ctrl_high)), 0.1
        )
        joint_positions = self.data.qpos[self._joint_qpos_adrs] / joint_scales
        joint_velocities = self.data.qvel[self._joint_dof_adrs] / 8.0
        ee_position = self.data.site_xpos[self._ee_site_id].copy()
        ee_rotation = self.data.site_xmat[self._ee_site_id].reshape(3, 3).copy()
        cap_pos, _, cap_vel = self._body_pose_and_velocity(self._cap_body_id)
        mrk_pos, _, mrk_vel = self._body_pose_and_velocity(self._marker_body_id)
        cap_vel = np.r_[
            cap_vel[3:] / linear_velocity_scale,
            cap_vel[:3] / angular_velocity_scale,
        ]
        mrk_vel = np.r_[
            mrk_vel[3:] / linear_velocity_scale,
            mrk_vel[:3] / angular_velocity_scale,
        ]
        obs = np.concatenate((
            joint_positions,                                   # 6
            joint_velocities,                                  # 6
            ee_position / position_scale,                      # 3
            rotation_6d(ee_rotation),                          # 6
            cap_pos / position_scale,                          # 3
            rotation_6d(self._rotation(self._cap_body_id)),    # 6
            cap_vel,                                           # 6
            mrk_pos / position_scale,                          # 3
            rotation_6d(self._rotation(self._marker_body_id)), # 6
            mrk_vel,                                           # 6
            (cap_pos - ee_position) / position_scale,          # 3
            (self._marker_tip_position()
             - self._cap_mouth_position()) / position_scale,   # 3
        )).astype(np.float32)                                  # total: 57
        if obs.shape != (OBS_DIM,) or not np.isfinite(obs).all():
            raise RuntimeError(
                f"Invalid observation: shape={obs.shape}, "
                f"finite={np.isfinite(obs).all()}"
            )
        return obs

    # -- actuator + reset (identical to ppo_sgs) ---------------------------

    def _set_normalized_action(self, action: np.ndarray) -> None:
        clipped = np.clip(action, -1.0, 1.0)
        ctrl = self._ctrl_low + 0.5 * (clipped + 1.0) * (self._ctrl_high - self._ctrl_low)
        self.data.ctrl[self._actuator_ids] = ctrl

    def _set_free_body(
        self, qpos_adr: int, dof_adr: int, position: np.ndarray, quat: np.ndarray
    ) -> None:
        self.data.qpos[qpos_adr : qpos_adr + 3] = position
        self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = quat
        self.data.qvel[dof_adr : dof_adr + 6] = 0.0

    def _randomize_reset(self) -> None:
        cap_position = np.array([0.005, 0.130, 0.776], dtype=np.float64)
        cap_position[:2] += self.np_random.uniform(
            -self.config.cap_xy_jitter, self.config.cap_xy_jitter, size=2
        )
        yaw = float(self.np_random.uniform(-0.15, 0.15))
        cap_quat = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        self._set_free_body(
            self._cap_qpos_adr, self._cap_dof_adr, cap_position, cap_quat
        )
        if self.marker_start == "holder":
            self._set_free_body(
                self._marker_qpos_adr, self._marker_dof_adr,
                MARKER_HOLE_POSITION, MARKER_DOWN_QUAT,
            )
        else:
            xy = slice(self._marker_qpos_adr, self._marker_qpos_adr + 2)
            self.data.qpos[xy] += self.np_random.uniform(
                -self.config.marker_xy_jitter, self.config.marker_xy_jitter, size=2
            )
        self.data.ctrl[self._actuator_ids] = self.data.qpos[self._joint_qpos_adrs]
        self.data.ctrl[self._actuator_ids[-1]] = self._ctrl_high[-1]
        mujoco.mj_forward(self.model, self.data)

    # -- contact queries (identical to ppo_sgs) ----------------------------

    def _contacting_pads(self, body_id: int) -> set[int]:
        pads: set[int] = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            bodies = {
                int(self.model.geom_bodyid[c.geom1]),
                int(self.model.geom_bodyid[c.geom2]),
            }
            if body_id not in bodies:
                continue
            pads.update({c.geom1, c.geom2}.intersection(self._pad_geom_ids))
        return pads

    def _cap_is_grasped(self) -> bool:
        return self._contacting_pads(self._cap_body_id) == self._pad_geom_ids

    def _cap_touches_marker(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            bodies = {
                int(self.model.geom_bodyid[c.geom1]),
                int(self.model.geom_bodyid[c.geom2]),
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

    def _geometrically_seated(self) -> bool:
        cap_pos = self.data.xpos[self._cap_body_id]
        mrk_pos = self.data.xpos[self._marker_body_id]
        relative = cap_pos - mrk_pos
        cap_axis = self._cap_axis()
        mrk_axis = self._marker_axis()
        vertical = float(relative @ (-mrk_axis))
        lateral = relative - vertical * (-mrk_axis)
        return bool(
            self._marker_is_seated()
            and np.linalg.norm(lateral) < self.config.success_distance
            and abs(vertical - SEATED_CAP_CENTER_OFFSET) < 0.012
            and cap_axis @ (-mrk_axis) > self.config.success_alignment_cos
            and self._cap_touches_marker()
        )

    def _is_success(self) -> bool:
        return self._success_steps >= self.config.success_hold_steps

    def _object_dropped(self) -> bool:
        return bool(
            min(
                self.data.xpos[self._cap_body_id, 2],
                self.data.xpos[self._marker_body_id, 2],
            )
            < 0.705
        )

    # -- reward (the key difference from ppo_sgs) --------------------------

    def _potential(self) -> float:
        """Single global potential: reach + placement + alignment + grasp.

        Unlike PPO+SGS which switches between phase-local potentials,
        vanilla PPO sees one combined signal the whole episode.
        """
        ee_pos = self.data.site_xpos[self._ee_site_id]
        cap_pos = self.data.xpos[self._cap_body_id]
        seated = self._seated_cap_position()
        cap_axis = self._cap_axis()
        mrk_axis = self._marker_axis()

        ee_to_cap = float(np.linalg.norm(ee_pos - cap_pos))
        cap_to_goal = float(np.linalg.norm(cap_pos - seated))
        alignment = float(np.clip(cap_axis @ (-mrk_axis), -1.0, 1.0))
        grasp = float(self._cap_is_grasped())

        return float(
            -ee_to_cap / 0.15
            - cap_to_goal / 0.12
            + 0.25 * alignment
            + 0.15 * grasp
        )

    def compute_reward(
        self, previous_potential: float | None
    ) -> tuple[float, float, dict[str, float]]:
        potential = self._potential()
        shaping = (
            0.0
            if previous_potential is None
            else self.config.gamma * potential - previous_potential
        )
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

    # -- gym interface ------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._elapsed_steps = 0
        self._success_steps = 0
        self._episode_return = 0.0
        marker_start = self.config.marker_start
        if marker_start == "mixed":
            marker_start = "table" if self.np_random.random() < 0.5 else "holder"
        self.marker_start = marker_start
        self.episode_step_limit = self.config.episode_steps
        if self.marker_start == "table":
            self.episode_step_limit += self.config.marker_placement_steps
        mujoco.mj_resetData(self.model, self.data)
        self._randomize_reset()
        obs = self._observation()
        return obs, {
            "curriculum": (
                "marker_on_table"
                if self.marker_start == "table"
                else "marker_preseated"
            ),
            "marker_start": self.marker_start,
        }

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (ACTION_DIM,):
            raise ValueError(
                f"Expected action shape {(ACTION_DIM,)}, got {action.shape}"
            )
        if not np.isfinite(action).all():
            raise ValueError("Action contains NaN or infinity.")

        old_potential = self._potential()
        self._set_normalized_action(action)
        for _ in range(self._n_substeps):
            mujoco.mj_step(self.model, self.data)
        self._elapsed_steps += 1

        if self._geometrically_seated() and not self._cap_is_grasped():
            self._success_steps += 1
        else:
            self._success_steps = 0

        reward, _, components = self.compute_reward(old_potential)
        action_penalty = -0.001 * float(
            np.square(np.clip(action, -1.0, 1.0)).mean()
        )
        reward += action_penalty
        components["reward_action"] = action_penalty
        components["success_hold_steps"] = float(self._success_steps)

        terminated = self._is_success() or self._object_dropped()
        truncated = self._elapsed_steps >= self.episode_step_limit
        self._episode_return += reward
        if terminated or truncated:
            self.last_rollout_metrics["returns"].append(self._episode_return)
            self.last_rollout_metrics["lengths"].append(float(self._elapsed_steps))
            self.last_rollout_metrics["successes"].append(float(self._is_success()))
        if self.render_mode == "human":
            self.render()
        info: dict[str, Any] = {"is_success": self._is_success(), **components}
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


# ---------------------------------------------------------------------------
# Actor-Critic network (same architecture as ppo_sgs, adjusted obs dim)
# ---------------------------------------------------------------------------


class ActorCritic(nn.Module if nn is not None else object):  # type: ignore[misc]
    """Two-head Gaussian actor-critic with tanh-bounded actions."""

    def __init__(
        self, observation_dim: int = OBS_DIM, action_dim: int = ACTION_DIM
    ):
        require_torch()
        super().__init__()
        assert nn is not None
        self.actor = nn.Sequential(
            nn.Linear(observation_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(observation_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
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
        self,
        observations: Tensor,
        actions: Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        distribution = self.distribution(observations)
        if actions is None:
            raw = distribution.mean if deterministic else distribution.rsample()
            actions = torch.tanh(raw)
        else:
            bounded = torch.clamp(actions, -0.999999, 0.999999)
            raw = 0.5 * (torch.log1p(bounded) - torch.log1p(-bounded))
        log_prob = (
            distribution.log_prob(raw) - torch.log(1 - actions.square() + 1e-6)
        ).sum(-1)
        entropy = distribution.entropy().sum(-1)
        value = self.critic(observations).squeeze(-1)
        return actions, log_prob, entropy, value


# ---------------------------------------------------------------------------
# GAE, PPO update, rollout collection (identical to ppo_sgs)
# ---------------------------------------------------------------------------


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    advantages = np.zeros_like(rewards, dtype=np.float32)
    next_value = float(last_value)
    gae = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        nonterminal = 1.0 - float(dones[i])
        delta = float(rewards[i]) + gamma * next_value * nonterminal - float(values[i])
        gae = delta + gamma * gae_lambda * nonterminal * gae
        advantages[i] = gae
        next_value = float(values[i])
    return advantages, advantages + values


def ppo_update(
    policy: ActorCritic, optimizer: Any, batch: RolloutBatch, config: PPOConfig
) -> dict[str, float]:
    require_torch()
    device = next(policy.parameters()).device
    obs_t = torch.as_tensor(batch.observations, dtype=torch.float32, device=device)
    act_t = torch.as_tensor(batch.actions, dtype=torch.float32, device=device)
    old_lp = torch.as_tensor(batch.log_probs, dtype=torch.float32, device=device)
    ret_t = torch.as_tensor(batch.returns, dtype=torch.float32, device=device)
    adv_t = torch.as_tensor(batch.advantages, dtype=torch.float32, device=device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)

    logs: dict[str, list[float]] = {
        k: []
        for k in (
            "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"
        )
    }
    n = len(batch.observations)
    for _ in range(config.epochs_per_update):
        indices = torch.randperm(n, device=device)
        stop = False
        for start in range(0, n, config.minibatch_size):
            mb = indices[start : start + config.minibatch_size]
            _, new_lp, ent, vals = policy.action_and_value(obs_t[mb], act_t[mb])
            ratio = torch.exp(new_lp - old_lp[mb])
            surr1 = ratio * adv_t[mb]
            surr2 = (
                torch.clamp(ratio, 1 - config.clip_ratio, 1 + config.clip_ratio)
                * adv_t[mb]
            )
            pi_loss = -torch.minimum(surr1, surr2).mean()
            v_loss = 0.5 * (ret_t[mb] - vals).square().mean()
            ent_bonus = ent.mean()
            loss = pi_loss + config.value_coef * v_loss - config.entropy_coef * ent_bonus
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PPO loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimizer.step()
            kl = (old_lp[mb] - new_lp).mean().item()
            logs["policy_loss"].append(pi_loss.item())
            logs["value_loss"].append(v_loss.item())
            logs["entropy"].append(ent_bonus.item())
            logs["approx_kl"].append(kl)
            logs["clip_fraction"].append(
                ((ratio - 1.0).abs() > config.clip_ratio).float().mean().item()
            )
            if kl > config.target_kl:
                stop = True
                break
        if stop:
            break
    return {k: float(np.mean(v)) for k, v in logs.items()}


def _value_of(policy: ActorCritic, obs: np.ndarray) -> float:
    with torch.no_grad():
        t = torch.as_tensor(
            obs[None], dtype=torch.float32, device=next(policy.parameters()).device
        )
        return float(policy.action_and_value(t, deterministic=True)[3].item())


def collect_rollout(
    env: PenCapEnv, policy: ActorCritic, config: PPOConfig
) -> RolloutBatch:
    require_torch()
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    log_probs: list[float] = []
    rewards: list[float] = []
    dones: list[bool] = []
    values: list[float] = []
    advantages = np.zeros(config.rollout_steps, dtype=np.float32)
    returns = np.zeros(config.rollout_steps, dtype=np.float32)

    obs = getattr(env, "_rollout_observation", None)
    if obs is None:
        obs, _ = env.reset(seed=config.seed)
    seg_start = 0

    for step in range(config.rollout_steps):
        with torch.no_grad():
            t = torch.as_tensor(
                obs[None],
                dtype=torch.float32,
                device=next(policy.parameters()).device,
            )
            a_t, lp_t, _, v_t = policy.action_and_value(t)
        action = a_t.squeeze(0).cpu().numpy().astype(np.float32)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        observations.append(obs)
        actions.append(action)
        log_probs.append(float(lp_t.item()))
        rewards.append(reward)
        dones.append(terminated)
        values.append(float(v_t.item()))
        obs = next_obs

        if terminated or truncated:
            fv = 0.0 if terminated else _value_of(policy, obs)
            seg_adv, seg_ret = compute_gae(
                np.asarray(rewards[seg_start:], dtype=np.float32),
                np.asarray(values[seg_start:], dtype=np.float32),
                np.asarray(dones[seg_start:], dtype=np.bool_),
                fv,
                config.gamma,
                config.gae_lambda,
            )
            advantages[seg_start : step + 1] = seg_adv
            returns[seg_start : step + 1] = seg_ret
            seg_start = step + 1
            obs, _ = env.reset()

    if seg_start < config.rollout_steps:
        seg_adv, seg_ret = compute_gae(
            np.asarray(rewards[seg_start:], dtype=np.float32),
            np.asarray(values[seg_start:], dtype=np.float32),
            np.asarray(dones[seg_start:], dtype=np.bool_),
            _value_of(policy, obs),
            config.gamma,
            config.gae_lambda,
        )
        advantages[seg_start:] = seg_adv
        returns[seg_start:] = seg_ret

    env._rollout_observation = obs  # type: ignore[attr-defined]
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


# ---------------------------------------------------------------------------
# Checkpointing, training loop, evaluation
# ---------------------------------------------------------------------------


def _save_checkpoint(
    policy: ActorCritic, optimizer: Any, config: PPOConfig, update: int
) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = OUTPUT_DIR / "latest.pt"
    torch.save(
        {
            "model": policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(config),
            "update": update,
            "obs_dim": OBS_DIM,
        },
        ckpt,
    )
    if update % 25 == 0:
        torch.save(
            torch.load(ckpt, weights_only=False),
            OUTPUT_DIR / f"update_{update:04d}.pt",
        )
    return ckpt


def train(config: PPOConfig, resume: bool = False) -> None:
    """Train vanilla PPO; checkpoints and CSV metrics go to outputs/ppo/."""

    require_torch()
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    env = PenCapEnv(config)
    policy = ActorCritic()
    optimizer = torch.optim.Adam(
        policy.parameters(), lr=config.learning_rate, eps=1e-5
    )
    start_update = 1
    if resume:
        ckpt_path = OUTPUT_DIR / "latest.pt"
        if ckpt_path.exists():
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            policy.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            start_update = saved["update"] + 1
            print(f"Resuming from update {saved['update']}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "metrics.csv"
    fieldnames = [
        "update", "steps", "mean_return", "mean_length", "success_rate",
        "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
        "seconds",
    ]
    csv_mode = "a" if resume and csv_path.exists() else "w"
    with csv_path.open(csv_mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if csv_mode == "w":
            writer.writeheader()
        for update in range(start_update, config.updates + 1):
            t0 = time.perf_counter()
            batch = collect_rollout(env, policy, config)
            losses = ppo_update(policy, optimizer, batch, config)
            m = env.last_rollout_metrics
            row: dict[str, float | int] = {
                "update": update,
                "steps": update * config.rollout_steps,
                "mean_return": (
                    float(np.mean(m["returns"])) if m["returns"] else float("nan")
                ),
                "mean_length": (
                    float(np.mean(m["lengths"])) if m["lengths"] else float("nan")
                ),
                "success_rate": (
                    float(np.mean(m["successes"])) if m["successes"] else float("nan")
                ),
                "seconds": time.perf_counter() - t0,
                **losses,
            }
            writer.writerow(row)
            f.flush()
            print(
                "update {update:04d} | steps {steps:>8} | "
                "return {mean_return:7.3f} | success {success_rate:5.1%} | "
                "kl {approx_kl:.4f}".format(**row)
            )
            env.last_rollout_metrics = {
                "returns": [], "lengths": [], "successes": [],
            }
            if update == 1 or update % 25 == 0 or update == config.updates:
                print(
                    f"  checkpoint: "
                    f"{_save_checkpoint(policy, optimizer, config, update)}"
                )
    env.close()


def evaluate(
    checkpoint: Path,
    episodes: int,
    view: bool = False,
    marker_start: MarkerStart | None = None,
) -> None:
    """Run deterministic (mean-action) episodes and report task success."""

    require_torch()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    settings = {"marker_start": "holder", **saved["config"]}
    if marker_start is not None:
        settings["marker_start"] = marker_start
    config = PPOConfig(**settings)
    env = PenCapEnv(config, render_mode="human" if view else None)
    policy = ActorCritic()
    policy.load_state_dict(saved["model"])
    policy.eval()
    successes = 0
    ep_returns: list[float] = []
    for ep in range(episodes):
        obs, reset_info = env.reset(seed=config.seed + 10_000 + ep)
        total = 0.0
        for _ in range(env.episode_step_limit):
            with torch.no_grad():
                t = torch.as_tensor(obs[None], dtype=torch.float32)
                a = policy.action_and_value(t, deterministic=True)[0]
                a = a.squeeze(0).numpy()
            obs, r, terminated, truncated, info = env.step(a)
            total += r
            if terminated or truncated:
                successes += int(info["is_success"])
                break
        ep_returns.append(total)
        print(
            f"episode {ep + 1:02d}: "
            f"marker_start={reset_info['marker_start']}, "
            f"return={total:.3f}, success={info['is_success']}"
        )
    print(
        f"Success rate: {successes}/{episodes} = {successes / episodes:.1%}; "
        f"mean return={np.mean(ep_returns):.3f}"
    )
    env.close()


def check_scene(marker_start: MarkerStart = "mixed") -> None:
    """Read-only preflight check that does not require PyTorch."""

    config = PPOConfig(marker_start=marker_start)
    env = PenCapEnv(config)
    _, info = env.reset(seed=config.seed)
    print(
        f"Scene OK. obs_dim={OBS_DIM}, action_dim={ACTION_DIM}, "
        f"marker_start={info['marker_start']}"
    )
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train or evaluate vanilla PPO for marker capping (baseline)"
    )
    parser.add_argument("--check-scene", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--resume", action="store_true", help="resume from latest checkpoint")
    parser.add_argument("--evaluate", type=Path, metavar="CHECKPOINT")
    parser.add_argument("--view", action="store_true")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--rollout-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--marker-start", choices=("mixed", "holder", "table"),
    )
    args = parser.parse_args()
    requested = sum((args.check_scene, args.train, args.evaluate is not None))
    if requested != 1:
        parser.error("choose exactly one of --check-scene, --train, or --evaluate")
    if args.check_scene:
        check_scene(args.marker_start or "mixed")
    elif args.train:
        config = PPOConfig(marker_start=args.marker_start or "mixed")
        if args.updates is not None:
            config = replace(config, updates=args.updates)
        if args.rollout_steps is not None:
            config = replace(config, rollout_steps=args.rollout_steps)
        if args.seed is not None:
            config = replace(config, seed=args.seed)
        train(config, resume=args.resume)
    else:
        evaluate(args.evaluate, args.episodes, args.view, args.marker_start)


if __name__ == "__main__":
    main()
