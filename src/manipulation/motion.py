"""Nominal IK motion with bounded, learned joint corrections."""
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from .observations import OBS_DIM, limit_targets

MOTION_VERSION = 1
MOTION_OBS_DIM = OBS_DIM + 7
RESIDUAL_LIMIT = (.022, .022, .022, .022, .018, .020)


@dataclass(frozen=True)
class MotionReference:
    controls: torch.Tensor
    grasp_anchor: torch.Tensor
    anchor_position: torch.Tensor
    position_gain: torch.Tensor
    starts: torch.Tensor
    freeze_at: torch.Tensor

    @classmethod
    def from_demos(cls, demos, model):
        """Use the successful first recording and compute differential IK once."""
        controls = demos['reference_ctrl']
        starts = demos['starts']
        anchors = demos['reference_anchors']
        data = mujoco.MjData(model)
        site = model.site('robot_gripperframe').id
        dofs = model.actuator_trnid[:5, 0]
        dofs = model.jnt_dofadr[dofs]
        jacobian = np.zeros((3, model.nv))
        angular = np.zeros_like(jacobian)
        base_rotation = np.zeros(9)
        mujoco.mju_quat2Mat(base_rotation, model.body('robot_mount').quat)
        base_rotation = base_rotation.reshape(3, 3)
        gain = np.empty((len(controls), 5, 3), dtype=np.float32)
        for index in range(len(controls)):
            data.qpos[:] = demos['qpos'][index]
            mujoco.mj_forward(model, data)
            mujoco.mj_jacSite(model, data, jacobian, angular, site)
            # Preserve gripper orientation while translating pickup waypoints.
            matrix = np.vstack((base_rotation.T @ jacobian[:, dofs], .09 * angular[:, dofs]))
            inverse = np.linalg.solve(matrix.T @ matrix + .003**2 * np.eye(5), matrix.T)
            gain[index] = inverse[:, :3]
        return cls(controls, anchors, demos['reference_positions'], torch.from_numpy(gain), starts, demos['reference_freeze'])

    @classmethod
    def from_checkpoint(cls, payload):
        if payload['version'] != MOTION_VERSION:
            raise ValueError('Incompatible IK reference version')
        return cls(*(payload[name] for name in cls.__dataclass_fields__))

    def checkpoint(self):
        return {'version': MOTION_VERSION, **{name: getattr(self, name).cpu() for name in self.__dataclass_fields__}}


class MotionController:
    """Track a successful IK reference and blend in a small policy correction."""

    def __init__(self, n, reference, fk):
        self.reference = reference
        self.low, self.high = fk.low, fk.high
        device = self.low.device
        self.controls = reference.controls.to(device=device)
        self.anchors = reference.grasp_anchor.to(device)
        self.anchor_pos = reference.anchor_position.to(device)
        self.gain = reference.position_gain.to(device)
        self.starts = reference.starts.to(device)
        self.freeze_at = reference.freeze_at.to(device)
        self.residual_limit = torch.tensor(RESIDUAL_LIMIT, device=device)
        self.tick = torch.zeros(n, dtype=torch.long, device=device)
        self.observed_shift = torch.zeros(n, 3, 3, device=device)
        self.seen = torch.zeros(n, 3, dtype=torch.bool, device=device)
        self.correction = torch.zeros(n, 6, device=device)
        self.latest_residual = torch.zeros_like(self.correction)
        self.held = torch.zeros(n, dtype=torch.bool, device=device)

    def reset(self, ids, stages):
        self.tick[ids] = self.starts[stages]
        self.observed_shift[ids] = 0
        self.seen[ids] = False
        self.correction[ids] = 0
        self.latest_residual[ids] = 0
        self.held[ids] = False

    def observe(self, observer, ids):
        index = self.tick[ids]
        fresh = (observer.age[ids] < .16) & (observer.confidence[ids] > .25)
        positions = observer.pos[ids]
        error = (positions - self.anchor_pos).clamp(-.020, .020)
        error[:, :2, 2] = 0  # Tabletop pickup heights are fixed by the fixture.
        # Freeze each pickup offset before closing the fingers. Once the object
        # moves, its displacement is no longer a tabletop placement offset.
        mutable = torch.cat((index[:, None] < self.freeze_at, torch.ones_like(index[:, None], dtype=torch.bool)), -1)
        current = self.observed_shift[ids]
        smoothed = torch.where(self.seen[ids, :, None], .97 * current + .03 * error, error)
        accepted = fresh & mutable
        self.observed_shift[ids] = torch.where(accepted[:, :, None], smoothed, current)
        self.seen[ids] |= accepted
        offset = (self.observed_shift[ids] * self.anchors[index, :, None]).sum(1)
        arm_correction = (self.gain[index] @ offset[..., None]).squeeze(-1).clamp(-.11, .11)
        target_correction = torch.cat((arm_correction, torch.zeros_like(arm_correction[:, :1])), -1)
        self.correction[ids] = .8 * self.correction[ids] + .2 * target_correction
        # Wait for measurements at a tabletop start, then keep the planned
        # sequence through transient occlusions during physical grasping.
        needs_pickup = index < self.starts[1]
        self.held[ids] = needs_pickup & ~self.seen[ids, :2].all(-1)

    def features(self, observation):
        target = self.controls[self.tick, 0].float() + self.correction
        scaled = (target - self.low) / (self.high - self.low) * 2 - 1
        progress = self.tick.float() / max(len(self.controls) - 1, 1)
        return torch.cat((observation, scaled.clamp(-1, 1), progress[:, None]), -1)

    def command_sequence(self, action, observer, previous_target, dt=.04):
        # Slowly varying residuals keep the prior's delicate grasp intact.
        trusted = ((observer.age < observer.config.max_age_s) & (observer.confidence > .2)).all(-1)
        residual = action.clamp(-1, 1) * self.residual_limit * trusted[:, None]
        self.latest_residual = .85 * self.latest_residual + .15 * residual
        points = self.controls[self.tick] + (self.correction + self.latest_residual)[:, None]
        final = limit_targets(points[:, -1].float(), previous_target, self.low, self.high, dt, feedback=observer.q)
        points = points + (final - points[:, -1])[:, None]
        points = points.clamp(self.low, self.high)
        points = torch.where(self.held[:, None, None], observer.q[:, None].clamp(self.low, self.high), points)
        return points

    def advance(self):
        self.tick = (self.tick + (~self.held).long()).clamp_max(len(self.controls) - 1)
