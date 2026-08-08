from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.actuator import (
  BuiltinPositionActuator,
  XmlActuator,
)
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import Entity
from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_error_magnitude

from .commands import MotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _get_body_indexes(
  command: MotionCommand, body_names: tuple[str, ...] | None
) -> list[int]:
  return [
    i
    for i, name in enumerate(command.cfg.body_names)
    if (body_names is None) or (name in body_names)
  ]


def motion_global_anchor_position_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = torch.sum(
    torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1
  )
  return torch.exp(-error / std**2)


def motion_global_anchor_orientation_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
  return torch.exp(-error / std**2)


def motion_relative_body_position_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_pos_relative_w[:, body_indexes]
      - command.robot_body_pos_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_relative_body_orientation_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = (
    quat_error_magnitude(
      command.body_quat_relative_w[:, body_indexes],
      command.robot_body_quat_w[:, body_indexes],
    )
    ** 2
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_linear_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_lin_vel_w[:, body_indexes]
      - command.robot_body_lin_vel_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_angular_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_ang_vel_w[:, body_indexes]
      - command.robot_body_ang_vel_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_joint_position_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
) -> torch.Tensor:
  """Reward matching the reference joint positions."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = torch.mean(
    torch.square(command.joint_pos - command.robot_joint_pos), dim=-1
  )
  return torch.exp(-error / std**2)


def motion_joint_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
) -> torch.Tensor:
  """Reward matching the reference joint velocities."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = torch.mean(
    torch.square(command.joint_vel - command.robot_joint_vel), dim=-1
  )
  return torch.exp(-error / std**2)


def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Penalize self-collisions.

  When the sensor provides force history (from ``history_length > 0``),
  counts substeps where any contact force exceeds *force_threshold*.
  Falls back to the instantaneous ``found`` count otherwise.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()  # [B]
  assert data.found is not None
  return data.found.squeeze(-1)


class raw_action_torque_limit_penalty:
  """Penalize torque-limit violations implied by unclipped joint actions.

  Uses the current raw actor action (not delayed/applied targets). Runtime
  MuJoCo gains and force limits are read each call so actuator DR is respected.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    action_name = cfg.params.get("action_name", "joint_pos")
    asset_cfg = cfg.params["asset_cfg"]

    asset: Entity = env.scene[asset_cfg.name]
    action_term = env.action_manager.get_term(action_name)
    if not isinstance(action_term, JointPositionAction):
      raise TypeError(
        "raw_action_torque_limit_penalty requires a JointPositionAction, "
        f"but action term '{action_name}' is {type(action_term).__name__}."
      )
    self._action_name = action_name

    all_joint_ids = torch.arange(asset.num_joints, device=env.device, dtype=torch.long)
    selected_joint_ids = all_joint_ids[asset_cfg.joint_ids]
    matches = selected_joint_ids[:, None] == action_term.target_ids[None, :]
    matched_joint_mask = torch.any(matches, dim=1)

    self._joint_ids = selected_joint_ids[matched_joint_mask]
    self._action_columns = torch.argmax(
      matches[matched_joint_mask].to(torch.long), dim=1
    )

    joint_to_ctrl_id: dict[int, int] = {}
    for actuator in asset.actuators:
      if actuator.transmission_type != TransmissionType.JOINT:
        continue
      is_position_actuator = isinstance(actuator, BuiltinPositionActuator) or (
        isinstance(actuator, XmlActuator) and actuator.command_field == "position"
      )
      if not is_position_actuator:
        continue

      for joint_id, ctrl_id in zip(
        actuator.target_ids.tolist(),
        actuator.global_ctrl_ids.tolist(),
        strict=True,
      ):
        if joint_id in joint_to_ctrl_id:
          raise ValueError(
            "raw_action_torque_limit_penalty found more than one position "
            f"actuator for joint '{asset.joint_names[joint_id]}'."
          )
        joint_to_ctrl_id[joint_id] = ctrl_id

    unsupported_joint_ids = [
      joint_id
      for joint_id in self._joint_ids.tolist()
      if joint_id not in joint_to_ctrl_id
    ]
    if unsupported_joint_ids:
      unsupported_joint_names = [
        asset.joint_names[joint_id] for joint_id in unsupported_joint_ids
      ]
      raise TypeError(
        "raw_action_torque_limit_penalty only supports MuJoCo built-in "
        "position actuators, but the following selected joints use another "
        f"actuator type: {unsupported_joint_names}."
      )

    self._ctrl_ids = torch.tensor(
      [joint_to_ctrl_id[joint_id] for joint_id in self._joint_ids.tolist()],
      device=env.device,
      dtype=torch.long,
    )

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    action_name: str = "joint_pos",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    soft_ratio: float = 1.0,
  ) -> torch.Tensor:
    del action_name  # Resolved and validated during initialization.

    if soft_ratio <= 0.0:
      raise ValueError(f"soft_ratio must be positive, got {soft_ratio}.")
    if self._joint_ids.numel() == 0:
      return torch.zeros(env.num_envs, device=env.device)

    asset: Entity = env.scene[asset_cfg.name]
    action_term = env.action_manager.get_term(self._action_name)
    assert isinstance(action_term, JointPositionAction)

    raw_actions = action_term.raw_action[:, self._action_columns]
    scale = action_term.scale
    if isinstance(scale, torch.Tensor):
      scale = scale[:, self._action_columns]
    offset = action_term.offset
    if isinstance(offset, torch.Tensor):
      offset = offset[:, self._action_columns]

    # JointPositionAction compensates encoder bias before writing the target.
    raw_position_target = raw_actions * scale + offset
    raw_position_target -= asset.data.encoder_bias[:, self._joint_ids]

    stiffness = env.sim.model.actuator_gainprm[:, self._ctrl_ids, 0]
    damping = -env.sim.model.actuator_biasprm[:, self._ctrl_ids, 2]
    raw_torque = (
      stiffness * (raw_position_target - asset.data.joint_pos[:, self._joint_ids])
      - damping * asset.data.joint_vel[:, self._joint_ids]
    )

    force_range = env.sim.model.actuator_forcerange[:, self._ctrl_ids]
    torque_limit = torch.where(
      raw_torque >= 0.0,
      force_range[..., 1],
      -force_range[..., 0],
    )
    torque_limit = torque_limit * soft_ratio

    excess = torch.clamp(torch.abs(raw_torque) - torque_limit, min=0.0)
    normalized_excess = excess / torque_limit.clamp_min(1.0e-6)
    return torch.sum(torch.square(normalized_excess), dim=1)
