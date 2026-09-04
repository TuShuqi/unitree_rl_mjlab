"""Export deploy.yaml for the G1 velocity task's C++ deploy runtime
(deploy/robots/g1/src/State_RLBase.cpp).

The C++ side hardcodes observation/action/command names that don't match
this task's own attribute names (see velocity_env_cfg.py), so a fixed
translation table is used below. It was derived by cross-checking against
the known-good deploy.yaml/policy.onnx pair already checked into
deploy/robots/g1/config/policy/velocity/v0/ (numeric values matched).
"""

from typing import cast

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from src.utils.deploy_export import (
  build_observations_cfg,
  joint_gains,
  joint_position_action_cfg,
  write_deploy_cfg,
)

# mjlab observation attribute name -> name expected by the C++ deploy runtime.
_DEPLOY_OBS_NAME = {
  "base_ang_vel": "base_ang_vel",
  "projected_gravity": "projected_gravity",
  "command": "velocity_commands",
  "phase": "gait_phase",
  "joint_pos": "joint_pos_rel",
  "joint_vel": "joint_vel_rel",
  "actions": "last_action",
}
_DEPLOY_COMMAND_NAME = "base_velocity"


def export_deploy_cfg(env: ManagerBasedRlEnv, out_dir: str) -> str:
  cfg: dict = {}
  cfg.update(joint_gains(env))

  twist_cfg = cast(
    UniformVelocityCommandCfg, env.command_manager.get_term_cfg("twist")
  )
  ranges = twist_cfg.ranges
  cfg["commands"] = {
    _DEPLOY_COMMAND_NAME: {
      "ranges": {
        "lin_vel_x": list(ranges.lin_vel_x),
        "lin_vel_y": list(ranges.lin_vel_y),
        "ang_vel_z": list(ranges.ang_vel_z),
        "heading": list(ranges.heading) if ranges.heading is not None else None,
      }
    }
  }

  cfg["actions"] = {"JointPositionAction": joint_position_action_cfg(env, "joint_pos")}

  cfg["observations"] = build_observations_cfg(
    env,
    "actor",
    _DEPLOY_OBS_NAME.get,
    command_name_override={"twist": _DEPLOY_COMMAND_NAME},
  )

  return write_deploy_cfg(cfg, out_dir)
