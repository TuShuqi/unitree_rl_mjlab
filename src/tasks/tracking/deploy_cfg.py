"""Export deploy.yaml for the G1/G1-23dof motion-mimic (tracking) task's C++
deploy runtime (deploy/robots/g1/src/State_Mimic.cpp and
deploy/robots/g1_23dof/src/State_Mimic.cpp).

Only `motion_command` (motion reference joint_pos+joint_vel, computed from the
on-robot MotionLoader_) and `motion_anchor_ori_b` are custom-registered on the
C++ side; the rest reuse the shared isaaclab observation registrations.
`command` (mjlab's mdp.generated_commands for the "motion" command) is
`torch.cat([joint_pos, joint_vel])` of the motion reference -- the same
quantity `motion_command` computes on the robot, just from a different
source, so the two are interchangeable and safe to rename.

NOTE: as of this writing, tracking_env_cfg.py's actor group also includes
`motion_anchor_pos_b` and `base_lin_vel` (added in commit 6705dde
"fix tracking deploy"), neither of which has a REGISTER_OBSERVATION
counterpart anywhere under deploy/. A policy trained with those terms active
in its actor group is NOT deployable via the current C++ runtime -- its
ONNX input tensor includes them and there is no way to supply matching
values on the real robot. This exporter raises instead of silently
dropping them; see build_observations_cfg in src/utils/deploy_export.py.
"""

from mjlab.envs import ManagerBasedRlEnv

from src.utils.deploy_export import (
  build_observations_cfg,
  joint_gains,
  joint_position_action_cfg,
  write_deploy_cfg,
)

# mjlab observation attribute name -> name expected by the C++ deploy runtime.
# Deliberately a closed whitelist (not a catch-all identity fallback): any
# actor term not listed here has no known C++ counterpart and must raise.
_DEPLOY_OBS_NAME = {
  "base_ang_vel": "base_ang_vel",
  "motion_anchor_ori_b": "motion_anchor_ori_b",
  "command": "motion_command",
  "joint_pos": "joint_pos_rel",
  "joint_vel": "joint_vel_rel",
  "actions": "last_action",
}
_DEPLOY_COMMAND_NAME = "motion"


def export_deploy_cfg(env: ManagerBasedRlEnv, out_dir: str) -> str:
  cfg: dict = {}
  cfg.update(joint_gains(env))
  cfg["commands"] = {}
  cfg["actions"] = {"JointPositionAction": joint_position_action_cfg(env, "joint_pos")}
  cfg["observations"] = build_observations_cfg(
    env,
    "actor",
    _DEPLOY_OBS_NAME.get,
    command_name_override={"motion": _DEPLOY_COMMAND_NAME},
  )
  return write_deploy_cfg(cfg, out_dir)
