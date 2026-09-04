"""Shared helpers for exporting deploy.yaml configs for the C++ deploy runtime
under deploy/.

The C++ side (deploy/include/isaaclab/..., deploy/robots/*/src/State_*.cpp)
was carried over from unitree_rl_lab and hardcodes observation/action/command
names per task family that generally don't match this repo's own, shorter
mjlab attribute names. Each task therefore keeps its own name-translation
table next to its env cfg (see src/tasks/velocity/deploy_cfg.py and
src/tasks/tracking/deploy_cfg.py); this module only holds the generic,
task-agnostic pieces those thin wrappers share.
"""

import os
from typing import Callable

import yaml

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction


def format_value(x):
  if isinstance(x, float):
    return float(f"{x:.3g}")
  if isinstance(x, (list, tuple)):
    return [format_value(v) for v in x]
  if isinstance(x, dict):
    return {k: format_value(v) for k, v in x.items()}
  return x


def joint_gains(env: ManagerBasedRlEnv) -> dict:
  """Joint order/gain info common to every deploy.yaml, independent of task."""
  robot = env.scene["robot"]
  joint_names = list(robot.joint_names)
  joint_name_to_ctrl_id = {}
  for actuator in robot.spec.actuators:
    joint_name_to_ctrl_id[actuator.target.split("/")[-1]] = actuator.id
  ctrl_ids_natural = [
    joint_name_to_ctrl_id[j] for j in joint_names if j in joint_name_to_ctrl_id
  ]
  return {
    "joint_ids_map": list(range(len(joint_names))),
    "step_dt": env.step_dt,
    "stiffness": env.sim.mj_model.actuator_gainprm[ctrl_ids_natural, 0].tolist(),
    "damping": (-env.sim.mj_model.actuator_biasprm[ctrl_ids_natural, 2]).tolist(),
    "default_joint_pos": robot.data.default_joint_pos[0].cpu().tolist(),
  }


def joint_position_action_cfg(env: ManagerBasedRlEnv, action_term_name: str) -> dict:
  """Build the `actions.JointPositionAction` block (scale/offset extraction)."""
  joint_action = env.action_manager.get_term(action_term_name)
  assert isinstance(joint_action, JointPositionAction)
  scale = joint_action._scale
  offset = joint_action._offset
  return {
    "clip": None,
    "joint_names": [".*"],
    "scale": scale[0].cpu().tolist() if hasattr(scale, "cpu") else scale,
    "offset": offset[0].cpu().tolist() if hasattr(offset, "cpu") else offset,
    "joint_ids": None,
  }


def build_observations_cfg(
  env: ManagerBasedRlEnv,
  obs_group: str,
  deploy_obs_name: Callable[[str], str | None],
  command_name_override: dict[str, str] | None = None,
) -> dict:
  """Build the `observations` block, renaming mjlab attribute names to the
  names the C++ deploy runtime's REGISTER_OBSERVATION macros expect.

  `deploy_obs_name(term_name)` must return the deploy-side name for a term,
  or None if that term has no known C++ counterpart. Terms with no
  counterpart raise rather than being silently dropped: the exported ONNX's
  input tensor still includes them, so a deploy.yaml missing them would not
  match the model and would silently feed it a wrong-shaped observation on
  the real robot.
  """
  command_name_override = command_name_override or {}
  obs_names = env.observation_manager.active_terms[obs_group]
  obs_dims = env.observation_manager.group_obs_term_dim[obs_group]

  observations: dict = {}
  unsupported: list[str] = []
  for term_name, dims in zip(obs_names, obs_dims):
    deploy_name = deploy_obs_name(term_name)
    if deploy_name is None:
      unsupported.append(term_name)
      continue

    term_cfg = env.observation_manager.get_term_cfg(obs_group, term_name)
    dim = dims[-1]

    params = dict(term_cfg.params or {})
    if "command_name" in params and params["command_name"] in command_name_override:
      params["command_name"] = command_name_override[params["command_name"]]

    if term_cfg.scale is None:
      scale_list = [1.0] * dim
    else:
      raw_scale = term_cfg.scale
      scale_list = raw_scale.cpu().tolist() if hasattr(raw_scale, "cpu") else raw_scale
      if isinstance(scale_list, (int, float)):
        scale_list = [float(scale_list)] * dim

    clip = None if term_cfg.clip is None else list(term_cfg.clip)

    observations[deploy_name] = {
      "params": params,
      "clip": clip,
      "scale": scale_list,
      "history_length": term_cfg.history_length or 1,
    }

  if unsupported:
    raise RuntimeError(
      "Observation terms with no known C++ deploy-side counterpart: "
      f"{unsupported}. The trained policy's input tensor includes them, so "
      "this deploy.yaml would not match the exported ONNX model. Add "
      "matching REGISTER_OBSERVATION entries under deploy/, or update the "
      "task's deploy name map."
    )

  return observations


def write_deploy_cfg(cfg: dict, out_dir: str, filename: str = "deploy.yaml") -> str:
  os.makedirs(out_dir, exist_ok=True)
  filepath = os.path.join(out_dir, filename)
  with open(filepath, "w") as f:
    yaml.dump(format_value(cfg), f, default_flow_style=None, sort_keys=False)
  return filepath
