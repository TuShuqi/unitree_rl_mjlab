"""TienKung 3 flat-terrain motion-tracking environment configuration."""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

import src.tasks.tracking.mdp as mdp
from src.assets.robots import TK3_ACTION_SCALE, get_tk3_robot_cfg
from src.assets.robots.tiangong3.tk3_constants import (
  COLLISION_GEOM_PATTERN,
  DELAY_MAX_LAG,
  DELAY_MIN_LAG,
  FOOT_GEOM_PATTERN,
  HAND_GEOM_PATTERN,
)
from src.tasks.tracking.mdp import MotionCommandCfg
from src.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg


def tk3_flat_tracking_env_cfg(
  has_state_estimation: bool = False,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the TienKung 3 BeyondMimic tracking configuration.

  Defaults to no state-estimation obs in the actor
  (``motion_anchor_pos_b``, ``base_lin_vel``) for sim-to-real deployability.
  """
  cfg = make_tracking_env_cfg()

  cfg.scene.entities = {"robot": get_tk3_robot_cfg()}
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = TK3_ACTION_SCALE

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.motion_file = ""
  motion_cmd.adaptive_kernel_size = 5
  motion_cmd.velocity_range = {
    "x": (-0.25, 0.25),
    "y": (-0.25, 0.25),
    "z": (-0.1, 0.1),
    "roll": (-0.52 / 2, 0.52 / 2),
    "pitch": (-0.52 / 2, 0.52 / 2),
    "yaw": (-0.78 / 2, 0.78 / 2),
  }
  motion_cmd.anchor_body_name = "pelvis"
  motion_cmd.body_names = (
    "pelvis",
    "hip_roll_l_link",
    "knee_pitch_l_link",
    "ankle_roll_l_link",
    "hip_roll_r_link",
    "knee_pitch_r_link",
    "ankle_roll_r_link",
    "waist_pitch_link",
    "shoulder_roll_l_link",
    "elbow_pitch_l_link",
    "wrist_roll_l_link",
    "shoulder_roll_r_link",
    "elbow_pitch_r_link",
    "wrist_roll_r_link",
  )

  cfg.events["base_com"].params["asset_cfg"].body_names = ("pelvis",)

  # Match Tiangong3-mjlab push magnitude (smaller than base VELOCITY_RANGE).
  cfg.events["push_robot"].params["velocity_range"] = {
    "x": (-0.25, 0.25),
    "y": (-0.25, 0.25),
    "z": (-0.12, 0.12),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
  }

  # Physics-consistent mass/inertia scale in [0.7, 1.3].
  # Must run before ``base_com``: ``pseudo_inertia`` rebuilds body_ipos from
  # defaults (alpha leaves COM unchanged), which would otherwise wipe the
  # pelvis COM offset sampled by ``base_com``.
  cfg.events["body_mass"] = EventTermCfg(
    mode="startup",
    func=dr.pseudo_inertia,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
      "alpha_range": (0.5 * math.log(0.7), 0.5 * math.log(1.3)),
      "distribution": mdp.UNIFORM_MASS_SCALE_DISTRIBUTION,
    },
  )
  # Re-insert base_com after body_mass so EventManager startup order is correct.
  cfg.events["base_com"] = cfg.events.pop("base_com")
  cfg.events["joint_armature"] = EventTermCfg(
    mode="startup",
    func=dr.joint_armature,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "operation": "scale",
      "ranges": (0.8, 1.2),
    },
  )
  cfg.events["pd_gains"] = EventTermCfg(
    mode="startup",
    func=dr.pd_gains,
    params={
      "kp_range": (0.8, 1.2),
      "kd_range": (0.8, 1.2),
      "distribution": "uniform",
      "operation": "scale",
    },
  )
  cfg.events["joint_friction"] = EventTermCfg(
    mode="startup",
    func=dr.joint_friction,
    params={
      "ranges": (0.001, 0.4),
      "operation": "abs",
    },
  )
  # Contact friction DR:
  # 1) other collision geoms use the same range as Tiangong3-mjlab (0.1–1.0)
  # 2) foot / hand then override with dedicated ground-contact ranges
  cfg.events["other_friction"] = EventTermCfg(
    mode="startup",
    func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=COLLISION_GEOM_PATTERN),
      "operation": "abs",
      "ranges": (0.5, 1.0),
      "shared_random": True,
    },
  )
  cfg.events["foot_friction"].mode = "startup"
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOM_PATTERN
  cfg.events["foot_friction"].params["ranges"] = (0.6, 1.8)
  cfg.events["foot_friction"].params["shared_random"] = True
  cfg.events["hand_friction"] = EventTermCfg(
    mode="startup",
    func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=HAND_GEOM_PATTERN),
      "operation": "abs",
      "ranges": (0.5, 1.5),
      "shared_random": True,
    },
  )
  # mjlab clears DelayBuffer lags on Entity.reset (scene reset). Re-sample a
  # shared 0–4 step lag here; MotionCommand must only clear targets (not call
  # Entity.reset) so these lags survive command reset afterward.
  cfg.events["actuator_delay_reset"] = EventTermCfg(
    mode="reset",
    func=mdp.sync_actuator_delays,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "lag_range": (DELAY_MIN_LAG, DELAY_MAX_LAG),
    },
  )

  cfg.terminations["ee_body_pos"].params["body_names"] = (
    "ankle_roll_l_link",
    "ankle_roll_r_link",
    "wrist_roll_l_link",
    "wrist_roll_r_link",
  )
  cfg.terminations["anchor_pos"].params["threshold"] = 0.15
  cfg.terminations["anchor_ori"].params["threshold"] = 0.6
  cfg.terminations["ee_body_pos"].params["threshold"] = 0.15

  cfg.rewards["motion_joint_pos"] = RewardTermCfg(
    func=mdp.motion_joint_position_error_exp,
    weight=1.0,
    params={"command_name": "motion", "std": math.sqrt(0.1)},
  )
  cfg.rewards["motion_joint_vel"] = RewardTermCfg(
    func=mdp.motion_joint_velocity_error_exp,
    weight=0.5,
    params={"command_name": "motion", "std": math.sqrt(5.0)},
  )
  # Penalize raw PD demand above the rectangular peak effort envelope
  # (no TN speed derating on this branch).
  cfg.rewards["raw_action_torque_limit"] = RewardTermCfg(
    func=mdp.raw_action_torque_limit_penalty,
    weight=-10.0,
    params={
      "action_name": "joint_pos",
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
    },
  )

  cfg.viewer.body_name = "waist_pitch_link"
  cfg.viewer.distance = 3.5

  # The bundled TK3 reference motion is sampled at 100 Hz. With a 5 ms
  # simulation step, decimation=2 keeps one policy step per motion frame.
  cfg.decimation = 2
  cfg.episode_length_s = 20.0
  cfg.sim.nconmax = 50

  if not has_state_estimation:
    actor_terms = {
      name: term
      for name, term in cfg.observations["actor"].terms.items()
      if name not in ("motion_anchor_pos_b", "base_lin_vel")
    }
    cfg.observations["actor"] = ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
    )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)

    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.joint_position_range = (0.0, 0.0)
    motion_cmd.sampling_mode = "start"

  return cfg
