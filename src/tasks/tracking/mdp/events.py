"""Event terms for the tracking tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def sync_actuator_delays(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  lag_range: tuple[int, int],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Sample one delay lag per environment and apply it to every actuator.

  Actuators configured with a delay resample their lag every physics step unless
  ``delay_hold_prob`` suppresses it, and a reset zeroes the lag. Drawing the lag
  here keeps a single latency fixed for the whole episode and identical across
  joints, which matches a real robot's shared command bus.

  Args:
    env: The environment.
    env_ids: Environment IDs to set. If None, sets all environments.
    lag_range: Inclusive (min_lag, max_lag) range, in physics timesteps.
    asset_cfg: Asset configuration specifying which entity and actuators.
  """
  asset: Entity = env.scene[asset_cfg.name]

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.long)

  actuator_ids = asset_cfg.actuator_ids
  if isinstance(actuator_ids, list):
    actuators = [asset.actuators[i] for i in actuator_ids]
  else:
    actuators = asset.actuators[actuator_ids]

  delayed_actuators = [a for a in actuators if a.has_delay]
  if not delayed_actuators:
    return

  lags = torch.randint(
    lag_range[0],
    lag_range[1] + 1,
    (len(env_ids),),
    device=env.device,
    dtype=torch.long,
  )

  for actuator in delayed_actuators:
    actuator.set_lags(lags, env_ids)
