"""Compare tracking checkpoints on one motion, without DR.

Picks among the latest checkpoints using tracking error, shuffle proxies,
and torque saturation — not training return.
"""

from __future__ import annotations

import csv
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import tyro
from prettytable import PrettyTable

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

from src.tasks.tracking.mdp import MotionCommand, MotionCommandCfg
from src.tasks.tracking.mdp import terminations as term_fns
from src.tasks.tracking.tracking_env_cfg import apply_no_dr_eval

_MODEL_ITER_RE = re.compile(r"model_(\d+)\.pt$")
_ANKLE_BODY_SUBSTR = "ankle_roll"

# Lower is better. Weights are for rank-sum (not raw units).
_SCORE_WEIGHTS: dict[str, float] = {
  "fail_frac": 4.0,
  "err_body_m": 3.0,
  "err_anchor_m": 2.0,
  "err_joint_rad": 2.0,
  "ankle_xy_err": 2.5,
  "action_rate": 1.5,
  "sat_frac": 2.0,
  "err_body_vel": 1.0,
}


@dataclass
class CompareConfig:
  motion_file: str
  checkpoints: list[str] = field(default_factory=list)
  run_dir: str | None = None
  """Run directory that contains model_*.pt. Default: newest run under logs/rsl_rl/<experiment>."""
  ckpt_glob: str = "model_*.pt"
  last: int = 10
  """Keep the last N checkpoints by iteration (the most recently saved). 0 = keep all."""
  every: int = 1
  """Keep every Nth checkpoint after sorting by iteration. Applied before --last."""
  device: str | None = None
  num_steps: int | None = None
  csv: str | None = None
  """Optional CSV path for the printed table."""


@dataclass
class _TermThresholds:
  anchor_pos: float
  anchor_ori: float
  ee_pos: float
  ee_bodies: tuple[str, ...]


class _RawTorqueProbe:
  """Unclipped PD torque vs rectangular effort, same idea as the train penalty."""

  def __init__(self, env: ManagerBasedRlEnv):
    robot = env.scene["robot"]
    action_term = env.action_manager.get_term("joint_pos")
    if not isinstance(action_term, JointPositionAction):
      raise TypeError("compare_ckpts expects a JointPositionAction named 'joint_pos'")

    from mjlab.actuator import BuiltinPositionActuator, XmlActuator
    from mjlab.actuator.actuator import TransmissionType

    joint_to_ctrl: dict[int, int] = {}
    for actuator in robot.actuators:
      if actuator.transmission_type != TransmissionType.JOINT:
        continue
      is_position = isinstance(actuator, BuiltinPositionActuator) or (
        isinstance(actuator, XmlActuator) and actuator.command_field == "position"
      )
      if not is_position:
        continue
      for joint_id, ctrl_id in zip(
        actuator.target_ids.tolist(),
        actuator.global_ctrl_ids.tolist(),
        strict=True,
      ):
        joint_to_ctrl[int(joint_id)] = int(ctrl_id)

    matches = action_term.target_ids[:, None] == torch.tensor(
      list(joint_to_ctrl.keys()), device=env.device, dtype=torch.long
    )[None, :]
    keep = torch.any(matches, dim=1)
    self._action_columns = torch.where(keep)[0]
    joint_ids = action_term.target_ids[keep]
    self._joint_ids = joint_ids
    self._ctrl_ids = torch.tensor(
      [joint_to_ctrl[int(j)] for j in joint_ids.tolist()],
      device=env.device,
      dtype=torch.long,
    )
    self._action_name = "joint_pos"

  def measure(self, env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
    robot = env.scene["robot"]
    action_term = env.action_manager.get_term(self._action_name)
    assert isinstance(action_term, JointPositionAction)

    raw_actions = action_term.raw_action[:, self._action_columns]
    scale = action_term.scale
    if isinstance(scale, torch.Tensor):
      scale = scale[:, self._action_columns]
    offset = action_term.offset
    if isinstance(offset, torch.Tensor):
      offset = offset[:, self._action_columns]

    target = raw_actions * scale + offset
    target = target - robot.data.encoder_bias[:, self._joint_ids]

    stiffness = env.sim.model.actuator_gainprm[:, self._ctrl_ids, 0]
    damping = -env.sim.model.actuator_biasprm[:, self._ctrl_ids, 2]
    raw_torque = (
      stiffness * (target - robot.data.joint_pos[:, self._joint_ids])
      - damping * robot.data.joint_vel[:, self._joint_ids]
    )
    force_range = env.sim.model.actuator_forcerange[:, self._ctrl_ids]
    limit = torch.where(raw_torque >= 0.0, force_range[..., 1], -force_range[..., 0])
    excess = torch.clamp(torch.abs(raw_torque) - limit, min=0.0)
    sat_frac = (excess > 0.0).float().mean(dim=-1)
    norm_excess = (excess / limit.clamp_min(1.0e-6)).mean(dim=-1)
    return sat_frac, norm_excess


def _iter_of(path: Path) -> int:
  match = _MODEL_ITER_RE.search(path.name)
  return int(match.group(1)) if match else 10**18


def _latest_run_dir(log_root: Path) -> Path:
  if not log_root.is_dir():
    raise FileNotFoundError(f"Log root not found: {log_root}")
  runs = [
    path
    for path in log_root.iterdir()
    if path.is_dir() and any(path.glob("model_*.pt"))
  ]
  if not runs:
    raise FileNotFoundError(f"No run with model_*.pt under {log_root}")
  return max(runs, key=lambda path: path.stat().st_mtime)


def _resolve_checkpoints(cfg: CompareConfig, log_root: Path) -> list[Path]:
  paths: list[Path] = [Path(p).expanduser().resolve() for p in cfg.checkpoints]
  run_dir: Path | None = None
  if cfg.run_dir is not None:
    run_dir = Path(cfg.run_dir).expanduser().resolve()
  elif not paths:
    run_dir = _latest_run_dir(log_root)
    print(f"[INFO] using latest run: {run_dir}")

  if run_dir is not None:
    if not run_dir.is_dir():
      raise FileNotFoundError(f"run_dir not found: {run_dir}")
    paths.extend(run_dir.glob(cfg.ckpt_glob))

  unique: list[Path] = []
  seen: set[Path] = set()
  for path in paths:
    if path in seen:
      continue
    if not path.exists():
      raise FileNotFoundError(f"Checkpoint not found: {path}")
    unique.append(path)
    seen.add(path)

  if not unique:
    raise ValueError("Provide --checkpoints, --run-dir, or a run under logs/rsl_rl.")

  unique = sorted(unique, key=_iter_of)
  if cfg.every > 1:
    unique = unique[:: cfg.every]
  if cfg.last > 0:
    unique = unique[-cfg.last :]
  print(f"[INFO] {len(unique)} checkpoints: {unique[0].name} .. {unique[-1].name}")
  return unique


def _snapshot_term_thresholds(env_cfg) -> _TermThresholds:
  terms = env_cfg.terminations
  ee_bodies = tuple(terms["ee_body_pos"].params.get("body_names", ()))
  return _TermThresholds(
    anchor_pos=float(terms["anchor_pos"].params["threshold"]),
    anchor_ori=float(terms["anchor_ori"].params["threshold"]),
    ee_pos=float(terms["ee_body_pos"].params["threshold"]),
    ee_bodies=ee_bodies,
  )


def _would_fail(env: ManagerBasedRlEnv, thresholds: _TermThresholds) -> torch.Tensor:
  from mjlab.managers.scene_entity_config import SceneEntityCfg

  failed = term_fns.bad_anchor_pos_z_only(
    env, command_name="motion", threshold=thresholds.anchor_pos
  )
  failed = failed | term_fns.bad_anchor_ori(
    env,
    asset_cfg=SceneEntityCfg("robot"),
    command_name="motion",
    threshold=thresholds.anchor_ori,
  )
  if thresholds.ee_bodies:
    failed = failed | term_fns.bad_motion_body_pos_z_only(
      env,
      command_name="motion",
      threshold=thresholds.ee_pos,
      body_names=thresholds.ee_bodies,
    )
  return failed


def _reset_obs(env: RslRlVecEnvWrapper) -> torch.Tensor:
  result = env.reset()
  if isinstance(result, tuple):
    return result[0]
  return result


def _step(
  env: RslRlVecEnvWrapper, actions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  out = env.step(actions)
  return out[0], out[2]


def _mean(values: list[torch.Tensor]) -> float:
  if not values:
    return float("nan")
  return float(torch.stack(values).mean().item())


def _p95(values: list[torch.Tensor]) -> float:
  if not values:
    return float("nan")
  stacked = torch.stack(values).flatten()
  return float(torch.quantile(stacked, 0.95).item())


def _eval_one(
  env: RslRlVecEnvWrapper,
  policy,
  thresholds: _TermThresholds,
  probe: _RawTorqueProbe,
  num_steps: int,
) -> dict[str, float]:
  raw_env = env.unwrapped
  command = raw_env.command_manager.get_term("motion")
  assert isinstance(command, MotionCommand)

  ankle_ids = [
    i for i, name in enumerate(command.cfg.body_names) if _ANKLE_BODY_SUBSTR in name
  ]

  obs = _reset_obs(env)
  prev_action: torch.Tensor | None = None
  first_fail_step: int | None = None
  fail_hits = 0
  series: dict[str, list[torch.Tensor]] = {
    "error_anchor_pos": [],
    "error_anchor_rot": [],
    "error_body_pos": [],
    "error_joint_pos": [],
    "error_body_lin_vel": [],
    "ankle_xy_speed": [],
    "ankle_xy_err": [],
    "action_rate": [],
    "sat_frac": [],
    "sat_excess": [],
  }

  for step in range(num_steps):
    with torch.inference_mode():
      actions = policy(obs)
    obs, _dones = _step(env, actions)

    if prev_action is not None:
      series["action_rate"].append((actions - prev_action).abs().mean(dim=-1))
    prev_action = actions.detach()

    sat_frac, sat_excess = probe.measure(raw_env)
    series["sat_frac"].append(sat_frac)
    series["sat_excess"].append(sat_excess)

    for key in (
      "error_anchor_pos",
      "error_anchor_rot",
      "error_body_pos",
      "error_joint_pos",
      "error_body_lin_vel",
    ):
      metric = command.metrics.get(key)
      if metric is not None:
        series[key].append(metric.detach())

    if ankle_ids:
      robot_xy = command.robot_body_lin_vel_w[:, ankle_ids, :2]
      ref_xy = command.body_lin_vel_w[:, ankle_ids, :2]
      series["ankle_xy_speed"].append(robot_xy.norm(dim=-1).mean(dim=-1))
      series["ankle_xy_err"].append((robot_xy - ref_xy).norm(dim=-1).mean(dim=-1))

    failed = bool(_would_fail(raw_env, thresholds)[0].item())
    if failed:
      fail_hits += 1
      if first_fail_step is None:
        first_fail_step = step

  step_dt = float(raw_env.step_dt)
  return {
    "steps": float(num_steps),
    "first_fail_s": (
      float("nan") if first_fail_step is None else first_fail_step * step_dt
    ),
    "fail_frac": fail_hits / max(num_steps, 1),
    "err_anchor_m": _mean(series["error_anchor_pos"]),
    "err_body_m": _mean(series["error_body_pos"]),
    "err_body_p95": _p95(series["error_body_pos"]),
    "err_joint_rad": _mean(series["error_joint_pos"]),
    "err_body_vel": _mean(series["error_body_lin_vel"]),
    "ankle_xy_mps": _mean(series["ankle_xy_speed"]),
    "ankle_xy_err": _mean(series["ankle_xy_err"]),
    "action_rate": _mean(series["action_rate"]),
    "sat_frac": _mean(series["sat_frac"]),
    "sat_excess": _mean(series["sat_excess"]),
  }


def _rank_values(values: list[float]) -> list[int]:
  order = sorted(range(len(values)), key=lambda i: values[i])
  ranks = [0] * len(values)
  for rank, index in enumerate(order):
    ranks[index] = rank
  return ranks


def _score_rows(rows: list[dict[str, float | str]]) -> list[dict[str, float | str]]:
  n = len(rows)
  ranks: dict[str, list[int]] = {}
  for key in _SCORE_WEIGHTS:
    ranks[key] = _rank_values([float(row[key]) for row in rows])

  scored: list[dict[str, float | str]] = []
  for i, row in enumerate(rows):
    score = sum(_SCORE_WEIGHTS[key] * ranks[key][i] for key in _SCORE_WEIGHTS)
    scored.append({**row, "score": score})
  order = sorted(range(n), key=lambda i: float(scored[i]["score"]))
  for place, index in enumerate(order, start=1):
    scored[index]["rank"] = float(place)
  return scored


def _fmt_cell(key: str, value: float | str) -> str:
  if key == "ckpt":
    return str(value)
  if key == "pick":
    return str(value)
  if key in {"fail_frac", "sat_frac"}:
    return f"{100.0 * float(value):.1f}"
  if key == "first_fail_s":
    return "ok" if value != value else f"{float(value):.2f}"
  if key == "rank":
    return str(int(float(value)))
  return f"{float(value):.4f}"


def _print_table(rows: list[dict[str, float | str]]) -> PrettyTable:
  columns = [
    ("rank", "#"),
    ("pick", ""),
    ("ckpt", "ckpt"),
    ("first_fail_s", "fail_s"),
    ("fail_frac", "fail%"),
    ("err_body_m", "body_m"),
    ("err_body_p95", "body_p95"),
    ("err_anchor_m", "anchor_m"),
    ("err_joint_rad", "joint"),
    ("ankle_xy_err", "碎步"),
    ("action_rate", "act_rate"),
    ("sat_frac", "sat%"),
    ("sat_excess", "sat_ex"),
  ]
  table = PrettyTable([title for _, title in columns])
  for row in rows:
    table.add_row([_fmt_cell(key, row[key]) for key, _title in columns])
  return table


def _recommend(rows: list[dict[str, float | str]]) -> dict[str, float | str]:
  survivors = [row for row in rows if float(row["fail_frac"]) == 0.0]
  pool = survivors or rows
  return min(pool, key=lambda row: float(row["score"]))


def _reason_lines(best: dict[str, float | str], rows: list[dict[str, float | str]]) -> list[str]:
  def _best_of(key: str) -> bool:
    values = [float(row[key]) for row in rows]
    return float(best[key]) <= min(values) + 1e-12

  lines = []
  if float(best["fail_frac"]) == 0.0:
    lines.append("followed the full motion without crossing train fail thresholds")
  else:
    lines.append(
      f"least time over fail thresholds (fail%={100.0 * float(best['fail_frac']):.1f})"
    )
  if _best_of("err_body_m"):
    lines.append("lowest mean body tracking error")
  else:
    lines.append(f"body_m={float(best['err_body_m']):.4f} m (not the lowest, but best overall rank)")
  if _best_of("ankle_xy_err"):
    lines.append("least 碎步 (lowest ankle xy tracking error)")
  else:
    lines.append(f"碎步 ankle_err={float(best['ankle_xy_err']):.4f} m/s")
  if _best_of("sat_frac"):
    lines.append("least torque saturation")
  else:
    lines.append(f"sat%={100.0 * float(best['sat_frac']):.1f}")
  return lines


def run_compare(task_id: str, cfg: CompareConfig) -> None:
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  motion_path = Path(cfg.motion_file).expanduser().resolve()
  if not motion_path.exists():
    raise FileNotFoundError(f"Motion file not found: {motion_path}")

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  log_root = Path("logs") / "rsl_rl" / agent_cfg.experiment_name
  checkpoints = _resolve_checkpoints(cfg, log_root)
  thresholds = _snapshot_term_thresholds(env_cfg)
  apply_no_dr_eval(env_cfg)

  motion_cmd = env_cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.motion_file = str(motion_path)
  env_cfg.scene.num_envs = 1

  print(f"[INFO] motion: {motion_path}")
  print("[INFO] no DR / no delay resample / no obs noise / no auto-reset terms")
  print(
    "[INFO] fail uses train thresholds: "
    f"anchor_z>{thresholds.anchor_pos}, "
    f"ori>{thresholds.anchor_ori}, "
    f"ee_z>{thresholds.ee_pos} {thresholds.ee_bodies}"
  )

  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
  env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
  command = raw_env.command_manager.get_term("motion")
  assert isinstance(command, MotionCommand)
  num_steps = cfg.num_steps or int(command.motion.time_step_total)
  print(f"[INFO] steps: {num_steps} ({num_steps * float(raw_env.step_dt):.2f}s)")

  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  probe = _RawTorqueProbe(raw_env)

  rows: list[dict[str, float | str]] = []
  try:
    for ckpt in checkpoints:
      print(f"[INFO] evaluating {ckpt.name}")
      runner.load(
        str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device
      )
      policy = runner.get_inference_policy(device=device)
      metrics = _eval_one(env, policy, thresholds, probe, num_steps)
      rows.append(
        {
          "ckpt": ckpt.name,
          "ckpt_path": str(ckpt),
          **metrics,
        }
      )
  finally:
    env.close()

  rows = _score_rows(rows)
  best = _recommend(rows)
  for row in rows:
    row["pick"] = "*" if row["ckpt"] == best["ckpt"] else ""
  rows.sort(key=lambda row: (0 if row["pick"] else 1, float(row["score"])))
  for place, row in enumerate(rows, start=1):
    row["rank"] = float(place)

  table = _print_table(rows)
  print()
  print(table)
  print()
  print(f"Recommended: {best['ckpt_path']}")
  for line in _reason_lines(best, rows):
    print(f"  - {line}")
  print()
  print(
    "Play it:\n"
    f"  uv run python scripts/play.py {task_id} "
    f"--motion-file {motion_path} "
    f"--checkpoint-file {best['ckpt_path']} "
    "--export-onnx False"
  )
  print()
  print(
    "Read: #1 is the pick. fail% is time over train kill thresholds. "
    "碎步 is ankle xy velocity error vs the motion. sat% is unclipped PD over effort. "
    "Training return is ignored."
  )

  if cfg.csv is not None:
    csv_path = Path(cfg.csv).expanduser().resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [key for key in rows[0].keys() if key != "pick"]
    with csv_path.open("w", newline="") as handle:
      writer = csv.DictWriter(handle, fieldnames=fieldnames)
      writer.writeheader()
      for row in rows:
        writer.writerow({key: row[key] for key in fieldnames})
    print(f"[INFO] wrote {csv_path}")


def main() -> None:
  import mjlab
  import mjlab.tasks  # noqa: F401
  import src.tasks

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    CompareConfig,
    args=remaining_args,
    default=CompareConfig(motion_file=""),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  if not args.motion_file:
    raise ValueError("Tracking compare requires --motion-file /path/to/motion.npz.")
  run_compare(chosen_task, args)


if __name__ == "__main__":
  main()
