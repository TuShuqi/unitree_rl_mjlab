"""Asset loading helpers.

``update_assets`` was provided by ``mjlab.utils.os`` up to mjlab 1.2.0 and removed
in later releases; it is kept here since the robot specs in this repository embed
their meshes as bytes rather than relying on on-disk path resolution at compile
time.
"""

from pathlib import Path
from typing import Any, Dict


def update_assets(
  assets: Dict[str, Any],
  path: str | Path,
  meshdir: str | None = None,
  glob: str = "*",
  recursive: bool = False,
) -> None:
  """Update assets dictionary with files from a directory.

  Args:
    assets: Dictionary to update with file contents. Keys are asset paths, values
      are file contents as bytes.
    path: Path to directory containing asset files.
    meshdir: Optional mesh directory prefix, typically `spec.meshdir`. If provided,
      will be prepended to asset keys (e.g., "mesh.obj" becomes "custom_dir/mesh.obj").
    glob: Glob pattern for file matching. Defaults to "*" (all files).
    recursive: If True, recursively search subdirectories.
  """
  for f in Path(path).glob(glob):
    if f.is_file():
      asset_key = f"{meshdir}/{f.name}" if meshdir else f.name
      assets[asset_key] = f.read_bytes()
    elif f.is_dir() and recursive:
      update_assets(assets, f, meshdir, glob, recursive)
