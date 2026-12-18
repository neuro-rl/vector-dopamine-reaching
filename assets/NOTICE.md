# Third-party notice: SO-101 arm model

The files in this directory (`so101_new_calib.urdf` and everything under
`stl/`) are **not original to this project**. They are the SO-101 robot
arm's CAD-derived URDF and mesh files, vendored unmodified from:

- **Upstream project**: TheRobotStudio/SO-ARM100
- **Repository**: https://github.com/TheRobotStudio/SO-ARM100
- **Path upstream**: `Simulation/SO101/so101_new_calib.urdf` (+ matching
  mesh files)
- **License**: Apache License, Version 2.0. Verified directly against the
  repository's own top-level `LICENSE` file on 2026-11-29 — full text
  included verbatim alongside this notice, at
  `LICENSE-SO-ARM100-APACHE-2.0.txt`.
- **Generated via**: the `onshape-to-robot` tool, from the project's own
  Onshape CAD document (link preserved in `so101_new_calib.urdf`'s own
  header comment).

No changes were made to these files' content. Apache 2.0 requires marking
any file that is changed from the original — none have been.

One known upstream caveat, relevant to anyone using these files for
anything torque-related (not a licensing issue, just worth knowing): every
joint's `effort` value in `so101_new_calib.urdf` is a known placeholder
(10), not the real servo's calibrated stall torque — see upstream issue
https://github.com/TheRobotStudio/SO-ARM100/issues/146. This project's own
code sources the real torque value (STS3215 servo datasheet) separately;
see `rate-model/env_pybullet.py`.
