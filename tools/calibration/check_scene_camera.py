#!/usr/bin/env python
"""Check that the scene's overhead camera is the real one: same pose as the installed extrinsics, same
intrinsics as the camera's calibration, and that MuJoCo really draws points where that camera model says.

    python tools/calibration/check_scene_camera.py            # exits 1 if anything is off

Three checks:
  pose        the scene camera's position and orientation against config/overhead_cam_extrinsics.yaml
  intrinsics  so100_expert.perception.scene_camera_matrix() of the scene camera against config/overhead_cam.yaml
  rendering   small balls placed at known base-frame points on and above the mat are rendered through the
              scene camera, and their centres in the picture compared with Camera.project() (the function the
              expert uses, OpenCV convention) on the extrinsics and the calibration

The third is the one that catches a sign convention: on 30 Nov 2026 the principal point went into MuJoCo
with OpenCV's sign and the camera pose came out 16 mm off (docs/experiments.md E21).
Needs a display or MUJOCO_GL=egl for MuJoCo's renderer.
"""
import os
import sys

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'ros2_ws', 'src', 'so100_expert'))
from so100_expert.perception import Camera, scene_camera_matrix   # noqa: E402

SCENE = os.path.join(REPO, 'scenes', 'so100_with_wrist_cam.xml')
CONFIG = os.path.join(REPO, 'ros2_ws', 'src', 'so100_telemetry', 'config')
W, H = 640, 480
POINTS = [(x, y, z) for z in (0.0, 0.10, 0.20) for x in (0.10, 0.22, 0.34) for y in (-0.20, 0.0, 0.20)]
MARK = np.array([1.0, 0.0, 1.0, 1.0])     # magenta: nothing in the scene has it


def main():
    ext_path, info_path = os.path.join(CONFIG, 'overhead_cam_extrinsics.yaml'), os.path.join(CONFIG, 'overhead_cam.yaml')
    ext = yaml.safe_load(open(ext_path))
    K_real = np.array(yaml.safe_load(open(info_path))['camera_matrix']['data'], float).reshape(3, 3)
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, 'overhead_cam')
    ok = True

    # pose: MuJoCo cameras look along -z with +y up; the yaml holds the optical frame (z forward, y down)
    R_scene = d.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    dpos = 1000 * np.linalg.norm(d.cam_xpos[cam] - np.array(ext['translation']))
    dang = np.degrees((Rot.from_matrix(R_scene).inv() * Rot.from_quat(ext['rotation_xyzw'])).magnitude())
    good = dpos < 0.05 and dang < 0.01
    ok &= good
    print('pose        scene camera against the extrinsics file: %.3f mm, %.4f deg   %s' % (dpos, dang, 'ok' if good else 'DIFFERENT'))

    K = scene_camera_matrix(m, cam, W, H)
    dk = np.abs(K - K_real).max()
    good = dk < 0.02
    ok &= good
    print('intrinsics  scene fx %.3f fy %.3f cx %.3f cy %.3f against the calibration fx %.3f fy %.3f cx %.3f cy %.3f   %s' % (
        K[0, 0], K[1, 1], K[0, 2], K[1, 2], K_real[0, 0], K_real[1, 1], K_real[0, 2], K_real[1, 2], 'ok' if good else 'DIFFERENT'))

    # rendering: one ball at a time and nothing else drawn, so that nothing hides it
    model_cam = Camera(ext_path, info_path)
    nothing = mujoco.MjvOption()
    nothing.geomgroup[:] = 0
    r = mujoco.Renderer(m, H, W)
    errs = []
    for p in POINTS:
        r.update_scene(d, camera=cam, scene_option=nothing)
        g = r.scene.geoms[r.scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.006, 0.0, 0.0]), np.array(p, float), np.eye(3).ravel(), MARK.astype(np.float32))
        g.emission = 1.0
        r.scene.ngeom += 1
        im = r.render().astype(int)
        ys, xs = np.nonzero((im[:, :, 0] > 120) & (im[:, :, 1] < 90) & (im[:, :, 2] > 120))
        want = model_cam.project(p)
        if len(xs) < 12:
            if 4 <= want[0] < W - 4 and 4 <= want[1] < H - 4:
                errs.append((p, want, None))
            continue
        errs.append((p, want, np.array([xs.mean() + 0.5, ys.mean() + 0.5]) - want))
    r.close()
    seen = [e for e in errs if e[2] is not None]
    lost = [e for e in errs if e[2] is None]
    worst = max(np.abs(e[2]).max() for e in seen) if seen else float('nan')
    good = bool(seen) and not lost and worst < 0.6
    ok &= good
    print('rendering   %d balls at known points (mat, 0.10 and 0.20 m up): drawn within %.2f px of where the extrinsics and calibration put them   %s' % (
        len(seen), worst, 'ok' if good else 'DIFFERENT'))
    for p, want, e in errs:
        if e is None or np.abs(e).max() >= 0.6:
            print('   point %s expected at (%.1f, %.1f): %s' % (p, want[0], want[1], 'not found in the picture' if e is None else 'drawn %+.2f, %+.2f px away' % tuple(e)))
    print('scene camera is the real camera' if ok else 'scene camera and real camera DISAGREE')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
