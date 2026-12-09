"""How the sim is lit and how its cameras respond: one spec string, used by sim_node and the offline tools.

    Look('scene')     the scene file as it is: MuJoCo's headlight on every camera, plain mat
    Look('bench')     matched to the real bench (docs/experiments.md E16, E17): the default of sim.launch.py
    Look('bench_dark')  the same with the wrist camera darkened to the real one's tone
    Look('headlight=0.1,0.2;lamp=0.3,0.0,1.2,0.9;wrist.gain=0.35;wrist.gamma=1.4;wrist.tint=0.8,1.0,0.5')

model terms
  headlight=<ambient>,<diffuse>       MuJoCo's camera-mounted light (every camera lights what it looks at)
  sun=<diffuse>                       the scene's directional light from straight above
  lamp=<x>,<y>,<z>,<diffuse>[,<cutoff deg>]   turn the scene light into a spot lamp at that position, pointing down
  shadows=<0|1>                       whether the scene light casts shadows
  arm=<r>,<g>,<b>                     colour of the printed parts (material so100_printed; the scene has 0.45,0.80,0.20)
camera terms (prefix overhead. or wrist.), applied to the rendered image in this order
  gain=<g>            multiply (the render is taken as it comes, 0..1)
  tint=<r>,<g>,<b>    per-channel multiply
  gamma=<g>           out = in ** g after the gains
  vignette=<k>        multiply by 1 - k * (r / r_corner)^2
  lift=<v>            add v (0..1): sensor black level
  blur=<sigma px>     gaussian blur
  plate=<png>         a photo of the empty bench from this (fixed) camera: only the sim's arm and block are drawn
                      over it, and the camera terms above then apply to those pixels alone. tools/sim_plate.py
                      makes one from recorded episodes. A relative path is looked for from the working
                      directory, then from the repository root. The photo includes the bowl where it stood
                      on the bench (the scene's bowl position): the sim's bowl is not drawn, so do not move it.
"""
import os
import re

import cv2
import mujoco
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', '..', '..'))
CAMERA = {'overhead': 'overhead_cam', 'wrist': 'wrist_cam'}
LOOKS = {
    'scene': '',
    # 8 Dec 2026, from so100_real_teleop_v0_clean (docs/experiments.md E16, E17): headlight diffuse off (the real
    # wrist camera has no lamp on it), no cast shadows, arm colour as the overhead camera sees the printed
    # parts, the empty-bench photo behind the overhead camera. The wrist camera is left as rendered: every
    # exposure response fitted to the real wrist frames so far made T7 grasp more often and deliver far less
    # often (bench_dark is the one closest to the real frames' tone).
    'bench': 'headlight=0.3,0.0;shadows=0;arm=0.60,0.80,0.38;overhead.plate=scenes/looks/bench_overhead.png',
    'bench_dark': 'headlight=0.3,0.0;shadows=0;arm=0.60,0.80,0.38;overhead.plate=scenes/looks/bench_overhead.png;'
                  'wrist.gain=0.837;wrist.tint=0.708,1.0,0.591;wrist.gamma=1.697',
}


class Look:
    def __init__(self, spec=''):
        spec = (spec or '').strip()
        self.name = spec if spec in LOOKS else re.sub(r'[^A-Za-z0-9_-]', '', spec.replace(';', '_').replace(',', '-'))
        self.spec = LOOKS.get(spec, spec)
        self.model_terms = {}; self.cam = {c: {} for c in CAMERA.values()}; self.plates = {}
        for term in [t for t in self.spec.split(';') if t.strip()]:
            k, v = term.split('=', 1); k = k.strip()
            if '.' not in k:
                self.model_terms[k] = [float(x) for x in v.split(',')]
                continue
            c, p = k.split('.'); c = CAMERA[c]
            if p == 'plate':
                path = v.strip() if os.path.exists(v.strip()) else os.path.join(REPO_ROOT, v.strip())
                im = cv2.imread(path)
                if im is None:
                    raise FileNotFoundError('plate image not found for %s: %s' % (c, v.strip()))
                self.plates[c] = np.ascontiguousarray(im[:, :, ::-1])
            else:
                self.cam[c][p] = [float(x) for x in v.split(',')]
        self._fg = None; self._vig = {}; self._lut = {}

    def apply_model(self, m):
        t = self.model_terms
        if 'headlight' in t:
            m.vis.headlight.ambient[:] = t['headlight'][0]; m.vis.headlight.diffuse[:] = t['headlight'][1]
        if 'sun' in t:
            m.light_diffuse[0] = t['sun'][0]
        if 'shadows' in t:
            m.light_castshadow[0] = bool(t['shadows'][0])
        if 'arm' in t:
            m.mat_rgba[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, 'so100_printed'), :3] = t['arm']
        if 'lamp' in t:
            x, y, z, dif = t['lamp'][:4]
            m.light_type[0] = mujoco.mjtLightType.mjLIGHT_SPOT
            m.light_pos[0] = [x, y, z]; m.light_pos0[0] = [x, y, z]; m.light_dir[0] = [0, 0, -1]; m.light_dir0[0] = [0, 0, -1]
            m.light_diffuse[0] = dif; m.light_cutoff[0] = t['lamp'][4] if len(t['lamp']) > 4 else 60.0
            m.light_attenuation[0] = [1.0, 0.0, 0.0]

    def post(self, cam, rgb):
        """The camera terms applied to an RGB uint8 image."""
        p = self.cam[cam]
        if not p:
            return rgb
        if cam not in self._lut:      # gain, tint and gamma are per value: one table per channel
            v = np.arange(256, dtype=np.float32)[:, None] / 255.0 * (p.get('gain', [1.0])[0] * np.array(p.get('tint', [1.0, 1.0, 1.0]), np.float32))
            self._lut[cam] = np.clip(v, 0, None) ** p['gamma'][0] if 'gamma' in p else v
        lut = self._lut[cam]
        x = np.stack([lut[rgb[:, :, c], c] for c in range(3)], axis=-1)
        if 'vignette' in p:
            h, w = x.shape[:2]
            if (h, w) not in self._vig:
                yy, xx = np.mgrid[0:h, 0:w]; r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
                self._vig[(h, w)] = r2.astype(np.float32)[:, :, None]
            x = x * (1.0 - p['vignette'][0] * self._vig[(h, w)])
        if 'lift' in p:
            x = x + p['lift'][0]
        if 'blur' in p:
            x = cv2.GaussianBlur(x, (0, 0), p['blur'][0])
        return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)

    def needs_bodies(self, cam):
        return cam in self.plates

    def frame(self, cam, rgb, bodies, model):
        """One camera frame with this look. rgb: the plain render (RGB uint8); bodies: a function returning
        the body id per pixel of the same view, called only for a camera that has a plate."""
        out = self.post(cam, rgb)
        if cam not in self.plates:
            return out
        if self._fg is None:      # by body id + 1 (0: nothing rendered there): is this body drawn over the photo?
            self._fg = np.array([False] + [model.body(i).name not in ('world', 'bowl') for i in range(model.nbody)])
        mask = self._fg[bodies() + 1]
        plate = self.plates[cam]
        if plate.shape[:2] != out.shape[:2]:
            plate = self.plates[cam] = cv2.resize(plate, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_AREA)
        res = plate.copy(); res[mask] = out[mask]
        return res

    def render(self, sim, cam):
        """One camera frame (RGB uint8) of a tools/sim_replay.Sim with this look."""
        return self.frame(cam, sim.render(cam), lambda: sim.bodies(cam), sim.model)
