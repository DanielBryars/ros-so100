"""How the sim is lit and how its cameras respond: one spec string, used by sim_gap.py and friends.

    Look('')                                  the scene as so100_sim renders it
    Look('headlight=0.1,0.2;lamp=0.3,0.0,1.2,0.9;wrist.gain=0.35;wrist.gamma=1.4;wrist.tint=0.8,1.0,0.5;wrist.vignette=0.6')

model terms
  headlight=<ambient>,<diffuse>       MuJoCo's camera-mounted light (every camera lights what it looks at)
  sun=<diffuse>                       the scene's directional light from straight above
  lamp=<x>,<y>,<z>,<diffuse>[,<cutoff deg>]   turn the scene light into a spot lamp at that position, pointing down
  shadows=<0|1>                       whether the scene light casts shadows
  arm=<r>,<g>,<b>                     colour of the printed parts (material so100_printed; the scene has 0.45,0.80,0.20)
camera terms (prefix overhead. or wrist.), applied to the rendered image in this order
  gain=<g>            multiply (linear light: the render is taken as sRGB, see gamma)
  tint=<r>,<g>,<b>    per-channel multiply
  gamma=<g>           out = in ** g after the gains
  lift=<v>            add v (0..1) at the end: sensor black level
  vignette=<k>        multiply by 1 - k * (r / r_corner)^2
  blur=<sigma px>     gaussian blur
  plate=<png>         a photo of the empty bench from this (fixed) camera: only the sim's arm and block are drawn
                      over it, the camera terms above then apply to those pixels alone (sim_plate.py makes one)
"""
import cv2
import mujoco
import numpy as np


class Look:
    def __init__(self, spec=''):
        self.spec = spec.strip(); self.model_terms = {}; self.cam = {'overhead_cam': {}, 'wrist_cam': {}}
        for term in [t for t in self.spec.split(';') if t.strip()]:
            k, v = term.split('=', 1); k = k.strip(); vals = v.strip() if k.endswith('plate') else [float(x) for x in v.split(',')]
            if '.' in k:
                c, p = k.split('.'); self.cam[{'overhead': 'overhead_cam', 'wrist': 'wrist_cam'}[c]][p] = vals
            else:
                self.model_terms[k] = vals
        import re
        self.name = re.sub(r'[^A-Za-z0-9_-]', '', self.spec.replace(';', '_').replace(',', '-')) if self.spec else ''
        self.plates = {}
        for c, p in self.cam.items():
            if 'plate' in p:
                im = cv2.imread(p.pop('plate'))
                if im is None:
                    raise FileNotFoundError('plate image not found for ' + c)
                self.plates[c] = np.ascontiguousarray(im[:, :, ::-1])
        self._fg = None
        self._vig = {}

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
        p = self.cam[cam]
        if not p:
            return rgb
        x = rgb.astype(np.float32) / 255.0
        if 'gain' in p or 'tint' in p:
            x = x * (p.get('gain', [1.0])[0] * np.array(p.get('tint', [1.0, 1.0, 1.0]), np.float32))
        if 'gamma' in p:
            x = np.clip(x, 0, None) ** p['gamma'][0]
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

    def render(self, sim, cam):
        """One camera frame (RGB uint8) of a sim_replay.Sim with this look."""
        rgb = self.post(cam, sim.render(cam))
        if cam in self.plates:
            if self._fg is None:
                m = sim.model
                names = [m.body(i).name for i in range(m.nbody)]
                self._fg = np.array([i for i, n in enumerate(names) if n not in ('world', 'bowl')])
            mask = np.isin(sim.bodies(cam), self._fg)
            out = self.plates[cam].copy(); out[mask] = rgb[mask]
            return out
        return rgb
