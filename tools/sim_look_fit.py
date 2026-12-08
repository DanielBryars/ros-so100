"""Fit the camera terms of a look (gain, tint, gamma, vignette, lift) to pose-matched real/sim frame pairs.

    <python> tools/sim_look_fit.py <pairs.npz from sim_gap.py --dump> [--terms gain,tint,gamma,vignette,lift]

The pairs must have been dumped with the model terms (lighting) you intend to keep and no camera terms.
Per camera, minimises the difference in tone (per-frame colour quantiles, which needs no pixel
alignment) plus the difference in layout (frames averaged down to 16x12), and prints the camera part
of the look spec. A plain per-pixel difference is no use here: the content never lines up exactly and
the optimum is then a black image.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_look import Look  # noqa: E402


def spec_for(cam, x, terms):
    i = 0; out = []
    short = {'overhead_cam': 'overhead', 'wrist_cam': 'wrist'}[cam]
    if 'gain' in terms:
        out.append('%s.gain=%.3f' % (short, x[i])); i += 1
    if 'tint' in terms:
        out.append('%s.tint=%.3f,1.0,%.3f' % (short, x[i], x[i + 1])); i += 2
    if 'gamma' in terms:
        out.append('%s.gamma=%.3f' % (short, x[i])); i += 1
    if 'vignette' in terms:
        out.append('%s.vignette=%.3f' % (short, x[i])); i += 1
    if 'lift' in terms:
        out.append('%s.lift=%.4f' % (short, x[i])); i += 1
    return ';'.join(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('pairs'); ap.add_argument('--terms', default='gain,tint,gamma,vignette,lift')
    a = ap.parse_args(); terms = a.terms.split(',')
    z = np.load(a.pairs); parts = []
    for cam in ('overhead_cam', 'wrist_cam'):
        real, sim = z[cam + '_real'], z[cam + '_sim']
        x0 = ([1.0] if 'gain' in terms else []) + ([1.0, 1.0] if 'tint' in terms else []) + ([1.0] if 'gamma' in terms else []) + ([0.0] if 'vignette' in terms else []) + ([0.0] if 'lift' in terms else [])
        lo = ([0.05] if 'gain' in terms else []) + ([0.3, 0.3] if 'tint' in terms else []) + ([0.4] if 'gamma' in terms else []) + ([-0.5] if 'vignette' in terms else []) + ([-0.1] if 'lift' in terms else [])
        hi = ([6.0] if 'gain' in terms else []) + ([3.0, 3.0] if 'tint' in terms else []) + ([3.0] if 'gamma' in terms else []) + ([0.95] if 'vignette' in terms else []) + ([0.2] if 'lift' in terms else [])

        Q = np.linspace(2, 98, 25)
        rq = [np.percentile(r.reshape(-1, 3), Q, axis=0) for r in real]            # tone: per-frame quantiles per channel
        rb = [cv2.resize(r, (16, 12), interpolation=cv2.INTER_AREA).astype(np.float32) for r in real]   # layout: heavily averaged

        def measure(x, every=1):
            x = np.clip(x, lo, hi); look = Look(spec_for(cam, x, terms)); tone = []; lay = []
            for k in range(0, len(sim), every):
                o = look.post(cam, sim[k])
                tone.append(np.abs(np.percentile(o.reshape(-1, 3), Q, axis=0) - rq[k]).mean())
                lay.append(np.abs(cv2.resize(o, (16, 12), interpolation=cv2.INTER_AREA).astype(np.float32) - rb[k]).mean())
            return float(np.mean(tone)), float(np.mean(lay))

        loss = lambda x: sum(measure(x, 3))      # noqa: E731
        before = measure(np.array(x0))
        r = minimize(loss, np.array(x0), method='Powell', options={'xtol': 1e-2, 'ftol': 1e-3, 'maxfev': 800})
        x = np.clip(r.x, lo, hi); parts.append(spec_for(cam, x, terms)); after = measure(x)
        print('%-13s tone (quantile) error %5.1f -> %5.1f, layout (16x12) error %5.1f -> %5.1f of 255   %s' % (cam, before[0], after[0], before[1], after[1], parts[-1]))
    print('LOOK ' + ';'.join(parts))


if __name__ == '__main__':
    main()
