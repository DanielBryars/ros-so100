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
from scipy.optimize import differential_evolution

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
    ap.add_argument('--vignette-max', type=float, default=0.5, help='upper bound: with a free vignette the fit darkens everything but the image centre, which a real lens does not do')
    ap.add_argument('--cameras', default='overhead_cam,wrist_cam')
    ap.add_argument('--every', type=int, default=2, help='use every Nth pair')
    a = ap.parse_args(); terms = a.terms.split(',')
    z = np.load(a.pairs); parts = []; a_every = a.every
    for cam in a.cameras.split(','):
        real, sim = z[cam + '_real'], z[cam + '_sim']
        x0 = ([1.0] if 'gain' in terms else []) + ([1.0, 1.0] if 'tint' in terms else []) + ([1.0] if 'gamma' in terms else []) + ([0.0] if 'vignette' in terms else []) + ([0.0] if 'lift' in terms else [])
        lo = ([0.05] if 'gain' in terms else []) + ([0.3, 0.3] if 'tint' in terms else []) + ([0.4] if 'gamma' in terms else []) + ([-0.5] if 'vignette' in terms else []) + ([-0.1] if 'lift' in terms else [])
        hi = ([6.0] if 'gain' in terms else []) + ([3.0, 3.0] if 'tint' in terms else []) + ([3.0] if 'gamma' in terms else []) + ([a.vignette_max] if 'vignette' in terms else []) + ([0.2] if 'lift' in terms else [])

        # work on 80x60 copies: quantiles and layout survive it and a global search becomes affordable
        small = lambda a: np.stack([cv2.resize(f, (80, 60), interpolation=cv2.INTER_AREA) for f in a[::a_every]])   # noqa: E731
        real_s, sim_s = small(real), small(sim)
        Q = np.linspace(2, 98, 25)
        rq = np.stack([np.percentile(r.reshape(-1, 3), Q, axis=0) for r in real_s])           # tone: per-frame quantiles per channel
        lay = lambda a: a.astype(np.float32).reshape(len(a), 12, 5, 16, 5, 3).mean((2, 4))   # noqa: E731  layout: 16x12 block means
        rb = lay(real_s)

        def measure(x):
            look = Look(spec_for(cam, np.clip(x, lo, hi), terms))
            o = np.stack([look.post(cam, f) for f in sim_s])
            oq = np.stack([np.percentile(f.reshape(-1, 3), Q, axis=0) for f in o])
            return float(np.abs(oq - rq).mean()), float(np.abs(lay(o) - rb).mean())

        before = measure(np.array(x0))
        r = differential_evolution(lambda x: sum(measure(x)), list(zip(lo, hi)), seed=0, popsize=12, maxiter=40, tol=1e-3, polish=False, x0=np.array(x0))
        x = np.clip(r.x, lo, hi); parts.append(spec_for(cam, x, terms)); after = measure(x)
        print('%-13s tone (quantile) error %5.1f -> %5.1f, layout (16x12) error %5.1f -> %5.1f of 255   %s' % (cam, before[0], after[0], before[1], after[1], parts[-1]))
    print('LOOK ' + ';'.join(parts))


if __name__ == '__main__':
    main()
