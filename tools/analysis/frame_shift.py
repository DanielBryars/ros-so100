"""How far named regions of an image move between frames, to a few hundredths of a pixel.

    python tools/analysis/frame_shift.py <reference.png> <other.png> [...] --roi name:x0,y0,x1,y1 [--roi ...]
    python tools/analysis/frame_shift.py <reference.png> --selftest --roi name:x0,y0,x1,y1

For each region: the shift (dx right, dy down, pixels) of the other frame's content that best matches the
reference region, by normalised cross-correlation of the grey images over a search of +/- 4 px in steps
of 0.5, then +/- 0.5 px in steps of 0.05 around the best (the other frame resampled with cubic
interpolation). Also prints the correlation there (near 1: the region looks the same; low: part of it
changed, read the shift with care). --selftest moves the reference frame by (+0.40, -0.70) px and by
(-1.30, +2.15) px and measures those. Used with bench/hover_frames.py to check that the arm's base stays
put as the arm reaches out.
"""
import argparse
import os

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('frames', nargs='+')
ap.add_argument('--roi', action='append', required=True)
ap.add_argument('--selftest', action='store_true')
args = ap.parse_args()


def grey(f):
    return cv2.GaussianBlur(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 0.7)


def moved(img, dx, dy):
    """img with its content moved by (dx, dy)."""
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def shift(ref, other, box):
    x0, y0, x1, y1 = box; pad = 8
    a = ref[y0:y1, x0:x1]; a = a - a.mean()
    big = other[y0 - pad:y1 + pad, x0 - pad:x1 + pad]

    def ncc(dx, dy):
        b = moved(big, -dx, -dy)[pad:-pad, pad:-pad]; b = b - b.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))
    best = max(((ncc(dx, dy), dx, dy) for dx in np.arange(-4, 4.01, 0.5) for dy in np.arange(-4, 4.01, 0.5)))
    best = max(((ncc(dx, dy), dx, dy) for dx in best[1] + np.arange(-0.5, 0.501, 0.05) for dy in best[2] + np.arange(-0.5, 0.501, 0.05)))
    return best[1], best[2], best[0]


ref = grey(args.frames[0])
others = [(os.path.basename(f), grey(f)) for f in args.frames[1:]]
if args.selftest:
    others = [('moved +0.40 -0.70', moved(ref, 0.40, -0.70)), ('moved -1.30 +2.15', moved(ref, -1.30, 2.15))]
for spec in args.roi:
    name, box = spec.rsplit(':', 1); box = tuple(int(v) for v in box.split(','))
    print('%s (%d, %d)-(%d, %d), against %s' % ((name,) + box + (os.path.basename(args.frames[0]),)))
    for label, img in others:
        print('   %-18s dx %+5.2f  dy %+5.2f  correlation %.3f' % ((label,) + shift(ref, img, box)))
