"""Single-joint sweep touches: repeatability, direction, pitch, and which kind of error fits.

    python tools/analysis/sweep_points.py "outputs/touch_20261209/s1/*.csv" --csv outputs/touch_20261209/s1/points.csv
    python tools/analysis/sweep_fit.py outputs/touch_20261209/s1/points.csv [--cond w200]

Works on the per-touch table written by sweep_points.py. Three heights per touch, all of the model's lowest
gripper vertex (mm; 0 if model and arm agreed):

  touch     at the moment the real tip touches the mat
  no load   where the swept motor would carry nothing while the tip is held (midway between the way down
            and the way up, which differ by the joint's friction): the part of `touch` that does not go
            with the load. Shoulder-lift sweeps only.
  give      touch - no load: the part that goes with the load

and for each:

  repeats   spread between repeats of the same touch: the noise everything else is judged against
  side      +y against -y (a base or mat tilt is odd in y; anything inside the arm is even)
  pitch     the same spot with the gripper at other pitches (moves the elbow and wrist, not the reach)
  models    fixed errors (height, mat plane, a constant angle error per joint: -Jz x error) and compliance
            (a joint gives by c x its gravity torque beyond its encoder: c x torque x Jz, c >= 0), compared
            by residual sd and by leaving one place out at a time (every touch aimed at that x, y).
"""
import argparse
import csv
import sys

import numpy as np
from scipy.optimize import lsq_linear

ap = argparse.ArgumentParser()
ap.add_argument('points')
ap.add_argument('--cond', default='', help='condition to analyse (the @text of the file names); default the unmarked touches')
args = ap.parse_args()

R = [r for r in csv.DictReader(open(args.points)) if r['cond'] == args.cond]
if not R:
    sys.exit('no touches with condition %r' % args.cond)
num = lambda k: np.array([float(r[k]) for r in R])      # noqa: E731
x, y, pitch = num('x'), num('y'), num('pitch')
tx, ty = num('touch_x'), num('touch_y'); reach = np.hypot(tx, ty)
jt = np.array([r['joint'] for r in R]); sl = jt == 'sl'
touch = num('touch_lowest_mm'); off = touch - num('touch_tip_mm')       # lowest vertex below the tip point
doubt = np.abs(num('loadcorner_tip_mm') - num('touch_tip_mm')) > 3.0     # the two corners disagree: the touch was not read cleanly
touch = np.where(doubt, np.nan, touch)
noload = np.where(sl, num('noload_mid_mm') + off, np.nan); give = touch - noload
lift_off = num('liftoff_tip_mm') + off; load_corner = num('loadcorner_tip_mm') + off
Jz = np.c_[[num('Jz%d' % i) for i in range(1, 6)]].T; tau = np.c_[[num('tau%d' % i) for i in range(1, 6)]].T
spot = np.array(['%s p%02.0f x%.2f y%+.2f' % (j, p, a, b) for j, p, a, b in zip(jt, pitch, x, y)])
spots = sorted(set(spot)); first = {s: int(np.where(spot == s)[0][0]) for s in spots}
print('%d touches at %d spots (condition %r)' % (len(R), len(spots), args.cond))
if doubt.any():
    print('touch height not used where the encoder corner and the load corner are more than 3 mm apart: ' + ', '.join(
        '%s (%+.1f against %+.1f)' % (r['tag'], float(r['touch_tip_mm']), float(r['loadcorner_tip_mm'])) for r, d in zip(R, doubt) if d))


def spot_means(v):
    return {s: float(np.nanmean(v[spot == s])) for s in spots if np.isfinite(v[spot == s]).any()}


def rep_sd(v):
    dev, k = [], 0
    for s in spots:
        w = v[spot == s]; w = w[np.isfinite(w)]
        if len(w) > 1:
            dev += list(w - w.mean()); k += 1
    return (np.sqrt(np.sum(np.square(dev)) / (len(dev) - k)), k) if k else (np.nan, 0)


T, N, G = spot_means(touch), spot_means(noload), spot_means(give)
print('\nrepeats (sd of one touch about its spot mean; mm):  touch %.2f   no load %.2f   give %.2f   (%d spots touched more than once)' % (
    rep_sd(touch)[0], rep_sd(noload)[0], rep_sd(give)[0], rep_sd(touch)[1]))
k = np.isfinite(lift_off) & np.isfinite(load_corner) & np.isfinite(touch)
print('three readings of the touch height: load corner - touch %+.2f (sd %.2f), lift-off - touch %+.2f (sd %.2f) mm over %d touches' % (
    (load_corner - touch)[k].mean(), (load_corner - touch)[k].std(), (lift_off - touch)[k].mean(), (lift_off - touch)[k].std(), k.sum()))
print('lift-off - touch, median %+.2f mm, half of them within %.2f mm' % (np.median((lift_off - touch)[k]), np.median(np.abs((lift_off - touch)[k] - np.median((lift_off - touch)[k])))))

print('\nmethod: elbow sweep against shoulder-lift sweep aimed at the same point (they touch a little apart; reach of each touch in brackets)')
dm = []
for s in spots:
    if s.startswith('el') and 'sl' + s[2:] in T:
        o = 'sl' + s[2:]; dm.append(T[s] - T[o])
        print('  %s: elbow %+5.1f (%.3f)  shoulder lift %+5.1f (%.3f)  difference %+4.1f mm' % (s[3:], T[s], reach[first[s]], T[o], reach[first[o]], dm[-1]))
if dm:
    print('  mean difference %+.2f mm, sd %.2f' % (np.mean(dm), np.std(dm)))

print('\nside: the same shoulder-lift sweep at +y and at -y (pitch 10)       touch: +y    -y   diff |  no load: diff |  give: diff')
dd = []
for s in spots:
    i = first[s]
    if y[i] > 0 and jt[i] == 'sl':
        o = '%s p%02.0f x%.2f y%+.2f' % (jt[i], pitch[i], x[i], -y[i])
        if o in T:
            dd.append((y[i], T[s] - T[o], N[s] - N[o], G[s] - G[o]))
            print('  x %.2f y +/-%.2f (reach %.3f)                                   %+5.1f %+5.1f  %+4.1f |          %+4.1f  |       %+4.1f' % (x[i], y[i], np.hypot(x[i], y[i]), T[s], T[o], *dd[-1][1:]))
if dd:
    dd = np.array(dd); se = dd[:, 1:].std(axis=0, ddof=1) / np.sqrt(len(dd))
    print('  mean difference (+y minus -y) over %d pairs: touch %+.2f (se %.2f), no load %+.2f (se %.2f), give %+.2f (se %.2f) mm' % (len(dd), dd[:, 1].mean(), se[0], dd[:, 2].mean(), se[1], dd[:, 3].mean(), se[2]))
    slope = np.sum(dd[:, 1] * 2 * dd[:, 0]) / np.sum((2 * dd[:, 0]) ** 2)
    print('  touch difference per metre between the two touches: %.1f mm per m (a tilt of %.2f deg about the forward axis)' % (slope, np.degrees(np.arctan(slope / 1000))))

ps = sorted(set(pitch[sl & (y == 0)])); xs = sorted(set(x[sl & (y == 0)]))
for name, M in (('touch', T), ('no load', N), ('give', G)):
    print('\npitch: shoulder-lift sweeps straight ahead (y = 0), %s by pitch (mm)' % name)
    print('   x     ' + '  '.join('pitch %2.0f' % p for p in ps))
    for xx in xs:
        print('  %.2f   ' % xx + '  '.join(('  %+5.1f ' % M[s]) if (s := 'sl p%02.0f x%.2f y%+.2f' % (p, xx, 0.0)) in M else '     -  ' for p in ps))

# models: each term is (kind, column); kind h = height (mm), s = slope (mm per m), a = angle error (shown in degrees), c = compliance (rad per N m, >= 0)
one = np.ones_like(touch); INF = np.inf
SL, EL, WF = 1, 2, 3
H, Rr, Xx, Yy = ('h', one), ('s', reach), ('s', tx), ('s', ty)
ang = lambda j: ('a', -1000 * Jz[:, j])                    # noqa: E731
comp = lambda j: ('c', 1000 * tau[:, j] * Jz[:, j])        # noqa: E731
place = np.array(['%.2f %+.2f' % (a, b) for a, b in zip(x, y)])      # leave out every touch aimed at one (x, y): all joints, pitches, repeats


def fit(A, b, lo):
    return lsq_linear(A, b, bounds=(lo, np.full(A.shape[1], INF))).x


def compare(title, v, models, keep):
    keep = keep & np.isfinite(v)
    print('\nmodels for %s: %d touches (heights in mm, slopes in mm per m, angle errors in degrees, compliance in rad per N m)' % (title, keep.sum()))
    print('  %-58s %-52s resid sd   leave-one-place-out rms (mm)' % ('model', 'coefficients'))
    out = {}
    for name, terms in models:
        A = np.c_[[col for _, col in terms]].T[keep]; b = v[keep]; lo = np.array([0.0 if kind == 'c' else -INF for kind, _ in terms])
        c = fit(A, b, lo); e = np.empty_like(b); pl = place[keep]
        for s in set(pl):
            kk = pl != s
            e[~kk] = b[~kk] - A[~kk] @ fit(A[kk], b[kk], lo)
        show = ['%+.2f deg' % np.degrees(w) if kind == 'a' else '%.3f' % w if kind == 'c' else '%+.1f' % w for w, (kind, _) in zip(c, terms)]
        out[name] = (c, terms)
        print('  %-58s %-52s %5.2f      %5.2f' % (name, '  '.join(show), (b - A @ c).std(), np.sqrt(np.mean(e ** 2))))
    return out


shape = [('constant', [H]), ('reach: a + b r', [H, Rr]), ('reach: k r', [Rr]), ('reach and side: a + b r + c y', [H, Rr, Yy]), ('mat plane: a + b x + c y', [H, Xx, Yy])]
fixed = [('angle error: lift', [ang(SL)]), ('angle errors: lift, elbow', [ang(SL), ang(EL)]), ('angle errors: lift, elbow, wrist', [ang(SL), ang(EL), ang(WF)]),
         ('height + angle error: lift', [H, ang(SL)]), ('height + angle error: wrist', [H, ang(WF)]), ('height + angle errors: lift, wrist', [H, ang(SL), ang(WF)]),
         ('height + angle errors: lift, elbow, wrist', [H, ang(SL), ang(EL), ang(WF)]), ('height + side + angle errors: lift, wrist', [H, Yy, ang(SL), ang(WF)])]
soft = [('compliance: lift', [comp(SL)]), ('compliance: lift, elbow', [comp(SL), comp(EL)]), ('compliance: lift, elbow, wrist', [comp(SL), comp(EL), comp(WF)]),
        ('height + compliance: lift', [H, comp(SL)])]
both = [('angle error lift + compliance lift', [ang(SL), comp(SL)]),
        ('height + angle error wrist + compliance lift', [H, ang(WF), comp(SL)]),
        ('height + side + angle error wrist + compliance lift', [H, Yy, ang(WF), comp(SL)]),
        ('height + angle errors lift, wrist + compliance lift', [H, ang(SL), ang(WF), comp(SL)]),
        ('height + side + angle errors lift, wrist + compliance lift', [H, Yy, ang(SL), ang(WF), comp(SL)])]
allk = np.ones(len(R), bool)
compare('the touch height, every sweep', touch, shape + fixed + soft + both, allk)
compare('the give (touch - no load), shoulder-lift sweeps', give, shape[:4] + soft, sl)
compare('the no-load height, shoulder-lift sweeps', noload, shape + fixed, sl)
print('\n(noise from the repeats: touch %.2f, no load %.2f, give %.2f mm)' % (rep_sd(touch)[0], rep_sd(noload)[0], rep_sd(give)[0]))
