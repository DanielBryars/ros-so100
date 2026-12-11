"""A demonstration's commands sent to the arm again (tools/replay_real.py through tools/policy_eval_places.sh
with <name>=replay:<dir> and WRIST_FILM=1): do the arm and both cameras give today what they gave on the
day of the demonstration?

    python tools/analysis/replay_check.py <run dir> <replay set dir> [--name demo] [--out <run dir>/replay_check.csv]
        [--sheet <png>] [--repo danbhf/so100_real_teleop_v0_clean]

Per trial (place n = episode of <replay set>/episodes.csv):
  commands   the logged commands against the file: which tick the first logged one is, how many agree
  readings   the follower's readings at each tick against the demonstration's observation.state at the same
             tick (after the 30-tick ramp), with the one time shift (in ticks) that fits best: per joint the
             median and largest difference, and the jaw tip's distance by the arm model
  overhead   at ticks after the ramp where the demonstration's arm is still (tip under 1.5 mm in 4 ticks)
             and the tip is 3 cm or more from the last tick used: the green arm in the demonstration's
             frame against today's film (10 fps; the nearest of the frames within 0.2 s): the outlines'
             mean distance apart (px) and the offset of the masks' centres
  wrist      at the end of the episode, the arm back at its rest pose (four ticks): how far today's wrist
             picture is shifted against the day's (px; by intensity over the whole picture: ECC,
             translation only; the film frame within 0.2 s that matches best), the correlation, and the
             picture's brightness, today over the day
One row per trial and tick in the csv; the summary per trial is printed. --sheet: the frames of both days
side by side for the first trial.
"""
import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closing_points as C                                         # noqa: E402

JOINTS = ['pan', 'lift', 'elbow', 'wrist_flex', 'wrist_roll', 'gripper']


def green(img, vmin, smin=70):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (35, smin, vmin), (90, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 300:
            keep[lab == i] = 255
    return keep, hsv[..., 2]


def apart(a, b):
    """mean distance (px) between the outlines of two masks, both ways, and the offset of their centres (b minus a)"""
    ea = cv2.Canny(a, 50, 150) > 0
    eb = cv2.Canny(b, 50, 150) > 0
    if ea.sum() < 50 or eb.sum() < 50:
        return np.nan, np.nan, np.nan
    da = cv2.distanceTransform((~ea).astype(np.uint8), cv2.DIST_L2, 3)
    db = cv2.distanceTransform((~eb).astype(np.uint8), cv2.DIST_L2, 3)
    ma, mb = cv2.moments(a, True), cv2.moments(b, True)
    return (0.5 * (db[ea].mean() + da[eb].mean()), mb['m10'] / mb['m00'] - ma['m10'] / ma['m00'], mb['m01'] / mb['m00'] - ma['m01'] / ma['m00'])


def shifted(ref, img, mask):
    """how far (px) the picture img is shifted against ref where mask is set, by intensity (ECC, translation only), and the correlation there"""
    a = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    W = np.eye(2, 3, dtype=np.float32)
    try:
        cc, W = cv2.findTransformECC(a, b, W, cv2.MOTION_TRANSLATION, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7), mask, 5)
    except cv2.error:
        return np.nan, np.nan, np.nan
    return float(W[0, 2]), float(W[1, 2]), float(cc)


def tip(q):
    C.kin.set(q)
    return C.kin.point().copy()


def frame(cap, i):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    ok, img = cap.read()
    return img if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run'); ap.add_argument('set'); ap.add_argument('--name', default='demo'); ap.add_argument('--out', default='')
    ap.add_argument('--sheet', default=''); ap.add_argument('--repo', default='danbhf/so100_real_teleop_v0_clean')
    a = ap.parse_args()
    root = str(Path.home() / '.cache/huggingface/lerobot' / a.repo) + '/'
    ep = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(root + 'meta/episodes/**/*.parquet', recursive=True))])
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(root + 'data/**/*.parquet', recursive=True))])
    start = ep['dataset_from_index'].tolist()
    dcap = {n: cv2.VideoCapture(root + 'videos/observation.images.%s/chunk-000/file-000.mp4' % n) for n in ('overhead_cam', 'wrist_cam')}
    E = pd.read_csv(os.path.join(a.set, 'episodes.csv'))
    T = pd.read_csv(os.path.join(a.run, 'trials.csv')) if os.path.exists(os.path.join(a.run, 'trials.csv')) else None
    rows, sheet = [], []
    for _, e in E.iterrows():
        pre = os.path.join(a.run, 'p%d_%s' % (e.place, a.name))
        if not os.path.exists(pre + '_joints.csv'):
            continue
        A = np.load(os.path.join(a.set, 'p%d.npy' % e.place)).astype(float)
        g = df[df['episode_index'] == e.episode].sort_values('frame_index')
        D = np.stack(g['observation.state'].to_numpy()).astype(float)
        L = list(csv.reader(open(pre + '_joints.csv')))[1:]
        S = np.array([[float(l[0])] + [float(v) for v in l[2:8]] for l in L if l[1] == 'state' and l[2]])
        K = np.array([[float(l[0])] + [float(v) for v in l[2:8]] for l in L if l[1] != 'state' and l[2]])
        # which tick is the first logged command: the offset at which most logged commands equal the file's
        best = max(range(0, 90), key=lambda o: (np.abs(K[:len(A) - o, 1:] - A[o:o + len(K)]).max(1) < 3e-4).mean() if len(A) - o > 40 else -1)
        nk = min(len(K), len(A) - best)
        same = np.abs(K[:nk, 1:] - A[best:best + nk]).max(1) < 3e-4
        ramp = max(0, 30 - best)                                                        # logged commands still inside the ramp
        tk = np.full(len(A), np.nan); tk[best:best + nk] = K[:nk, 0]                      # log time of each tick's command
        ticks = np.array([k for k in range(30, len(A)) if np.isfinite(tk[k])])

        def reading(k, shift):
            return S[np.clip(np.searchsorted(S[:, 0], tk[k] + shift / 30.0), 0, len(S) - 1), 1:]

        fit = {s: np.median([np.abs(reading(k, s)[:5] - D[k, :5]).max() for k in ticks]) for s in range(-6, 7)}      # the median: a stall of the command stream must not decide it
        shift = min(fit, key=fit.get)
        gaps = np.diff(K[:nk, 0])
        R = np.array([reading(k, shift) for k in ticks]); dq = R - D[ticks]
        dt = np.array([1000 * np.linalg.norm(tip(R[i]) - tip(D[k])) for i, k in enumerate(ticks)])
        P = np.array([tip(q) for q in D])
        still, last = [], None
        for k in range(35, len(A) - 4):
            if np.isfinite(tk[k]) and np.linalg.norm(P[k + 2] - P[k - 2]) < 0.0015 and (last is None or np.linalg.norm(P[k] - last) >= 0.03):
                still.append(k); last = P[k]
        films = {'overhead_cam': cv2.VideoCapture(pre + '_trial.mp4'), 'wrist_cam': cv2.VideoCapture(pre + '_wrist.mp4')}
        nf = {n: int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for n, c in films.items()}
        per = {'overhead_cam': [], 'wrist_cam': []}
        # the wrist picture at the end of the episode: the arm is back at its rest pose and looks at the bare mat between its jaws
        wrist = [k for k in range(len(A) - 16, len(A) - 3, 3) if np.isfinite(tk[k])]
        use = {'overhead_cam': set(still), 'wrist_cam': set(wrist)}
        for k in sorted(use['overhead_cam'] | use['wrist_cam']):
            row = dict(place=e.place, episode=e.episode, tick=k, tip_mm=round(1000 * np.linalg.norm(tip(reading(k, shift)) - P[k]), 1))
            for n, vmin, smin, area in (('overhead_cam', 60, 70, 2000), ('wrist_cam', 50, 110, 0)):
                if nf[n] < 5 or k not in use[n]:
                    continue
                ref = frame(dcap[n], start[e.episode] + k)
                off = nf[n] / 10.0 - S[-1, 0]                                   # the film starts this long before the joint log
                f0 = int(round((tk[k] + shift / 30.0 + off) * 10))
                ma, va = green(ref, vmin, smin)
                if (ma > 0).sum() < area:
                    continue
                got = None
                for f in range(f0 - 2, f0 + 3):
                    img = frame(films[n], f) if 0 <= f < nf[n] else None
                    if img is None:
                        continue
                    if img.shape != ref.shape:
                        img = cv2.resize(img, (ref.shape[1], ref.shape[0]))
                    mb, vb = green(img, vmin, smin)
                    if (mb > 0).sum() < area:
                        continue
                    both = (ma > 0) & (mb > 0)
                    bright = float(vb[both].mean() / max(1.0, va[both].mean())) if both.sum() > 200 else np.nan
                    if n == 'overhead_cam':                                     # the arm's outline
                        d, dx, dy = apart(ma, mb)
                        if np.isfinite(d) and (got is None or d < got[0]):
                            got = (d, dx, dy, f - f0, bright, img)
                    else:                                                       # the whole picture's shift
                        dx, dy, cc = shifted(ref, img, None)
                        bright = float(vb.mean() / max(1.0, va.mean()))
                        if np.isfinite(cc) and (got is None or cc > got[0]):
                            got = (cc, dx, dy, f - f0, bright, img)
                if got is None:
                    continue
                short = n.split('_')[0]
                row.update({short + ('_outline_px' if n == 'overhead_cam' else '_match'): round(got[0], 3), short + '_dx_px': round(got[1], 1), short + '_dy_px': round(got[2], 1), short + '_frames_off': got[3], short + '_bright': round(got[4], 3)})
                per[n].append(got[:5])
                if a.sheet and not sheet_done(sheet, e.place):
                    sheet.append((e.place, k, n, ref, got[5], got[0]))
            rows.append(row)
        ok = '' if T is None else T[(T.place == e.place) & (T.policy == a.name)].iloc[0]
        print('place %d, episode %d (%d ticks)%s' % (e.place, e.episode, len(A), '' if T is None else ': block %.0f mm from the demonstration\'s place, %s up, %s' % (
            1000 * np.hypot(ok.block_x - e.block_x, ok.block_y - e.block_y), ok.face_up, 'DELIVERED' if ok.success == 1 else 'not delivered')))
        print('   commands: first logged is tick %d; %d of %d after the ramp as in the file; %d of them more than 50 ms after the one before (longest %.0f ms)' % (best, int(same[ramp:].sum()), nk - ramp, (gaps > 0.05).sum(), 1000 * gaps.max()))
        print('   readings against the day (best shift %+d ticks): ' % shift + ', '.join('%s %.1f (%.1f)' % (j, np.degrees(np.median(np.abs(dq[:, i]))), np.degrees(np.abs(dq[:, i]).max())) for i, j in enumerate(JOINTS)) + ' deg median (largest)')
        print('   jaw tip against the day: median %.1f mm, 90th %.1f, largest %.1f; at the %d still ticks %s' % (np.median(dt), np.percentile(dt, 90), dt.max(), len(still), ', '.join('%.1f' % r['tip_mm'] for r in rows if r['place'] == e.place and r['tick'] in still)))
        v = np.array([p[:5] for p in per['overhead_cam']], float)
        if len(v):
            print('   overhead picture, %d ticks: the arm\'s outlines %.1f px apart (median; largest %.1f), centres %+.1f, %+.1f px, brightness of the green %.2f of the day\'s' % (
                len(v), np.median(v[:, 0]), v[:, 0].max(), np.median(v[:, 1]), np.median(v[:, 2]), np.nanmedian(v[:, 4])))
        v = np.array([p[:5] for p in per['wrist_cam']], float)
        if len(v):
            print('   wrist picture at the end, %d ticks: shifted %+.1f, %+.1f px against the day\'s (median; all between %+.1f and %+.1f, %+.1f and %+.1f), match %.2f, brightness %.2f of the day\'s' % (
                len(v), np.median(v[:, 1]), np.median(v[:, 2]), v[:, 1].min(), v[:, 1].max(), v[:, 2].min(), v[:, 2].max(), np.median(v[:, 0]), np.nanmedian(v[:, 4])))
    out = a.out or os.path.join(a.run, 'replay_check.csv')
    pd.DataFrame(rows).to_csv(out, index=False)
    print('wrote %s (%d rows)' % (out, len(rows)))
    if a.sheet and sheet:
        # first trial: the overhead picture at the still tick in the middle of the episode (the grasp) and the wrist picture at its
        # best-matching tick; the day | today | both laid over each other (the day red, today cyan: where they agree the picture is grey)
        tiles = []
        for n, lab in (('overhead_cam', 'overhead'), ('wrist_cam', 'wrist')):
            hit = [h for h in sheet if h[2] == n]
            if not hit:
                continue
            h = hit[len(hit) // 2] if n == 'overhead_cam' else max(hit, key=lambda h: h[5])
            ga, gb = cv2.cvtColor(h[3], cv2.COLOR_BGR2GRAY), cv2.cvtColor(h[4], cv2.COLOR_BGR2GRAY)
            gain = 2.5 if n == 'wrist_cam' else 1.0                                   # the wrist picture is dark
            over = cv2.merge([cv2.convertScaleAbs(gb, alpha=gain), cv2.convertScaleAbs(gb, alpha=gain), cv2.convertScaleAbs(ga, alpha=gain)])
            line = []
            for img, text in ((h[3], '%s, the day, tick %d' % (lab, h[1])), (h[4], '%s, today' % lab), (over, 'the day red, today cyan')):
                im = img.copy(); cv2.putText(im, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2); line.append(im)
            tiles.append(np.hstack(line))
        cv2.imwrite(a.sheet, np.vstack(tiles)); print('wrote', a.sheet)


def sheet_done(sheet, place):
    return bool(sheet) and sheet[0][0] != place


if __name__ == '__main__':
    main()
