"""Is the disc that train_act.py --marker draws on the block it means? (E36, the paper's marker baseline)

    <python with torch + cv2> tools/training/check_marker.py <folder for the pictures> [--cache D:/so100_frame_cache] [<repo_id> ...]

Goes through the trainer's own classes (frame_cache.CachedFrames, train_act.WithCoord with frame_uv), so what it
looks at is what a training batch holds before it goes to the GPU:
1. block_xy.json's stored pixels against the registered camera's projection of the stored places (the camera file
   as it is today: a registration changed after the table was written would show here).
2. The first frame of every episode: the pixels the trainer changed (how many, their colour), the block's pixels
   in the unmarked picture against the disc's middle, and how much of the block the disc covers.
3. Pictures: crops round the disc, unmarked above marked, per dataset; and one marked picture per dataset as the
   ViT backbone resizes it (bilinear to 224 x 224), enlarged three times.
The evaluator's side is seen with tools/sim_policy_eval.py --sheet (it draws with the same act_io.draw_marker).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'tools' / 'training')); sys.path.insert(0, str(REPO / 'tools')); sys.path.insert(0, str(REPO / 'ros2_ws' / 'src' / 'so100_expert'))
TWO = ['danbhf/so100_real_teleop_v0_clean', 'danbhf/so100_sim_replay_teleop_v0_two', 'danbhf/so100_sim_replay_teleop_v0_turned_two']


class Frames:
    """what episode_spans() reads of a dataset's metadata"""

    def __init__(self, n):
        self.total_frames = n


def block_pixels(im, uv, half=26):
    """The connected patch of block-coloured pixels nearest uv in the unmarked picture: (distance, centroid, area, box w, box h,
    mask, x0, y0) or None. Block colour: far from the median of the window's border (the mat), split by Otsu."""
    u, v = int(round(uv[0])), int(round(uv[1])); x0, y0 = max(0, u - half), max(0, v - half)
    w = im[y0:v + half + 1, x0:u + half + 1].astype(np.float32)
    edge = np.concatenate([w[0], w[-1], w[:, 0], w[:, -1]]); d = np.linalg.norm(w - np.median(edge, 0), axis=2)
    if d.max() < 40:
        return None
    d8 = np.clip(d / d.max() * 255, 0, 255).astype(np.uint8); _, mask = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8); best = None
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 20:
            continue
        c = cen[i] + [x0, y0]; dist = float(np.hypot(*(c - np.asarray(uv))))
        if best is None or dist < best[0]:
            best = (dist, c, int(st[i, cv2.CC_STAT_AREA]), int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT]), lab == i, x0, y0)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('repos', nargs='*', default=TWO); ap.add_argument('--cache', default='D:/so100_frame_cache')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); repos = a.repos
    from act_io import MARKER, draw_marker  # noqa: F401
    from frame_cache import CachedFrames
    from so100_expert.perception import Camera
    from train_act import WithCoord, episode_spans, frame_uv
    table = json.loads((REPO / 'tools/training/block_xy.json').read_text())
    cam = Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')); short = lambda r: r.split('/')[-1]      # noqa: E731

    print('1. stored pixel against the projection of the stored place (today\'s camera file), px')
    for r in repos:
        d = [np.abs(np.array(cam.project(np.array([x, y, MARKER['z']]))) - table[r]['uv'][e]).max() for e, (x, y) in table[r]['xy'].items()]
        print('   %-42s %3d episodes   largest difference %.2f px' % (short(r), len(d), max(d)))

    K = 'observation.images.' + MARKER['camera']
    raw = CachedFrames(repos, a.cache, 100, {MARKER['camera']})
    spans = episode_spans(repos, [Frames(p['n']) for p in raw.parts], raw, True); assert spans[-1][3] == len(raw)
    marked = WithCoord(raw, uv=frame_uv(table, spans, repos, len(raw)))
    print('2. the first frame of every episode through the trainer\'s classes: %d episodes, %d frames' % (len(spans), len(raw)))
    rows = {r: [] for r in repos}; tiles = {r: [] for r in repos}; changed = []
    for k, e, f0, _ in spans:
        im0 = raw[f0][K].numpy().copy(); im1 = marked[f0][K].numpy(); uv = marked.uv[f0]; r = repos[k]
        assert im1.shape == im0.shape == (480, 640, 3) and im1.dtype == np.uint8, (im1.shape, im1.dtype)
        diff = np.any(im0 != im1, axis=2); ys, xs = np.where(diff)
        assert len(xs) and (im1[diff] == MARKER['rgb']).all(), '%s episode %d: the changed pixels are not the marker\'s colour' % (r, e)
        changed.append(int(diff.sum())); disc = np.array([xs.mean(), ys.mean()]); f = block_pixels(im0, uv)
        if f is None:
            rows[r].append((e, np.nan, np.nan, 0, 0, 0, np.nan)); continue
        _, c, area, bw, bh, m, x0, y0 = f
        full = np.zeros(diff.shape, bool); full[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
        rows[r].append((e, c[0] - disc[0], c[1] - disc[1], area, bw, bh, float((full & diff).sum()) / area))
        if len(tiles[r]) < 8 and e % max(1, sum(1 for s in spans if s[0] == k) // 8) == 0:
            u, v = int(round(uv[0])), int(round(uv[1])); h = 36
            crop = [cv2.copyMakeBorder(im, h, h, h, h, cv2.BORDER_CONSTANT)[v:v + 2 * h, u:u + 2 * h] for im in (im0, im1)]
            t = np.vstack([cv2.resize(c_, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST) for c_ in crop])
            cv2.putText(t, 'ep %d' % e, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA); tiles[r].append(t)
    print('   pixels changed per picture: %d to %d (a disc of radius %d px has %.0f), every one of them %s' % (min(changed), max(changed), MARKER['radius_px'], np.pi * MARKER['radius_px'] ** 2, MARKER['rgb']))
    print('   %-42s episodes | block\'s middle from the disc\'s, px: mean, 95 %%, largest (mean du, dv) | block in the picture: area, box, px | of the block under the disc: mean, least' % '')
    for r in repos:
        t = np.array(rows[r], float); ok = np.isfinite(t[:, 1]); o = np.hypot(t[ok, 1], t[ok, 2])
        print('   %-42s %3d (%d with no block found) | %.1f, %.1f, %.1f (%+.1f, %+.1f) | %.0f, %.0f x %.0f | %.0f %%, %.0f %%' % (
            short(r), len(t), int((~ok).sum()), o.mean(), np.percentile(o, 95), o.max(), t[ok, 1].mean(), t[ok, 2].mean(), t[ok, 3].mean(), t[ok, 4].mean(), t[ok, 5].mean(), 100 * t[ok, 6].mean(), 100 * t[ok, 6].min()))
        far = t[ok][o > 6]
        if len(far):
            print('      the block\'s middle more than 6 px from the disc\'s: ' + ', '.join('episode %d (%.0f px)' % (x[0], np.hypot(x[1], x[2])) for x in far[:20]))
        if tiles[r]:
            cv2.imwrite(str(out / ('marker_train_%s.png' % short(r))), cv2.cvtColor(np.hstack(tiles[r]), cv2.COLOR_RGB2BGR))
    for r in repos:
        f0 = [s for s in spans if s[0] == repos.index(r)][3][2]
        x = marked[f0][K].permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        y = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)[0].permute(1, 2, 0).mul(255).round().byte().numpy()
        red = y[:, :, 0].astype(int) - y[:, :, 1:].max(2); vy, vx = np.unravel_index(red.argmax(), red.shape)
        print('3. %-42s at 224 x 224: reddest pixel %s at (%d, %d), patch (%d, %d) of 14 x 14; pixels with red over green and blue by more than 80: %d' % (short(r), y[vy, vx].tolist(), vx, vy, vx // 16, vy // 16, int((red > 80).sum())))
        cv2.imwrite(str(out / ('marker_vit224_%s.png' % short(r))), cv2.cvtColor(cv2.resize(y, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))
    print('pictures in', out)


if __name__ == '__main__':
    main()
