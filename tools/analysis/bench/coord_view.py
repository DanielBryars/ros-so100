#!/usr/bin/env python3
"""Live view of how the coordinate told to vACT+ is got from the overhead picture, step by step.

    <python with mujoco + cv2> tools/analysis/bench/coord_view.py [--source sim|real] [--blocks 2] [--log <png>]
        (opens a window; --source real and the r key need ROS sourced and the overhead camera running)
    <python with mujoco + cv2> tools/analysis/bench/coord_view.py --out <dir> [--scenes 4] [--frames a.png ...]
        (no ROS, no window: writes the view of some sim scenes and of the pictures given)

It only looks: it publishes nothing and commands no arm. The finding is so100_expert.perception's own
(find_bowl, find_block), as tools/policy_eval_places.sh uses it before a trial on the arm; the panels show
its intermediate steps with its own functions and limits:
  1 the overhead picture
  2 the colour masks (white enough for the block, blue enough for the bowl)
  3 the blobs of the white mask, each kept or dropped, and why
  4 the rectangle fitted to the block that is meant, its centre pixel
  5 the pixel carried along its ray to the height of the block's top: a place on the mat, from above
  6 the numbers given to the policy
In the sim the block's true place is known and the error is shown. The detector returns one block, the one
nearest the expected size; with several in view a click on one (panel 1, 3 or 5) says which is meant. Nothing
in the pipeline decides that by itself. An orange block is found as well, by the same steps with another
colour, for tests with two blocks on the arm; find_block knows white only.

Keys: r sim / real camera, space next scene, p hold the scene, 1 or 2 blocks, c forget the click, q or Esc close.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
for p in ('tools', 'ros2_ws/src/so100_expert'):
    sys.path.insert(0, str(REPO / p))
from so100_expert import perception as P  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX
BG, PANEL, INK, DIM, GREEN, ORANGE, RED, CYAN, BLUE, MAGENTA = (24, 24, 24), (38, 38, 38), (240, 240, 240), (165, 165, 165), (90, 220, 90), (0, 170, 255), (90, 90, 255), (220, 200, 60), (235, 150, 60), (220, 90, 220)
W, H, HEAD, GAP = 600, 450, 34, 8                 # a panel's picture, its title bar, the space between panels
BOUNDS = ((0.10, 0.42), (-0.33, 0.33))            # tools/training/act_io.py COORD_BOUNDS (not imported: it needs torch and lerobot)
BOWL_CLEAR = 0.13                                 # m round the bowl in which no block is looked for (policy_eval_places.sh)
HOME = [0.0, -1.6, 1.58, 1.2, 1.6, -0.17]         # tools/sim_policy_eval.py HOMES['rest']
Z_TOP = P.DUPLO_HEIGHT + P.DUPLO_STUD
ORANGE_HSV = ((4, 110, 90), (20, 255, 255))       # a second, orange Duplo (16 Dec 2026); the detector itself looks for white only


def text(img, s, at, size=0.5, col=INK, thick=1):
    cv2.putText(img, s, (int(at[0]) + 1, int(at[1]) + 1), FONT, size, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, (int(at[0]), int(at[1])), FONT, size, col, thick, cv2.LINE_AA)


def scaled(xy):
    return [max(-1.0, min(1.0, 2.0 * (float(v) - lo) / (hi - lo) - 1.0)) for v, (lo, hi) in zip(xy, BOUNDS)]


class Finder:
    """perception.Perception, with what it passes over on the way."""

    def __init__(self):
        self.cam = P.Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')); self.per = P.Perception(self.cam)
        self.ppm = self.cam.pixels_per_metre(Z_TOP); self.expect = P.DUPLO_LENGTH * P.DUPLO_WIDTH * self.ppm ** 2

    def look(self, bgr):
        per = self.per; t0 = time.perf_counter()
        bowl = per.find_bowl(bgr); ex = dict(exclude_xy=bowl.xy if bowl else None, exclude_radius=BOWL_CLEAR)
        block = per.find_block(bgr, **ex); ms = 1000 * (time.perf_counter() - t0)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        masks = [cv2.inRange(hsv, np.array(lo), np.array(hi)) for lo, hi in (per.block_hsv, per.bowl_hsv, ORANGE_HSV)]
        blobs = []; least = int(0.3 * self.expect)
        for close in (False, True):              # as find_block: a second pass with the gaps closed if the first finds nothing
            blobs = [self.judge(lab, i, st, c, least, ex) for i, lab, st, c in P._components(hsv, *per.block_hsv, min_area=60, close=close)]
            if any(b['why'] is None for b in blobs):
                break
        blobs += [dict(b, colour='orange') for b in (self.judge(lab, i, st, c, least, ex) for i, lab, st, c in P._components(hsv, *ORANGE_HSV, min_area=60)) if b['why'] != 'outside']
        return dict(bgr=bgr, bowl=bowl, block=block, masks=masks, blobs=blobs, ms=ms)

    def judge(self, lab, i, st, c, least, ex):
        p, yaw, (long, short) = P._world_rect(self.cam, lab, i, c, Z_TOP); area = int(st[cv2.CC_STAT_AREA])
        ys, xs = np.where(lab == i); box = cv2.boxPoints(cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32)))
        if p is None or not self.per.in_workspace(p):
            why = 'outside'
        elif ex['exclude_xy'] is not None and np.linalg.norm(p[:2] - ex['exclude_xy']) < BOWL_CLEAR:
            why = 'at the bowl'
        elif area < max(least, 0.25 * self.expect):
            why = 'too small'
        elif area > 2.0 * self.expect:
            why = 'too big'
        elif short <= 0 or not 1.3 <= long / short <= 3.8:
            why = 'wrong shape'
        else:
            why = None
        return dict(colour='white', xy=None if p is None else p[:2].copy(), yaw=yaw, uv=(float(c[0]), float(c[1])), area=area, mm=(1000 * long / self.ppm, 1000 * short / self.ppm), box=box, why=why, least=least)


class View:
    def __init__(self, finder):
        self.f = finder; self.click = None; self.guide = []          # guide: (x, y, yaw rad, colour) where blocks should be put
        try:
            t = json.loads((REPO / 'tools/training/block_xy.json').read_text())
            self.demos = np.array(list(t['danbhf/so100_real_teleop_v0_clean']['xy'].values()))
        except (OSError, KeyError):
            self.demos = np.zeros((0, 2))
        # panel 5: seen as the camera sees it, base at the top: +y (the robot's left) to the picture's right
        self.s = 760.0; self.o = np.array([W / 2 + 10, 48.0])

    def m2p(self, xy):
        return np.array([self.o[0] + self.s * xy[1], self.o[1] + self.s * xy[0]])

    def panel(self, n, title, img):
        out = np.full((HEAD + H, W, 3), PANEL, np.uint8); out[HEAD:] = img
        text(out, '%d  %s' % (n, title), (10, 23), 0.58); return out

    def meant(self, r):
        """-> (the blob the policy is told of, was it clicked?)"""
        ok = [b for b in r['blobs'] if b['why'] is None]
        if self.click is not None and ok:
            b = min(ok, key=lambda b: np.linalg.norm(b['xy'] - self.click))
            if np.linalg.norm(b['xy'] - self.click) < 0.08:
                self.click = b['xy'].copy(); return b, True
        if r['block'] is None:
            return None, False
        return min(r['blobs'], key=lambda b: math.dist(b['uv'], r['block'].pixel)), False

    def draw(self, r, source, truth, note=''):
        f = W / 640.0; bgr = r['bgr']; big = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
        m, clicked = self.meant(r); ok = [b for b in r['blobs'] if b['why'] is None]; ids = {id(b): 'AB CDEFG'.replace(' ', '')[k % 7] for k, b in enumerate(sorted(ok, key=lambda b: -b['xy'][1]))}
        q = lambda pts: np.round(np.asarray(pts) * f).astype(np.int32)          # noqa: E731
        # 1 picture
        one = big.copy()
        if m and not self.guide:
            cv2.circle(one, tuple(int(v) for v in q(m['uv'])), 24, GREEN, 2, cv2.LINE_AA)
        for x, y, w, colour in self.guide:
            u, n = np.array([math.cos(w), math.sin(w), 0]), np.array([-math.sin(w), math.cos(w), 0]); hl, hs = P.DUPLO_LENGTH / 2 + 0.002, P.DUPLO_WIDTH / 2 + 0.002
            near = [b for b in ok if b['colour'] == colour and math.dist(b['xy'], (x, y)) < 0.10]
            col = INK if colour == 'white' else ORANGE; there = False
            if near:
                b = min(near, key=lambda b: math.dist(b['xy'], (x, y))); d = 1000 * math.dist(b['xy'], (x, y)); turn = abs((math.degrees(b['yaw'] - w) + 90) % 180 - 90)
                there = d < 8 and turn < 8
                text(one, 'IN PLACE' if there else '%.0f mm, %.0f deg off' % (d, turn), q(self.f.cam.project([x + 0.055, y - 0.03, Z_TOP])), 0.5, GREEN if there else col)
            else:
                text(one, colour + ' here', q(self.f.cam.project([x + 0.055, y - 0.03, Z_TOP])), 0.5, col)
            cv2.polylines(one, [q([self.f.cam.project(np.array([x, y, Z_TOP]) + a * hl * u + b * hs * n) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))])], True, GREEN if there else col, 2, cv2.LINE_AA)
        # 2 masks
        wm, bm, om = (cv2.resize(k, (W, H), interpolation=cv2.INTER_NEAREST) > 0 for k in r['masks'])
        two = (0.18 * big).astype(np.uint8); two[wm] = (235, 235, 235); two[bm] = BLUE; two[om] = ORANGE
        (_, _, v0), (_, s1, _) = self.f.per.block_hsv
        if any(b['colour'] == 'orange' and b['why'] is None for b in r['blobs']):
            text(two, 'orange: a second block, found the same way', (10, H - 52), 0.46, ORANGE)
        text(two, 'white: brightness >= %d of 255 and saturation <= %d' % (v0, s1), (10, H - 32), 0.46); text(two, 'blue: the bowl', (10, H - 12), 0.46, BLUE)
        # 3 blobs
        three = (0.45 * big).astype(np.uint8); (x0, x1), (y0, y1) = self.f.per.workspace
        quad = [self.f.cam.project([x, y, 0.0]) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        cv2.polylines(three, [q(quad)], True, CYAN, 1, cv2.LINE_AA)
        if r['bowl'] is not None:
            rim = [self.f.cam.project([r['bowl'].xy[0] + BOWL_CLEAR * math.cos(t), r['bowl'].xy[1] + BOWL_CLEAR * math.sin(t), 0.0]) for t in np.linspace(0, 2 * math.pi, 60)]
            cv2.polylines(three, [q(rim)], True, BLUE, 1, cv2.LINE_AA)
        for b in sorted(r['blobs'], key=lambda b: b['why'] is None):
            good = b['why'] is None
            if not good and b['area'] < b['least']:
                cv2.polylines(three, [q(b['box'])], True, (70, 70, 150), 1, cv2.LINE_AA); continue
            col = GREEN if b is m else ORANGE if good else RED
            cv2.polylines(three, [q(b['box'])], True, col, 2, cv2.LINE_AA)
            at = q(b['uv']); s = '%s%s  %.0f x %.0f mm' % (ids[id(b)], ' orange' if b['colour'] == 'orange' else '', *b['mm']) if good else b['why']
            text(three, s, (min(max(at[0] - 30, 4), W - 150), max(at[1] - (38 if good else 22), 14)), 0.46, col)
        text(three, 'cyan: where blocks are looked for   blue ring: kept clear of the bowl', (10, H - 12), 0.42, DIM)
        # 4 the fit, enlarged
        four = np.full((H, W, 3), BG, np.uint8); wrong_size = False
        if m:
            z = 6.0; c = np.array(m['uv']); hw, hh = W / z / 2, H / z / 2
            A = np.array([[z, 0, W / 2 - z * c[0]], [0, z, H / 2 - z * c[1]]]); four = cv2.warpAffine(bgr, A, (W, H), flags=cv2.INTER_CUBIC, borderValue=BG)
            k = lambda p: np.round((np.asarray(p) - c) * z + [W / 2, H / 2]).astype(np.int32)          # noqa: E731
            cv2.polylines(four, [k(m['box'])], True, GREEN, 2, cv2.LINE_AA)
            top = np.append(m['xy'], Z_TOP); e = self.f.cam.project(top + 0.045 * np.array([math.cos(m['yaw']), math.sin(m['yaw']), 0]))
            cv2.line(four, tuple(int(v) for v in k(c)), tuple(int(v) for v in k(e)), GREEN, 1, cv2.LINE_AA); cv2.drawMarker(four, tuple(int(v) for v in k(c)), GREEN, cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
            text(four, 'centre pixel  u %.1f  v %.1f' % m['uv'], (10, 26), 0.6, GREEN)
            long, short = m['mm']; wrong_size = not (54 <= long <= 76 and 15 <= short <= 40)
            text(four, '%.0f x %.0f mm, lying %s' % (long, short, 'flat' if short >= 27 else 'on its side'), (10, H - 36), 0.52)
            text(four, 'a Duplo is 64 x 32 mm, or 64 x 19 on its side', (10, H - 12), 0.46, DIM)
            if wrong_size:
                text(four, 'NOT THE SIZE OF THE BLOCK', (10, 56), 0.7, RED, 2)
        else:
            text(four, 'no block found', (190, H // 2), 0.9, RED, 2)
        # 5 the mat from above
        five = np.full((H, W, 3), BG, np.uint8); pt = lambda xy: tuple(int(round(v)) for v in self.m2p(xy))          # noqa: E731
        for gx in np.arange(0.1, 0.5, 0.1):
            cv2.line(five, pt((gx, -0.36)), pt((gx, 0.36)), (52, 52, 52), 1); text(five, 'x %.1f' % gx, (4, pt((gx, 0))[1] - 4), 0.38, DIM)
        for gy in np.arange(-0.3, 0.31, 0.1):
            cv2.line(five, pt((0.0, gy)), pt((0.5, gy)), (52, 52, 52), 1); text(five, 'y %+.1f' % gy, (pt((0, gy))[0] - 22, H - 30), 0.38, DIM)
        cv2.rectangle(five, pt((x0, y0)), pt((x1, y1)), CYAN, 1); cv2.circle(five, pt((0, 0)), 11, (90, 220, 120), -1, cv2.LINE_AA); text(five, "the arm's base", (pt((0, 0))[0] + 18, pt((0, 0))[1] + 5), 0.42, DIM)
        for d in self.demos:
            cv2.circle(five, pt(d), 2, (120, 120, 120), -1, cv2.LINE_AA)
        if r['bowl'] is not None:
            cv2.circle(five, pt(r['bowl'].xy), int(0.08 * self.s), BLUE, 2, cv2.LINE_AA); text(five, 'bowl', (pt(r['bowl'].xy)[0] - 16, pt(r['bowl'].xy)[1] + 5), 0.45, BLUE)
        for tx, ty, tw in truth or []:
            u, n = np.array([math.cos(tw), math.sin(tw)]), np.array([-math.sin(tw), math.cos(tw)]); hl, hs = P.DUPLO_LENGTH / 2, P.DUPLO_WIDTH / 2
            cv2.polylines(five, [np.array([pt(np.array([tx, ty]) + a * hl * u + b * hs * n) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))], np.int32)], True, INK, 1, cv2.LINE_AA)
        for b in ok:
            col = GREEN if b is m else ORANGE; cv2.circle(five, pt(b['xy']), 6, col, -1, cv2.LINE_AA); text(five, ids[id(b)], (pt(b['xy'])[0] + 14, pt(b['xy'])[1] - 12), 0.55, col)
        text(five, 'grey dots: the 49 real demonstrations' + ('   white outline: where the sim has the block' if truth else ''), (10, H - 10), 0.42, DIM)
        # 6 the numbers
        six = np.full((H, W, 3), BG, np.uint8)
        if m:
            sx, sy = scaled(m['xy']); y = 34
            for a, b, col in (('pixel', 'u %.1f   v %.1f' % m['uv'], INK), ('ray meets the height', 'z = %.1f mm (the top of the studs)' % (1000 * Z_TOP), INK),
                              ('place on the mat', 'x %.3f m   y %+.3f m' % tuple(m['xy']), GREEN), ('scaled to -1 .. 1', '%+.3f   %+.3f' % (sx, sy), GREEN)):
                text(six, a, (14, y), 0.5, DIM); text(six, b, (220, y), 0.6, col); y += 36
            y += 2; cv2.line(six, (14, y), (W - 14, y), (80, 80, 80), 1); y += 30
            text(six, 'given to vACT+ at every look, the same all through a trial', (14, y), 0.5, DIM); y += 14
            for k, (t, col) in enumerate((('[%+.2f, %+.2f]' % (sx, sy), GREEN), ('Linear 2 > 512', INK), ('one token', INK), ('transformer', INK))):
                xx = 14 + [0, 160, 320, 440][k]; w = [148, 148, 108, 126][k]
                cv2.rectangle(six, (xx, y), (xx + w, y + 36), col, 1, cv2.LINE_AA); text(six, t, (xx + 9, y + 24), 0.48, col)
                if k:
                    cv2.line(six, (xx - 12, y + 18), (xx, y + 18), INK, 1)
            y += 60; text(six, 'beside the picture patches and the joint angles', (14, y), 0.46, DIM); y += 34
            if truth:
                e = min(1000 * math.dist(m['xy'], t[:2]) for t in truth); text(six, 'error against the sim: %.1f mm' % e, (14, y), 0.72, GREEN if e < 10 else RED, 2)
            elif wrong_size:
                text(six, 'do not trust this one: wrong size for the block', (14, y), 0.62, RED, 2)
            else:
                text(six, 'real camera: no true place to compare with', (14, y), 0.52, DIM)
            y += 34
            if len(ok) > 1:
                text(six, '%d could be the block. %s' % (len(ok), 'Told: %s, by your click.' % ids[id(m)] if clicked else 'Told: %s, nearest the expected size;' % ids[id(m)]), (14, y), 0.5, ORANGE)
                if not clicked:
                    text(six, 'the detector does not know which one you mean: click one.', (14, y + 22), 0.5, ORANGE)
        else:
            text(six, 'nothing to tell the policy', (14, 40), 0.7, RED, 2)
        rows = [[self.panel(1, 'The overhead picture (%s)' % source, one), self.panel(2, 'The right colour to be a block?', two), self.panel(3, 'Right size, right shape, right area?', three)],
                [self.panel(4, 'Fit a rectangle, take the centre', four), self.panel(5, 'From pixel to a place on the mat', five), self.panel(6, 'What the policy is told', six)]]
        v = np.full((HEAD * 3 + 2 * H + 4 * GAP + 30, 3 * W + 4 * GAP, 3), BG, np.uint8)
        text(v, 'How the block\'s coordinate is found     source: %s%s' % (source, '     ' + note if note else ''), (GAP + 4, 25), 0.7, INK, 1)
        for j, row in enumerate(rows):
            for i, p in enumerate(row):
                yy, xx = HEAD + GAP + j * (HEAD + H + GAP), GAP + i * (W + GAP); v[yy:yy + HEAD + H, xx:xx + W] = p
        text(v, 'r: sim / real camera    space: next scene    p: hold    1, 2: blocks    click a block: that one is meant    c: forget the click    q: close        found in %.0f ms' % r['ms'], (GAP + 4, v.shape[0] - 10), 0.48, DIM)
        return v

    def clicked(self, x, y):
        """A click in the window -> the place on the mat it points at (panels 1 and 3: through the camera; 5: the map)."""
        for j in range(2):
            for i in range(3):
                px, py = x - (GAP + i * (W + GAP)), y - (2 * HEAD + GAP + j * (HEAD + H + GAP))
                if 0 <= px < W and 0 <= py < H and (j, i) in ((0, 0), (0, 1), (0, 2), (1, 1)):
                    self.click = np.array([(py - self.o[1]) / self.s, (px - self.o[0]) / self.s]) if j else self.f.cam.pixel_to_plane(px * 640 / W, py * 640 / W, Z_TOP)[:2]


class Scenes:
    """The sim's overhead picture of the standing scene with one or two blocks that glide to a new place every few seconds.
    No ROS and no physics: the blocks are set where they are drawn."""

    def __init__(self, blocks=2, seed=3, hold=6.0, glide=1.5):
        self.rng = np.random.default_rng(seed); self.hold, self.glide = hold, glide; self.sims = {}; self.paused = False; self.set_blocks(blocks)

    def set_blocks(self, n):
        if n not in self.sims:
            from sim_replay import Sim
            self.sims[n] = Sim(blocks=n)
        self.n = n; self.sim = self.sims[n]; self.a = self.b = self.place(); self.t = 0.0

    def place(self):
        while True:          # the reset area of the two-block tests, 9 cm apart at least, clear of the arm and the bowl
            s = [(self.rng.uniform(0.17, 0.30), self.rng.uniform(-0.05, 0.20), self.rng.uniform(-math.pi / 2, math.pi / 2)) for _ in range(self.n)]
            if self.n == 2 and math.dist(s[0][:2], s[1][:2]) < 0.09:
                continue
            self.put(s)
            if not self.sim.block_obstructed():
                return s

    def put(self, s):
        self.sim.reset(HOME, s[0][:2], s[0][2], *s[1:])

    def next(self):
        self.a, self.b, self.t = self.b, self.place(), 0.0

    def tick(self, dt):
        self.t += 0.0 if self.paused and self.t >= self.glide else dt
        if self.t > self.glide + self.hold:
            self.next()
        k = min(1.0, self.t / self.glide); k = k * k * (3 - 2 * k)
        s = [tuple(p + k * (q - p) for p, q in zip(u, v)) for u, v in zip(self.a, self.b)]
        self.put(s); return cv2.cvtColor(self.sim.render('overhead_cam'), cv2.COLOR_RGB2BGR), s


class Real:
    """The overhead camera's latest picture. Subscribes only."""

    def __init__(self, topic):
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        self.rclpy = rclpy; rclpy.init(); self.node = rclpy.create_node('coord_view'); self.img, self.t = None, 0.0
        self.node.create_subscription(Image, topic, self.on_image, qos_profile_sensor_data)

    def on_image(self, m):
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
        self.img = a.copy() if m.encoding == 'bgr8' else cv2.cvtColor(a, cv2.COLOR_RGB2BGR); self.t = time.time()

    def latest(self):
        self.rclpy.spin_once(self.node, timeout_sec=0.05)
        return self.img if time.time() - self.t < 2.0 else None


def offline(a, view):
    os.makedirs(a.out, exist_ok=True)
    for fn in a.frames or []:
        out = os.path.join(a.out, 'view_' + os.path.basename(fn)); cv2.imwrite(out, view.draw(view.f.look(cv2.imread(fn)), 'a saved picture', None)); print(out)
    err = []; sc = Scenes(a.blocks) if a.scenes else None
    for k in range(a.scenes):
        img, s = sc.tick(0.0); r = view.f.look(img); ok = [b for b in r['blobs'] if b['why'] is None]
        e = [min([1000 * math.dist(b['xy'], t[:2]) for b in ok] or [float('nan')]) for t in s]; err += e
        if k < 4:
            cv2.imwrite(os.path.join(a.out, 'view_sim%d.png' % k), view.draw(r, 'the simulator', s))
        sc.a = sc.b = sc.place()
    if err:
        e = np.array(err); hit = e < 20
        print('%d blocks in %d sim scenes: %d found within 20 mm; error median %.1f mm, 95 %% under %.1f, largest %.1f' % (len(e), a.scenes, hit.sum(), np.median(e[hit]), np.percentile(e[hit], 95), e[hit].max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', choices=['sim', 'real'], default='sim'); ap.add_argument('--blocks', type=int, choices=[1, 2], default=2)
    ap.add_argument('--topic', default='/overhead_cam/image_raw'); ap.add_argument('--log', default='', help='the window\'s picture, written every two seconds')
    ap.add_argument('--out', default=''); ap.add_argument('--scenes', type=int, default=4); ap.add_argument('--frames', nargs='*')
    ap.add_argument('--guide', default='', help='"x,y,yaw_deg,white|orange;...": outlines in panel 1 of where to put the blocks')
    a = ap.parse_args(); view = View(Finder())
    view.guide = [(float(x), float(y), math.radians(float(w)), c.strip()) for x, y, w, c in (g.split(',') for g in a.guide.split(';') if g.strip())]
    if a.out:
        return offline(a, view)
    win = "The block's coordinate"; cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(win, 1650, 958); cv2.moveWindow(win, 110, 5)
    cv2.setMouseCallback(win, lambda e, x, y, *_: view.clicked(x, y) if e == cv2.EVENT_LBUTTONDOWN else None)
    sc = Scenes(a.blocks); real = None; src = a.source; last = time.time(); last_log = 0.0; shown = False
    while True:
        now = time.time(); dt, last = now - last, now
        if src == 'real':
            real = real or Real(a.topic); img = real.latest()
            v = view.draw(view.f.look(img), 'the real overhead camera, live', None) if img is not None else None
            if v is None:
                v = np.full((1000, 1780, 3), BG, np.uint8); text(v, 'no picture on %s (r: back to the sim)' % a.topic, (60, 120), 1.1, RED, 2)
        else:
            img, s = sc.tick(min(dt, 0.1)); v = view.draw(view.f.look(img), 'the simulator', s, 'held' if sc.paused else '')
        cv2.imshow(win, v); key = cv2.waitKey(20) & 0xFF
        if key in (27, ord('q')) or (shown and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1):
            break
        shown = True
        if key == ord('r'):
            src = 'sim' if src == 'real' else 'real'; view.click = None
        elif key == ord('c'):
            view.click = None
        elif key == ord('p'):
            sc.paused = not sc.paused
        elif key == ord(' '):
            view.click = None; sc.next()
        elif key in (ord('1'), ord('2')):
            view.click = None; sc.set_blocks(key - ord('0'))
        if a.log and now - last_log >= 2.0:
            tmp = a.log + '.tmp.png'; cv2.imwrite(tmp, v); os.replace(tmp, a.log); last_log = now
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
