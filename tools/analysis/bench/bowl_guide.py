#!/usr/bin/env python3
"""Live guide for putting the bowl back: the overhead picture with the outline of where the bowl stood.

    python3 tools/analysis/bench/bowl_guide.py [--ref <png>] [--topic /overhead_cam/image_raw] [--log <png>]
        (ROS sourced, the overhead camera running; opens a window; q or Esc closes it)
    python3 tools/analysis/bench/bowl_guide.py --frames a.png b.png --out <dir>
        (no ROS, no window: writes what the window would show for each picture)

Yellow: the bowl's outline in the reference picture. The default, bowl_ref_20261209_noon.png beside
this file, is the bowl where it stands since it was put back on 9 Dec 2026, which is where the scene
has it; bowl_ref_20261209.png is where it stood before that (all recordings up to then), 1.5 mm away.
White, green once it is in place: the bowl as the camera sees it now. The read-out says how far and which way to
move it, in directions on the screen; it is only to be trusted with the hands out of the picture,
and says so when the bowl's outline is not the shape it should be.
The measure is bowl_place.py's: an ellipse fitted to the hull of the largest blue region, 1.12 mm per
pixel at the rim. "In place" is within --tol mm (default 1.0) for a second.
--log writes the window's picture to a file every two seconds (to look at it from another machine).
"""
import argparse
import collections
import math
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bowl_place import MM_PER_PX, bowl  # noqa: E402

YELLOW, WHITE, GREEN, AMBER, GREY, RED = (0, 215, 255), (255, 255, 255), (80, 220, 80), (0, 170, 255), (150, 150, 150), (70, 70, 255)
ZOOM, HALF, FULL = 3, 150, 1.25            # left panel: 2 * HALF px square around the reference at ZOOM; right: whole frame at FULL
FONT = cv2.FONT_HERSHEY_SIMPLEX


def fill(b):
    """area of the bowl's hull over the area of the ellipse fitted to it"""
    return b['area'] / (math.pi / 4 * b['axes'][0] * b['axes'][1])


class Guide:
    def __init__(self, ref_path, tol_mm=1.0):
        ref = cv2.imread(ref_path)
        if ref is None:
            sys.exit('cannot read the reference picture ' + ref_path)
        self.ref = bowl(ref)
        if self.ref is None:
            sys.exit('no bowl found in the reference picture ' + ref_path)
        self.tol = tol_mm
        self.recent = collections.deque()                # (time, centre) of the clean outlines of the last half second
        self.since = None                                # time from which the bowl has been within tol
        self.state, self.off_mm = 'no picture yet', None

    def measure(self, frame, now):
        """-> (live bowl or None, reading to be trusted?, offset live - reference in px or None)"""
        live = bowl(frame)
        while self.recent and now - self.recent[0][0] > 0.5:
            self.recent.popleft()
        if live is None:
            self.recent.clear(); self.since = None; self.state, self.off_mm = 'no bowl in view', None
            return None, False, None
        raw = live['centre'] - self.ref['centre']
        # a hand over the rim changes the fitted ellipse; frames of the bowl left alone repeat to 0.3 % in the axes
        # and 0.0002 in the fill, put down again it came out up to 0.9 % different in the axes; a hand across 60 px
        # of rim (centre 1.4 px out) gives 1.4 % and 0.0025, which the fill catches. Further than 10 mm away the
        # bowl's picture is a little different anyway and a millimetre does not matter yet.
        near = np.linalg.norm(raw) * MM_PER_PX < 10
        dev = max(abs(a / b - 1) for a, b in zip(sorted(live['axes']), sorted(self.ref['axes'])))
        if dev < (0.014 if near else 0.03) and abs(fill(live) - fill(self.ref)) < (0.0012 if near else 0.01):
            self.recent.append((now, live['centre']))
        if not self.recent:                              # no clean outline for half a second
            self.since = None; self.state, self.off_mm = 'outline not clean', raw * MM_PER_PX
            return live, False, raw
        d = np.median(np.array([c for _, c in self.recent]), axis=0) - self.ref['centre']
        self.off_mm = d * MM_PER_PX
        if np.linalg.norm(self.off_mm) <= self.tol:
            self.since = self.since or now
            self.state = 'in place' if now - self.since >= 1.0 else 'nearly'
        else:
            self.since = None; self.state = 'move'
        return live, True, d

    def view(self, frame, now):
        live, clean, d = self.measure(frame, now)
        colour = {'in place': GREEN, 'nearly': GREEN, 'move': WHITE}.get(self.state, GREY)
        c = self.ref['centre']; h, w = frame.shape[:2]
        x0 = int(np.clip(round(c[0]) - HALF, 0, w - 2 * HALF)); y0 = int(np.clip(round(c[1]) - HALF, 0, h - 2 * HALF))

        def draw(img, scale, origin, thick):
            to = lambda p: np.round((np.asarray(p, float) - origin) * scale * 16).astype(np.int32)   # noqa: E731  (1/16 px)
            cv2.polylines(img, [to(self.ref['hull']).reshape(-1, 1, 2)], True, YELLOW, thick, cv2.LINE_AA, shift=4)
            cv2.drawMarker(img, tuple(int(v) for v in to(c) // 16), YELLOW, cv2.MARKER_CROSS, int(8 * scale), thick, cv2.LINE_AA)
            if live is not None:
                cv2.polylines(img, [to(live['hull']).reshape(-1, 1, 2)], True, colour, thick, cv2.LINE_AA, shift=4)
                a, b = to(live['centre']) // 16, to(c) // 16
                if np.linalg.norm(a - b) > 12:
                    cv2.arrowedLine(img, tuple(int(v) for v in a), tuple(int(v) for v in b), colour, thick + 1, cv2.LINE_AA, tipLength=min(0.3, 24 / np.linalg.norm(a - b)))
                else:
                    cv2.drawMarker(img, tuple(int(v) for v in a), colour, cv2.MARKER_TILTED_CROSS, int(8 * scale), thick, cv2.LINE_AA)

        zoom = cv2.resize(frame[y0:y0 + 2 * HALF, x0:x0 + 2 * HALF], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
        draw(zoom, ZOOM, np.array([x0, y0]), 2)
        full = cv2.resize(frame, None, fx=FULL, fy=FULL, interpolation=cv2.INTER_LINEAR)
        draw(full, FULL, np.zeros(2), 1)
        cv2.rectangle(full, (int(x0 * FULL), int(y0 * FULL)), (int((x0 + 2 * HALF) * FULL), int((y0 + 2 * HALF) * FULL)), GREY, 1)
        side = np.full((zoom.shape[0], full.shape[1], 3), 24, np.uint8); side[:full.shape[0]] = full
        y = full.shape[0]

        def text(s, dy, size, col, thick=2):
            nonlocal y
            y += dy; cv2.putText(side, s, (16, y), FONT, size, col, thick, cv2.LINE_AA)

        if self.state == 'in place':
            text('IN PLACE', 72, 2.4, GREEN, 5)
        elif self.state == 'nearly':
            text('HOLD IT THERE', 72, 2.0, GREEN, 4)
        elif self.state == 'move':
            text('MOVE IT', 72, 2.4, AMBER if np.linalg.norm(self.off_mm) <= 3 else WHITE, 5)
        elif self.state == 'outline not clean':
            text('HANDS CLEAR TO MEASURE', 70, 1.5, AMBER, 3)
        else:
            text(self.state.upper(), 70, 1.8, RED, 4)
        if self.off_mm is not None:
            mx, my = -self.off_mm                                    # the move that corrects it, on the screen
            col = colour if clean else GREY
            text('%4.1f mm %s' % (abs(mx), 'RIGHT' if mx > 0 else 'LEFT'), 56, 1.5, col, 3)
            text('%4.1f mm %s' % (abs(my), 'DOWN' if my > 0 else 'UP'), 50, 1.5, col, 3)
            text('%.1f mm from the reference (%.1f px)%s' % (np.linalg.norm(self.off_mm), np.linalg.norm(self.off_mm) / MM_PER_PX, '' if clean else ', not to be trusted'), 34, 0.7, GREY)
        y = side.shape[0] - 58
        text('yellow: where the bowl stood      in place: within %.1f mm' % self.tol, 0, 0.55, GREY, 1)
        text('directions are on this screen; up = towards the wooden edge behind the arm', 24, 0.55, GREY, 1)
        text('q or Esc closes', 24, 0.55, GREY, 1)
        return np.hstack([zoom, side])


def offline(a, guide):
    os.makedirs(a.out, exist_ok=True)
    for f in a.frames:
        img = cv2.imread(f)
        for k in range(40):                                # as if the same picture arrived for 1.3 s
            v = guide.view(img, 100.0 + k / 30.0)
        o = None if guide.off_mm is None else tuple(np.round(guide.off_mm, 2))
        out = os.path.join(a.out, 'guide_' + os.path.basename(f)); cv2.imwrite(out, v)
        print('%s: %s, offset (right, down) mm %s -> %s  %dx%d' % (os.path.basename(f), guide.state, o, out, v.shape[1], v.shape[0]))
        guide.recent.clear(); guide.since = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bowl_ref_20261209_noon.png'))
    ap.add_argument('--topic', default='/overhead_cam/image_raw'); ap.add_argument('--tol', type=float, default=1.0)
    ap.add_argument('--log', default=''); ap.add_argument('--frames', nargs='*'); ap.add_argument('--out', default='.')
    a = ap.parse_args()
    guide = Guide(a.ref, a.tol)
    if a.frames:
        return offline(a, guide)

    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    rclpy.init(); node = rclpy.create_node('bowl_guide'); got = {}

    def on_image(m):
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
        got['frame'] = img.copy() if m.encoding == 'bgr8' else cv2.cvtColor(img, cv2.COLOR_RGB2BGR); got['t'] = time.time()

    node.create_subscription(Image, a.topic, on_image, qos_profile_sensor_data)
    win = 'Bowl guide'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(win, 2 * HALF * ZOOM + int(640 * FULL), 2 * HALF * ZOOM); cv2.moveWindow(win, 100, 40)
    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
    blank = np.full((2 * HALF * ZOOM, 2 * HALF * ZOOM + int(640 * FULL), 3), 24, np.uint8)
    last_log = last_print = 0.0; shown = False; was = ''
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.03); now = time.time()
            if 'frame' in got and now - got['t'] < 2.0:
                v = guide.view(got['frame'], now)
            else:
                v = blank.copy(); guide.state = 'no camera picture'
                cv2.putText(v, 'NO PICTURE ON ' + a.topic, (40, 120), FONT, 1.4, RED, 3, cv2.LINE_AA)
            cv2.imshow(win, v); key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')) or (shown and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1):
                break
            shown = True
            if now - last_print >= 1.0 or guide.state != was:
                o = '' if guide.off_mm is None else '  move %+.1f mm right, %+.1f mm down; %.1f mm off' % (-guide.off_mm[0], -guide.off_mm[1], np.linalg.norm(guide.off_mm))
                print('%s  %s%s' % (time.strftime('%H:%M:%S'), guide.state, o), flush=True); last_print = now; was = guide.state
            if a.log and now - last_log >= 2.0:
                tmp = a.log + '.tmp.png'; cv2.imwrite(tmp, v); os.replace(tmp, a.log); last_log = now
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows(); node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
