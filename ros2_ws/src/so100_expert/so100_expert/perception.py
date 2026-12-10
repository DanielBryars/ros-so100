"""Overhead-camera perception for the scripted expert: where the Duplo and the bowl are.

Colour thresholds on the registered overhead camera; a pixel becomes a base-frame point by
intersecting its ray with a horizontal plane at a known height (the block's top, the table).
Candidates are filtered in world units, so the wooden batten behind the base, the table edge
and anything outside the reachable workspace drop out regardless of where they appear in the
image. The real block is a white 2x4 Duplo (63.8 x 31.8 x 19.2 mm plus 4.5 mm studs); the sim's
is the same size.
"""
from dataclasses import dataclass

import math
import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

# Factory Intel RealSense D435 colour intrinsics at 640x480, confirmed by tape measure and a
# straight-line test on 30 Nov 2026 (no measurable distortion). Overridable from a camera_info yaml.
DEFAULT_K = np.array([[616.338, 0.0, 329.03], [0.0, 616.316, 240.18], [0.0, 0.0, 1.0]])

DUPLO_LENGTH, DUPLO_WIDTH, DUPLO_HEIGHT, DUPLO_STUD = 0.0638, 0.0318, 0.0192, 0.0045


def scene_camera_matrix(model, cam_id, width, height):
    """The 3x3 camera matrix (OpenCV convention, pixels) of a MuJoCo camera rendered at width x height.

    A camera given by focal length and principal point (sensorsize > 0) keeps them; one given by fovy
    alone has square pixels and its optical axis at the image centre. MuJoCo's principal-point offset
    is positive towards image left and up, the opposite of cx - w/2 and cy - h/2
    (docs/experiments.md E21; tools/calibration/check_scene_camera.py renders against this)."""
    sw, sh = (float(v) for v in model.cam_sensorsize[cam_id])
    if sw > 0 and sh > 0:
        fx, fy, px, py = (float(v) for v in model.cam_intrinsic[cam_id])
        return np.array([[fx / sw * width, 0.0, width / 2 - px / sw * width],
                         [0.0, fy / sh * height, height / 2 - py / sh * height],
                         [0.0, 0.0, 1.0]])
    f = (height / 2) / math.tan(math.radians(float(model.cam_fovy[cam_id])) / 2)
    return np.array([[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]])


class Camera:
    """Pinhole camera registered to the robot base (OpenCV axes: z forward, y down)."""

    def __init__(self, extrinsics_yaml, camera_info_yaml=None):
        ext = yaml.safe_load(open(extrinsics_yaml))
        self.t = np.array(ext['translation'], float)
        self.R = Rot.from_quat(ext['rotation_xyzw']).as_matrix()
        self.K = DEFAULT_K.copy()
        if camera_info_yaml:
            info = yaml.safe_load(open(camera_info_yaml))
            self.K = np.array(info['camera_matrix']['data'], float).reshape(3, 3)

    def pixel_to_plane(self, u, v, z):
        d = self.R @ np.linalg.solve(self.K, [float(u), float(v), 1.0])
        if abs(d[2]) < 1e-6:
            return None
        return self.t + (z - self.t[2]) / d[2] * d

    def project(self, p):
        c = self.R.T @ (np.asarray(p, float) - self.t)
        uv = self.K @ (c / c[2])
        return uv[:2]

    def pixels_per_metre(self, z):
        return float(self.K[0, 0] / (self.t[2] - z))


class WristCamera:
    """The follower's wrist camera: intrinsics and distortion from its calibration yaml. Its pose
    comes from the MuJoCo model (body wrist_cam_mount, hand-eye calibrated 30 Nov 2026)."""

    def __init__(self, camera_info_yaml):
        info = yaml.safe_load(open(camera_info_yaml))
        self.K = np.array(info['camera_matrix']['data'], float).reshape(3, 3)
        self.D = np.array(info['distortion_coefficients']['data'], float)

    def ray(self, u, v):
        """Unit-depth direction (x, y, 1) in the camera frame (OpenCV axes) for a raw-image pixel."""
        pt = cv2.undistortPoints(np.array([[[float(u), float(v)]]]), self.K, self.D)
        return np.array([pt[0, 0, 0], pt[0, 0, 1], 1.0])


@dataclass
class Detection:
    xy: np.ndarray        # base-frame x, y of the centroid (m)
    yaw: float            # heading of the long axis (rad), only meaningful for the block
    pixel: tuple          # centroid (u, v)
    area_px: int
    size_px: tuple        # minAreaRect (w, h)
    upright: bool = True  # block: standing on its base (32 mm across, studs up) or lying on a long side (19 mm across, 32 mm tall)
    width: float = DUPLO_WIDTH     # across the jaws
    height: float = DUPLO_HEIGHT
    studs: bool = True


def _components(hsv, lo, hi, min_area, close=False):
    mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
    if close:      # bridge the print of a label before the opening eats what is left between its letters
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out.append((i, lab, stats[i], cent[i]))
    return out


def _world_rect(cam, lab, i, cent, z):
    ys, xs = np.where(lab == i)
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    a = np.radians(ang if rw >= rh else ang + 90.0)
    p0 = cam.pixel_to_plane(cx, cy, z)
    p1 = cam.pixel_to_plane(cx + 10 * np.cos(a), cy + 10 * np.sin(a), z)
    yaw = float(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    return p0, yaw, (max(rw, rh), min(rw, rh))


class Perception:
    def __init__(self, cam, workspace=((0.10, 0.42), (-0.33, 0.33)),
                 block_hsv=((0, 0, 150), (180, 95, 255)), bowl_hsv=((90, 80, 60), (130, 255, 255))):
        self.cam = cam
        self.workspace = workspace
        self.block_hsv = block_hsv
        self.bowl_hsv = bowl_hsv

    def in_workspace(self, p):
        (x0, x1), (y0, y1) = self.workspace
        return x0 <= p[0] <= x1 and y0 <= p[1] <= y1

    def block_face(self, bgr, det):
        """Which way up the block found by find_block lies: ('studs' | 'hollow' | 'side' | 'unclear', score).
        The reset keeps whichever face was up, a block dropped into the bowl lands on either, and the
        demonstrations show studs in 47 of 49 (E29). The block is cut out along its fitted rectangle,
        turned level, averaged with itself turned half round, its shading removed, and scored along the
        direction between the two faces' averages (block_face_model)."""
        from so100_expert import block_face_model as fm
        if not det.upright:
            return 'side', 0.0
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        u, v = int(round(det.pixel[0])), int(round(det.pixel[1]))
        # one long side face carries a red-printed label: red inside the outline means that face is up
        # (10 and 19 % of the blob on 10 Dec; at most 1.6 % in 39 pictures of the block lying flat)
        r = int(max(det.size_px) / 2) + 3
        w = cv2.cvtColor(bgr[max(0, v - r):v + r, max(0, u - r):u + r], cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
        if (((w[:, 0] < 12) | (w[:, 0] > 168)) & (w[:, 1] > 90) & (w[:, 2] > 80)).sum() > 0.05 * max(1, det.area_px):
            return 'side', 0.0
        x0, y0 = max(0, u - 50), max(0, v - 50)
        win = g[y0:v + 50, x0:u + 50]
        _, th = cv2.threshold(win, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(th)
        if n < 2:
            return 'unclear', 0.0
        k = lab[min(v - y0, lab.shape[0] - 1), min(u - x0, lab.shape[1] - 1)]
        if k == 0:
            k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        pts = (np.argwhere(lab == k)[:, ::-1] + np.array([x0, y0])).astype(np.float32).reshape(-1, 1, 2).copy()
        (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
        if w < h:
            w, h, ang = h, w, ang + 90
        if h < 8:
            return 'unclear', 0.0
        M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        M[0, 2] += w / 2 - cx
        M[1, 2] += h / 2 - cy
        patch = cv2.warpAffine(g, M, (int(round(w)), int(round(h))), flags=cv2.INTER_CUBIC)
        patch = cv2.resize(patch, (64, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        patch = (patch - patch.mean()) / (patch.std() + 1e-6)
        patch = (patch + patch[::-1, ::-1]) / 2
        hp = (patch - cv2.GaussianBlur(patch, (0, 0), fm.SIGMA))[4:28, 5:59]
        score = float((hp / (np.linalg.norm(hp) + 1e-9) * fm.WEIGHTS).sum() - fm.OFFSET)
        return ('studs' if score > fm.STUDS_ABOVE else 'hollow' if score < fm.HOLLOW_BELOW else 'unclear'), score

    def find_block(self, bgr, exclude_xy=None, exclude_radius=0.0):
        """The Duplo: a white blob of about the right size and aspect, inside the workspace, not
        within exclude_radius of exclude_xy (used to ignore the bowl). None if not found."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        z = DUPLO_HEIGHT + DUPLO_STUD
        ppm = self.cam.pixels_per_metre(z)
        expect = DUPLO_LENGTH * DUPLO_WIDTH * ppm * ppm
        best = None
        comps = _components(hsv, *self.block_hsv, min_area=int(0.3 * expect))
        if not any(self._block_like(lab, i, st, c, z, expect, exclude_xy, exclude_radius) for i, lab, st, c in comps):
            # nothing: the block may lie on its side with its labelled face up (red print on white, 10 Dec),
            # which the white mask breaks into pieces. Look again with the gaps closed
            comps = _components(hsv, *self.block_hsv, min_area=int(0.3 * expect), close=True)
        for i, lab, st, c in comps:
            p, yaw, (long, short) = _world_rect(self.cam, lab, i, c, z)
            if p is None or not self.in_workspace(p):
                continue
            if exclude_xy is not None and np.linalg.norm(p[:2] - exclude_xy) < exclude_radius:
                continue
            area = st[cv2.CC_STAT_AREA]
            if not (0.25 * expect <= area <= 2.0 * expect) or short <= 0 or not (1.3 <= long / short <= 3.8):
                continue
            # the rectangle's short side in metres tells the orientation: an upright block reads
            # 31-34 mm (its 32 mm width plus a little side face), one lying on a long side 19-25 mm
            short_m = short / ppm
            upright = short_m >= 0.027
            score = abs(np.log(area / (expect if upright else 0.6 * expect)))
            if best is None or score < best[0]:
                det = Detection(p[:2].copy(), yaw, (float(c[0]), float(c[1])), int(area), (float(long), float(short)))
                if not upright:
                    det.upright, det.width, det.height, det.studs = False, DUPLO_HEIGHT, DUPLO_WIDTH, False
                best = (score, det)
        return best[1] if best else None

    def _block_like(self, lab, i, st, c, z, expect, exclude_xy, exclude_radius):
        p, yaw, (long, short) = _world_rect(self.cam, lab, i, c, z)
        if p is None or not self.in_workspace(p):
            return False
        if exclude_xy is not None and np.linalg.norm(p[:2] - exclude_xy) < exclude_radius:
            return False
        return 0.25 * expect <= st[cv2.CC_STAT_AREA] <= 2.0 * expect and short > 0 and 1.3 <= long / short <= 3.8

    def find_bowl(self, bgr):
        """Largest blue blob inside the workspace; its centroid at table height."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        best = None
        for i, lab, st, c in _components(hsv, *self.bowl_hsv, min_area=2000):
            p = self.cam.pixel_to_plane(c[0], c[1], 0.0)
            if p is None or not self.in_workspace(p):
                continue
            area = st[cv2.CC_STAT_AREA]
            if best is None or area > best.area_px:
                w, h = st[cv2.CC_STAT_WIDTH], st[cv2.CC_STAT_HEIGHT]
                best = Detection(p[:2].copy(), 0.0, (float(c[0]), float(c[1])), int(area), (float(w), float(h)))
        return best

    def find_block_wrist(self, bgr, expect_uv, max_dist_px=160, min_area=800, allowed=None):
        """The Duplo in a wrist-camera image: the white blob nearest to the pixel where the model
        expects it (not the largest: a screen or a sheet of paper at the table's edge can be bigger).
        Returns (Detection with pixel centroid and size, xy None; touches_border) or (None, False)."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, w = bgr.shape[:2]
        # The wrist image is dim and its exposure varies, so threshold brightness adaptively (Otsu)
        # inside a window around the expected pixel; the table is dark, the block the brightest thing.
        # Saturation stays bounded so the green gripper does not pass.
        u0, v0 = int(np.clip(expect_uv[0] - max_dist_px, 0, w - 1)), int(np.clip(expect_uv[1] - max_dist_px, 0, h - 1))
        u1, v1 = int(np.clip(expect_uv[0] + max_dist_px, 1, w)), int(np.clip(expect_uv[1] + max_dist_px, 1, h))
        roi_v = hsv[v0:v1, u0:u1, 2]
        thresh = float(np.clip(cv2.threshold(roi_v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0], 90, 150))
        # the camera's white balance tints the block green or blue under the bench lights, so the
        # saturation bound is loose; the printed gripper is far more saturated still
        mask = ((hsv[:, :, 2] >= thresh) & (hsv[:, :, 1] <= 170)).astype(np.uint8) * 255
        mask[:v0, :] = 0; mask[v1:, :] = 0; mask[:, :u0] = 0; mask[:, u1:] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))   # studs and shading split the block
        raw = mask.copy()
        if allowed is not None:
            mask &= allowed   # the caller's prior on where the block can be: keeps the lamp's reflection on the table out
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
        self.last_wrist = dict(mask=mask, raw=raw, thresh=thresh, roi=(u0, v0, u1, v1), allowed=allowed, expect=tuple(expect_uv))
        best = None
        for i in range(1, n):
            st, c = stats[i], cent[i]
            if st[cv2.CC_STAT_AREA] < min_area:
                continue
            dist = float(np.hypot(c[0] - expect_uv[0], c[1] - expect_uv[1]))
            if dist > max_dist_px:
                continue
            if best is None or dist < best[0]:
                ys, xs = np.where(lab == i)
                (_, _), (rw, rh), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
                x0, y0, bw, bh = (int(st[k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
                touches = x0 <= 1 or y0 <= 1 or x0 + bw >= w - 1 or y0 + bh >= h - 1
                # yaw here is the blob's long-axis direction in the image (rad), for comparison with the
                # predicted silhouette's
                det = Detection(None, math.radians(ang if rw >= rh else ang + 90.0), (float(c[0]), float(c[1])), int(st[cv2.CC_STAT_AREA]), (float(max(rw, rh)), float(min(rw, rh))))
                best = (dist, det, touches)
        return (best[1], best[2]) if best else (None, False)

    # ---- what the detector sees, for RViz (/expert/overhead_mask, /expert/wrist_mask) -------------
    def debug_overhead(self, bgr, block=None, bowl=None, exclude_radius=0.0):
        """The overhead image with the block-colour mask (magenta), the bowl-colour mask (blue), the
        workspace (cyan), every block-colour component with its verdict (green: chosen, orange:
        passed but not chosen, red: rejected and why) and the bowl exclusion circle."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        out = bgr.copy()
        bm = cv2.inRange(hsv, np.array(self.block_hsv[0]), np.array(self.block_hsv[1])) > 0
        wm = cv2.inRange(hsv, np.array(self.bowl_hsv[0]), np.array(self.bowl_hsv[1])) > 0
        out[bm] = (0.45 * out[bm] + np.array([140, 0, 140])).clip(0, 255).astype(np.uint8)
        out[wm] = (0.6 * out[wm] + np.array([100, 40, 0])).clip(0, 255).astype(np.uint8)
        (x0, x1), (y0, y1) = self.workspace
        quad = np.array([self.cam.project([x, y, 0.0])[:2] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], np.int32)
        cv2.polylines(out, [quad], True, (255, 255, 0), 1)
        z = DUPLO_HEIGHT + DUPLO_STUD
        ppm = self.cam.pixels_per_metre(z)
        expect = DUPLO_LENGTH * DUPLO_WIDTH * ppm * ppm
        if bowl is not None and exclude_radius > 0:
            c = self.cam.project([*bowl.xy, 0.0])
            cv2.circle(out, (int(c[0]), int(c[1])), int(exclude_radius * ppm), (255, 128, 0), 1)
        for i, lab, st, c in _components(hsv, *self.block_hsv, min_area=120):
            p, yaw, (long, short) = _world_rect(self.cam, lab, i, c, z)
            area = int(st[cv2.CC_STAT_AREA])
            why = None
            if p is None or not self.in_workspace(p):
                why = 'outside'
            elif bowl is not None and exclude_radius > 0 and np.linalg.norm(p[:2] - bowl.xy) < exclude_radius:
                why = 'bowl'
            elif not (0.25 * expect <= area <= 2.0 * expect):
                why = 'area %d/%d' % (area, expect)
            elif short <= 0 or not (1.3 <= long / short <= 3.8):
                why = 'aspect %.1f' % (long / max(short, 1))
            chosen = block is not None and abs(c[0] - block.pixel[0]) < 2 and abs(c[1] - block.pixel[1]) < 2
            colour = (0, 255, 0) if chosen else ((0, 165, 255) if why is None else (0, 0, 255))
            ys, xs = np.where(lab == i)
            box = cv2.boxPoints(cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))).astype(np.int32)
            cv2.polylines(out, [box], True, colour, 2 if chosen else 1)
            label = ('%d px %.0fx%.0f mm %s' % (area, long / ppm * 1000, short / ppm * 1000, 'upright' if short / ppm >= 0.027 else 'on side')) if why is None else why
            cv2.putText(out, label, (int(c[0]) + 6, int(c[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)
        cv2.putText(out, 'block HSV %s..%s  bowl HSV %s..%s' % (self.block_hsv[0], self.block_hsv[1], self.bowl_hsv[0], self.bowl_hsv[1]),
                    (6, out.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        return out

    def debug_wrist(self, bgr, det=None, hull=None, note=''):
        """The wrist image with the adaptive threshold mask (magenta where kept, dark red where the
        silhouette prior removed it), the search window, the predicted silhouette (orange), the
        expected pixel (orange cross) and the chosen blob (green)."""
        out = bgr.copy()
        lw = getattr(self, 'last_wrist', None)
        if lw is not None:
            raw, mask = lw['raw'] > 0, lw['mask'] > 0
            out[raw & ~mask] = (0.5 * out[raw & ~mask] + np.array([0, 0, 110])).clip(0, 255).astype(np.uint8)
            out[mask] = (0.45 * out[mask] + np.array([140, 0, 140])).clip(0, 255).astype(np.uint8)
            u0, v0, u1, v1 = lw['roi']
            cv2.rectangle(out, (u0, v0), (u1 - 1, v1 - 1), (200, 200, 200), 1)
            if lw['allowed'] is not None:
                cnts, _ = cv2.findContours(lw['allowed'], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(out, cnts, -1, (255, 255, 0), 1)
            e = lw['expect']
            cv2.drawMarker(out, (int(e[0]), int(e[1])), (0, 128, 255), cv2.MARKER_CROSS, 24, 2)
            cv2.putText(out, 'V >= %d (Otsu, clipped 90..150), S <= 170%s' % (lw['thresh'], note), (6, out.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        if hull is not None:
            cv2.polylines(out, [hull.astype(np.int32).reshape(-1, 1, 2)], True, (0, 165, 255), 1)
        if det is not None:
            cv2.circle(out, (int(det.pixel[0]), int(det.pixel[1])), 8, (0, 255, 0), 2)
            cv2.putText(out, '%d px, %.0fx%.0f px' % (det.area_px, det.size_px[0], det.size_px[1]), (int(det.pixel[0]) + 10, int(det.pixel[1]) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        return out

    def bright_near(self, bgr, xy, radius, z=0.0, v_min=150):
        """Count of bright pixels inside the circle of `radius` around base-frame xy on the plane z.
        The difference before and after a drop says whether something light landed there, whatever
        colour cast the bowl gives it."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        c = self.cam.project([*xy, z])
        r = radius * self.cam.pixels_per_metre(z)
        mask = np.zeros(bgr.shape[:2], np.uint8)
        cv2.circle(mask, (int(c[0]), int(c[1])), int(r), 255, -1)
        return int(np.count_nonzero((hsv[:, :, 2] >= v_min) & (mask > 0)))

    def find_block_in_bowl(self, bgr, bowl_xy, radius, z):
        """The block lying in the bowl: the largest bright blob inside the bowl circle, taken at
        height z (the bowl floor plus the block). Colour is no use there (the white block takes the
        bowl's cast), so brightness and size decide. Detection with xy and yaw, or None."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        c = self.cam.project([*bowl_xy, z])
        r = radius * self.cam.pixels_per_metre(z)
        circle = np.zeros(bgr.shape[:2], np.uint8)
        cv2.circle(circle, (int(c[0]), int(c[1])), int(r), 255, -1)
        mask = ((hsv[:, :, 2] >= 150) & (circle > 0)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        ppm = self.cam.pixels_per_metre(z)
        expect = DUPLO_LENGTH * DUPLO_WIDTH * ppm * ppm
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
        best = None
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 0.5 * expect or (best is not None and area <= best.area_px):   # the bowl's own highlight is ~0.4
                continue
            p, yaw, (long, short) = _world_rect(self.cam, lab, i, cent[i], z)
            if p is None:
                continue
            best = Detection(p[:2].copy(), yaw, (float(cent[i][0]), float(cent[i][1])), area, (float(long), float(short)))
        return best

    def block_near(self, bgr, xy, radius):
        """Is there white block-like material within radius of xy (used to confirm a drop)?"""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        z = DUPLO_HEIGHT
        ppm = self.cam.pixels_per_metre(z)
        min_area = int(0.25 * DUPLO_LENGTH * DUPLO_WIDTH * ppm * ppm)
        for i, lab, st, c in _components(hsv, *self.block_hsv, min_area=min_area):
            p = self.cam.pixel_to_plane(c[0], c[1], z)
            if p is not None and np.linalg.norm(p[:2] - xy) < radius:
                return True
        return False

    def annotate(self, bgr, block=None, bowl=None):
        out = bgr.copy()
        if block is not None:
            u, v = map(int, block.pixel)
            cv2.circle(out, (u, v), 6, (0, 255, 0), 2)
            e = self.cam.project([*(block.xy + 0.03 * np.array([np.cos(block.yaw), np.sin(block.yaw)])), DUPLO_HEIGHT])
            cv2.line(out, (u, v), (int(e[0]), int(e[1])), (0, 255, 0), 2)
            cv2.putText(out, 'block %.3f %.3f' % tuple(block.xy), (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        if bowl is not None:
            u, v = map(int, bowl.pixel)
            cv2.circle(out, (u, v), 6, (255, 128, 0), 2)
            cv2.putText(out, 'bowl %.3f %.3f' % tuple(bowl.xy), (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 1)
        return out
