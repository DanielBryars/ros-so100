"""MuJoCo-backed kinematics for the scripted expert: FK, a jaw-tip IK, and safety checks.

The model is the repo's scene (scenes/so100_with_wrist_cam.xml), the same one the sim backend
runs and the one the arm's zero was calibrated to, so a pose that is safe here is safe on the
real arm up to calibration error. Loose objects (the Duplo, anything with a free joint) are
parked far away so they never count as contacts.
"""
import numpy as np
import mujoco
from scipy.optimize import least_squares

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
ARM_LOW = np.array([-1.9, -1.7, -1.65, -1.6])
ARM_HIGH = np.array([1.9, 1.7, 1.65, 1.6])
GRIPPER_CLOSED, GRIPPER_OPEN_MAX = -0.17453, 1.74533
# Tip of the fixed jaw in the gripper body frame (m), measured against the touch tests of 30 Nov 2026.
JAW_TIP = np.array([-0.0102, -0.0002, -0.1045])
# The moving jaw opens along the gripper frame's +x axis; its tip sits 5 mm from the fixed tip when
# closed and the opening grows roughly 0.08 rad per 10 mm up to about 0.6 rad (67 mm).
PAN_AXIS_X = 0.0388         # shoulder pan axis offset along base x


def opening_to_angle(opening_m):
    """Gripper joint angle for a jaw opening (approximation fitted to the model, valid 5-90 mm)."""
    table = [(0.0052, -0.17453), (0.0185, 0.0), (0.0432, 0.3), (0.0671, 0.6), (0.0895, 0.9)]
    xs, ys = zip(*table)
    return float(np.interp(opening_m, xs, ys))


SELF_TOL = 0.002      # m: the arm's own parts may be this far into each other in the model
SELF_START_MOST = 0.006


def self_tol_on_path(d0, k, n):
    """Overlap of the arm's own parts allowed at step k of an n-step path that starts d0 into itself.

    A policy can leave the arm pressed into its rest pose a little further than the model allows (wrist
    against the shoulder, 2.6 mm in the model, E31); the arm is there, so the pose is not a collision,
    and every move out of it used to be refused. Such a path may start as deep as it is plus 1 mm and
    must come back to the usual allowance by its end. Deeper than 6 mm at the start is still refused.
    """
    if d0 <= SELF_TOL or d0 > SELF_START_MOST:
        return SELF_TOL
    return max(SELF_TOL, d0 + 0.001 + (SELF_TOL - d0 - 0.001) * (k + 1) / max(1, n))


class Kinematics:
    def __init__(self, scene_xml):
        self.m = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.d = mujoco.MjData(self.m)
        self.adr = [self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINTS]
        base = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, 'base')
        self.robot_bodies = set()
        for b in range(self.m.nbody):
            p = b
            while p > 0:
                if p == base:
                    self.robot_bodies.add(b)
                    break
                p = self.m.body_parentid[p]
        self.moving = self.robot_bodies - {base, mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, 'shoulder')}
        self.gripper = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, 'gripper')
        for j in range(self.m.njnt):
            if self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                self.d.qpos[self.m.jnt_qposadr[j]:self.m.jnt_qposadr[j] + 3] = [5, 5 + j, 1]
        self._mesh = {}
        for g in range(self.m.ngeom):
            if self.m.geom_bodyid[g] in self.moving and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = self.m.geom_dataid[g]
                self._mesh[g] = self.m.mesh_vert[self.m.mesh_vertadr[mid]:self.m.mesh_vertadr[mid] + self.m.mesh_vertnum[mid]]

    # ---- state ---------------------------------------------------------------------------------
    def set(self, q):
        for a, v in zip(self.adr, q):
            self.d.qpos[a] = v
        mujoco.mj_forward(self.m, self.d)

    def gripper_pose(self):
        """(position, rotation matrix) of the gripper body in the base frame for the pose last set."""
        return self.d.xpos[self.gripper].copy(), self.d.xmat[self.gripper].reshape(3, 3).copy()

    def point(self, local=JAW_TIP):
        p, R = self.gripper_pose()
        return p + R @ local

    def jaw_heading(self):
        """World heading (rad) of the jaw opening axis (gripper +x) for the pose last set."""
        _, R = self.gripper_pose()
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def zmin(self):
        z = 1.0
        for g, v in self._mesh.items():
            R = self.d.geom_xmat[g].reshape(3, 3)
            z = min(z, float((v @ R[2]).min() + self.d.geom_xpos[g][2]))
        return z

    def self_contacts(self, tol=SELF_TOL):
        n = 0
        for c in self.d.contact[:self.d.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if b1 in self.robot_bodies and b2 in self.robot_bodies and c.dist < -tol:
                n += 1
        return n

    def self_depth(self):
        """How far (m) two of the arm's own parts are into each other for the pose last set; 0 if none touch."""
        d = 0.0
        for c in self.d.contact[:self.d.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if b1 in self.robot_bodies and b2 in self.robot_bodies:
                d = max(d, -float(c.dist))
        return d

    def check(self, q, floor, self_tol=SELF_TOL):
        """None if the pose is acceptable, else why not."""
        self.set(q)
        z = self.zmin()
        if z < floor:
            return 'too low: %.0f mm' % (z * 1000)
        if self.self_contacts(self_tol):
            return 'self collision'
        return None

    # ---- IK -----------------------------------------------------------------------------------
    def ik(self, xyz, pitch_deg=0.0, roll=0.0, grip=GRIPPER_CLOSED, local=JAW_TIP, seed=None):
        """Arm joints that put the gripper-frame point `local` at `xyz` with the jaw axis (gripper -z)
        pitched `pitch_deg` from straight down, leaning away from the base, with the given wrist
        roll. Returns (q (6,), position error in m)."""
        xyz = np.asarray(xyz, float)
        pan = np.arctan2(xyz[1], xyz[0] - PAN_AXIS_X)
        th = np.radians(pitch_deg)
        want = np.array([np.sin(th) * np.cos(pan), np.sin(th) * np.sin(pan), -np.cos(th)])

        def res(v):
            self.set([v[0], v[1], v[2], v[3], roll, grip])
            p, R = self.gripper_pose()
            return np.concatenate([(p + R @ local - xyz) * 1000, (R @ [0, 0, -1.0] - want) * 30])

        seeds = ([np.asarray(seed[:4], float)] if seed is not None else []) + \
                [[pan, 0.0, 0.5, 1.0], [pan, -0.5, 1.0, 1.0], [pan, 0.5, 0.0, 1.2]]
        best = None
        for s in seeds:
            r = least_squares(res, np.clip(s, ARM_LOW + 1e-3, ARM_HIGH - 1e-3), bounds=(ARM_LOW, ARM_HIGH))
            if best is None or r.cost < best.cost:
                best = r
        if best.cost > 0.5:
            # more than 1 mm out. The pan joint turns against the azimuth, so the seeds above start on
            # the wrong side; in front of the arm the solver crosses over, beside the base (azimuth
            # beyond about 80 deg) it does not (10 Dec: a block 10 cm to the side of the base)
            for s in ([-pan, 0.0, 0.5, 1.0], [-pan, -0.5, 1.0, 1.0], [-pan, 0.5, 0.0, 1.2], [-pan, -1.0, 1.5, 1.0]):
                r = least_squares(res, np.clip(s, ARM_LOW + 1e-3, ARM_HIGH - 1e-3), bounds=(ARM_LOW, ARM_HIGH))
                if r.cost < best.cost:
                    best = r
        q = np.array([*best.x, roll, grip])
        self.set(q)
        return q, float(np.linalg.norm(self.point(local) - xyz))

    def roll_for_heading(self, xyz, pitch_deg, heading, local=JAW_TIP):
        """Wrist roll that points the jaw axis along `heading` (or its opposite, whichever needs
        the smaller roll) at this pose. Heading is linear in roll, so two evaluations suffice."""
        q0, _ = self.ik(xyz, pitch_deg, 0.0, local=local)
        h0 = self.jaw_heading()
        q1, _ = self.ik(xyz, pitch_deg, 0.5, local=local, seed=q0)
        slope = (np.angle(np.exp(1j * (self.jaw_heading() - h0)))) / 0.5
        if abs(slope) < 1e-3:
            slope = 1.0
        best = None
        for target in (heading, heading + np.pi):
            roll = np.angle(np.exp(1j * (target - h0))) / slope
            if abs(roll) <= 2.7 and (best is None or abs(roll) < abs(best)):
                best = roll
        return float(best if best is not None else 0.0)


def interpolate(start, target, max_step):
    """Joint-space straight line from start to target, eased in and out (smoothstep timing) so the
    arm does not start or stop with a jerk; the peak step is no larger than max_step (rad)."""
    start, target = np.asarray(start, float), np.asarray(target, float)
    n = max(1, int(np.ceil(1.5 * np.abs(target - start).max() / max_step)))   # smoothstep peaks at 1.5x the mean rate
    out = []
    for k in range(1, n + 1):
        t = k / n
        s = t * t * (3.0 - 2.0 * t)
        out.append(start + (target - start) * s)
    return out
