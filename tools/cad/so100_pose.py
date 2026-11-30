"""Shared helpers: load the SO-100 follower assembly STEP, group solids into links, pose the arm.

Assembly frame: Y up, Z forward (along the arm at pan 0), X sideways; base plate underside at y=0.
Pose used for the jig ("folded, gripper tilted"):
  - shoulder lift: upper arm axis line (shoulder -> elbow) horizontal, pointing backward (-Z)
  - elbow: forearm folded down onto the upper arm until the parts touch (physical fold stop)
  - wrist flex: roll axis pointing THETA degrees forward of straight down
  - pan / roll / jaw: as modelled (jaws open sideways, arm in the base plate's symmetry plane)
"""
import math
import FreeCAD, Import, Part
from FreeCAD import Vector as V, Matrix, Placement, Rotation

STEP = r"D:\git\ai\lerobot-thesis\assets\SO-ARM100\STEP\SO100\Follower_Specific\SO_5DOF_ARM100_Assembly.step"

LINKS = {
    "base": ["Base_08q001", "Base_08q002", "Base_08q", "WaveShare_Mounting_Plate_01d", "STS3215_03a", "Passive_Horn_01"],
    "shoulder": ["Rotation_Pitch_08i", "STS3215_03a001", "SO_ARM100_08k_Asym_Mirror_Clip"],
    "upper_arm": ["SO_ARM100_08k_116_Square", "STS3215_03a002"],
    "forearm": ["SO_ARM100_08k_Mirror", "STS3215_03a003", "SO_ARM100_08k_Mirror001"],
    "wrist": ["Wrist_Roll_Pitch_08i", "STS3215_03a_Wrist_Roll"],
    "gripper": ["Wrist_Roll_08c", "STS3215_03a004"],
    "jaw": ["Moving_Jaw_08d"],
}
CHAIN = ["shoulder", "upper_arm", "forearm", "wrist", "gripper", "jaw"]
AXES0 = {
    "shoulder_pan": [V(0, 0, 45.2), V(0, 1, 0)],
    "shoulder_lift": [V(0, 119.0, 75.8), V(1, 0, 0)],
    "elbow_flex": [V(0, 126.04, -39.99), V(1, 0, 0)],
    "wrist_flex": [V(0, 152.43, 92.41), V(1, 0, 0)],
    "wrist_roll": [V(-0.2, 95.84, 115.44), V(0, -0.93, 0.38).normalize()],
    "jaw": [V(20.0, 67.08, 106.84), V(0, 0.38, 0.93).normalize()],
}


def load_cad():
    doc = FreeCAD.newDocument("asm")
    Import.insert(STEP, doc.Name)
    cad = {}
    for o in doc.Objects:
        if hasattr(o, "Shape") and not o.Shape.isNull():
            s = o.Shape
            if s.ShapeType == "Solid" or (s.ShapeType in ("Compound", "CompSolid") and len(s.Solids) == 1):
                cad[o.Label] = s.copy()
    missing = set(cad) ^ set(sum(LINKS.values(), []))
    assert not missing, missing
    return cad


def rot_matrix(center, axis, deg):
    m = Matrix()
    m.move(-center)
    m = Placement(V(0, 0, 0), Rotation(axis, deg)).toMatrix().multiply(m)
    m.move(center)
    return m


def xf(shape, m):
    return shape.transformShape(m, True, False)


def solve(fn, lo, hi, it=70):
    flo = fn(lo)
    for _ in range(it):
        mid = (lo + hi) / 2
        fmid = fn(mid)
        if flo * fmid <= 0:
            hi = mid
        else:
            lo, flo = mid, fmid
    return (lo + hi) / 2


def pose(cad, theta_deg):
    """Return (solids, axes, info)."""
    S = {k: v.copy() for k, v in cad.items()}
    A = {k: [v[0], v[1]] for k, v in AXES0.items()}

    def apply(links, m, axnames):
        for L in links:
            for n in LINKS[L]:
                S[n] = xf(S[n], m)
        for k in axnames:
            p, d = A[k]
            A[k] = [m.multiply(p), (m.multiply(p + d) - m.multiply(p)).normalize()]

    info = {}
    sp, ep = A["shoulder_lift"][0], A["elbow_flex"][0]
    a1 = solve(lambda a: rot_matrix(sp, V(1, 0, 0), a).multiply(ep).y - sp.y, -30, 30)
    apply(CHAIN[1:], rot_matrix(sp, V(1, 0, 0), a1), ["elbow_flex", "wrist_flex", "wrist_roll", "jaw"])
    info["shoulder_rot_deg"] = a1

    ep = A["elbow_flex"][0]
    clipbox = Part.makeBox(300, 500, 400, V(-150, -200, ep.z + 30.0))
    ua = Part.makeCompound([S[n] for n in LINKS["upper_arm"]]).common(clipbox)
    fa_parts = [S[n] for n in LINKS["forearm"]]

    def gap(a):
        m = rot_matrix(ep, V(1, 0, 0), a)
        fa = Part.makeCompound([xf(p, m) for p in fa_parts]).common(clipbox)
        return fa.distToShape(ua)[0] - 0.05
    g0 = gap(0.0)
    a2 = solve(gap, 0.0, 20.0, 50) if g0 > 0 else 0.0
    apply(CHAIN[2:], rot_matrix(ep, V(1, 0, 0), a2), ["wrist_flex", "wrist_roll", "jaw"])
    info["elbow_rot_deg"] = a2
    info["cad_fold_gap_mm"] = g0 + 0.05

    wp = A["wrist_flex"][0]
    target = V(0, -math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg)))

    def f3(a):
        m = rot_matrix(wp, V(1, 0, 0), a)
        p, d = A["wrist_roll"]
        return (m.multiply(p + d) - m.multiply(p)).cross(target).x
    a3 = solve(f3, -90, 90)
    apply(CHAIN[3:], rot_matrix(wp, V(1, 0, 0), a3), ["wrist_roll", "jaw"])
    info["wrist_rot_deg"] = a3
    info["theta_deg"] = theta_deg
    ep, wp = A["elbow_flex"][0], A["wrist_flex"][0]
    info["forearm_elevation_deg"] = math.degrees(math.atan2(wp.y - ep.y, wp.z - ep.z))
    return S, A, info


def planar_faces(shape, amin=80.0):
    rows = []
    for f in shape.Faces:
        if f.Surface.__class__.__name__ != "Plane" or f.Area < amin:
            continue
        u0, u1, v0, v1 = f.ParameterRange
        n = f.normalAt((u0 + u1) / 2, (v0 + v1) / 2)
        rows.append((f.Area, n, f.CenterOfMass, f.BoundBox, f))
    rows.sort(key=lambda r: -r[0])
    return rows


def find_face(shape, normal, amin=80.0, pred=None):
    """Largest planar face whose outward normal is within ~8 deg of `normal` (and pred(bbox) if given)."""
    nn = V(*normal).normalize()
    for area, n, c, bb, f in planar_faces(shape, amin):
        if n.dot(nn) > 0.99 and (pred is None or pred(bb, c)):
            return dict(area=area, n=n, c=c, bb=bb, face=f)
    return None


def pose_zero(cad, roll_sign=+1):
    """Model zero pose: upper arm vertical (elbow above shoulder), forearm horizontal forward,
    gripper horizontal forward, rolled so the jaw hinge axis is along X (jaws open vertically).
    roll_sign=+1 rotates +90 deg about the (forward) roll axis, which takes +X to +Y."""
    S = {k: v.copy() for k, v in cad.items()}
    A = {k: [v[0], v[1]] for k, v in AXES0.items()}

    def apply(links, m, axnames):
        for L in links:
            for n in LINKS[L]:
                S[n] = xf(S[n], m)
        for k in axnames:
            p, d = A[k]
            A[k] = [m.multiply(p), (m.multiply(p + d) - m.multiply(p)).normalize()]

    info = {}
    sp, ep = A["shoulder_lift"][0], A["elbow_flex"][0]
    a1 = solve(lambda a: rot_matrix(sp, V(1, 0, 0), a).multiply(ep).z - sp.z, 60, 120)
    apply(CHAIN[1:], rot_matrix(sp, V(1, 0, 0), a1), ["elbow_flex", "wrist_flex", "wrist_roll", "jaw"])
    info["shoulder_rot_deg"] = a1
    ep, wp = A["elbow_flex"][0], A["wrist_flex"][0]
    assert ep.y > sp.y, "elbow should be above the shoulder"
    a2 = solve(lambda a: rot_matrix(ep, V(1, 0, 0), a).multiply(wp).y - ep.y, -120, -30)
    apply(CHAIN[2:], rot_matrix(ep, V(1, 0, 0), a2), ["wrist_flex", "wrist_roll", "jaw"])
    info["elbow_rot_deg"] = a2
    wp = A["wrist_flex"][0]
    assert A["wrist_flex"][0].z > ep.z, "wrist should be in front of the elbow"

    def f3(a):
        m = rot_matrix(wp, V(1, 0, 0), a)
        p, d = A["wrist_roll"]
        return (m.multiply(p + d) - m.multiply(p)).y
    a3 = solve(f3, -90, 90)
    apply(CHAIN[3:], rot_matrix(wp, V(1, 0, 0), a3), ["wrist_roll", "jaw"])
    info["wrist_rot_deg"] = a3
    assert A["wrist_roll"][1].z > 0.99, A["wrist_roll"][1]
    rp, rd = A["wrist_roll"]
    apply(["gripper", "jaw"], rot_matrix(rp, rd, 90.0 * roll_sign), ["jaw"])
    info["roll_rot_deg"] = 90.0 * roll_sign
    return S, A, info


def pose_model_zero(cad, roll_tilt_deg=0.0):
    """Zero of the so101_new_calib URDF/MJCF, as the user's models define it:
      - upper-arm BODY vertical (its long flat faces vertical; the shoulder->elbow line is then ~14 deg
        forward of vertical, elbow ~28 mm in front of the shoulder axis),
      - forearm BODY horizontal (underside flat horizontal; elbow->wrist rises ~2.2 deg),
      - wrist-roll axis horizontal, pointing forward,
      - gripper rolled +90 deg about the (forward) roll axis (+X -> +Y, moving jaw on top) plus
        roll_tilt_deg (the model's 0.0487 rad roll offset, sign chosen by the caller)."""
    S = {k: v.copy() for k, v in cad.items()}
    A = {k: [v[0], v[1]] for k, v in AXES0.items()}
    M = {L: Matrix() for L in LINKS}       # accumulated world transform per link (CAD pose -> zero pose)
    X = V(1, 0, 0)

    def apply(links, m, axnames):
        for L in links:
            for n in LINKS[L]:
                S[n] = xf(S[n], m)
            M[L] = m.multiply(M[L])
        for k in axnames:
            p, d = A[k]
            A[k] = [m.multiply(p), (m.multiply(p + d) - m.multiply(p)).normalize()]

    def ndir(m, c, n):
        return (m.multiply(c + n) - m.multiply(c)).normalize()

    info = {}
    dist_s = ["elbow_flex", "wrist_flex", "wrist_roll", "jaw"]
    dist_e = ["wrist_flex", "wrist_roll", "jaw"]
    # shoulder: first elbow straight above the shoulder, then make the upper arm's front flat vertical
    sp, ep = A["shoulder_lift"][0], A["elbow_flex"][0]
    a1 = solve(lambda a: rot_matrix(sp, X, a).multiply(ep).z - sp.z, 60, 120)
    apply(CHAIN[1:], rot_matrix(sp, X, a1), dist_s)
    front = find_face(S["SO_ARM100_08k_116_Square"], (0, 0.24, 0.97), pred=lambda bb, c: bb.YMax > 200)
    assert front is not None, "upper arm front flat not found"
    a1b = solve(lambda a: ndir(rot_matrix(sp, X, a), front["c"], front["n"]).y, -40, 40)
    apply(CHAIN[1:], rot_matrix(sp, X, a1b), dist_s)
    info["shoulder_rot_deg"] = a1 + a1b
    info["shoulder_body_correction_deg"] = a1b
    # elbow: wrist level with the elbow, then make the forearm's underside flat horizontal
    ep, wp = A["elbow_flex"][0], A["wrist_flex"][0]
    a2 = solve(lambda a: rot_matrix(ep, X, a).multiply(wp).y - ep.y, -130, -30)
    apply(CHAIN[2:], rot_matrix(ep, X, a2), dist_e)
    fa_under = find_face(S["SO_ARM100_08k_Mirror"], (0, -1, -0.04), pred=lambda bb, c: bb.ZMax > 150)
    assert fa_under is not None, "forearm underside flat not found"
    a2b = solve(lambda a: ndir(rot_matrix(ep, X, a), fa_under["c"], fa_under["n"]).z, -20, 20)
    apply(CHAIN[2:], rot_matrix(ep, X, a2b), dist_e)
    info["elbow_rot_deg"] = a2 + a2b
    info["elbow_body_correction_deg"] = a2b
    # wrist flex: roll axis horizontal forward
    wp = A["wrist_flex"][0]
    a3 = solve(lambda a: ndir(rot_matrix(wp, X, a), A["wrist_roll"][0], A["wrist_roll"][1]).y, -90, 90)
    apply(CHAIN[3:], rot_matrix(wp, X, a3), ["wrist_roll", "jaw"])
    info["wrist_rot_deg"] = a3
    assert A["wrist_roll"][1].z > 0.99, A["wrist_roll"][1]
    # roll
    rp, rd = A["wrist_roll"]
    apply(["gripper", "jaw"], rot_matrix(rp, rd, 90.0), ["jaw"])
    roll = 90.0
    if S["Moving_Jaw_08d"].CenterOfMass.y < rp.y:      # moving jaw must end up on top, whichever side it starts
        apply(["gripper", "jaw"], rot_matrix(rp, rd, 180.0), ["jaw"])
        roll += 180.0
    apply(["gripper", "jaw"], rot_matrix(rp, rd, roll_tilt_deg), ["jaw"])   # model roll offset, +ve = top tilts right
    info["roll_rot_deg"] = roll + roll_tilt_deg
    info["jaw_above_roll_axis_mm"] = S["Moving_Jaw_08d"].CenterOfMass.y - rp.y
    # diagnostics (compare with the URDF: elbow-shoulder dz 28.0 dy 112.6; wrist-elbow dz 134.9 dy 5.2)
    sp, ep, wp = A["shoulder_lift"][0], A["elbow_flex"][0], A["wrist_flex"][0]
    info["elbow_minus_shoulder_dz_dy"] = (ep.z - sp.z, ep.y - sp.y)
    info["wrist_minus_elbow_dz_dy"] = (wp.z - ep.z, wp.y - ep.y)
    info["upper_arm_axis_lean_deg"] = math.degrees(math.atan2(ep.z - sp.z, ep.y - sp.y))
    info["forearm_axis_elev_deg"] = math.degrees(math.atan2(wp.y - ep.y, wp.z - ep.z))
    f2 = find_face(S["SO_ARM100_08k_116_Square"], (0, 0, 1), pred=lambda bb, c: bb.YMax > 200)
    info["upper_arm_front_normal"] = (f2["n"].x, f2["n"].y, f2["n"].z) if f2 else None
    info["link_matrices"] = {L: list(M[L].A) for L in LINKS}   # 16 row-major floats each; FreeCAD.Matrix(*vals)
    return S, A, info
