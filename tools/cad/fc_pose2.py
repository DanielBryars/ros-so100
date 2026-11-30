# Jig pose study, v2: upper arm horizontal back; forearm folded down onto the upper arm until
# contact (physical fold stop); gripper tilted forward of vertical by THETA (sweep).
# Reports mass balance about the shoulder for each THETA, contact points, and exports posed
# links for selected angles.  FreeCADCmd; env FC_OUTDIR.
import os, sys, math, json
import FreeCAD, Import, Part, Mesh, MeshPart
from FreeCAD import Vector as V, Matrix, Placement, Rotation

OUT = os.environ["FC_OUTDIR"]
os.makedirs(OUT, exist_ok=True)
rep = open(os.path.join(OUT, "pose2_report.txt"), "w", encoding="utf-8")


def P(*a):
    print(*a)
    print(*a, file=rep)
    rep.flush()


doc = FreeCAD.newDocument("asm")
Import.insert(r"D:\git\ai\lerobot-thesis\assets\SO-ARM100\STEP\SO100\Follower_Specific\SO_5DOF_ARM100_Assembly.step", doc.Name)
cad = {}
for o in doc.Objects:
    if hasattr(o, "Shape") and not o.Shape.isNull():
        s = o.Shape
        if s.ShapeType == "Solid" or (s.ShapeType in ("Compound", "CompSolid") and len(s.Solids) == 1):
            cad[o.Label] = s.copy()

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
    "shoulder_lift": [V(0, 119.0, 75.8), V(1, 0, 0)],
    "elbow_flex": [V(0, 126.04, -39.99), V(1, 0, 0)],
    "wrist_flex": [V(0, 152.43, 92.41), V(1, 0, 0)],
    "wrist_roll": [V(-0.2, 95.84, 115.44), V(0, -0.93, 0.38).normalize()],
    "jaw": [V(20.0, 67.08, 106.84), V(0, 0.38, 0.93).normalize()],
}
PLA = 1.24 * 0.55   # printed parts: effective density with infill (indicative)
SERVO_G = 62.0


def mass_of(name, shape):
    return SERVO_G if name.startswith("STS3215") else shape.Volume / 1000.0 * PLA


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


def pose(theta_deg, elbow_extra=None):
    """Return (solids, axes, info) for gripper tilt theta (deg forward of vertical)."""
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
    # shoulder: elbow level with shoulder axis
    sp, ep = A["shoulder_lift"][0], A["elbow_flex"][0]
    a1 = solve(lambda a: rot_matrix(sp, V(1, 0, 0), a).multiply(ep).y - sp.y, -30, 30)
    apply(CHAIN[1:], rot_matrix(sp, V(1, 0, 0), a1), ["elbow_flex", "wrist_flex", "wrist_roll", "jaw"])
    info["shoulder_rot"] = a1
    # elbow: fold forearm chain down until it touches the upper arm (gap -> 0.05 mm)
    ep = A["elbow_flex"][0]
    # ignore everything within 30 mm (in z) of the elbow axis: the links touch at the pivot
    clipbox = Part.makeBox(300, 500, 400, V(-150, -200, ep.z + 30.0))
    ua = Part.makeCompound([S[n] for n in LINKS["upper_arm"]]).common(clipbox)
    fa_parts = [S[n] for n in LINKS["forearm"]]

    def gap(a):
        m = rot_matrix(ep, V(1, 0, 0), a)
        fa = Part.makeCompound([xf(p, m) for p in fa_parts]).common(clipbox)
        return fa.distToShape(ua)[0] - 0.05
    if elbow_extra is None:
        g0 = gap(0.0)
        a2 = solve(gap, 0.0, 20.0, 50) if g0 > 0 else 0.0   # positive a = tip down
        info_gap0 = g0 + 0.05
    else:
        a2 = elbow_extra
        info_gap0 = None
    m2 = rot_matrix(ep, V(1, 0, 0), a2)
    apply(CHAIN[2:], m2, ["wrist_flex", "wrist_roll", "jaw"])
    fa = Part.makeCompound([S[n] for n in LINKS["forearm"]]).common(clipbox)
    d, pts, _ = fa.distToShape(ua)
    info["cad_gap_mm"] = info_gap0
    info["elbow_rot"] = a2
    info["elbow_gap_mm"] = d
    info["elbow_contact_pts"] = [(round(p.x, 1), round(p.y, 1), round(p.z, 1)) for pr in pts for p in pr]
    # wrist: roll axis direction = (0, -cos(theta), +sin(theta))
    wp = A["wrist_flex"][0]
    target = V(0, -math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg)))

    def f3(a):
        m = rot_matrix(wp, V(1, 0, 0), a)
        p, d = A["wrist_roll"]
        nd = (m.multiply(p + d) - m.multiply(p))
        return nd.cross(target).x  # zero when parallel
    a3 = solve(f3, -90, 90)
    apply(CHAIN[3:], rot_matrix(wp, V(1, 0, 0), a3), ["wrist_roll", "jaw"])
    info["wrist_rot"] = a3
    return S, A, info


def com_distal(S, links):
    m = 0.0
    c = V(0, 0, 0)
    for L in links:
        for n in LINKS[L]:
            w = mass_of(n, S[n])
            m += w
            c += S[n].CenterOfMass * w
    return m, c * (1.0 / m)


P("== Pose study: upper arm horizontal back, forearm folded to contact, gripper tilt theta ==")
first = True
for theta in (0, 10, 20, 30, 45):
    S, A, info = pose(theta)
    if first:
        P(f"shoulder rotation {info['shoulder_rot']:+.3f} deg; CAD-pose fold gap {info['cad_gap_mm']:.2f} mm; elbow fold rotation {info['elbow_rot']:+.3f} deg "
          f"(residual gap {info['elbow_gap_mm']:.2f} mm) contact pts {info['elbow_contact_pts'][:4]}")
        ep, wp = A["elbow_flex"][0], A["wrist_flex"][0]
        fe = math.degrees(math.atan2(wp.y - ep.y, wp.z - ep.z))
        P(f"posed elbow axis (y,z)=({ep.y:.2f},{ep.z:.2f}); wrist flex axis ({wp.y:.2f},{wp.z:.2f}); forearm elevation {fe:+.2f} deg above horizontal-forward")
        first = False
    m_s, c_s = com_distal(S, CHAIN[1:])        # distal of shoulder incl. shoulder link? no: distal of shoulder lift = upper_arm..jaw
    m_s, c_s = com_distal(S, CHAIN[1:])
    m_u, c_u = com_distal(S, CHAIN[1:])
    m_d, c_d = com_distal(S, ["upper_arm", "forearm", "wrist", "gripper", "jaw"])
    m_w, c_w = com_distal(S, ["wrist", "gripper", "jaw"])
    sp = A["shoulder_lift"][0]
    wp = A["wrist_flex"][0]
    bb = FreeCAD.BoundBox()
    for L in ("gripper", "jaw"):
        for n in LINKS[L]:
            bb.add(S[n].BoundBox)
    rd = A["wrist_roll"][1]
    P(f"theta={theta:2d}: wrist rot {info['wrist_rot']:+.2f}; roll dir=({rd.y:+.3f},{rd.z:+.3f}); "
      f"distal-of-shoulder {m_d:.0f} g CoM dz={c_d.z - sp.z:+.1f} dy={c_d.y - sp.y:+.1f}; "
      f"distal-of-wrist {m_w:.0f} g CoM dz={c_w.z - wp.z:+.1f} dy={c_w.y - wp.y:+.1f}; "
      f"gripper+jaw bbox y[{bb.YMin:.1f},{bb.YMax:.1f}] z[{bb.ZMin:.1f},{bb.ZMax:.1f}]")

# detailed export for the candidate angles
for theta in (0, 30, 45):
    S, A, info = pose(theta)
    sub = os.path.join(OUT, f"theta{theta}")
    os.makedirs(sub, exist_ok=True)
    for L, names in LINKS.items():
        for n in names:
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in n)
            mm = MeshPart.meshFromShape(Shape=S[n], LinearDeflection=0.05, AngularDeflection=0.25, Relative=False)
            mm.write(os.path.join(sub, f"{L}__{safe}.obj"))
        Part.makeCompound([S[n] for n in names]).exportStep(os.path.join(sub, f"link_{L}.step"))
    json.dump({"info": {k: (v if not isinstance(v, float) else round(v, 4)) for k, v in info.items()},
               "axes": {k: dict(point=[v[0].x, v[0].y, v[0].z], dir=[v[1].x, v[1].y, v[1].z]) for k, v in A.items()}},
              open(os.path.join(sub, "pose.json"), "w"), indent=1)
    # planar faces of gripper / wrist / upper arm rear in this pose
    with open(os.path.join(sub, "faces.txt"), "w", encoding="utf-8") as ff:
        for name in ["Wrist_Roll_08c", "STS3215_03a004", "Moving_Jaw_08d", "Wrist_Roll_Pitch_08i", "STS3215_03a_Wrist_Roll",
                     "SO_ARM100_08k_116_Square", "STS3215_03a002", "SO_ARM100_08k_Mirror"]:
            print(f"## {name}", file=ff)
            rows = []
            for f in S[name].Faces:
                if f.Surface.__class__.__name__ != "Plane" or f.Area < 80:
                    continue
                u0, u1, v0, v1 = f.ParameterRange
                n = f.normalAt((u0 + u1) / 2, (v0 + v1) / 2)
                c = f.CenterOfMass
                b = f.BoundBox
                rows.append((f.Area, n, c, b))
            rows.sort(key=lambda r: -r[0])
            for area, n, c, b in rows[:40]:
                print(f"   {area/100:6.1f}cm2 n=({n.x:+.2f},{n.y:+.2f},{n.z:+.2f}) c=({c.x:6.1f},{c.y:6.1f},{c.z:6.1f}) "
                      f"x[{b.XMin:.1f},{b.XMax:.1f}] y[{b.YMin:.1f},{b.YMax:.1f}] z[{b.ZMin:.1f},{b.ZMax:.1f}]", file=ff)
    P(f"exported theta={theta} -> {sub}")
rep.close()
sys.exit(0)
