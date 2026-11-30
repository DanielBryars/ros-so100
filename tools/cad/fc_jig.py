# Generate the SO-100 homing jig for the folded / gripper-tilted pose. FreeCADCmd script.
# env: FC_OUTDIR (output dir), FC_THETA (gripper tilt forward of vertical, default 30)
import os, sys, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import FreeCAD, Part, Mesh, MeshPart
from FreeCAD import Vector as V, Matrix, Placement, Rotation
import so100_pose as SP

OUT = os.environ["FC_OUTDIR"]
THETA = float(os.environ.get("FC_THETA", "30"))
os.makedirs(OUT, exist_ok=True)
rep = open(os.path.join(OUT, "jig_report.txt"), "w", encoding="utf-8")


def P(*a):
    print(*a)
    print(*a, file=rep)
    rep.flush()


CLR = 0.2          # clearance on every contact face
CLR_POCKET = 0.3   # base plate pocket
FLOOR_T = 6.0      # jig floor thickness (below y=0)
Y0 = -FLOOR_T

cad = SP.load_cad()
S, A, info = SP.pose(cad, THETA)
P("pose:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()})
link_shape = {L: Part.makeCompound([S[n] for n in names]) for L, names in SP.LINKS.items()}

# ---------------------------------------------------------------- reference geometry
ua = S["SO_ARM100_08k_116_Square"]
grip = S["Wrist_Roll_08c"]
under = SP.find_face(ua, (0, -0.97, 0.24))                      # upper arm underside flat
back = SP.find_face(grip, (0, -math.sin(math.radians(THETA)), -math.cos(math.radians(THETA))),
                    pred=lambda bb, c: bb.XMin < -10 and bb.XMax > 10)   # gripper back flat
flank = SP.find_face(grip, (-1, 0, 0), pred=lambda bb, c: c.x < -35)      # gripper -X flank
fl_r = SP.find_face(ua, (1, 0, 0), pred=lambda bb, c: 24 < c.x < 26 and c.z < -10)   # upper arm rear side flats
fl_l = SP.find_face(ua, (-1, 0, 0), pred=lambda bb, c: -26 < c.x < -24 and c.z < -10)
for name, f in (("upper arm underside", under), ("gripper back", back), ("gripper flank", flank),
                ("upper arm rear flat +X", fl_r), ("upper arm rear flat -X", fl_l)):
    assert f is not None, name
    P(f"ref {name:24s} area={f['area']/100:5.1f}cm2 n=({f['n'].x:+.4f},{f['n'].y:+.4f},{f['n'].z:+.4f}) "
      f"c=({f['c'].x:7.2f},{f['c'].y:7.2f},{f['c'].z:7.2f}) x[{f['bb'].XMin:.1f},{f['bb'].XMax:.1f}] "
      f"y[{f['bb'].YMin:.1f},{f['bb'].YMax:.1f}] z[{f['bb'].ZMin:.1f},{f['bb'].ZMax:.1f}]")

n_u, c_u = under["n"], under["c"]          # outward normal (down-ish) and a point
tilt_under = math.degrees(math.atan2(n_u.z, -n_u.y))
P(f"upper arm underside tilt relative to base plate: {tilt_under:.2f} deg (rises toward +Z)")


def y_under(z):
    """y of the upper-arm underside plane at a given z (x-independent)."""
    return c_u.y + (n_u.z / -n_u.y) * (z - c_u.z)


def halfspace_behind(point, normal, size=600.0):
    """Big box occupying the side of the plane through `point` opposite to `normal`."""
    nn = V(*normal).normalize() if not isinstance(normal, V) else normal.normalize()
    rot = Rotation(V(0, 0, 1), nn)
    box = Part.makeBox(size, size, size, V(-size / 2, -size / 2, -size))
    box.Placement = Placement(point, rot)
    return box


# ---------------------------------------------------------------- base plate pocket
# slice the (unposed) base plate at mid-thickness and discretise the outer wire so rounded corners are kept
_ws = S["Base_08q001"].slice(V(0, 1, 0), 8.0)
_ws.sort(key=lambda w: -w.BoundBox.DiagonalLength)
_pts = _ws[0].discretize(Deflection=0.02)
pts = [V(p.x, 0, p.z) for p in _pts]
if (pts[0] - pts[-1]).Length > 1e-6:
    pts.append(pts[0])
wire = Part.makePolygon(pts)
face = Part.Face(wire)
P(f"plate outline area {face.Area/100:.1f} cm2, {len(pts)} points (discretised)")


def offset_face(f, d):
    try:
        w = f.OuterWire.makeOffset2D(d, 2, False, False, True)   # join=intersection
        return Part.Face(w)
    except Exception as e:
        P("offset2D failed", d, e)
        return None


inner = offset_face(face, CLR_POCKET)
outer = offset_face(face, CLR_POCKET + 5.0)
RING_H = 8.0
pocket_ring = outer.extrude(V(0, RING_H, 0)).cut(inner.extrude(V(0, RING_H + 1, 0)))
# no key in the rear clamp slot (keep it free), and keep the front recess free for the clamp tab (Base_08q)
pocket_ring = pocket_ring.cut(Part.makeBox(26.0, RING_H + 2, 46.0, V(-13.0, -1.0, -17.0)))
pocket_ring = pocket_ring.cut(Part.makeBox(33.0, RING_H + 2, 15.0, V(-16.5, -1.0, 49.0)))
plate_bb = face.BoundBox
P(f"pocket ring: outer bbox x[{outer.BoundBox.XMin:.1f},{outer.BoundBox.XMax:.1f}] z[{outer.BoundBox.ZMin:.1f},{outer.BoundBox.ZMax:.1f}]")

# ---------------------------------------------------------------- floor
X0, X1 = -52.0, 44.0
Z0, Z1 = -64.0, 152.0
floor = Part.makeBox(X1 - X0, FLOOR_T, Z1 - Z0, V(X0, Y0, Z0))

# ---------------------------------------------------------------- rear cradle (shoulder lift + pan)
XR = fl_r["c"].x + CLR          # inner face of +X wall
XL = fl_l["c"].x - CLR          # inner face of -X wall
WALL_T = 10.0
CR_Z0, CR_Z1 = -60.0, -17.0     # cradle z extent (plate back edge is at -16.2)
WALL_TOP = 102.0
wall_r = Part.makeBox(WALL_T, WALL_TOP - Y0, CR_Z1 - CR_Z0, V(XR, Y0, CR_Z0))
wall_l = Part.makeBox(WALL_T, WALL_TOP - Y0, CR_Z1 - CR_Z0, V(XL - WALL_T, Y0, CR_Z0))
# sloped floor block between the walls, top = underside plane - CLR, from z=-58 to -32,
# with a central well (x +-18, z > -42) left open for the controller board / cables
PAD_Z0, PAD_Z1 = -58.0, -32.0
prof = [V(0, Y0, PAD_Z0), V(0, Y0, PAD_Z1), V(0, y_under(PAD_Z1) - CLR, PAD_Z1), V(0, y_under(PAD_Z0) - CLR, PAD_Z0), V(0, Y0, PAD_Z0)]
pad_face = Part.Face(Part.makePolygon(prof))
pad = pad_face.extrude(V(XR - XL, 0, 0))
pad.translate(V(XL, 0, 0))
well = Part.makeBox(36.0, 400, 60, V(-18.0, Y0 - 1, -42.0))
pad = pad.cut(well)
cradle = wall_r.fuse(wall_l).fuse(pad)
# back wall tying the cradle together (behind the upper arm end cap at z=-54)
backwall = Part.makeBox((XR + WALL_T) - (XL - WALL_T), 60.0 - Y0, 4.0, V(XL - WALL_T, Y0, CR_Z0))
cradle = cradle.fuse(backwall)
P(f"cradle: walls inner faces x={XL:.2f} / x={XR:.2f} (slot {XR - XL:.2f} wide), pad top y={y_under(PAD_Z0) - CLR:.2f}@z={PAD_Z0} to {y_under(PAD_Z1) - CLR:.2f}@z={PAD_Z1}")

# ---------------------------------------------------------------- gripper wedge (wrist flex)
n_b, c_b = back["n"], back["c"]               # outward normal (down-back), point on face
c_j = c_b + n_b * CLR                         # jig contact plane point
WX0, WX1 = -12.0, 8.0
WZ_BACK = 104.5
W_TOP = back["bb"].YMax - 6.0                 # stop a bit below the top edge of the face
wedge = Part.makeBox(WX1 - WX0, W_TOP - Y0, 60.0, V(WX0, Y0, WZ_BACK))
wedge = wedge.common(halfspace_behind(c_j, n_b * -1.0))   # keep material behind the contact plane
P(f"wedge: contact plane through ({c_j.x:.2f},{c_j.y:.2f},{c_j.z:.2f}) normal ({-n_b.x:+.3f},{-n_b.y:+.3f},{-n_b.z:+.3f}); x[{WX0},{WX1}] back face z={WZ_BACK} top y={W_TOP:.1f}")

# ---------------------------------------------------------------- roll wall (gripper -X flank)
XF = flank["c"].x - CLR
RW_T = 8.0
RW_Z0, RW_Z1 = flank["bb"].ZMin + 2.0, flank["bb"].ZMax - 2.0
RW_TOP = min(flank["bb"].YMax, 98.0)
rollwall = Part.makeBox(RW_T, RW_TOP - Y0, RW_Z1 - RW_Z0, V(XF - RW_T, Y0, RW_Z0))
# buttress toward -X on the floor
butt = Part.makeBox(RW_T + 10.0, 25.0 - Y0, RW_Z1 - RW_Z0, V(XF - RW_T - 10.0, Y0, RW_Z0))
rollwall = rollwall.fuse(butt)
P(f"roll wall: face x={XF:.2f}, z[{RW_Z0:.1f},{RW_Z1:.1f}], top y={RW_TOP:.1f}")

# ---------------------------------------------------------------- assemble
jig = floor.fuse(pocket_ring).fuse(cradle).fuse(wedge).fuse(rollwall).removeSplitter()
P(f"jig volume {jig.Volume/1000:.1f} cm3, bbox x[{jig.BoundBox.XMin:.1f},{jig.BoundBox.XMax:.1f}] y[{jig.BoundBox.YMin:.1f},{jig.BoundBox.YMax:.1f}] z[{jig.BoundBox.ZMin:.1f},{jig.BoundBox.ZMax:.1f}]")
P(f"print footprint {jig.BoundBox.XLength:.0f} x {jig.BoundBox.ZLength:.0f} mm, height {jig.BoundBox.YLength:.0f} mm (MK4 bed 250x210x220)")

# ---------------------------------------------------------------- checks
P("== contact / clearance checks (min distance jig feature -> part, mm) ==")
feat = {"pocket_ring": pocket_ring, "cradle": cradle, "wedge": wedge, "rollwall": rollwall, "floor": floor}
for fname, fs in feat.items():
    for pname, ps in sorted(S.items()):
        d = fs.distToShape(ps)[0]
        if d < 3.0:
            flag = "CONTACT" if abs(d - CLR) < 0.05 else ("!! INTERFERENCE" if d < 0.05 else ("tight" if d < 1.0 else ""))
            P(f"   {fname:12s} {pname:32s} {d:6.2f}  {flag}")
# volumetric interference
for L, ls in link_shape.items():
    com = jig.common(ls)
    if com.Volume > 1e-3:
        P(f"!! jig intersects link {L}: {com.Volume:.2f} mm3")

# ---------------------------------------------------------------- export
jig.exportStep(os.path.join(OUT, "so100_homing_jig.step"))
m = MeshPart.meshFromShape(Shape=jig, LinearDeflection=0.02, AngularDeflection=0.2, Relative=False)
m.write(os.path.join(OUT, "so100_homing_jig.stl"))
m.write(os.path.join(OUT, "jig.obj"))
# print-oriented copy: slicers assume Z up; rotate +90 deg about X (Y->Z) and drop the floor onto z=0
jp = jig.copy()
jp.rotate(V(0, 0, 0), V(1, 0, 0), 90)
jp.translate(V(0, 0, FLOOR_T))
mp = MeshPart.meshFromShape(Shape=jp, LinearDeflection=0.02, AngularDeflection=0.2, Relative=False)
mp.write(os.path.join(OUT, "so100_homing_jig_print_zup.stl"))
P(f"print STL bbox x[{jp.BoundBox.XMin:.1f},{jp.BoundBox.XMax:.1f}] y[{jp.BoundBox.YMin:.1f},{jp.BoundBox.YMax:.1f}] z[{jp.BoundBox.ZMin:.1f},{jp.BoundBox.ZMax:.1f}]")
arm = Part.makeCompound([S[n] for L in SP.LINKS for n in SP.LINKS[L]])
arm.exportStep(os.path.join(OUT, "so100_posed_arm.step"))
Part.makeCompound([jig, arm]).exportStep(os.path.join(OUT, "so100_jig_with_arm.step"))
for L, names in SP.LINKS.items():
    for n in names:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in n)
        mm = MeshPart.meshFromShape(Shape=S[n], LinearDeflection=0.05, AngularDeflection=0.25, Relative=False)
        mm.write(os.path.join(OUT, f"arm__{L}__{safe}.obj"))
json.dump(dict(info=info, theta=THETA, clearance=CLR,
               axes={k: dict(point=[v[0].x, v[0].y, v[0].z], dir=[v[1].x, v[1].y, v[1].z]) for k, v in A.items()},
               refs={k: dict(n=[f["n"].x, f["n"].y, f["n"].z], c=[f["c"].x, f["c"].y, f["c"].z])
                     for k, f in (("under", under), ("back", back), ("flank", flank), ("fl_r", fl_r), ("fl_l", fl_l))}),
          open(os.path.join(OUT, "jig_pose.json"), "w"), indent=1)
P("exported")
rep.close()
sys.exit(0)
