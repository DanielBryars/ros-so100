# SO-100 zero-pose jig (two pieces), level base. FreeCADCmd script. env: FC_OUTDIR
# Zero pose: upper arm vertical, forearm horizontal forward, gripper horizontal forward,
# jaws opening vertically with the moving jaw on top (SO-101 model zero).
import os, sys, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import FreeCAD, Part, Mesh, MeshPart
from FreeCAD import Vector as V, Matrix, Placement, Rotation
import so100_pose as SP

OUT = os.environ["FC_OUTDIR"]
os.makedirs(OUT, exist_ok=True)
rep = open(os.path.join(OUT, "jig_zero_report.txt"), "w", encoding="utf-8")


def P(*a):
    rep.write(" ".join(str(x) for x in a) + "\n")
    rep.flush()


CLR = 0.2
CLR_POCKET = 0.3
FLOOR_T = 6.0
Y0 = -FLOOR_T
SPLIT_Z = 120.0          # rear piece / front piece boundary
FX0, FX1 = -34.4, 34.0   # front piece width (= gripper tower width, so it prints lying on its -X side)
LAP = 30.0               # lap joint length

cad = SP.load_cad()
S, A, info = SP.pose_zero(cad, +1)
P("pose:", {k: round(v, 3) for k, v in info.items()})
link_shape = {L: Part.makeCompound([S[n] for n in names]) for L, names in SP.LINKS.items()}

ua = S["SO_ARM100_08k_116_Square"]
fa = S["SO_ARM100_08k_Mirror"]
grip = S["Wrist_Roll_08c"]
front = SP.find_face(ua, (0, 0.24, 0.97), pred=lambda bb, c: bb.YMax > 200)          # upper arm front flat
fa_under = SP.find_face(fa, (0, -1, -0.04), pred=lambda bb, c: bb.ZMax > 150)       # forearm underside flat
flank = SP.find_face(grip, (0, -1, 0), pred=lambda bb, c: c.y < 205)                 # gripper flank, now facing down
side_r = SP.find_face(grip, (1, 0, 0), pred=lambda bb, c: c.x > 20)                  # gripper +X side (former back)
side_l = SP.find_face(grip, (-1, 0, 0), pred=lambda bb, c: c.x < -20)                # gripper -X side (former front)
for name, f in (("upper arm front", front), ("forearm underside", fa_under), ("gripper flank(down)", flank),
                ("gripper +X side", side_r), ("gripper -X side", side_l)):
    assert f is not None, name
    P(f"ref {name:20s} area={f['area']/100:5.1f}cm2 n=({f['n'].x:+.4f},{f['n'].y:+.4f},{f['n'].z:+.4f}) "
      f"c=({f['c'].x:7.2f},{f['c'].y:7.2f},{f['c'].z:7.2f}) x[{f['bb'].XMin:.1f},{f['bb'].XMax:.1f}] "
      f"y[{f['bb'].YMin:.1f},{f['bb'].YMax:.1f}] z[{f['bb'].ZMin:.1f},{f['bb'].ZMax:.1f}]")


def probe(fref, title, u_axis, v_axis, step=4.0):
    """ASCII map of where the face actually exists within its bbox (projected onto its plane)."""
    f, n, c, bb = fref["face"], fref["n"], fref["c"], fref["bb"]
    us = [getattr(bb, u_axis + "Min") + step / 2 + i * step for i in range(int((getattr(bb, u_axis + "Max") - getattr(bb, u_axis + "Min")) / step))]
    vs = [getattr(bb, v_axis + "Min") + step / 2 + i * step for i in range(int((getattr(bb, v_axis + "Max") - getattr(bb, v_axis + "Min")) / step))]
    P(f"-- probe {title}: rows = {v_axis} from {vs[0]:.0f} (top) to {vs[-1]:.0f}, cols = {u_axis} from {us[0]:.0f} to {us[-1]:.0f}, step {step}")
    for v in reversed(vs):
        row = ""
        for u in us:
            p = V(0, 0, 0)
            setattr(p, u_axis.lower(), u)
            setattr(p, v_axis.lower(), v)
            # third coordinate from the plane equation
            w_axis = ({"X", "Y", "Z"} - {u_axis, v_axis}).pop()
            nw = getattr(n, w_axis.lower())
            if abs(nw) < 1e-6:
                row += "?"
                continue
            d = n.dot(c)
            wval = (d - n.dot(p)) / nw
            setattr(p, w_axis.lower(), wval)
            row += "#" if f.isInside(p, 0.05, True) else "."
        P(f"   {v:6.1f} {row}")


probe(front, "upper arm front face (x across, y up)", "X", "Y")
probe(fa_under, "forearm underside (x across, z along)", "X", "Z", 2.0)
probe(flank, "gripper flank underside (x across, z along)", "X", "Z", 2.0)
probe(side_r, "gripper +X side (z along, y up)", "Z", "Y", 2.0)


def halfspace_behind(point, normal, size=800.0):
    nn = V(*normal).normalize() if not isinstance(normal, V) else V(normal).normalize()
    box = Part.makeBox(size, size, size, V(-size / 2, -size / 2, -size))
    box.Placement = Placement(point, Rotation(V(0, 0, 1), nn))
    return box


def plane_y(fref, x, z):
    """y on the face plane at (x,z)."""
    n, c = fref["n"], fref["c"]
    return c.y + (n.x * (c.x - x) + n.z * (c.z - z)) / n.y


def plane_z(fref, x, y):
    n, c = fref["n"], fref["c"]
    return c.z + (n.x * (c.x - x) + n.y * (c.y - y)) / n.z


# ======================================================================= REAR PIECE
# floor with lap tongue at the front
RZ0 = -64.0
floor_r = Part.makeBox(122.0, FLOOR_T, SPLIT_Z - RZ0, V(-61.0, Y0, RZ0))
tongue = Part.makeBox((FX1 - 1.0) - (FX0 + 1.0), FLOOR_T / 2, LAP, V(FX0 + 1.0, Y0, SPLIT_Z))
pins = [Part.makeCylinder(3.0, FLOOR_T / 2 + 2.5, V(x, Y0 + FLOOR_T / 2, SPLIT_Z + 5.0), V(0, 1, 0)) for x in (-26.0, 26.0)]
rear = floor_r.fuse(tongue)
for p in pins:
    rear = rear.fuse(p)

# base plate pocket ring (discretised outline, 0.3 mm)
_ws = S["Base_08q001"].slice(V(0, 1, 0), 8.0)
_ws.sort(key=lambda w: -w.BoundBox.DiagonalLength)
pts = [V(p.x, 0, p.z) for p in _ws[0].discretize(Deflection=0.02)]
if (pts[0] - pts[-1]).Length > 1e-6:
    pts.append(pts[0])
face = Part.Face(Part.makePolygon(pts))
inner = Part.Face(face.OuterWire.makeOffset2D(CLR_POCKET, 2, False, False, True))
outer = Part.Face(face.OuterWire.makeOffset2D(CLR_POCKET + 5.0, 2, False, False, True))
RING_H = 8.0
ring = outer.extrude(V(0, RING_H, 0)).cut(inner.extrude(V(0, RING_H + 1, 0)))
ring = ring.cut(Part.makeBox(26.0, RING_H + 2, 46.0, V(-13.0, -1.0, -17.0)))     # rear clamp slot free
ring = ring.cut(Part.makeBox(33.0, RING_H + 2, 15.0, V(-16.5, -1.0, 49.0)))      # front recess / clamp tab free
rear = rear.fuse(ring)

# shoulder bracket: wall in front of the shoulder housing + reach-back pad on the upper arm's front face
BW_Z0, BW_Z1 = 104.5, 116.5
PAD_Y0, PAD_Y1 = 185.0, 205.0
PAD_X0, PAD_X1 = -22.0, 22.0
wall = Part.makeBox(60.0, PAD_Y1 - Y0, BW_Z1 - BW_Z0, V(-30.0, Y0, BW_Z0))
reach = Part.makeBox(PAD_X1 - PAD_X0, PAD_Y1 - 150.0, BW_Z1 - 50.0, V(PAD_X0, 150.0, 50.0))
# keep only material in front of the upper arm's front plane (+CLR) ...
cj = front["c"] + front["n"] * CLR
reach = reach.common(halfspace_behind(cj, front["n"] * -1.0))      # material on the +n side (in front of the arm)
# ... and above a 45 deg gusset line so it is self-supporting: cut everything below the plane through
# (z=BW_Z0, y=PAD_Y0-40) rising backward at 45 deg
g_pt = V(0, PAD_Y0 - 40.0, BW_Z0)
g_n = V(0, -1, -1).normalize()          # keep side where (p-g_pt).(0,1,1) >= 0  -> remove below
reach = reach.cut(halfspace_behind(g_pt, V(0, 1, 1)))
bracket = wall.fuse(reach)
rear = rear.fuse(bracket).removeSplitter()
P(f"shoulder pad plane through ({cj.x:.2f},{cj.y:.2f},{cj.z:.2f}) n=({front['n'].x:+.3f},{front['n'].y:+.3f},{front['n'].z:+.3f}); z at y={PAD_Y0}: {plane_z(front, 0, PAD_Y0)+front['n'].z*CLR:.2f}, at y={PAD_Y1}: {plane_z(front, 0, PAD_Y1)+front['n'].z*CLR:.2f}")

# ======================================================================= FRONT PIECE
FZ1 = 325.0
floor_f = Part.makeBox(FX1 - FX0, FLOOR_T, FZ1 - SPLIT_Z, V(FX0, Y0, SPLIT_Z))
# lap: remove the lower half over the tongue and add pin holes
floor_f = floor_f.cut(Part.makeBox(FX1 - FX0 + 2.0, FLOOR_T / 2 + 0.2, LAP + 0.2, V(FX0 - 1.0, Y0 - 0.1, SPLIT_Z - 0.1)))
for x in (-26.0, 26.0):
    floor_f = floor_f.cut(Part.makeCylinder(3.2, FLOOR_T + 2, V(x, Y0 - 1, SPLIT_Z + 5.0), V(0, 1, 0)))
frontp = floor_f

# forearm post: under the forearm's solid cross-member (z 131-145, full width), above the lap joint
FP_Z0, FP_Z1 = 131.0, 145.0
FP_X0, FP_X1 = FX0, 16.0
post = Part.makeBox(FP_X1 - FP_X0, 400.0, FP_Z1 - FP_Z0, V(FP_X0, 0.0, FP_Z0))
post = post.common(halfspace_behind(fa_under["c"] + fa_under["n"] * CLR, fa_under["n"] * -1.0))
post = post.cut(Part.makeBox(FP_X1 - FP_X0 - 12.0, 200.0, FP_Z1 - FP_Z0 - 8.0, V(FP_X0 + 6.0, 4.0, FP_Z0 + 4.0)))   # hollow core
frontp = frontp.fuse(post)
P(f"forearm post top y at z={FP_Z0}: {plane_y(fa_under, -5, FP_Z0) - CLR:.2f}, at z={FP_Z1}: {plane_y(fa_under, -5, FP_Z1) - CLR:.2f}")

# gripper tower: block under the gripper, flank pad on top, slot walls on the gripper's +-X sides
TW_Z0, TW_Z1 = 270.0, 312.0
PADF_X0, PADF_X1 = -12.0, 12.0
PADF_Z0, PADF_Z1 = 282.0, 314.0
XS_R = side_r["c"].x + CLR          # slot wall inner faces
XS_L = side_l["c"].x - CLR
SW_T = 10.0
SW_Z0, SW_Z1 = side_r["bb"].ZMin + 1.0, side_r["bb"].ZMax - 1.0
SW_TOP = 243.0
assert abs((XS_L - SW_T) - FX0) < 0.1 and abs((XS_R + SW_T) - FX1) < 0.1, (XS_L - SW_T, XS_R + SW_T)
tower = Part.makeBox((XS_R + SW_T) - (XS_L - SW_T), (flank["c"].y - CLR - 8.0) - Y0, TW_Z1 - TW_Z0, V(XS_L - SW_T, Y0, TW_Z0))
tower = tower.cut(Part.makeBox((XS_R + SW_T) - (XS_L - SW_T) - 12.0, (flank["c"].y - CLR - 8.0) - 8.0, TW_Z1 - TW_Z0 - 12.0, V(XS_L - SW_T + 6.0, 0.0, TW_Z0 + 6.0)))   # shell, 6 mm walls
padf = Part.makeBox(PADF_X1 - PADF_X0, 400.0, PADF_Z1 - PADF_Z0, V(PADF_X0, Y0, PADF_Z0))
padf = padf.common(halfspace_behind(flank["c"] + flank["n"] * CLR, flank["n"] * -1.0))
sw_r = Part.makeBox(SW_T, SW_TOP - Y0, SW_Z1 - SW_Z0, V(XS_R, Y0, SW_Z0))
sw_l = Part.makeBox(SW_T, SW_TOP - Y0, SW_Z1 - SW_Z0, V(XS_L - SW_T, Y0, SW_Z0))
frontp = frontp.fuse(tower).fuse(padf).fuse(sw_r).fuse(sw_l).removeSplitter()
P(f"flank pad top y={flank['c'].y - CLR:.2f}; slot inner faces x={XS_L:.2f} / {XS_R:.2f} (width {XS_R - XS_L:.2f}), z[{SW_Z0:.1f},{SW_Z1:.1f}], top y={SW_TOP}")

for name, sh in (("rear", rear), ("front", frontp)):
    bb = sh.BoundBox
    P(f"{name} piece: volume {sh.Volume/1000:.1f} cm3, bbox x[{bb.XMin:.1f},{bb.XMax:.1f}] y[{bb.YMin:.1f},{bb.YMax:.1f}] z[{bb.ZMin:.1f},{bb.ZMax:.1f}] "
      f"-> size {bb.XLength:.0f} x {bb.ZLength:.0f} x {bb.YLength:.0f} mm")

# ======================================================================= CHECKS
P("== contact / clearance checks (min distance, mm) ==")
feat = {"rear.ring": ring, "rear.bracket": bracket, "front.post": None, "front.tower": tower, "front.pad": padf, "front.sw_r": sw_r, "front.sw_l": sw_l, "rear.floor": floor_r, "front.floor": floor_f}
feat["front.post"] = post
for fname, fs in feat.items():
    for pname, ps in sorted(S.items()):
        d = fs.distToShape(ps)[0]
        if d < 3.0:
            flag = "CONTACT" if abs(d - CLR) < 0.06 else ("!! INTERFERENCE" if d < 0.05 else ("tight" if d < 1.0 else ""))
            P(f"   {fname:14s} {pname:32s} {d:6.2f}  {flag}")
for pname, piece in (("rear", rear), ("front", frontp)):
    for L, ls in link_shape.items():
        com = piece.common(ls)
        if com.Volume > 1e-3:
            P(f"!! {pname} piece intersects link {L}: {com.Volume:.2f} mm3  bbox {com.BoundBox}")
P(f"rear/front piece overlap volume: {rear.common(frontp).Volume:.2f} mm3 (should be 0)")

# ======================================================================= EXPORT
rear.exportStep(os.path.join(OUT, "so100_zero_jig_rear.step"))
frontp.exportStep(os.path.join(OUT, "so100_zero_jig_front.step"))
for name, sh in (("rear", rear), ("front", frontp)):
    MeshPart.meshFromShape(Shape=sh, LinearDeflection=0.02, AngularDeflection=0.2, Relative=False).write(os.path.join(OUT, f"jig_{name}.obj"))
# print orientations: rear upright (Y->Z), front lying on its -X side
rp = rear.copy(); rp.rotate(V(0, 0, 0), V(1, 0, 0), 90); rp.translate(V(0, 0, FLOOR_T))
MeshPart.meshFromShape(Shape=rp, LinearDeflection=0.02, AngularDeflection=0.2, Relative=False).write(os.path.join(OUT, "so100_zero_jig_rear_print_zup.stl"))
fp = frontp.copy(); fp.rotate(V(0, 0, 0), V(0, 1, 0), -90)   # x -> z
fp.translate(V(0, 0, -fp.BoundBox.ZMin))
MeshPart.meshFromShape(Shape=fp, LinearDeflection=0.02, AngularDeflection=0.2, Relative=False).write(os.path.join(OUT, "so100_zero_jig_front_print_zup.stl"))
P(f"print STLs: rear {rp.BoundBox.XLength:.0f}x{rp.BoundBox.YLength:.0f}x{rp.BoundBox.ZLength:.0f}, front (on its side) {fp.BoundBox.XLength:.0f}x{fp.BoundBox.YLength:.0f}x{fp.BoundBox.ZLength:.0f}")
arm = Part.makeCompound([S[n] for L in SP.LINKS for n in SP.LINKS[L]])
Part.makeCompound([rear, frontp, arm]).exportStep(os.path.join(OUT, "so100_zero_jig_with_arm.step"))
for L, names in SP.LINKS.items():
    for n in names:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in n)
        MeshPart.meshFromShape(Shape=S[n], LinearDeflection=0.05, AngularDeflection=0.25, Relative=False).write(os.path.join(OUT, f"arm__{L}__{safe}.obj"))
json.dump(dict(info=info, clearance=CLR, pocket_clearance=CLR_POCKET,
               axes={k: dict(point=[v[0].x, v[0].y, v[0].z], dir=[v[1].x, v[1].y, v[1].z]) for k, v in A.items()},
               refs={k: dict(n=[f["n"].x, f["n"].y, f["n"].z], c=[f["c"].x, f["c"].y, f["c"].z])
                     for k, f in (("upper_arm_front", front), ("forearm_underside", fa_under), ("gripper_flank_down", flank),
                                  ("gripper_side_plusX", side_r), ("gripper_side_minusX", side_l))}),
          open(os.path.join(OUT, "jig_zero_pose.json"), "w"), indent=1)
P("exported")
rep.close()
sys.exit(0)
