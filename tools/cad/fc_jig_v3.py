# SO-100 model-zero jig v3: three printed pieces, robot stays screwed to the desk.
# FreeCADCmd script. env: FC_OUTDIR
#   rear piece  = two prints: base = fork (two arms that slide along the base plate's sides: X + yaw reference) + floor
#                 in front of the plate + lap tongue for the front piece; bracket = wall + pad in front of the upper arm +
#                 gusset + foot plate, standing on four dia-6 pins in dia-6.3 holes through the floor
#   bar         = clips onto the arms' rear ears behind the base plate: forward stop (Z reference) for the jig
#   front piece = four prints: base (floor), forearm post, gripper tower lower, gripper tower upper (pad + pan slot);
#                 pins down from post/tower into dia-6.3 holes in the base, tower split at Y_SPLIT with pins up
# Zero pose = so101_new_calib zero (upper-arm BODY vertical, forearm BODY horizontal, gripper forward,
# moving jaw on top, gripper NOT rolled: see ROLL_TILT_DEG).  Seating: push the upper arm forward onto the pad (drives
# the jig forward onto the bar, which bears on the plate's rear edge), press forearm and gripper down.
import os, sys, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import FreeCAD, Part, Mesh, MeshPart
from FreeCAD import Vector as V, Matrix, Placement, Rotation
import so100_pose as SP

OUT = os.environ["FC_OUTDIR"]
os.makedirs(OUT, exist_ok=True)
rep = open(os.path.join(OUT, "jig_v3_report.txt"), "w", encoding="utf-8")


def P(*a):
    rep.write(" ".join(str(x) for x in a) + "\n")
    rep.flush()


CLR = 0.2            # lateral clearance (pan slot)
GAP_V = 0.05         # nominal gap at hand-seated / gravity-seated references (post, pad, shoulder pad, bar)
CLR_SIDE = 0.25      # fork arms to base-plate side edges, per side
FLOOR_T = 6.0
Y0 = 0.0             # desk plane = base plate underside
SPLIT_Z = 150.0
LAP = 30.0
FX0, FX1 = -34.4, 34.0   # front piece width (prints lying on its -X side)
PIN_X = 29.0
ARM_T, ARM_H = 8.0, 14.0   # fork arms (plate is 16 thick, chamfer from ~14.5)
EAR_W = 20.0
# The upstream so101_new_calib.urdf had wrist_roll origin pitch 0.0486795 rad (2.789 deg roll of the gripper at q=0): exactly half
# the asymmetry of its joint limits (-2.7438..+2.8412 = 2.789 deg +- 160 deg), i.e. the URDF author's hand-set calibration zero,
# not a feature of the arm. Removed from the URDF/MJCF on 23 Nov 2026 (Daniel: "redo that piece so that its 0 roll"), so the jig
# holds the gripper straight: flats parallel to the wrist housing, jaws vertical.
ROLL_TILT_DEG = 0.0
# front piece in four prints (22 Nov 2026, Daniel's choice: one piece was 245 mm long, the MK4 bed is 250 x 210 x 220)
TOWER_PIN_R, TOWER_HOLE_R = 3.0, 3.15      # printed pins / matching holes (0.3 clearance on the diameter)
TOWER_PIN_H, POST_PIN_H = 5.0, 2.6         # pin lengths below the floor top; the base is only FLOOR_T/2 thick over the rear tongue under the post
TOWER_PIN_DX, POST_PIN_INSET = 22.0, 8.0   # tower pins at x = roll axis +- DX (z = channel walls mid, solid there); post pins inset from its x ends
Y_SPLIT, SPLIT_PIN_DX, SPLIT_PIN_H = 130.0, 20.0, 6.0   # tower split plane, split pins (x = roll axis +- DX), pin length above the split
# rear piece in two prints (23 Nov 2026, Daniel's choice): the shoulder bracket comes off the fork/floor so the fork prints flat and the
# 205 mm wall prints lying on its side (layers along its height). Foot plate on the floor in front of the wall, four pins:
# two under the wall, two under the foot's front edge (same TOWER_PIN_R / TOWER_HOLE_R as the front joints)
BR_FOOT_L, BR_PIN_DX, BR_PIN_H = 30.0, 20.0, 5.0

cad = SP.load_cad()
hx = cad["STS3215_03a_Wrist_Roll"].BoundBox.Center.x
P(f"handedness note: wrist-roll servo centre x in the SO-100 CAD = {hx:+.2f} (CAD +X = left); in the SO-101 URDF it is at +12.5 (left). "
  f"{'same' if hx > 0 else 'OPPOSITE'} side -> the jig is kept symmetric in X (post/pad/slot centred) so this cannot matter.")
S, A, info = SP.pose_model_zero(cad, ROLL_TILT_DEG)
S0, A0, _ = SP.pose_model_zero(cad, 0.0)     # untilted twin, used to lay out the slot in the gripper frame
P("pose:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()})
link_shape = {L: Part.makeCompound([S[n] for n in names]) for L, names in SP.LINKS.items()}
sp, ep, wp = A["shoulder_lift"][0], A["elbow_flex"][0], A["wrist_flex"][0]
rp, rd = A["wrist_roll"]
P(f"posed axes (y,z): shoulder ({sp.y:.2f},{sp.z:.2f}) elbow ({ep.y:.2f},{ep.z:.2f}) wrist ({wp.y:.2f},{wp.z:.2f}); roll axis x={rp.x:.2f} y={rp.y:.2f} dir=({rd.x:+.3f},{rd.y:+.3f},{rd.z:+.3f})")

ua = S["SO_ARM100_08k_116_Square"]
fa = S["SO_ARM100_08k_Mirror"]
grip = S["Wrist_Roll_08c"]
grip0 = S0["Wrist_Roll_08c"]
front = SP.find_face(ua, (0, 0, 1), pred=lambda bb, c: bb.YMax > 200)
fa_under = SP.find_face(fa, (0, -1, 0), pred=lambda bb, c: bb.ZMax > 150)
flank = SP.find_face(grip, (0, -1, 0), pred=lambda bb, c: 150 < c.y < 215)
flank0 = SP.find_face(grip0, (0, -1, 0), pred=lambda bb, c: 150 < c.y < 215)
side_r0 = SP.find_face(grip0, (1, 0, 0), pred=lambda bb, c: c.x > 20)
side_l0 = SP.find_face(grip0, (-1, 0, 0), pred=lambda bb, c: c.x < -20)
side_r = SP.find_face(grip, (1, 0, 0), pred=lambda bb, c: c.x > 20)
side_l = SP.find_face(grip, (-1, 0, 0), pred=lambda bb, c: c.x < -20)
for name, f in (("upper arm front", front), ("forearm underside", fa_under), ("gripper flank(down)", flank), ("flank untilted", flank0),
                ("side +X untilted", side_r0), ("side -X untilted", side_l0), ("side +X", side_r), ("side -X", side_l)):
    assert f is not None, name
    P(f"ref {name:20s} area={f['area']/100:5.1f}cm2 n=({f['n'].x:+.4f},{f['n'].y:+.4f},{f['n'].z:+.4f}) "
      f"c=({f['c'].x:7.2f},{f['c'].y:7.2f},{f['c'].z:7.2f}) x[{f['bb'].XMin:.1f},{f['bb'].XMax:.1f}] "
      f"y[{f['bb'].YMin:.1f},{f['bb'].YMax:.1f}] z[{f['bb'].ZMin:.1f},{f['bb'].ZMax:.1f}]")
assert abs(fa_under["n"].z) < 1e-3 and abs(fa_under["n"].x) < 1e-3, fa_under["n"]
assert abs(front["n"].y) < 1e-3 and abs(front["n"].x) < 1e-3, front["n"]
ZF = front["c"].z     # upper arm front face plane (vertical)


def probe(fref, title, u_axis, v_axis, step=4.0):
    f, n, c, bb = fref["face"], fref["n"], fref["c"], fref["bb"]
    us = [getattr(bb, u_axis + "Min") + step / 2 + i * step for i in range(int((getattr(bb, u_axis + "Max") - getattr(bb, u_axis + "Min")) / step))]
    vs = [getattr(bb, v_axis + "Min") + step / 2 + i * step for i in range(int((getattr(bb, v_axis + "Max") - getattr(bb, v_axis + "Min")) / step))]
    P(f"-- probe {title}: rows = {v_axis} from {vs[-1]:.0f} (top) down to {vs[0]:.0f}, cols = {u_axis} from {us[0]:.0f} to {us[-1]:.0f}, step {step}")
    for v in reversed(vs):
        row = ""
        for u in us:
            p = V(0, 0, 0)
            setattr(p, u_axis.lower(), u)
            setattr(p, v_axis.lower(), v)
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


probe(front, "upper arm front face (x across, y up)", "X", "Y", 4.0)
probe(fa_under, "forearm underside (x across, z along)", "X", "Z", 2.0)
probe(flank, "gripper flank underside (x across, z along)", "X", "Z", 2.0)


def halfspace_behind(point, normal, size=800.0):
    nn = V(normal).normalize()
    box = Part.makeBox(size, size, size, V(-size / 2, -size / 2, -size))
    box.Placement = Placement(point, Rotation(V(0, 0, 1), nn))
    return box


# ======================================================================= base plate outline
plate = S["Base_08q001"]
_ws = plate.slice(V(0, 1, 0), 8.0)
_ws.sort(key=lambda w: -w.BoundBox.DiagonalLength)
pb = _ws[0].BoundBox
PX, PZ0, PZ1 = pb.XMax, pb.ZMin, pb.ZMax          # +-55.46, -16.0, 71.0
P(f"base plate outline at y=8: x +-{PX:.2f}, z [{PZ0:.2f},{PZ1:.2f}]")

# ======================================================================= REAR PIECE (fork + floor + bracket + tongue)
AX0 = PX + CLR_SIDE                 # arm inner face
AX1 = AX0 + ARM_T                   # arm outer face
AZ0 = PZ0 + 0.3                     # arms stop 0.3 short of the bar's front face
FLOOR_Z0 = PZ1 + CLR_SIDE
arms = [Part.makeBox(ARM_T, ARM_H, FLOOR_Z0 - AZ0, V(sgn * AX0 if sgn > 0 else -AX1, Y0, AZ0)) for sgn in (1, -1)]
ears = [Part.makeBox(EAR_W, FLOOR_T / 2, 21.0 - 0.3, V(AX1 if sgn > 0 else -(AX1 + EAR_W), Y0, AZ0)) for sgn in (1, -1)]
EAR_PIN = (AX1 + EAR_W / 2, AZ0 + 10.0)
ear_pins = [Part.makeCylinder(3.0, 2.6, V(sgn * EAR_PIN[0], Y0 + FLOOR_T / 2, EAR_PIN[1]), V(0, 1, 0)) for sgn in (1, -1)]
floor_r = Part.makeBox(2 * AX1, FLOOR_T, SPLIT_Z - FLOOR_Z0, V(-AX1, Y0, FLOOR_Z0))
tongue = Part.makeBox((FX1 - 1.0) - (FX0 + 1.0), FLOOR_T / 2, LAP, V(FX0 + 1.0, Y0, SPLIT_Z))
pins = [Part.makeCylinder(3.0, 2.6, V(x, Y0 + FLOOR_T / 2, SPLIT_Z + 5.0), V(0, 1, 0)) for x in (-PIN_X, PIN_X)]
rear = floor_r.fuse(tongue)
for s_ in arms + ears + ear_pins + pins:
    rear = rear.fuse(s_)
# shoulder bracket: wall in front of the shoulder housing + reach-back pad on the upper arm's (vertical) front face
BW_Z0, BW_Z1 = 98.5, 110.5
PAD_Y0, PAD_Y1 = 185.0, 205.0
PAD_X0, PAD_X1 = -22.0, 22.0
wall = Part.makeBox(60.0, PAD_Y1 - FLOOR_T, BW_Z1 - BW_Z0, V(-30.0, FLOOR_T, BW_Z0))     # stands on the floor top
reach = Part.makeBox(PAD_X1 - PAD_X0, PAD_Y1 - 150.0, BW_Z1 - (ZF + GAP_V), V(PAD_X0, 150.0, ZF + GAP_V))
g_pt = V(0, PAD_Y0 - 18.0, BW_Z0)   # gusset start raised: the upper arm has a 4 mm boss at x 14..22, y 151..162
reach = reach.cut(halfspace_behind(g_pt, V(0, 1, 1)))       # 45 deg gusset: self-supporting when printed upright
foot = Part.makeBox(60.0, FLOOR_T, BR_FOOT_L, V(-30.0, FLOOR_T, BW_Z1))
BR_PINS = [(sx * BR_PIN_DX, z) for z in ((BW_Z0 + BW_Z1) / 2, BW_Z1 + BR_FOOT_L - 7.5) for sx in (1, -1)]
bracket = wall.fuse(reach).fuse(foot)
for x, z in BR_PINS:
    bracket = bracket.fuse(Part.makeCylinder(TOWER_PIN_R, BR_PIN_H + 1.0, V(x, FLOOR_T - BR_PIN_H, z), V(0, 1, 0)))
bracket = bracket.removeSplitter()
for x, z in BR_PINS:
    rear = rear.cut(Part.makeCylinder(TOWER_HOLE_R, FLOOR_T + 2.0, V(x, Y0 - 1.0, z), V(0, 1, 0)))
rear = rear.removeSplitter()
P(f"rear in two: bracket foot x +-30 z[{BW_Z1},{BW_Z1 + BR_FOOT_L}] y[{FLOOR_T},{2 * FLOOR_T}]; pins dia {2 * TOWER_PIN_R} h {BR_PIN_H} at " + ", ".join(f"({x:+.0f}, z {z:.1f})" for x, z in BR_PINS))
P(f"fork arms x +-[{AX0:.2f},{AX1:.2f}] z[{AZ0:.2f},{FLOOR_Z0:.2f}] h={ARM_H}; ears to x +-{AX1+EAR_W:.1f}, ear pins at (+-{EAR_PIN[0]:.1f}, z {EAR_PIN[1]:.1f}); floor x +-{AX1:.1f} from z={FLOOR_Z0:.2f}")
P(f"shoulder pad: upper arm front face at z={ZF:.2f}; pad face at z={ZF+GAP_V:.2f}, x[{PAD_X0},{PAD_X1}], y[{PAD_Y0}..{PAD_Y1}] (gusset reaches the face from y={PAD_Y0-18+(BW_Z0-ZF-GAP_V):.1f}); wall z[{BW_Z0},{BW_Z1}] to y={PAD_Y1}")

# ======================================================================= BAR (rear stop)
BZ1 = PZ0 - GAP_V            # bar front face: on the plate's rear edge
BZ0 = BZ1 - 5.0
BX = AX1 + EAR_W
bar = Part.makeBox(2 * BX, 12.0, BZ1 - BZ0, V(-BX, Y0, BZ0))
bar = bar.cut(Part.makeBox(26.0, 8.0 + 1.0, 7.0, V(-13.0, Y0 - 1.0, BZ0 - 1.0)))      # cable arch, 26 x 8
tabs = [Part.makeBox(EAR_W - 0.3, FLOOR_T / 2, 21.0 + (BZ1 - BZ1), V(AX1 + 0.3 if sgn > 0 else -(AX1 + EAR_W), Y0 + FLOOR_T / 2, BZ1)) for sgn in (1, -1)]
for t in tabs:
    bar = bar.fuse(t)
for sgn in (1, -1):
    bar = bar.cut(Part.makeCylinder(3.15, FLOOR_T + 2, V(sgn * EAR_PIN[0], Y0 - 1, EAR_PIN[1]), V(0, 1, 0)))
bar = bar.removeSplitter()
P(f"bar: x +-{BX:.1f}, z[{BZ0:.2f},{BZ1:.2f}], h=12, cable arch 26x8 at x +-13; tabs over the ears with 6.3 holes")

# ======================================================================= FRONT PIECE
FP_Z0, FP_Z1 = ep.z + 55.2, ep.z + 69.2            # under the forearm's solid cross-member
FP_X0, FP_X1 = FX0, 16.0
POST_TOP = fa_under["c"].y - GAP_V
PADF_Z0, PADF_Z1 = flank["bb"].ZMin + 4.0, flank["bb"].ZMax - 4.0
TW_Z0, TW_Z1 = PADF_Z0 - 12.0, PADF_Z1 - 2.0
TW_TOP = flank0["c"].y - GAP_V - 8.0
SW_Z0, SW_Z1 = side_r0["bb"].ZMin + 3.0, side_r0["bb"].ZMax - 3.0
SW_TOP = flank0["c"].y + 43.3
XS_R = side_r0["c"].x + CLR
XS_L = side_l0["c"].x - CLR
FZ1 = TW_Z1 + 13.0

floor_f = Part.makeBox(FX1 - FX0, FLOOR_T, FZ1 - SPLIT_Z, V(FX0, Y0, SPLIT_Z))
floor_f = floor_f.cut(Part.makeBox(FX1 - FX0 + 2.0, FLOOR_T / 2 + 0.2, LAP + 0.2, V(FX0 - 1.0, Y0 - 0.1, SPLIT_Z - 0.1)))
for x in (-PIN_X, PIN_X):
    floor_f = floor_f.cut(Part.makeCylinder(3.15, FLOOR_T + 2, V(x, Y0 - 1, SPLIT_Z + 5.0), V(0, 1, 0)))
post = Part.makeBox(FP_X1 - FP_X0, POST_TOP - FLOOR_T, FP_Z1 - FP_Z0, V(FP_X0, FLOOR_T, FP_Z0))
post = post.cut(Part.makeBox(FP_X1 - FP_X0 - 12.0, (POST_TOP - 4.0) - (FLOOR_T + 4.0), FP_Z1 - FP_Z0 - 8.0, V(FP_X0 + 6.0, FLOOR_T + 4.0, FP_Z0 + 4.0)))
tower = Part.makeBox(FX1 - FX0, TW_TOP - Y0, TW_Z1 - TW_Z0, V(FX0, Y0, TW_Z0))
tower = tower.cut(Part.makeBox(FX1 - FX0 - 12.0, (TW_TOP - 6.0) - (Y0 + 6.0), TW_Z1 - TW_Z0 - 12.0, V(FX0 + 6.0, Y0 + 6.0, TW_Z0 + 6.0)))
walls = Part.makeBox(FX1 - FX0, SW_TOP - Y0, SW_Z1 - SW_Z0, V(FX0, Y0, SW_Z0))
channel = Part.makeBox(XS_R - XS_L, (SW_TOP + 5.0) - TW_TOP, (SW_Z1 - SW_Z0) + 2.0, V(XS_L, TW_TOP, SW_Z0 - 1.0))
channel.rotate(rp, rd, ROLL_TILT_DEG)
walls = walls.cut(channel)
padf = Part.makeBox(24.0, (flank["c"].y + 5.0) - (Y0 + 2.0), PADF_Z1 - PADF_Z0, V(rp.x - 12.0, Y0 + 2.0, PADF_Z0))
padf = padf.common(halfspace_behind(flank["c"] + flank["n"] * GAP_V, flank["n"] * -1.0))
P(f"post z[{FP_Z0:.1f},{FP_Z1:.1f}] x[{FP_X0},{FP_X1}] top y={POST_TOP:.2f}; pad z[{PADF_Z0:.1f},{PADF_Z1:.1f}] top on flank plane (roll tilt {ROLL_TILT_DEG:+.2f} deg) y~{flank['c'].y - GAP_V:.2f}; "
  f"tower z[{TW_Z0:.1f},{TW_Z1:.1f}] top y={TW_TOP:.2f}; slot x[{XS_L:.2f},{XS_R:.2f}] (width {XS_R-XS_L:.2f}) z[{SW_Z0:.1f},{SW_Z1:.1f}] top y={SW_TOP:.1f}; front floor to z={FZ1:.1f}")

# ---- the front piece as four prints
PZM, TZM = (FP_Z0 + FP_Z1) / 2, (SW_Z0 + SW_Z1) / 2
pin_specs = (("PostPinA", FP_X0 + POST_PIN_INSET, PZM, POST_PIN_H), ("PostPinB", FP_X1 - POST_PIN_INSET, PZM, POST_PIN_H),
             ("TowerPinR", rp.x + TOWER_PIN_DX, TZM, TOWER_PIN_H), ("TowerPinL", rp.x - TOWER_PIN_DX, TZM, TOWER_PIN_H))


def pin_down(x, z, h, y_top):       # dia TOWER_PIN_R*2 pin hanging h below y_top, 1 mm embedded above it
    return Part.makeCylinder(TOWER_PIN_R, h + 1.0, V(x, y_top - h, z), V(0, 1, 0))


def hole_up(x, z, y0, h):
    return Part.makeCylinder(TOWER_HOLE_R, h, V(x, y0, z), V(0, 1, 0))


base_f = floor_f
for _, x, z, h in pin_specs:
    base_f = base_f.cut(hole_up(x, z, Y0 - 1.0, FLOOR_T + 2.0))
base_f = base_f.removeSplitter()
post_p = post.fuse(pin_down(*pin_specs[0][1:], FLOOR_T)).fuse(pin_down(*pin_specs[1][1:], FLOOR_T)).removeSplitter()
tower_asm = tower.fuse(walls).fuse(padf)
below_floor = Part.makeBox(400.0, FLOOR_T + 100.0, 400.0, V(-200.0, -100.0, 100.0))
above_split = Part.makeBox(400.0, 400.0, 200.0, V(-200.0, Y_SPLIT, 250.0))
tower_af = tower_asm.cut(below_floor)
t_lower = tower_af.cut(above_split).fuse(pin_down(*pin_specs[2][1:], FLOOR_T)).fuse(pin_down(*pin_specs[3][1:], FLOOR_T))
for sgn in (1, -1):
    t_lower = t_lower.fuse(Part.makeCylinder(TOWER_PIN_R, SPLIT_PIN_H + 1.0, V(rp.x + sgn * SPLIT_PIN_DX, Y_SPLIT - 1.0, TZM), V(0, 1, 0)))
t_lower = t_lower.removeSplitter()
t_upper = tower_af.common(above_split)
for sgn in (1, -1):
    t_upper = t_upper.cut(hole_up(rp.x + sgn * SPLIT_PIN_DX, TZM, Y_SPLIT - 0.5, SPLIT_PIN_H + 1.0))
t_upper = t_upper.removeSplitter()
frontp = base_f.fuse(post_p).fuse(t_lower).fuse(t_upper)      # the assembled front, for the arm checks
P(f"front in four: pins dia {2*TOWER_PIN_R} / holes dia {2*TOWER_HOLE_R}; post pins x {pin_specs[0][1]:.1f},{pin_specs[1][1]:.1f} z {PZM:.1f} h {POST_PIN_H}; "
  f"tower pins x {pin_specs[2][1]:.1f},{pin_specs[3][1]:.1f} z {TZM:.2f} h {TOWER_PIN_H}; split y={Y_SPLIT}, split pins x {rp.x+SPLIT_PIN_DX:.1f},{rp.x-SPLIT_PIN_DX:.1f} h {SPLIT_PIN_H}")

pieces = (("rear_base", rear), ("rear_bracket", bracket), ("bar", bar), ("front_base", base_f), ("front_post", post_p), ("front_tower_lower", t_lower), ("front_tower_upper", t_upper))
for name, sh in pieces:
    bb = sh.BoundBox
    P(f"{name} piece: volume {sh.Volume/1000:.1f} cm3, bbox x[{bb.XMin:.1f},{bb.XMax:.1f}] y[{bb.YMin:.1f},{bb.YMax:.1f}] z[{bb.ZMin:.1f},{bb.ZMax:.1f}]")

# ======================================================================= CHECKS
P("== contact / clearance checks (min distance, mm) ==")
feat = {"rear.arms": Part.makeCompound(arms), "rear.ears": Part.makeCompound(ears), "rear.floor": floor_r, "rear.bracket": bracket, "bar": bar,
        "front.floor": floor_f, "front.post": post, "front.tower": tower, "front.walls": walls, "front.pad": padf}
for fname, fs in feat.items():
    for pname, ps in sorted(S.items()):
        d = fs.distToShape(ps)[0]
        if d < 3.0:
            flag = "CONTACT" if (abs(d - GAP_V) < 0.04 or abs(d - CLR) < 0.06 or abs(d - CLR_SIDE) < 0.04) else ("!! INTERFERENCE" if d < 0.02 else ("tight" if d < 1.0 else ""))
            P(f"   {fname:14s} {pname:32s} {d:6.2f}  {flag}")
for pname, piece in pieces:
    for L, ls in link_shape.items():
        com = piece.common(ls)
        if com.Volume > 1e-3:
            P(f"!! {pname} piece intersects link {L}: {com.Volume:.2f} mm3  bbox {com.BoundBox}")
ov = []
for i in range(len(pieces)):
    for j in range(i + 1, len(pieces)):
        v = pieces[i][1].common(pieces[j][1]).Volume
        if v > 1e-6:
            ov.append(f"{pieces[i][0]}/{pieces[j][0]} {v:.3f}")
P("piece overlaps (mm3, should be none):", ", ".join(ov) if ov else "none")
P("== rear joint ==")
for x, z in BR_PINS:
    ring = Part.makeCylinder(5.0, 3.0, V(x, FLOOR_T, z), V(0, 1, 0))
    P(f"   bracket pin x {x:6.2f} z {z:6.2f}: solid above the pin (r5, 3 deep) {100*bracket.common(ring).Volume/ring.Volume:.0f}%; hole through the floor: "
      f"{not rear.isInside(V(x, FLOOR_T/2, z), 0.01, True)}")
P(f"   bracket pad face z {min(f.CenterOfMass.z for f in bracket.Faces if abs(f.normalAt(0, 0).z) > 0.99 and f.CenterOfMass.y > 150):.2f} (upper arm front {ZF:.2f} + GAP_V)")
P("== front joints ==")
for name, x, z, h in pin_specs:
    ring = Part.makeCylinder(5.0, 3.0, V(x, FLOOR_T, z), V(0, 1, 0))
    body = tower_af if "Tower" in name else post
    P(f"   {name:9s} x {x:6.2f} z {z:6.2f}: solid above the pin (r5, 3 deep) {100*body.common(ring).Volume/ring.Volume:.0f}%; hole through the base: "
      f"{not base_f.isInside(V(x, FLOOR_T/2, z), 0.01, True)}; pin tip to rear tongue {pin_down(x, z, h, FLOOR_T).distToShape(rear)[0]:.2f}")
for sgn in (1, -1):
    x = rp.x + sgn * SPLIT_PIN_DX
    ring = Part.makeCylinder(5.0, 3.0, V(x, Y_SPLIT - 3.0, TZM), V(0, 1, 0))
    P(f"   split pin x {x:6.2f} z {TZM:6.2f}: solid below the split around it {100*tower_af.cut(above_split).common(ring).Volume/ring.Volume:.0f}%; "
      f"hole in the upper part: {not t_upper.isInside(V(x, Y_SPLIT + 2.0, TZM), 0.01, True)}")
P(f"   post top y {post_p.BoundBox.YMax:.3f} (POST_TOP {POST_TOP:.3f}); upper tower top y {t_upper.BoundBox.YMax:.2f}; "
  f"flank pad plane y {max(f.CenterOfMass.y for f in t_upper.Faces if abs(f.normalAt(0, 0).y) > 0.99 and f.Area > 400 and f.CenterOfMass.z > 300):.2f} (flank {flank['c'].y:.3f} - GAP_V)")
P("== reference levers (angle error per mm of reference error) ==")
P(f"   shoulder: pad centre {((PAD_Y0+PAD_Y1)/2 - sp.y):.0f} mm above the axis -> {math.degrees(1/((PAD_Y0+PAD_Y1)/2 - sp.y)):.2f} deg/mm")
P(f"   elbow:    post centre {((FP_Z0+FP_Z1)/2 - ep.z):.0f} mm from the axis  -> {math.degrees(1/((FP_Z0+FP_Z1)/2 - ep.z)):.2f} deg/mm")
P(f"   wrist:    pad centre {((PADF_Z0+PADF_Z1)/2 - wp.z):.0f} mm from the axis   -> {math.degrees(1/((PADF_Z0+PADF_Z1)/2 - wp.z)):.2f} deg/mm (gripper flat on pad)")
P(f"   pan:      slot {((SW_Z0+SW_Z1)/2 - A['shoulder_pan'][0].z):.0f} mm from the pan axis -> {math.degrees(1/((SW_Z0+SW_Z1)/2 - A['shoulder_pan'][0].z)):.2f} deg/mm; fork arms {FLOOR_Z0-AZ0:.0f} mm long with {CLR_SIDE} per side -> up to {math.degrees(2*CLR_SIDE/(FLOOR_Z0-AZ0)):.2f} deg yaw slop")

# ======================================================================= EXPORT
for name, sh in pieces:
    sh.exportStep(os.path.join(OUT, f"so100_zero_jig_{name}.step"))
    MeshPart.meshFromShape(Shape=sh, LinearDeflection=0.02, AngularDeflection=0.2, Relative=False).write(os.path.join(OUT, f"jig_{name}.obj"))
# print frames (proper rotations, assembly (x,y,z) -> printer): rear base/bar upright (x, -z, y); rear bracket on its -X face (y, z, x);
# front base upside down (x, z, -y) so the
# underside recess prints on the bed; post on its broad -Z face (y, -x, z); towers on their -X face (y, z, x)
PRINT_FRAMES = {"rear_base": Matrix(1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1), "rear_bracket": Matrix(0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1),
                "bar": Matrix(1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1),
                "front_base": Matrix(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1), "front_post": Matrix(0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1),
                "front_tower_lower": Matrix(0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1), "front_tower_upper": Matrix(0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1)}
prints = []
for name, sh in pieces:
    s_ = sh.copy(); s_.transformShape(PRINT_FRAMES[name], True, False)
    bb = s_.BoundBox; s_.translate(V(-bb.XMin, -bb.YMin, -bb.ZMin))
    prints.append((name, s_))
for name, sh in prints:
    MeshPart.meshFromShape(Shape=sh, LinearDeflection=0.02, AngularDeflection=0.2, Relative=False).write(os.path.join(OUT, f"so100_zero_jig_{name}_print_zup.stl"))
    mm = Mesh.Mesh(os.path.join(OUT, f"so100_zero_jig_{name}_print_zup.stl"))
    P(f"print STL {name}: {sh.BoundBox.XLength:.0f} x {sh.BoundBox.YLength:.0f} x {sh.BoundBox.ZLength:.0f} mm (bed 250x210x220); facets {mm.CountFacets} solid {mm.isSolid()} nonmanifold {mm.hasNonManifolds()} selfint {mm.hasSelfIntersections()} vol {mm.Volume/1000:.0f} cm3")
arm = Part.makeCompound([S[n] for L in SP.LINKS for n in SP.LINKS[L]])
Part.makeCompound([sh for _, sh in pieces] + [arm]).exportStep(os.path.join(OUT, "so100_zero_jig_with_arm.step"))
for L, names in SP.LINKS.items():
    for n in names:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in n)
        MeshPart.meshFromShape(Shape=S[n], LinearDeflection=0.05, AngularDeflection=0.25, Relative=False).write(os.path.join(OUT, f"arm__{L}__{safe}.obj"))
json.dump(dict(info=info, lateral_clearance=CLR, reference_gap=GAP_V, side_clearance=CLR_SIDE, roll_tilt_deg=ROLL_TILT_DEG,
               axes={k: dict(point=[v[0].x, v[0].y, v[0].z], dir=[v[1].x, v[1].y, v[1].z]) for k, v in A.items()},
               refs={k: dict(n=[f["n"].x, f["n"].y, f["n"].z], c=[f["c"].x, f["c"].y, f["c"].z])
                     for k, f in (("upper_arm_front", front), ("forearm_underside", fa_under), ("gripper_flank_down", flank), ("gripper_side_plusX", side_r), ("gripper_side_minusX", side_l))},
               features=dict(shoulder_pad_z=ZF + GAP_V, shoulder_pad_y=[PAD_Y0, PAD_Y1], post_z=[FP_Z0, FP_Z1], post_top_y=POST_TOP, pad_z=[PADF_Z0, PADF_Z1],
                             slot_x=[XS_L, XS_R], slot_z=[SW_Z0, SW_Z1], slot_top_y=SW_TOP, split_z=SPLIT_Z, fork_arm_x=[AX0, AX1], bar_front_z=BZ1,
                             front_pins=[dict(name=n, x=x, z=z, h=h) for n, x, z, h in pin_specs], tower_split_y=Y_SPLIT, split_pin_x=[rp.x - SPLIT_PIN_DX, rp.x + SPLIT_PIN_DX],
                             pin_r=TOWER_PIN_R, hole_r=TOWER_HOLE_R, bracket_pins=[dict(x=x, z=z, h=BR_PIN_H) for x, z in BR_PINS],
                             bracket_foot_z=[BW_Z1, BW_Z1 + BR_FOOT_L])),
          open(os.path.join(OUT, "jig_zero_pose.json"), "w"), indent=1)
json.dump(dict(collar=[0.0, 10.0, 25.0], post=[0.0, 200.0, (FP_Z0 + FP_Z1) / 2], tower=[0.0, 215.0, (TW_Z0 + TW_Z1) / 2], shoulder=[0.0, 160.0, 95.0]),
          open(os.path.join(OUT, "views.json"), "w"))
P("exported")
rep.close()
sys.exit(0)
