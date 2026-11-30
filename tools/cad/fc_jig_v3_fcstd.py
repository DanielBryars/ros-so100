# Build an editable FreeCAD document (FCStd) for the SO-100 model-zero jig v3.
# FreeCADCmd script. env: FC_OUTDIR (where the .FCStd and fcstd_report.txt go), optional FC_REFDIR (folder with
# the generator's so100_zero_jig_{rear_base,rear_bracket,bar,front_base,front_post,front_tower_lower,front_tower_upper}.step to compare against).
#
# Contents of the document:
#   Params            spreadsheet: every dimension the jig is built from (inputs, pose-derived constants, formulas)
#   Jig_rear/bar/front  groups: Part primitives + booleans; dimensions/positions bound to Params by expressions,
#                     final solids are jig_rear_base, jig_rear_bracket, jig_bar, jig_front_base, jig_front_post,
#                     jig_front_tower_lower, jig_front_tower_upper (seven prints, see fc_jig_v3.py)
#   SO100_arm         App::Part per link (Placement = zero-pose transform) holding the original SO-100 CAD solids
#   Reference         joint axes (lines) in the zero pose, desk plane, base-plate outline marks
#   Notes             text: frames, how to edit, how the pose was derived
# Same geometry as fc_jig_v3.py (which remains the generator for the STL/STEP exports); the finals are compared
# against its STEPs at the end and the symmetric-difference volumes are written to the report.
# FreeCADCmd saves no usable GuiDocument.xml, so colours/visibility are recorded in a hand-written one inside the
# FCStd and applied for real by fc_jig_v3_gui_finish.py, which must be run in the FreeCAD GUI afterwards:
#   FC_FCSTD=<out>/so100_zero_jig_v3.FCStd freecad.exe fc_jig_v3_gui_finish.py
import os, sys, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import FreeCAD, Part
from FreeCAD import Vector as V, Matrix, Placement, Rotation
import Spreadsheet  # noqa: F401  (registers Spreadsheet::Sheet)
try:
    import FreeCADGui
    FreeCADGui.setupWithoutGUI()
    HAS_GUI = True
except Exception as e:  # pragma: no cover
    HAS_GUI = False
    _gui_err = repr(e)
import so100_pose as SP

OUT = os.environ["FC_OUTDIR"]
REF = os.environ.get("FC_REFDIR", "")
os.makedirs(OUT, exist_ok=True)
rep = open(os.path.join(OUT, "fcstd_report.txt"), "w", encoding="utf-8")


def P(*a):
    rep.write(" ".join(str(x) for x in a) + "\n")
    rep.flush()


P("ViewObjects available:", HAS_GUI if HAS_GUI else f"no ({_gui_err})")

# ----------------------------------------------------------------------------------------------- pose (as fc_jig_v3)
CLR, GAP_V, CLR_SIDE, FLOOR_T, Y_0, SPLIT_Z, LAP = 0.2, 0.05, 0.25, 6.0, 0.0, 150.0, 30.0
FX_0, FX_1, PIN_X, ARM_T, ARM_H, EAR_W = -34.4, 34.0, 29.0, 8.0, 14.0, 20.0
ROLL_TILT_DEG = 0.0   # the URDF's 0.0486795 rad wrist_roll offset was a calibration artefact, removed 23 Nov 2026 (see fc_jig_v3.py)
TOWER_PIN_R, TOWER_HOLE_R, TOWER_PIN_H, POST_PIN_H, TOWER_PIN_DX, POST_PIN_INSET = 3.0, 3.15, 5.0, 2.6, 22.0, 8.0
Y_SPLIT, SPLIT_PIN_DX, SPLIT_PIN_H = 130.0, 20.0, 6.0
BR_FOOT_L, BR_PIN_DX, BR_PIN_H = 30.0, 20.0, 5.0
BW_Z0, BW_Z1, PAD_Y0, PAD_Y1, PAD_X0, PAD_X1, GUSSET_DROP, FP_X1 = 98.5, 110.5, 185.0, 205.0, -22.0, 22.0, 18.0, 16.0

cad = SP.load_cad()
S, A, info = SP.pose_model_zero(cad, ROLL_TILT_DEG)
S0, A0, _ = SP.pose_model_zero(cad, 0.0)
LM = {L: Matrix(*vals) for L, vals in info["link_matrices"].items()}
for L, names in SP.LINKS.items():                       # the matrices must reproduce the posed solids exactly
    for n in names:
        chk = cad[n].copy()
        chk.transformShape(LM[L], True, False)
        d = chk.distToShape(S[n])[0]
        bb1, bb2 = chk.BoundBox, S[n].BoundBox
        err = max(abs(bb1.XMin - bb2.XMin), abs(bb1.XMax - bb2.XMax), abs(bb1.YMin - bb2.YMin), abs(bb1.YMax - bb2.YMax), abs(bb1.ZMin - bb2.ZMin), abs(bb1.ZMax - bb2.ZMax))
        assert err < 1e-4, (L, n, err)
P("link matrices reproduce the posed solids (bbox error < 1e-4 mm)")

ua, fa, grip, grip0 = S["SO_ARM100_08k_116_Square"], S["SO_ARM100_08k_Mirror"], S["Wrist_Roll_08c"], S0["Wrist_Roll_08c"]
front = SP.find_face(ua, (0, 0, 1), pred=lambda bb, c: bb.YMax > 200)
fa_under = SP.find_face(fa, (0, -1, 0), pred=lambda bb, c: bb.ZMax > 150)
flank = SP.find_face(grip, (0, -1, 0), pred=lambda bb, c: 150 < c.y < 215)
flank0 = SP.find_face(grip0, (0, -1, 0), pred=lambda bb, c: 150 < c.y < 215)
side_r0 = SP.find_face(grip0, (1, 0, 0), pred=lambda bb, c: c.x > 20)
side_l0 = SP.find_face(grip0, (-1, 0, 0), pred=lambda bb, c: c.x < -20)
ZF = front["c"].z
sp, ep, wp = A["shoulder_lift"][0], A["elbow_flex"][0], A["wrist_flex"][0]
rp, rd = A["wrist_roll"]
plate = S["Base_08q001"]
_ws = plate.slice(V(0, 1, 0), 8.0)
_ws.sort(key=lambda w: -w.BoundBox.DiagonalLength)
pb = _ws[0].BoundBox
PX, PZ_0, PZ_1 = pb.XMax, pb.ZMin, pb.ZMax

# ----------------------------------------------------------------------------------------------- document
doc = FreeCAD.newDocument("so100_zero_jig_v3")
doc.Label = "so100_zero_jig_v3"


GUI_PROPS = {}   # obj.Name -> dict(Visibility/ShapeColor/Transparency/LineColor): FreeCADCmd does not save a GuiDocument.xml,
                 # so one is written into the FCStd by hand after saveAs (FreeCAD converts ShapeColor to ShapeAppearance on load)


def vo(obj, visible=None, color=None, transparency=None, line=None):
    d = GUI_PROPS.setdefault(obj.Name, {})
    if visible is not None:
        obj.Visibility = visible          # App-side property, saved in Document.xml, honoured by the GUI on load
        d["Visibility"] = visible
    if color is not None:
        d["ShapeColor"] = color
    if transparency is not None:
        d["Transparency"] = transparency
    if line is not None:
        d["LineColor"] = line
    v = getattr(obj, "ViewObject", None)
    if v is None:
        return
    try:
        if visible is not None:
            v.Visibility = visible
        if color is not None and hasattr(v, "ShapeColor"):
            v.ShapeColor = color
        if transparency is not None and hasattr(v, "Transparency"):
            v.Transparency = transparency
        if line is not None and hasattr(v, "LineColor"):
            v.LineColor = line
    except Exception as e:
        P("viewobject warning", obj.Name, repr(e))


def packed_color(rgb):
    r, g, b = (int(round(c * 255)) for c in rgb)
    return (r << 24) | (g << 16) | (b << 8) | 0xFF


def write_gui_document(fcstd_path):
    """Append a GuiDocument.xml (pre-1.0 property names, which FreeCAD still reads and converts) to the saved FCStd."""
    import zipfile, shutil
    from xml.sax.saxutils import escape
    NL = "\n"
    parts = ["<?xml version='1.0' encoding='utf-8'?>", "<!--", " FreeCAD Document, see https://www.freecad.org for more information...", "-->",
             '<Document SchemaVersion="1" HasExpansion="1">', '<ViewProviderData Count="%d">' % len(GUI_PROPS)]
    for name, d in GUI_PROPS.items():
        props = []
        if "Visibility" in d:
            props.append('<Property name="Visibility" type="App::PropertyBool">' + NL + '<Bool value="%s"/>' % ("true" if d["Visibility"] else "false") + NL + '</Property>')
        if "ShapeColor" in d:
            props.append('<Property name="ShapeColor" type="App::PropertyColor">' + NL + '<PropertyColor value="%d"/>' % packed_color(d["ShapeColor"]) + NL + '</Property>')
        if "LineColor" in d:
            props.append('<Property name="LineColor" type="App::PropertyColor">' + NL + '<PropertyColor value="%d"/>' % packed_color(d["LineColor"]) + NL + '</Property>')
        if "Transparency" in d:
            props.append('<Property name="Transparency" type="App::PropertyPercent">' + NL + '<Integer value="%d"/>' % int(d["Transparency"]) + NL + '</Property>')
        parts.append('<ViewProvider name="%s" expanded="0">' % escape(name) + NL + '<Properties Count="%d" TransientCount="0">' % len(props) + NL
                     + NL.join(props) + NL + '</Properties>' + NL + '</ViewProvider>')
    cam = ("OrthographicCamera {" + NL + "  viewportMapping ADJUST_CAMERA" + NL + "  position 650 500 650" + NL + "  orientation 0.74 0.3 0.6  1.0" + NL
           + "  nearDistance 100" + NL + "  farDistance 3000" + NL + "  aspectRatio 1" + NL + "  focalDistance 1000" + NL + "  height 700" + NL + "}")
    parts += ['</ViewProviderData>', '<Camera settings="%s"/>' % cam, '</Document>', '']
    xml = NL.join(parts)
    tmp = fcstd_path + ".tmp"
    with zipfile.ZipFile(fcstd_path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename != "GuiDocument.xml":
                zout.writestr(item, zin.read(item.filename))
        zout.writestr("GuiDocument.xml", xml)
    shutil.move(tmp, fcstd_path)
    return len(GUI_PROPS)


# ---------------------------------------------------------------- Params spreadsheet
sheet = doc.addObject("Spreadsheet::Sheet", "Params")
sheet.set("A1", "name"); sheet.set("B1", "value"); sheet.set("C1", "meaning")
row = [2]
ALIASES = {}


def param(alias, value, meaning):
    r = row[0]
    sheet.set(f"A{r}", alias)
    sheet.set(f"B{r}", str(value) if not isinstance(value, str) else value)
    sheet.set(f"C{r}", meaning)
    sheet.setAlias(f"B{r}", alias)
    ALIASES[alias] = value
    row[0] += 1


def heading(text):
    r = row[0]
    sheet.set(f"A{r}", text)
    sheet.setStyle(f"A{r}", "bold")
    row[0] += 1


heading("INPUTS (edit these)")
param("CLR", CLR, "lateral clearance of the pan channel to the gripper's side flats, per side (mm)")
param("GAP_V", GAP_V, "nominal gap at every hand-seated reference: bar, shoulder pad, post, flank pad (mm)")
param("CLR_SIDE", CLR_SIDE, "fork arm to base-plate side edge, per side (mm); open if the fork binds")
param("FLOOR_T", FLOOR_T, "floor thickness (mm); lap tongue/recess are half of it")
param("Y_0", Y_0, "desk plane = base plate underside")
param("SPLIT_Z", SPLIT_Z, "rear/front piece split plane (z)")
param("LAP", LAP, "lap joint length (z)")
param("FX_0", FX_0, "front piece -X side (flat, it prints lying on this side)")
param("FX_1", FX_1, "front piece +X side")
param("PIN_X", PIN_X, "lap pins at x = +-PIN_X, z = SPLIT_Z + 5")
param("ARM_T", ARM_T, "fork arm thickness (x)")
param("ARM_H", ARM_H, "fork arm height (y); plate is 16 thick, chamfer from ~14.5")
param("EAR_W", EAR_W, "ear width outboard of each fork arm (the bar's tabs sit on the ears)")
param("ROLL_TILT_DEG", round(ROLL_TILT_DEG, 4), "gripper roll at the zero pose, + = top tilts right seen from behind. 0 since 23 Nov 2026 (the URDF's 2.789 deg was a calibration artefact, removed). NOTE: only the Channel/FlankPlaneCut rotation angles use it, and those are set numerically; re-enter them (or rerun the script) if you change it")
param("BW_Z0", BW_Z0, "shoulder bracket wall, rear face z")
param("BW_Z1", BW_Z1, "shoulder bracket wall, front face z (1.8 in front of the shoulder clip)")
param("PAD_Y0", PAD_Y0, "shoulder pad bottom (y)")
param("PAD_Y1", PAD_Y1, "shoulder pad top (y) = bracket top")
param("PAD_X0", PAD_X0, "shoulder pad -X edge")
param("PAD_X1", PAD_X1, "shoulder pad +X edge")
param("GUSSET_DROP", GUSSET_DROP, "the 45 deg gusset under the pad starts PAD_Y0 - this (clears the 4 mm boss on the upper arm at y 151..162)")
param("FP_X1", FP_X1, "forearm post +X side (post is FX_0..FP_X1 so it prints flush with the floor)")
heading("FRONT PIECE IN FOUR PRINTS (base + post + tower lower + tower upper; pins down into the base, tower split with pins up)")
param("TOWER_PIN_R", TOWER_PIN_R, "radius of the printed pins under the post and the gripper tower, and of the tower split pins")
param("TOWER_HOLE_R", TOWER_HOLE_R, "radius of the matching holes (through the base; 0.5 deeper than the pins in the upper tower)")
param("TOWER_PIN_H", TOWER_PIN_H, "gripper-tower pin length below the floor top (base is FLOOR_T thick there)")
param("POST_PIN_H", POST_PIN_H, "post pin length: over the rear piece's lap tongue the base is only FLOOR_T/2 thick")
param("TOWER_PIN_DX", TOWER_PIN_DX, "gripper-tower pins at x = ROLL_X +- this, z = channel walls mid-plane (solid there)")
param("POST_PIN_INSET", POST_PIN_INSET, "post pins at x = FX_0 + inset and FP_X1 - inset, z = post mid-plane")
param("Y_SPLIT", Y_SPLIT, "tower split plane (y); below the tower cap (TW_TOP - 6) so the cap stays with the upper part")
param("SPLIT_PIN_DX", SPLIT_PIN_DX, "split pins at x = ROLL_X +- this, z = channel walls mid-plane")
param("SPLIT_PIN_H", SPLIT_PIN_H, "split pin length above the split plane")
heading("REAR PIECE IN TWO PRINTS (fork/floor base + shoulder bracket on a foot plate with four pins down into the floor)")
param("BR_FOOT_L", BR_FOOT_L, "bracket foot plate length (z) in front of the wall; FLOOR_T thick, 60 wide like the wall")
param("BR_PIN_DX", BR_PIN_DX, "bracket pins at x = +- this; z = wall mid-plane and foot front edge - 7.5")
param("BR_PIN_H", BR_PIN_H, "bracket pin length below the floor top (floor is FLOOR_T thick there)")
heading("FROM THE POSED CAD (fc_jig_v3.py measured these; constants here)")
param("PX", round(PX, 3), "base plate half width at y=8")
param("PZ_0", round(PZ_0, 3), "base plate rear edge z")
param("PZ_1", round(PZ_1, 3), "base plate front edge z")
param("ZF", round(ZF, 3), "upper arm front flat (vertical plane) z in the zero pose")
param("EP_Z", round(ep.z, 3), "elbow axis z in the zero pose")
param("FA_UNDER_Y", round(fa_under["c"].y, 3), "forearm underside flat y (horizontal plane)")
param("FLANK_Y", round(flank["c"].y, 3), "gripper flank flat centre y (tilted plane, with roll offset)")
param("FLANK0_Y", round(flank0["c"].y, 3), "gripper flank flat y without the roll offset (slot/tower layout)")
param("FLANK_ZMIN", round(flank["bb"].ZMin, 3), "gripper flank flat extent z min")
param("FLANK_ZMAX", round(flank["bb"].ZMax, 3), "gripper flank flat extent z max")
param("SIDE_ZMIN", round(side_r0["bb"].ZMin, 3), "gripper side flats extent z min")
param("SIDE_ZMAX", round(side_r0["bb"].ZMax, 3), "gripper side flats extent z max")
param("SIDE_R_X", round(side_r0["c"].x, 3), "gripper +X side flat x (untilted)")
param("SIDE_L_X", round(side_l0["c"].x, 3), "gripper -X side flat x (untilted)")
param("ROLL_X", round(rp.x, 3), "wrist roll axis x (arm plane)")
param("ROLL_Y", round(rp.y, 3), "wrist roll axis y")
param("ROLL_Z", round(rp.z, 3), "a point on the roll axis, z (axis runs along +Z)")
heading("DERIVED (formulas)")
param("AX_0", "=PX + CLR_SIDE", "fork arm inner face |x|")
param("AX_1", "=AX_0 + ARM_T", "fork arm outer face |x|")
param("AZ_0", "=PZ_0 + 0.3", "fork arms' rear end z (0.3 short of the bar's front face)")
param("FLOOR_Z0", "=PZ_1 + CLR_SIDE", "rear floor starts just in front of the plate")
param("EAR_PIN_X", "=AX_1 + EAR_W / 2", "ear pin |x|")
param("EAR_PIN_Z", "=AZ_0 + 10", "ear pin z")
param("BZ_1", "=PZ_0 - GAP_V", "bar front face z (on the plate's rear edge)")
param("BZ_0", "=BZ_1 - 5", "bar rear face z (5 thick)")
param("BX", "=AX_1 + EAR_W", "bar half length")
param("FP_Z0", "=EP_Z + 55.2", "forearm post rear face z (under the forearm's solid cross-member)")
param("FP_Z1", "=EP_Z + 69.2", "forearm post front face z")
param("POST_TOP", "=FA_UNDER_Y - GAP_V", "forearm post top y")
param("PADF_Z0", "=FLANK_ZMIN + 4", "flank pad rear z")
param("PADF_Z1", "=FLANK_ZMAX - 4", "flank pad front z")
param("TW_Z0", "=PADF_Z0 - 12", "tower rear z")
param("TW_Z1", "=PADF_Z1 - 2", "tower front z")
param("TW_TOP", "=FLANK0_Y - GAP_V - 8", "tower top y (channel floor)")
param("SW_Z0", "=SIDE_ZMIN + 3", "channel walls rear z")
param("SW_Z1", "=SIDE_ZMAX - 3", "channel walls front z")
param("SW_TOP", "=FLANK0_Y + 43.3", "channel walls top y")
param("XS_R", "=SIDE_R_X + CLR", "channel +X wall x (before tilt)")
param("XS_L", "=SIDE_L_X - CLR", "channel -X wall x (before tilt)")
param("FZ_1", "=TW_Z1 + 13", "front piece floor end z")
doc.recompute()
# numeric values of the derived cells, for the numeric placements below (must match the generator)
for a in ("AX_0", "AX_1", "AZ_0", "FLOOR_Z0", "EAR_PIN_X", "EAR_PIN_Z", "BZ_1", "BZ_0", "BX", "FP_Z0", "FP_Z1", "POST_TOP", "PADF_Z0", "PADF_Z1",
          "TW_Z0", "TW_Z1", "TW_TOP", "SW_Z0", "SW_Z1", "SW_TOP", "XS_R", "XS_L", "FZ_1"):
    ALIASES[a] = float(sheet.get(a))
G = ALIASES
P("derived:", {k: round(G[k], 3) for k in ("AX_0", "AX_1", "BZ_1", "FP_Z0", "POST_TOP", "TW_TOP", "SW_TOP", "XS_L", "XS_R", "FZ_1")})

# ---------------------------------------------------------------- feature helpers
def ex(v):
    """expression string for a numeric/str spec: numbers as literals, strings as 'Params.<...>' expressions."""
    return f"{v:.6g}" if isinstance(v, (int, float)) else v


def box(grp, name, L, W, Hh, x, y, z, rot=None):
    """Part::Box. L/W/H along X/Y/Z. Each arg is a number or an expression string (Params.XXX ...)."""
    o = doc.addObject("Part::Box", name)
    grp.addObject(o)
    for prop, spec in (("Length", L), ("Width", W), ("Height", Hh)):
        if isinstance(spec, str):
            o.setExpression(prop, spec)
        else:
            setattr(o, prop, spec)
    base = V(*(float(eval_spec(s)) for s in (x, y, z)))
    o.Placement = Placement(base, rot or Rotation())
    for comp, spec in (("x", x), ("y", y), ("z", z)):
        if isinstance(spec, str):
            o.setExpression(f".Placement.Base.{comp}", spec)
    return o


def cyl(grp, name, r, h, x, y, z, along_y=True):
    o = doc.addObject("Part::Cylinder", name)
    grp.addObject(o)
    if isinstance(r, str):
        o.setExpression("Radius", r)
    else:
        o.Radius = r
    if isinstance(h, str):
        o.setExpression("Height", h)
    else:
        o.Height = h
    base = V(*(float(eval_spec(s)) for s in (x, y, z)))
    o.Placement = Placement(base, Rotation(V(0, 0, 1), V(0, 1, 0)) if along_y else Rotation())
    for comp, spec in (("x", x), ("y", y), ("z", z)):
        if isinstance(spec, str):
            o.setExpression(f".Placement.Base.{comp}", spec)
    return o


def eval_spec(spec):
    """evaluate a Params expression string numerically (for the initial placement)."""
    if not isinstance(spec, str):
        return spec
    e = spec.replace("Params.", "G['").replace("'] ", "'] ")
    # turn G['NAME into G['NAME']
    import re
    e = re.sub(r"G\['([A-Za-z_][A-Za-z0-9_]*)", r"G['\1']", e)
    return eval(e, {"G": G, "math": math})


def fuse(grp, name, shapes, refine=False):
    o = doc.addObject("Part::MultiFuse", name)
    grp.addObject(o)
    o.Shapes = shapes
    if hasattr(o, "Refine"):
        o.Refine = refine
    for s in shapes:
        vo(s, visible=False)
    return o


def cut(grp, name, base, tool, refine=False):
    o = doc.addObject("Part::Cut", name)
    grp.addObject(o)
    o.Base, o.Tool = base, tool
    if hasattr(o, "Refine"):
        o.Refine = refine
    vo(base, visible=False); vo(tool, visible=False)
    return o


def common(grp, name, base, tool, refine=False):
    o = doc.addObject("Part::Common", name)
    grp.addObject(o)
    o.Base, o.Tool = base, tool
    if hasattr(o, "Refine"):
        o.Refine = refine
    vo(base, visible=False); vo(tool, visible=False)
    return o


def halfspace_box(grp, name, point, normal, size=800.0):
    """Big box covering the half-space 'behind' point along normal (same as fc_jig_v3.halfspace_behind)."""
    nn = V(normal).normalize()
    pl = Placement(point, Rotation(V(0, 0, 1), nn)).multiply(Placement(V(-size / 2, -size / 2, -size), Rotation()))
    o = doc.addObject("Part::Box", name)
    grp.addObject(o)
    o.Length = o.Width = o.Height = size
    o.Placement = pl
    return o


def rotated_box(grp, name, L, W, Hh, x, y, z, center, axis, deg):
    """Box whose corner (x,y,z) [expressions] is then rotated by deg about (center, axis).
    base = R*p0 + (center - R*center): the R entries are baked into the expressions, the angle is numeric."""
    R = Rotation(axis, deg)
    c = center - R.multVec(center)
    Rm = R.toMatrix()
    o = doc.addObject("Part::Box", name)
    grp.addObject(o)
    for prop, spec in (("Length", L), ("Width", W), ("Height", Hh)):
        if isinstance(spec, str):
            o.setExpression(prop, spec)
        else:
            setattr(o, prop, spec)
    p0 = V(*(float(eval_spec(s)) for s in (x, y, z)))
    o.Placement = Placement(R.multVec(p0) + c, R)
    comps = ("x", "y", "z")
    for i, comp in enumerate(comps):
        terms = []
        for j, spec in enumerate((x, y, z)):
            a = Rm.A[i * 4 + j]
            if abs(a) > 1e-12:
                terms.append(f"({a:.9g}) * ({ex(spec)})")
        terms.append(f"({getattr(c, comp):.9g})")
        o.setExpression(f".Placement.Base.{comp}", " + ".join(terms))
    return o


# ---------------------------------------------------------------- REAR PIECE
gr = doc.addObject("App::DocumentObjectGroup", "Jig_rear")
armR = box(gr, "ForkArmR", "Params.ARM_T", "Params.ARM_H", "Params.FLOOR_Z0 - Params.AZ_0", "Params.AX_0", "Params.Y_0", "Params.AZ_0")
armL = box(gr, "ForkArmL", "Params.ARM_T", "Params.ARM_H", "Params.FLOOR_Z0 - Params.AZ_0", "-Params.AX_1", "Params.Y_0", "Params.AZ_0")
earR = box(gr, "EarR", "Params.EAR_W", "Params.FLOOR_T / 2", 20.7, "Params.AX_1", "Params.Y_0", "Params.AZ_0")
earL = box(gr, "EarL", "Params.EAR_W", "Params.FLOOR_T / 2", 20.7, "-(Params.AX_1 + Params.EAR_W)", "Params.Y_0", "Params.AZ_0")
epinR = cyl(gr, "EarPinR", 3.0, 2.6, "Params.EAR_PIN_X", "Params.Y_0 + Params.FLOOR_T / 2", "Params.EAR_PIN_Z")
epinL = cyl(gr, "EarPinL", 3.0, 2.6, "-Params.EAR_PIN_X", "Params.Y_0 + Params.FLOOR_T / 2", "Params.EAR_PIN_Z")
floorR = box(gr, "FloorRear", "2 * Params.AX_1", "Params.FLOOR_T", "Params.SPLIT_Z - Params.FLOOR_Z0", "-Params.AX_1", "Params.Y_0", "Params.FLOOR_Z0")
tongue = box(gr, "LapTongue", "(Params.FX_1 - 1) - (Params.FX_0 + 1)", "Params.FLOOR_T / 2", "Params.LAP", "Params.FX_0 + 1", "Params.Y_0", "Params.SPLIT_Z")
lpinR = cyl(gr, "LapPinR", 3.0, 2.6, "Params.PIN_X", "Params.Y_0 + Params.FLOOR_T / 2", "Params.SPLIT_Z + 5")
lpinL = cyl(gr, "LapPinL", 3.0, 2.6, "-Params.PIN_X", "Params.Y_0 + Params.FLOOR_T / 2", "Params.SPLIT_Z + 5")
wall = box(gr, "BracketWall", 60.0, "Params.PAD_Y1 - Params.FLOOR_T", "Params.BW_Z1 - Params.BW_Z0", -30.0, "Params.FLOOR_T", "Params.BW_Z0")
reach = box(gr, "BracketReach", "Params.PAD_X1 - Params.PAD_X0", "Params.PAD_Y1 - 150", "Params.BW_Z1 - (Params.ZF + Params.GAP_V)",
            "Params.PAD_X0", 150.0, "Params.ZF + Params.GAP_V")
g_pt = V(0, PAD_Y0 - GUSSET_DROP, BW_Z0)
gcut = halfspace_box(gr, "GussetCut", g_pt, V(0, 1, 1))
# bind the gusset cut's position so PAD_Y0 / GUSSET_DROP / BW_Z0 still drive it (rotation stays fixed at 45 deg)
_off = gcut.Placement.Base - g_pt
gcut.setExpression(".Placement.Base.y", f"Params.PAD_Y0 - Params.GUSSET_DROP + ({_off.y:.9g})")
gcut.setExpression(".Placement.Base.z", f"Params.BW_Z0 + ({_off.z:.9g})")
reach_c = cut(gr, "BracketReachCut", reach, gcut)
foot = box(gr, "BracketFoot", 60.0, "Params.FLOOR_T", "Params.BR_FOOT_L", -30.0, "Params.FLOOR_T", "Params.BW_Z1")
br_pins, br_holes = [], []
for i, (xs, zs) in enumerate((("Params.BR_PIN_DX", "(Params.BW_Z0 + Params.BW_Z1) / 2"), ("-Params.BR_PIN_DX", "(Params.BW_Z0 + Params.BW_Z1) / 2"),
                              ("Params.BR_PIN_DX", "Params.BW_Z1 + Params.BR_FOOT_L - 7.5"), ("-Params.BR_PIN_DX", "Params.BW_Z1 + Params.BR_FOOT_L - 7.5"))):
    br_pins.append(cyl(gr, f"BracketPin{i + 1}", "Params.TOWER_PIN_R", "Params.BR_PIN_H + 1", xs, "Params.FLOOR_T - Params.BR_PIN_H", zs))
    br_holes.append(cyl(gr, f"BracketHole{i + 1}", "Params.TOWER_HOLE_R", "Params.FLOOR_T + 2", xs, "Params.Y_0 - 1", zs))
brholes = fuse(gr, "BracketHoles", br_holes)
rear_fused = fuse(gr, "RearBaseFused", [floorR, tongue, armR, armL, earR, earL, epinR, epinL, lpinR, lpinL])
jig_rear_base = cut(gr, "jig_rear_base", rear_fused, brholes, refine=True)
jig_rear_base.Label = "jig_rear_base"
jig_rear_bracket = fuse(gr, "jig_rear_bracket", [wall, reach_c, foot] + br_pins, refine=True)
jig_rear_bracket.Label = "jig_rear_bracket"

# ---------------------------------------------------------------- BAR
gb = doc.addObject("App::DocumentObjectGroup", "Jig_bar")
barb = box(gb, "BarBody", "2 * Params.BX", 12.0, "Params.BZ_1 - Params.BZ_0", "-Params.BX", "Params.Y_0", "Params.BZ_0")
arch = box(gb, "CableArch", 26.0, 9.0, 7.0, -13.0, "Params.Y_0 - 1", "Params.BZ_0 - 1")
tabR = box(gb, "TabR", "Params.EAR_W - 0.3", "Params.FLOOR_T / 2", 21.0, "Params.AX_1 + 0.3", "Params.Y_0 + Params.FLOOR_T / 2", "Params.BZ_1")
tabL = box(gb, "TabL", "Params.EAR_W - 0.3", "Params.FLOOR_T / 2", 21.0, "-(Params.AX_1 + Params.EAR_W)", "Params.Y_0 + Params.FLOOR_T / 2", "Params.BZ_1")
holeR = cyl(gb, "TabHoleR", 3.15, "Params.FLOOR_T + 2", "Params.EAR_PIN_X", "Params.Y_0 - 1", "Params.EAR_PIN_Z")
holeL = cyl(gb, "TabHoleL", 3.15, "Params.FLOOR_T + 2", "-Params.EAR_PIN_X", "Params.Y_0 - 1", "Params.EAR_PIN_Z")
bar_a = cut(gb, "BarArched", barb, arch)
bar_f = fuse(gb, "BarWithTabs", [bar_a, tabR, tabL])
holes = fuse(gb, "TabHoles", [holeR, holeL])
jig_bar = cut(gb, "jig_bar", bar_f, holes, refine=True)
jig_bar.Label = "jig_bar"

# ---------------------------------------------------------------- FRONT PIECE
gf = doc.addObject("App::DocumentObjectGroup", "Jig_front")
floorF = box(gf, "FloorFront", "Params.FX_1 - Params.FX_0", "Params.FLOOR_T", "Params.FZ_1 - Params.SPLIT_Z", "Params.FX_0", "Params.Y_0", "Params.SPLIT_Z")
recess = box(gf, "LapRecess", "Params.FX_1 - Params.FX_0 + 2", "Params.FLOOR_T / 2 + 0.2", "Params.LAP + 0.2", "Params.FX_0 - 1", "Params.Y_0 - 0.1", "Params.SPLIT_Z - 0.1")
lholeR = cyl(gf, "LapHoleR", 3.15, "Params.FLOOR_T + 2", "Params.PIN_X", "Params.Y_0 - 1", "Params.SPLIT_Z + 5")
lholeL = cyl(gf, "LapHoleL", 3.15, "Params.FLOOR_T + 2", "-Params.PIN_X", "Params.Y_0 - 1", "Params.SPLIT_Z + 5")
post = box(gf, "ForearmPost", "Params.FP_X1 - Params.FX_0", "Params.POST_TOP - Params.FLOOR_T", "Params.FP_Z1 - Params.FP_Z0", "Params.FX_0", "Params.FLOOR_T", "Params.FP_Z0")
postc = box(gf, "ForearmPostCore", "Params.FP_X1 - Params.FX_0 - 12", "(Params.POST_TOP - 4) - (Params.FLOOR_T + 4)", "Params.FP_Z1 - Params.FP_Z0 - 8",
            "Params.FX_0 + 6", "Params.FLOOR_T + 4", "Params.FP_Z0 + 4")
tower = box(gf, "GripperTower", "Params.FX_1 - Params.FX_0", "Params.TW_TOP - Params.Y_0", "Params.TW_Z1 - Params.TW_Z0", "Params.FX_0", "Params.Y_0", "Params.TW_Z0")
towerc = box(gf, "GripperTowerCore", "Params.FX_1 - Params.FX_0 - 12", "(Params.TW_TOP - 6) - (Params.Y_0 + 6)", "Params.TW_Z1 - Params.TW_Z0 - 12",
             "Params.FX_0 + 6", "Params.Y_0 + 6", "Params.TW_Z0 + 6")
walls = box(gf, "ChannelWalls", "Params.FX_1 - Params.FX_0", "Params.SW_TOP - Params.Y_0", "Params.SW_Z1 - Params.SW_Z0", "Params.FX_0", "Params.Y_0", "Params.SW_Z0")
channel = rotated_box(gf, "Channel", "Params.XS_R - Params.XS_L", "(Params.SW_TOP + 5) - Params.TW_TOP", "(Params.SW_Z1 - Params.SW_Z0) + 2",
                      "Params.XS_L", "Params.TW_TOP", "Params.SW_Z0 - 1", rp, rd, ROLL_TILT_DEG)
padf = box(gf, "FlankPad", 24.0, "(Params.FLANK_Y + 5) - (Params.Y_0 + 2)", "Params.PADF_Z1 - Params.PADF_Z0", "Params.ROLL_X - 12", "Params.Y_0 + 2", "Params.PADF_Z0")
fcut = halfspace_box(gf, "FlankPlaneCut", flank["c"] + flank["n"] * GAP_V, flank["n"] * -1.0)
floor1 = cut(gf, "FloorFrontRecessed", floorF, recess)
lholes = fuse(gf, "LapHoles", [lholeR, lholeL])
floor2 = cut(gf, "FloorFrontDrilled", floor1, lholes)
post_h = cut(gf, "ForearmPostHollow", post, postc)
tower_h = cut(gf, "GripperTowerShell", tower, towerc)
walls_c = cut(gf, "ChannelWallsCut", walls, channel)
pad_t = common(gf, "FlankPadTrimmed", padf, fcut)
# four prints: base = drilled floor; post + 2 pins; tower (shell + channel walls + flank pad, cut at the floor top) split at Y_SPLIT
below = box(gf, "BelowFloorTop", 400.0, "Params.FLOOR_T + 100", 400.0, -200.0, -100.0, 100.0)
tower_asm = fuse(gf, "TowerAssembly", [tower_h, walls_c, pad_t])
tower_af = cut(gf, "TowerAboveFloor", tower_asm, below)
PZM, TZM = "(Params.FP_Z0 + Params.FP_Z1) / 2", "(Params.SW_Z0 + Params.SW_Z1) / 2"
pins, holes = {}, []
for name, x, z, h in (("PostPinA", "Params.FX_0 + Params.POST_PIN_INSET", PZM, "Params.POST_PIN_H"),
                      ("PostPinB", "Params.FP_X1 - Params.POST_PIN_INSET", PZM, "Params.POST_PIN_H"),
                      ("TowerPinR", "Params.ROLL_X + Params.TOWER_PIN_DX", TZM, "Params.TOWER_PIN_H"),
                      ("TowerPinL", "Params.ROLL_X - Params.TOWER_PIN_DX", TZM, "Params.TOWER_PIN_H")):
    pins[name] = cyl(gf, name, "Params.TOWER_PIN_R", h + " + 1", x, "Params.FLOOR_T - " + h, z)     # 1 mm embedded in the part above
    holes.append(cyl(gf, name.replace("Pin", "Hole"), "Params.TOWER_HOLE_R", "Params.FLOOR_T + 2", x, "Params.Y_0 - 1", z))
tholes = fuse(gf, "TowerHoles", holes)
jig_front_base = cut(gf, "jig_front_base", floor2, tholes, refine=True)
jig_front_base.Label = "jig_front_base"
jig_front_post = fuse(gf, "jig_front_post", [post_h, pins["PostPinA"], pins["PostPinB"]], refine=True)
jig_front_post.Label = "jig_front_post"
upper_hs = box(gf, "UpperHalfspace", 400.0, 400.0, 200.0, -200.0, "Params.Y_SPLIT", 250.0)
t_up = common(gf, "TowerUpperPart", tower_af, upper_hs)
t_lo = cut(gf, "TowerLowerPart", tower_af, upper_hs)
spR = cyl(gf, "SplitPinR", "Params.TOWER_PIN_R", "Params.SPLIT_PIN_H + 1", "Params.ROLL_X + Params.SPLIT_PIN_DX", "Params.Y_SPLIT - 1", TZM)
spL = cyl(gf, "SplitPinL", "Params.TOWER_PIN_R", "Params.SPLIT_PIN_H + 1", "Params.ROLL_X - Params.SPLIT_PIN_DX", "Params.Y_SPLIT - 1", TZM)
shR = cyl(gf, "SplitHoleR", "Params.TOWER_HOLE_R", "Params.SPLIT_PIN_H + 1", "Params.ROLL_X + Params.SPLIT_PIN_DX", "Params.Y_SPLIT - 0.5", TZM)
shL = cyl(gf, "SplitHoleL", "Params.TOWER_HOLE_R", "Params.SPLIT_PIN_H + 1", "Params.ROLL_X - Params.SPLIT_PIN_DX", "Params.Y_SPLIT - 0.5", TZM)
sholes = fuse(gf, "SplitHoles", [shR, shL])
jig_front_tower_lower = fuse(gf, "jig_front_tower_lower", [t_lo, pins["TowerPinR"], pins["TowerPinL"], spR, spL], refine=True)
jig_front_tower_lower.Label = "jig_front_tower_lower"
jig_front_tower_upper = cut(gf, "jig_front_tower_upper", t_up, sholes, refine=True)
jig_front_tower_upper.Label = "jig_front_tower_upper"
FINALS = ((jig_rear_base, "rear_base"), (jig_rear_bracket, "rear_bracket"), (jig_bar, "bar"), (jig_front_base, "front_base"), (jig_front_post, "front_post"),
          (jig_front_tower_lower, "front_tower_lower"), (jig_front_tower_upper, "front_tower_upper"))

# ---------------------------------------------------------------- SO-100 arm (original CAD solids in per-link containers)
arm = doc.addObject("App::Part", "SO100_arm")
arm.Label = "SO100_arm (zero pose)"
COL_SERVO = (0.15, 0.15, 0.15)
COL_PRINT = (0.93, 0.58, 0.20)
COL_PLATE = (0.55, 0.57, 0.60)
link_parts = {}
for L, names in SP.LINKS.items():
    lp = doc.addObject("App::Part", f"link_{L}")
    lp.Label = f"link_{L}"
    lp.Placement = Placement(LM[L])
    arm.addObject(lp)
    link_parts[L] = lp
    for n in names:
        f = doc.addObject("Part::Feature", "".join(c if c.isalnum() or c == "_" else "_" for c in n))
        f.Label = n
        f.Shape = cad[n]
        lp.addObject(f)
        col = COL_SERVO if "STS3215" in n else (COL_PLATE if n in ("Base_08q001", "WaveShare_Mounting_Plate_01d") else COL_PRINT)
        vo(f, color=col)

# ---------------------------------------------------------------- reference geometry
ref = doc.addObject("App::DocumentObjectGroup", "Reference")
for k, (p, d) in A.items():
    ln = doc.addObject("Part::Line", f"axis_{k}")
    half = 300.0 if k == "wrist_roll" else 70.0
    a0 = p - d * (half if k != "wrist_roll" else 40.0)
    a1 = p + d * half
    ln.X1, ln.Y1, ln.Z1, ln.X2, ln.Y2, ln.Z2 = a0.x, a0.y, a0.z, a1.x, a1.y, a1.z
    ln.Label = f"axis_{k}"
    ref.addObject(ln)
    vo(ln, line=(0.85, 0.1, 0.1))
desk = doc.addObject("Part::Plane", "DeskPlane")
desk.Length, desk.Width = 260.0, 460.0
desk.Placement = Placement(V(-130.0, Y_0, -80.0), Rotation(V(1, 0, 0), 90))   # local (u,v,0) -> (u, 0, v)
ref.addObject(desk)
vo(desk, color=(0.75, 0.75, 0.75), transparency=80)
for nm, pt in (("ref_upper_arm_front", front), ("ref_forearm_underside", fa_under), ("ref_gripper_flank", flank)):
    pl = doc.addObject("Part::Plane", nm)
    bb = pt["bb"]
    pl.Length, pl.Width = 50.0, 50.0
    n = pt["n"]
    pl.Placement = Placement(pt["c"], Rotation(V(0, 0, 1), n)).multiply(Placement(V(-25, -25, 0), Rotation()))
    pl.Label = nm
    ref.addObject(pl)
    vo(pl, color=(0.2, 0.6, 0.2), transparency=60, visible=False)

# ---------------------------------------------------------------- stand it upright in FreeCAD's Z-up world
# All object coordinates stay in the assembly frame (Y up, Z forward, X left).  This container maps
# (x, y, z) -> (x, -z, y): assembly Y (up) -> FreeCAD Z (up), assembly Z (forward) -> FreeCAD -Y (towards the
# viewer in the Front view), X unchanged.
world = doc.addObject("App::Part", "ZUp")
world.Label = "ZUp (assembly frame stood upright)"
world.Placement = Placement(V(0, 0, 0), Rotation(V(1, 0, 0), 90))
for c in (gr, gb, gf, arm, ref):
    world.addObject(c)

# ---------------------------------------------------------------- notes
notes = doc.addObject("App::TextDocument", "Notes")
notes.Text = f"""SO-100 model-zero calibration jig v3 (22 Nov 2026) -- editable FreeCAD document

FRAME: Y up, Z forward (along the arm at pan 0), X left; the base plate's underside is y = 0 (the desk).
Every object's coordinates (Params, placements, measurements of the primitives) are in that frame. The top-level
container "ZUp" only rotates the whole scene 90 deg about X so it stands upright in FreeCAD's Z-up viewport
(assembly Y -> FreeCAD Z, assembly Z (forward) -> FreeCAD -Y, X unchanged); do not put new geometry outside it.
The robot stays screwed to the desk; the jig references the plate's two side edges (fork arms), the plate's
rear edge (bar) and three flats on the arm (upper arm front, forearm underside, gripper flank).

HOW TO EDIT
 * Params spreadsheet: INPUTS are the design choices; the FROM-THE-POSED-CAD block holds numbers measured from
   the arm in the zero pose by tools/cad/fc_jig_v3.py; DERIVED are formulas. Nearly every primitive's size and
   position is an expression on these, so changing a cell and recomputing moves the jig.
 * Exceptions (set numerically): the rotation angles of Channel and FlankPlaneCut (= ROLL_TILT_DEG about the
   roll axis, 0 since 23 Nov 2026), the 45 deg rotation of GussetCut. Their positions do follow the sheet.
 * Final solids: jig_rear_base, jig_rear_bracket, jig_bar, jig_front_base, jig_front_post, jig_front_tower_lower,
   jig_front_tower_upper (Part MultiFuse/Cut, Refine on). Everything below them in each group is an intermediate
   and hidden.
 * The rear piece is two prints (23 Nov 2026, Daniel's choice): the shoulder bracket (wall, pad, gusset) stands on
   a 60 x BR_FOOT_L x FLOOR_T foot plate with four dia-6 pins in dia-6.3 holes through the fork/floor base, glue
   optional; it prints lying on its -X side so the layers run along the 200 mm wall. Params block REAR PIECE IN
   TWO PRINTS drives it.
 * The front piece is four prints (22 Nov 2026, Daniel's choice; one piece was 245 mm long): the post and the
   tower stand on dia-6 pins in dia-6.3 holes through the base (glue optional), the tower is split at Y_SPLIT
   with two pins up from the lower part. Params block FRONT PIECE IN FOUR PRINTS drives it.
 * Export for printing: select a final solid, File > Export, STL. Print orientation: rear base and bar upright
   (Y here = printer Z); rear bracket lying on its -X face; front base upside down (its top face on the bed, so the underside recess needs no support);
   post lying on its broad face; both tower parts lying on their -X face.
 * The reference arm (SO100_arm) is the SO-100 follower CAD, one App::Part per link, each link container's
   Placement being the zero-pose transform, so you can re-pose a link by editing its Placement.

THE ZERO POSE (so101_new_calib.urdf at q = 0, see tools/cad/urdf_zero_fk.py)
 upper-arm body vertical (shoulder->elbow line 13.97 deg forward, elbow 28.0 mm in front of the shoulder axis),
 forearm body horizontal (elbow->wrist line rises 2.21 deg), roll axis horizontal forward, moving jaw on top,
 gripper roll {ROLL_TILT_DEG:+.3f} deg: the upstream URDF had +2.789 deg here (wrist_roll origin pitch 0.0486795 rad =
 half the asymmetry of its +-160 deg joint limits, i.e. the author's hand-set calibration zero); it was removed from
 the URDF and the MJCF on 23 Nov 2026 so zero = gripper flats parallel to the wrist housing, jaws vertical.
 Posed axes: shoulder lift (y {sp.y:.2f}, z {sp.z:.2f}); elbow ({ep.y:.2f}, {ep.z:.2f}); wrist flex ({wp.y:.2f}, {wp.z:.2f});
 roll axis along +Z at x {rp.x:.2f}, y {rp.y:.2f}.  CAD rotations from the modelled pose: shoulder {info['shoulder_rot_deg']:+.2f},
 elbow {info['elbow_rot_deg']:+.2f}, wrist flex {info['wrist_rot_deg']:+.2f}, roll {info['roll_rot_deg']:+.2f} deg.

REGENERATION: tools/cad/fc_jig_v3_fcstd.py builds this document (FreeCADCmd 1.1, env FC_OUTDIR=<output folder>,
FC_REFDIR=<folder with the generator STEPs> for the comparison), then tools/cad/fc_jig_v3_gui_finish.py run in
the FreeCAD GUI (freecad.exe, env FC_FCSTD=<the .FCStd>) applies colours and visibility and saves, because
FreeCADCmd cannot write the GUI side of the file. tools/cad/fc_jig_v3.py makes the STEP/STL exports, contact
checks and renders. All of them read the SO-100 assembly STEP via tools/cad/so100_pose.py.
"""

# ---------------------------------------------------------------- recompute, check, save
doc.recompute()
bad = [o.Name for o in doc.Objects if "Invalid" in o.State or "Touched" in o.State]
P("objects:", len(doc.Objects), " invalid/touched after recompute:", bad)
for o, _ in FINALS:
    bb = o.Shape.BoundBox
    P(f"{o.Name}: volume {o.Shape.Volume/1000:.1f} cm3, solids {len(o.Shape.Solids)}, valid {o.Shape.isValid()}, "
      f"bbox x[{bb.XMin:.2f},{bb.XMax:.2f}] y[{bb.YMin:.2f},{bb.YMax:.2f}] z[{bb.ZMin:.2f},{bb.ZMax:.2f}]")
for i in range(len(FINALS)):
    for j in range(i + 1, len(FINALS)):
        v = FINALS[i][0].Shape.common(FINALS[j][0].Shape).Volume
        if v > 1e-6:
            P(f"!! overlap {FINALS[i][1]}/{FINALS[j][1]}: {v:.3f} mm3")
if REF:
    for o, nm in FINALS:
        path = os.path.join(REF, f"so100_zero_jig_{nm}.step")
        if not os.path.exists(path):
            P("no reference STEP", path)
            continue
        r = Part.read(path)
        d1 = o.Shape.cut(r).Volume
        d2 = r.cut(o.Shape).Volume
        rel = (d1 + d2) / r.Volume
        # the pose-derived constants are rounded to 3 decimals in the sheet, so a few mm3 of difference is expected
        P(f"vs generator STEP {nm}: doc-not-ref {d1:.4f} mm3, ref-not-doc {d2:.4f} mm3, ref volume {r.Volume/1000:.1f} cm3, "
          f"relative {rel:.1e}  {'MATCH (within the 3-decimal rounding of the pose constants)' if rel < 1e-4 else '!! DIFFERS'}")
# visibility: finals, arm, axes, desk on; intermediates off
for o in doc.Objects:
    if o.TypeId in ("Part::Box", "Part::Cylinder") or (o.TypeId in ("Part::Cut", "Part::MultiFuse", "Part::Common") and o.Label not in [f.Label for f, _ in FINALS]):
        vo(o, visible=False)
vo(jig_rear_base, visible=True, color=(0.93, 0.93, 0.88))
vo(jig_rear_bracket, visible=True, color=(0.90, 0.88, 0.76))
vo(jig_bar, visible=True, color=(0.95, 0.82, 0.70))
vo(jig_front_base, visible=True, color=(0.80, 0.86, 0.95))
vo(jig_front_post, visible=True, color=(0.72, 0.82, 0.95))
vo(jig_front_tower_lower, visible=True, color=(0.64, 0.78, 0.95))
vo(jig_front_tower_upper, visible=True, color=(0.56, 0.72, 0.95))
out = os.path.join(OUT, "so100_zero_jig_v3.FCStd")
doc.saveAs(out)
n_vp = write_gui_document(out)
P("saved", out, f"{os.path.getsize(out)/1e6:.1f} MB; GuiDocument.xml written for {n_vp} objects")
rep.close()
sys.exit(0)
